"""P2: one answer for one claim. Gate 1 (retrieval, no LLM call), the verdict call, quote verification, gates 2 and 3,
the cost math and the confidence level. Used by `ask` and by the eval runner, so both report the same thing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from pydantic import BaseModel, Field

from policycheck.answer.abstain import ABSTAIN, GateResult, citation_gate, model_gate, retrieval_gate
from policycheck.answer.sufficiency import SufficiencyRun
from policycheck.answer.confidence import Confidence, ConfidenceSignals, confidence
from policycheck.answer.context import ClauseRow
from policycheck.answer.costmath import CostResult, compute_cost
from policycheck.answer.verdict import Finding, Params, ReasoningStep, run_verdict
from policycheck.answer.verify import CheckedFinding, supporting_findings, verify_findings
from policycheck.config import Settings
from policycheck.llm.client import CallMeta
from policycheck.retrieve.expand import OVERRIDE_TYPES, Expansion
from policycheck.retrieve.facets import Facts


class AnswerResult(BaseModel):
    """Everything the answer shows. verdict is the final one (after the gates); model_verdict is what the model said
    (None when gate 1 skipped the call). findings are the supporting ones; checked holds every quote with its band."""

    verdict: str
    model_verdict: str | None = None
    summary: str
    reasoning: list[ReasoningStep] = Field(default_factory=list)
    reasoning_enabled: bool = True
    checked: list[CheckedFinding] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    dropped_findings: list[Finding] = Field(default_factory=list)
    params: Params | None = None
    missing_facts: list[str] = Field(default_factory=list)
    cost: CostResult | None = None
    gates: list[GateResult] = Field(default_factory=list)
    confidence: Confidence
    meta: CallMeta | None = None
    context_clause_ids: list[str] = Field(default_factory=list)
    # S1: the sufficiency check of this claim (None when suff.mode is off or the setup does not run it).
    sufficiency: SufficiencyRun | None = None

    def verified_clause_ids(self) -> list[str]:
        """Clause ids of the findings whose quote verified (score >= 90), unique, in order."""
        return list(dict.fromkeys(c.finding.clause_id for c in self.checked if c.status == "verified"))


def _primary_scores(primary_ids: Sequence[str], rerank_scores: Mapping[str, float] | None) -> dict[str, float] | None:
    if rerank_scores is None:
        return None
    return {cid: rerank_scores[cid] for cid in primary_ids if cid in rerank_scores}


def _signals(
    primary_scores: dict[str, float] | None,
    facet_types: Sequence[str],
    checked: Sequence[CheckedFinding],
    supporting: Sequence[Finding],
    expansions: Sequence[Expansion],
    abstained: bool,
) -> ConfidenceSignals:
    max_rerank = margin = None
    if primary_scores:
        ordered = sorted(primary_scores.values(), reverse=True)
        max_rerank = ordered[0]
        margin = ordered[0] - ordered[1] if len(ordered) > 1 else None
    distinct = list(dict.fromkeys(facet_types))
    supported = {f.facet_type for f in supporting}
    facet_share = len([t for t in distinct if t in supported]) / len(distinct) if distinct else None
    quote_rate = sum(1 for c in checked if c.status == "verified") / len(checked) if checked else None
    cited = {f.clause_id for f in supporting}
    uncited = any(e.via_type in OVERRIDE_TYPES and e.clause_id not in cited for e in expansions)
    return ConfidenceSignals(
        max_rerank=max_rerank,
        margin=margin,
        facet_share=facet_share,
        quote_rate=quote_rate,
        uncited_override=uncited,
        abstained=abstained,
    )


def _cost(facts: Facts | None, params: Params | None, texts: Sequence[str]) -> CostResult | None:
    if params is None:
        return None
    if facts is None:
        return CostResult(payable_inr=None, missing=["facts (not available in this setup)"])
    return compute_cost(facts, params, texts)


def answer_claim(
    scenario: str,
    facts: Facts | None,
    rows: list[ClauseRow],
    primary_ids: Sequence[str],
    rerank_scores: Mapping[str, float] | None,
    expansions: Sequence[Expansion],
    facet_types: Sequence[str],
    settings: Settings,
    dependency_tags: bool = False,
    prebuilt_user: str | list[dict] | None = None,
    sufficiency: Callable[[list[ClauseRow]], SufficiencyRun] | None = None,
) -> AnswerResult:
    """The answer for one claim. rerank_scores: clause_id -> reranker score when the setup has one, else None.
    When gate 1 fires the verdict call is not made (meta is None). sufficiency (S1-S2) is the check of the context
    (sufficiency.sufficiency_hook); it runs after gate 1 and before the verdict call. Its rows (with any repairs)
    replace the context. In gate mode an insufficient context abstains before the verdict call (gate 4)."""
    cfg = settings.answer
    context_ids = [row.clause_id for row in rows]
    primary_scores = _primary_scores(primary_ids, rerank_scores)
    gate1 = retrieval_gate(primary_scores, cfg.tau)
    if gate1.fired:
        gates = [gate1, GateResult(name="gate2_model", evaluated=False, fired=False, reason="not evaluated: no model call"),
                 GateResult(name="gate3_citations", evaluated=False, fired=False, reason="not evaluated: no model call")]
        signals = _signals(primary_scores, facet_types, [], [], expansions, abstained=True)
        return AnswerResult(
            verdict=ABSTAIN,
            summary=f"Abstained before the verdict call: {gate1.reason}.",
            reasoning_enabled=cfg.reasoning,
            gates=gates,
            confidence=confidence(signals),
            context_clause_ids=context_ids,
        )

    suff_run: SufficiencyRun | None = None
    if sufficiency is not None:
        suff_run = sufficiency(list(rows))
        rows = suff_run.rows
        context_ids = [row.clause_id for row in rows]
        if suff_run.gate.fired:
            gates = [gate1, GateResult(name="gate2_model", evaluated=False, fired=False, reason="not evaluated: no model call"),
                     GateResult(name="gate3_citations", evaluated=False, fired=False, reason="not evaluated: no model call"),
                     suff_run.gate]
            signals = _signals(primary_scores, facet_types, [], [], expansions, abstained=True)
            return AnswerResult(
                verdict=ABSTAIN,
                summary=f"Abstained before the verdict call: {suff_run.gate.reason}.",
                reasoning_enabled=cfg.reasoning,
                gates=gates,
                confidence=confidence(signals),
                context_clause_ids=context_ids,
                sufficiency=suff_run,
            )

    texts = {row.clause_id: row.text for row in rows}
    run = run_verdict(
        scenario,
        facts,
        rows,
        dependency_tags=dependency_tags,
        reasoning=cfg.reasoning,
        prebuilt_user=prebuilt_user,
    )
    output = run.output
    checked = verify_findings(output.findings, texts)
    supporting = supporting_findings(checked)
    gate2 = model_gate(output.verdict)
    gate3 = citation_gate(output.verdict, len(supporting), len(output.findings))
    verdict = ABSTAIN if (gate2.fired or gate3.fired) else output.verdict
    abstained = verdict == ABSTAIN
    cost = None if abstained else _cost(facts, output.params, [row.text for row in rows])
    signals = _signals(primary_scores, facet_types, checked, supporting, expansions, abstained=abstained)
    gates = [gate1, gate2, gate3]
    missing_facts = output.missing_facts
    if suff_run is not None:
        gates.append(suff_run.gate)
        facts_gap = [item.what for item in suff_run.trace.facts_missing]
        missing_facts = list(dict.fromkeys([*output.missing_facts, *facts_gap]))
    return AnswerResult(
        verdict=verdict,
        model_verdict=output.verdict,
        summary=output.summary,
        reasoning=output.reasoning,
        reasoning_enabled=cfg.reasoning,
        checked=checked,
        findings=supporting,
        dropped_findings=run.dropped_findings,
        params=output.params,
        missing_facts=missing_facts,
        cost=cost,
        gates=gates,
        confidence=confidence(signals),
        meta=run.meta,
        context_clause_ids=context_ids,
        sufficiency=suff_run,
    )
