"""S1-S2: sufficiency check over the context of one claim (gate 4). Decides whether the context clauses let a careful
reader decide coverage for this claim, and names what is missing by type.

Two checks, both recorded in the trace:
- deterministic pre-checks (no model call): every facet has a primary clause scoring at least suff.min_rerank on its own
  query (needs per-facet reranker scores, base c); an exclusion in the context whose OVERRIDES/EXCEPTION_OF in-edges
  come from clauses outside the context is flagged (type "exception"); a list item whose PART_OF rule is outside the
  context is flagged (type "primary", the rule itself, with the rule's id as a hint).
- the LLM rater (role "sufficiency", prompt llm/prompts/sufficiency.md): a structured judgement over the context clauses,
  with typed missing items. Its output never replaces the clause text; it only decides and names gaps.

Types: primary, definition, exception, table, list_item are clause gaps (they block the answer in gate mode and are
repaired by repair.py). fact is a missing user fact: it is reported as missing_facts and never blocks the answer.

Stage flow (run_sufficiency_stage): round 0 = pre-checks + rater. If there are clause gaps and repair is on, one typed
repair round adds clauses to the context (budget suff.repair_*), then round 1 = pre-checks + rater again on the repaired
context. There is never a second repair round. The gate reads the final clause gaps.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from policycheck.answer.abstain import GateResult, sufficiency_gate
from policycheck.answer.context import ClauseRow
from policycheck.answer.verdict import clause_block
from policycheck.config import Settings, SufficiencyConfig
from policycheck.index.graph import Graph
from policycheck.llm.client import CallMeta, call_structured
from policycheck.llm.prompt_files import load_prompt
from policycheck.retrieve.expand import OVERRIDE_TYPES, PART_OF
from policycheck.retrieve.facets import Facet, Facts

SufficiencyType = Literal["primary", "definition", "exception", "table", "list_item", "fact"]
CLAUSE_GAP_TYPES: tuple[str, ...] = ("primary", "definition", "exception", "table", "list_item")
CHECK_FACETS = "facet_coverage"
CHECK_EXCLUSIONS = "exclusion_override"
CHECK_LIST_ITEMS = "list_item_rule"
SUFFICIENCY_MAX_TOKENS = 1500
WHAT_MAX_WORDS = 25
MODES: tuple[str, ...] = ("off", "signal", "gate")
REPAIR_SETUP = "s"
# The check runs on the expansion setups only. Every other setup gets no hook, so its verdict is unchanged even when
# suff.mode is signal or gate.
CHECKED_SETUPS: tuple[str, ...] = ("d", REPAIR_SETUP)


class Missing(BaseModel):
    """One gap: its type, what is missing (<= 25 words), the query that would find it in policy wording, and for the
    deterministic checks the clause ids that the graph says are the missing part (hints, fetched first by repair)."""

    type: SufficiencyType
    what: str
    search_query: str = ""
    hint_clause_ids: list[str] = Field(default_factory=list)

    @field_validator("what")
    @classmethod
    def _cap_words(cls, value: str) -> str:
        words = value.split()
        return value if len(words) <= WHAT_MAX_WORDS else " ".join(words[:WHAT_MAX_WORDS])


class RaterMissing(BaseModel):
    """One gap as the rater writes it. No hint field: hints come only from the deterministic checks (the graph), so the
    model cannot name clause ids. Converted to Missing by decide()."""

    type: SufficiencyType
    what: str
    search_query: str = ""

    @field_validator("what")
    @classmethod
    def _cap_words(cls, value: str) -> str:
        words = value.split()
        return value if len(words) <= WHAT_MAX_WORDS else " ".join(words[:WHAT_MAX_WORDS])


class SufficiencyOutput(BaseModel):
    """Rater output (structured). missing is read only when sufficient is false."""

    sufficient: bool
    missing: list[RaterMissing] = Field(default_factory=list)
    reason: str = ""


class PreCheck(BaseModel):
    """One deterministic check. evaluated is False when its inputs are not available (for example no reranker scores)."""

    name: str
    evaluated: bool = True
    ok: bool = True
    detail: str
    clause_ids: list[str] = Field(default_factory=list)
    missing: list[Missing] = Field(default_factory=list)


class RepairRecord(BaseModel):
    """One clause added by the repair round: the missing type it answers, the route taken, the via label written
    into the context (REPAIR:<type>), the clause's token count and the query or lookup that found it."""

    type: str
    clause_id: str
    route: str
    via: str
    tokens: int
    query: str = ""
    what: str = ""


class RepairOutcome(BaseModel):
    """What one repair round produced: the new context rows, their records and the tokens they add."""

    rows: list[ClauseRow] = Field(default_factory=list)
    records: list[RepairRecord] = Field(default_factory=list)
    tokens: int = 0


class SufficiencyTrace(BaseModel):
    """Everything the check decided, serialisable into the case trace. gate is gate 4 (abstain.sufficiency_gate)."""

    mode: str
    repair: bool = False
    prechecks: list[PreCheck] = Field(default_factory=list)
    round0: SufficiencyOutput | None = None
    repairs: list[RepairRecord] = Field(default_factory=list)
    repair_tokens: int = 0
    prechecks_after: list[PreCheck] | None = None
    round1: SufficiencyOutput | None = None
    gaps: list[Missing] = Field(default_factory=list)
    facts_missing: list[Missing] = Field(default_factory=list)
    sufficient: bool = True
    gate: GateResult
    context_clause_ids: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class SufficiencyRun(BaseModel):
    """The check's result: the trace, the final context rows (primary, expansions, then repairs) and the metas of the
    rater calls (round 0 and, after a repair, round 1)."""

    trace: SufficiencyTrace
    rows: list[ClauseRow] = Field(default_factory=list)
    llm_meta: list[CallMeta] = Field(default_factory=list)

    @property
    def gate(self) -> GateResult:
        return self.trace.gate


# A repair hook: (clause gaps, current context rows) -> the rows to add. Built from the database in api/cli/runner.
Repairer = Callable[[Sequence[Missing], Sequence[ClauseRow]], RepairOutcome]


def resolve_mode(setup: str, cfg: SufficiencyConfig) -> str:
    """The mode a setup runs with: setup s is always gate (plus repair); every other setup uses suff.mode."""
    return "gate" if setup == REPAIR_SETUP else cfg.mode


def facet_coverage(
    primary_ids: Sequence[str],
    facets: Sequence[Facet],
    facet_scores: Mapping[str, Mapping[str, float]],
    min_rerank: float,
) -> PreCheck:
    """Every facet needs a primary clause whose reranker score on that facet's query is at least min_rerank."""
    if not facet_scores:
        return PreCheck(
            name=CHECK_FACETS,
            evaluated=False,
            detail="not evaluated: no per-facet reranker scores (setup d on base a or b)",
            clause_ids=list(primary_ids),
        )
    missing: list[Missing] = []
    for facet in facets:
        scores = facet_scores.get(facet.query, {})
        best = max((scores.get(cid, 0.0) for cid in primary_ids), default=0.0)
        if best < min_rerank:
            missing.append(
                Missing(
                    type="primary",
                    what=(
                        f"no primary clause covers the {facet.facet_type} facet "
                        f"(best reranker score {best:.2f}, needs {min_rerank:.2f})"
                    ),
                    search_query=facet.query,
                )
            )
    detail = f"{len(facets) - len(missing)} of {len(facets)} facets covered at reranker score {min_rerank:.2f} or more"
    return PreCheck(name=CHECK_FACETS, ok=not missing, detail=detail, clause_ids=list(primary_ids), missing=missing)


def exclusion_overrides(rows: Sequence[ClauseRow], graph: Graph) -> PreCheck:
    """An exclusion in the context whose override or exception clauses (in-edges OVERRIDES / EXCEPTION_OF) are not in
    the context is flagged. The missing clauses are the hints."""
    context = {row.clause_id for row in rows}
    checked: list[str] = []
    missing: list[Missing] = []
    for row in rows:
        if row.clause_type != "exclusion":
            continue
        edges = graph.in_edges(row.clause_id, list(OVERRIDE_TYPES))
        if not edges:
            continue
        checked.append(row.clause_id)
        absent = list(dict.fromkeys(edge.src for edge in edges if edge.src not in context))
        if absent:
            missing.append(
                Missing(
                    type="exception",
                    what=f"an override or exception of the exclusion {row.heading} is not in the context",
                    search_query=row.heading,
                    hint_clause_ids=absent,
                )
            )
    return PreCheck(
        name=CHECK_EXCLUSIONS,
        ok=not missing,
        detail=f"{len(checked)} exclusion(s) with overrides checked, {len(missing)} without their override in context",
        clause_ids=checked,
        missing=missing,
    )


def list_item_rules(rows: Sequence[ClauseRow], graph: Graph) -> PreCheck:
    """A list item in the context whose PART_OF rule (out-edge) is not in the context is flagged. The rule is the
    missing clause, typed primary, and its id is the hint."""
    context = {row.clause_id for row in rows}
    checked: list[str] = []
    missing: list[Missing] = []
    for row in rows:
        if row.clause_type != "list_item":
            continue
        edges = graph.out_edges(row.clause_id, [PART_OF])
        if not edges:
            continue
        checked.append(row.clause_id)
        absent = list(dict.fromkeys(edge.dst for edge in edges if edge.dst not in context))
        if absent:
            missing.append(
                Missing(
                    type="primary",
                    what=f"the rule that the list item {row.heading} belongs to is not in the context",
                    search_query=row.heading,
                    hint_clause_ids=absent,
                )
            )
    return PreCheck(
        name=CHECK_LIST_ITEMS,
        ok=not missing,
        detail=f"{len(checked)} list item(s) checked, {len(missing)} without their rule in context",
        clause_ids=checked,
        missing=missing,
    )


def run_prechecks(
    rows: Sequence[ClauseRow],
    primary_ids: Sequence[str],
    facets: Sequence[Facet],
    facet_scores: Mapping[str, Mapping[str, float]],
    graph: Graph,
    min_rerank: float,
) -> list[PreCheck]:
    """The three deterministic checks, in a fixed order."""
    return [
        facet_coverage(primary_ids, facets, facet_scores, min_rerank),
        exclusion_overrides(rows, graph),
        list_item_rules(rows, graph),
    ]


def build_sufficiency_user_prompt(
    scenario: str, facts: Facts | None, facets: Sequence[Facet], rows: Sequence[ClauseRow]
) -> str:
    """The rater's user message: the claim, the facts, the facets, then the context clauses with their via tags."""
    facts_text = facts.model_dump_json(indent=2) if facts is not None else "not available"
    facet_lines = "\n".join(f"- [{f.facet_type}] {f.query}" for f in facets) or "none"
    blocks = "\n\n".join(clause_block(row, dependency_tags=True) for row in rows)
    return (
        "Claim described by the user:\n"
        f"{scenario}\n\n"
        "Facts (JSON):\n"
        f"{facts_text}\n\n"
        "Facets (the policy topics this claim needs):\n"
        f"{facet_lines}\n\n"
        "CONTEXT CLAUSES (the only text you may rely on):\n"
        f"{blocks}\n"
    )


def rate_sufficiency(
    scenario: str, facts: Facts | None, facets: Sequence[Facet], rows: Sequence[ClauseRow], cfg: SufficiencyConfig
) -> tuple[SufficiencyOutput, CallMeta]:
    """One structured call (role cfg.rater_role) over the context. Never sends sampling parameters (client.py)."""
    user = build_sufficiency_user_prompt(scenario, facts, facets, rows)
    return call_structured(
        cfg.rater_role,
        load_prompt("sufficiency"),
        user,
        SufficiencyOutput,
        max_tokens=SUFFICIENCY_MAX_TOKENS,
    )


class Decision(BaseModel):
    """The gaps of one round: clause gaps (block the answer in gate mode) and fact gaps (reported only)."""

    gaps: list[Missing] = Field(default_factory=list)
    facts: list[Missing] = Field(default_factory=list)


def _dedupe(items: Sequence[Missing]) -> list[Missing]:
    seen: set[tuple[str, str]] = set()
    out: list[Missing] = []
    for item in items:
        key = (item.type, item.what.strip().lower())
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def decide(prechecks: Sequence[PreCheck], output: SufficiencyOutput | None) -> Decision:
    """Combine one round. A failed pre-check is a gap even when the rater said sufficient. An insufficient rater with no
    named item gets one primary gap whose search query is its own reason."""
    items = [item for check in prechecks if check.evaluated for item in check.missing]
    if output is not None and not output.sufficient:
        named = [Missing(type=m.type, what=m.what, search_query=m.search_query) for m in output.missing]
        if not named:
            named = [Missing(type="primary",
                             what=f"the rater found the context insufficient: {output.reason or 'no reason given'}",
                             search_query=output.reason)]
        items.extend(named)
    items = _dedupe(items)
    return Decision(
        gaps=[item for item in items if item.type != "fact"],
        facts=[item for item in items if item.type == "fact"],
    )


def run_sufficiency_stage(
    *,
    scenario: str,
    facts: Facts | None,
    facets: Sequence[Facet],
    rows: Sequence[ClauseRow],
    primary_ids: Sequence[str],
    facet_scores: Mapping[str, Mapping[str, float]],
    graph: Graph,
    settings: Settings,
    mode: str,
    repair: bool = False,
    repairer: Repairer | None = None,
) -> SufficiencyRun:
    """The sufficiency check for one claim. See the module docstring for the flow. Callers only invoke it when the mode
    is not off (see sufficiency_hook)."""
    if mode not in MODES or mode == "off":
        raise ValueError(f"sufficiency stage needs mode signal or gate, got {mode!r}")
    cfg = settings.suff
    started = time.perf_counter()
    prechecks = (
        run_prechecks(rows, primary_ids, facets, facet_scores, graph, cfg.min_rerank) if cfg.prechecks else []
    )
    metas: list[CallMeta] = []
    round0: SufficiencyOutput | None = None
    if cfg.rater:
        round0, meta = rate_sufficiency(scenario, facts, facets, rows, cfg)
        metas.append(meta)
    first = decide(prechecks, round0)
    final_rows = list(rows)
    final = first
    repairs: list[RepairRecord] = []
    repair_tokens = 0
    after: list[PreCheck] | None = None
    round1: SufficiencyOutput | None = None

    if repair and repairer is not None and first.gaps:
        outcome = repairer(first.gaps, final_rows)
        repairs = outcome.records
        repair_tokens = outcome.tokens
        final_rows = [*final_rows, *outcome.rows]
        after = run_prechecks(final_rows, primary_ids, facets, facet_scores, graph, cfg.min_rerank) if cfg.prechecks else []
        if cfg.rater:
            round1, meta = rate_sufficiency(scenario, facts, facets, final_rows, cfg)
            metas.append(meta)
        final = decide(after, round1)

    gate = sufficiency_gate(mode, [f"missing {item.type}: {item.what}" for item in final.gaps])
    trace = SufficiencyTrace(
        mode=mode,
        repair=repair,
        prechecks=prechecks,
        round0=round0,
        repairs=repairs,
        repair_tokens=repair_tokens,
        prechecks_after=after,
        round1=round1,
        gaps=final.gaps,
        facts_missing=final.facts,
        sufficient=not final.gaps,
        gate=gate,
        context_clause_ids=[row.clause_id for row in final_rows],
        latency_ms=round((time.perf_counter() - started) * 1000, 1),
    )
    return SufficiencyRun(trace=trace, rows=final_rows, llm_meta=metas)


def sufficiency_hook(
    *,
    setup: str,
    scenario: str,
    facts: Facts | None,
    facets: Sequence[Facet],
    primary_ids: Sequence[str],
    facet_scores: Mapping[str, Mapping[str, float]],
    graph: Graph,
    settings: Settings,
    repairer: Repairer | None = None,
) -> Callable[[list[ClauseRow]], SufficiencyRun] | None:
    """The check as a function of the context rows, for answer_claim (which runs it after gate 1). None for every setup
    other than d and s, and when the setup's mode is off, so those setups run exactly as before."""
    if setup not in CHECKED_SETUPS:
        return None
    mode = resolve_mode(setup, settings.suff)
    if mode == "off":
        return None
    repair = setup == REPAIR_SETUP

    def check(rows: list[ClauseRow]) -> SufficiencyRun:
        return run_sufficiency_stage(
            scenario=scenario,
            facts=facts,
            facets=facets,
            rows=rows,
            primary_ids=primary_ids,
            facet_scores=facet_scores,
            graph=graph,
            settings=settings,
            mode=mode,
            repair=repair,
            repairer=repairer,
        )

    return check
