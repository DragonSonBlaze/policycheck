"""S9: plain-text rendering of retrieval and verdict results for `policycheck ask`."""

from __future__ import annotations

from collections.abc import Sequence

from policycheck.answer.context import ClauseRow
from policycheck.retrieve.expand import Expansion, InlineNote
from policycheck.retrieve.pipeline import RetrievalResult

TOP_SHOWN = 10


def _pages(clause: ClauseRow | None) -> str:
    if clause is None:
        return "p.?"
    if clause.page_start == clause.page_end:
        return f"p.{clause.page_start}"
    return f"pp.{clause.page_start}-{clause.page_end}"


def _timings(timings: dict[str, float]) -> str:
    return ", ".join(f"{name} {value:.1f}" for name, value in timings.items())


def render_retrieval(result: RetrievalResult, clauses: dict[str, ClauseRow]) -> str:
    """Facts, facets, timings and the top clauses with headings (retrieval-only output)."""
    lines = [f"Setup {result.setup}", f"Timings (ms): {_timings(result.timings_ms)}"]
    if result.facts is not None:
        lines.append("Facts:")
        lines.append(result.facts.model_dump_json(indent=2))
    else:
        lines.append("Facts: none (setup a0 uses the raw scenario as the query)")
    if result.facets:
        lines.append("Facets:")
        lines.extend(f"  [{f.facet_type}] {f.query}" for f in result.facets)
    if result.rerank_scores:
        lines.append(f"Rerank cache: {result.rerank_cache_hits} hit(s), {result.rerank_cache_misses} miss(es)")
    lines.append(f"Top {TOP_SHOWN} clauses (merged):")
    for item in result.ranked[:TOP_SHOWN]:
        clause = clauses.get(item.clause_id)
        heading = clause.heading if clause is not None else "(not in clause table)"
        score = result.rerank_scores.get(item.clause_id)
        rerank = "" if score is None else f" | rerank {score:.3f}"
        lines.append(f"  {item.rank:>2}. {item.clause_id} | {_pages(clause)} | {heading}{rerank}")
    return "\n".join(lines)


def render_expansions(
    expansions: Sequence[Expansion],
    clauses: dict[str, ClauseRow],
    inline_notes: Sequence[InlineNote] = (),
) -> str:
    """Setup d: each clause added by dependency closure, with the via chain and evidence; then the inline
    exceptions of primary clauses (reported, not expanded)."""
    total = sum(e.tokens for e in expansions)
    lines = [f"Expansions (setup d): {len(expansions)} added, {total} tokens"]
    if not expansions:
        lines.append("  none")
    for e in expansions:
        clause = clauses.get(e.clause_id)
        heading = clause.heading if clause is not None else "(not in clause table)"
        lines.append(f"  + {e.clause_id} | {_pages(clause)} | {heading}")
        lines.append(f"      via {e.via_label()} | hop {e.hop} | score {e.score:.3f} | rel {e.rel:.2f}")
        lines.append(f'      evidence: "{e.evidence[:240]}"')
    for note in inline_notes:
        lines.append(f"  ! {note.label()}")
    return "\n".join(lines)


def render_prechecks(checks: Sequence, title: str = "Pre-checks") -> str:  # noqa: ANN001 - sufficiency.PreCheck
    """The deterministic pre-checks, one line each, with every flagged item below it (no model call behind them)."""
    lines = [f"{title} (deterministic, no model call):"]
    if not checks:
        lines.append("  none (suff.prechecks is off)")
    for check in checks:
        if not check.evaluated:
            lines.append(f"  {check.name}: not evaluated - {check.detail}")
            continue
        state = "ok" if check.ok else "FLAG"
        lines.append(f"  {check.name}: {state} - {check.detail}")
        for item in check.missing:
            hints = f" (hint {', '.join(item.hint_clause_ids)})" if item.hint_clause_ids else ""
            lines.append(f"      missing {item.type}: {item.what}{hints}")
            if item.search_query:
                lines.append(f'        query: "{item.search_query}"')
    return "\n".join(lines)


def render_sufficiency(trace, clauses: dict[str, ClauseRow]) -> str:  # noqa: ANN001 - sufficiency.SufficiencyTrace
    """Setup s / suff.mode on: pre-checks, the rater's typed gaps (round 0), the repairs with their routes, the re-check
    (round 1), what is left, and gate 4. Repaired clauses carry via REPAIR:<type> in the context."""
    lines = [f"Sufficiency check (mode {trace.mode}, repair {'on' if trace.repair else 'off'}):"]
    lines.extend("  " + line for line in render_prechecks(trace.prechecks).splitlines())
    if trace.round0 is not None:
        verdict = "sufficient" if trace.round0.sufficient else "insufficient"
        lines.append(f"  Rater round 0: {verdict} - {trace.round0.reason}")
        for item in trace.round0.missing:
            lines.append(f"      missing {item.type}: {item.what}")
            if item.search_query:
                lines.append(f'        query: "{item.search_query}"')
    if trace.repairs:
        lines.append(f"  Repairs: {len(trace.repairs)} clause(s), {trace.repair_tokens} tokens")
        for record in trace.repairs:
            clause = clauses.get(record.clause_id)
            heading = clause.heading if clause is not None else "(not in clause table)"
            lines.append(f"    + {record.clause_id} | {_pages(clause)} | {heading}")
            lines.append(f"        via {record.via} | route {record.route} | {record.tokens} tokens | for {record.type}")
    elif trace.round0 is not None or trace.prechecks:
        lines.append("  Repairs: none")
    if trace.round1 is not None:
        verdict = "sufficient" if trace.round1.sufficient else "insufficient"
        lines.append(f"  Rater round 1 (after repair): {verdict} - {trace.round1.reason}")
    if trace.prechecks_after is not None:
        flagged = [c.name for c in trace.prechecks_after if c.evaluated and not c.ok]
        lines.append(f"  Pre-checks after repair: {', '.join(flagged) if flagged else 'all ok'}")
    if trace.gaps:
        lines.append("  Clause gaps left: " + "; ".join(f"{g.type}: {g.what}" for g in trace.gaps))
    else:
        lines.append("  Clause gaps left: none")
    if trace.facts_missing:
        lines.append("  Missing user facts (reported, never blocking): " + "; ".join(f.what for f in trace.facts_missing))
    lines.append(f"  {trace.gate.name}: {'FIRED' if trace.gate.fired else 'passed'} - {trace.gate.reason}")
    return "\n".join(lines)


def _mark(checked_status: str, score: float) -> str:
    """Verification mark shown after each finding: the band and the score (plain text, no symbols)."""
    return f"[{checked_status} {score:.0f}]"


def _gate_line(gate) -> str:  # noqa: ANN001 - policycheck.answer.abstain.GateResult
    state = "not evaluated" if not gate.evaluated else ("FIRED" if gate.fired else "passed")
    return f"  {gate.name}: {state} - {gate.reason}"


def render_answer(
    result: RetrievalResult,
    answer,  # policycheck.answer.answer.AnswerResult
    clauses: dict[str, ClauseRow],
    provenance,  # policycheck.llm.provenance.Provenance | None
) -> str:
    """`ask` output (P2), in this order: facts, clauses (+ expansions), reasoning steps, verdict + confidence (with the
    gates), findings with verification marks, cost math steps, missing facts, timings and prompt versions."""
    lines: list[str] = [f"Setup {result.setup}", "Facts:"]
    lines.append(result.facts.model_dump_json(indent=2) if result.facts is not None else "  none (setup a0)")
    lines.append("Clauses (merged, top 10):")
    for item in result.ranked[:TOP_SHOWN]:
        clause = clauses.get(item.clause_id)
        heading = clause.heading if clause is not None else "(not in clause table)"
        score = result.rerank_scores.get(item.clause_id)
        rerank = "" if score is None else f" | rerank {score:.3f}"
        lines.append(f"  {item.rank:>2}. {item.clause_id} | {_pages(clause)} | {heading}{rerank}")
    if result.setup == "d":
        lines.append(render_expansions(result.expansions, clauses, result.inline_notes))
    lines.append("")

    lines.append("Reasoning steps:")
    if not answer.reasoning_enabled:
        lines.append("  off (answer.reasoning is false)")
    elif answer.model_verdict is None:
        lines.append("  not run (the verdict call was skipped by gate 1)")
    elif not answer.reasoning:
        lines.append("  none returned")
    for index, step in enumerate(answer.reasoning, start=1):
        ids = ", ".join(step.clause_ids) or "no clause"
        lines.append(f"  {index}. {step.step} [{ids}]: {step.note}")
    lines.append("")

    if answer.sufficiency is not None:
        lines.append(render_sufficiency(answer.sufficiency.trace, clauses))
        lines.append("")

    shown_verdict = answer.verdict
    if answer.model_verdict is not None and answer.model_verdict != answer.verdict:
        shown_verdict = f"{answer.verdict} (model said {answer.model_verdict}; a gate abstained)"
    lines.append(f"Verdict: {shown_verdict}")
    lines.append(f"Confidence: {answer.confidence.level} (main reason: {answer.confidence.reason})")
    lines.append(f"Summary: {answer.summary}")
    lines.append("Gates:")
    lines.extend(_gate_line(gate) for gate in answer.gates)
    lines.append("")

    lines.append("Findings:")
    if not answer.checked:
        lines.append("  none")
    for checked in answer.checked:
        f = checked.finding
        clause = clauses.get(f.clause_id)
        mark = _mark(checked.status, checked.score)
        tail = "" if checked.supporting else "  (not supporting: dropped from the answer)"
        lines.append(f"  - [{f.facet_type}] {f.clause_id} ({_pages(clause)}) effect={f.effect} {mark}{tail}")
        lines.append(f'      quote: "{f.quote}"')
        lines.append(f"      why: {f.explanation}")
    if answer.dropped_findings:
        lines.append(f"  {len(answer.dropped_findings)} finding(s) cited a clause outside the context and were dropped")
    lines.append("")

    lines.append("Cost math:")
    cost = answer.cost
    if cost is None:
        lines.append("  not computed (no verdict or no params)")
    else:
        for step in cost.steps:
            lines.append(f"  {step.name}: {step.formula} = {step.value}")
        if cost.reason:
            lines.append(f"  reason: {cost.reason}")
        lines.append(f"  payable_inr: {cost.payable_inr if cost.payable_inr is not None else 'None'}")
        if cost.deduction_inr is not None:
            lines.append(f"  deduction_inr (room rent): {cost.deduction_inr}")
        for item in cost.assumptions:
            lines.append(f"  assumption: {item}")
        for item in cost.missing:
            lines.append(f"  missing input: {item}")
    p = answer.params
    if p is not None:
        values = [
            (name, getattr(p, name))
            for name in ("room_rent_cap_pct_of_si", "room_rent_cap_inr_per_day", "copay_pct",
                         "applicable_waiting_months", "sublimit_inr")
        ]
        shown = [f"{name}={value}" for name, value in values if value is not None]
        lines.append("  limits as written: " + (", ".join(shown) if shown else "none"))
        lines.extend(f"  note: {n}" for n in p.notes)
    lines.append("")

    lines.append("Missing facts:")
    if answer.missing_facts:
        lines.extend(f"  - {m}" for m in answer.missing_facts)
    else:
        lines.append("  none")
    lines.append("")

    lines.append(f"Timings (ms): {_timings(result.timings_ms)}")
    if answer.meta is not None:
        m = answer.meta
        lines.append(
            f"Verdict call: {m.model}, {m.latency_ms:.1f} ms, input {m.input_tokens}, output {m.output_tokens}, "
            f"cache read {m.cache_read_tokens}"
        )
    if provenance is not None:
        versions = ", ".join(f"{name} {version}" for name, version in provenance.prompt_versions.items())
        models = ", ".join(f"{role} {model}" for role, model in provenance.model_ids.items())
        lines.append(f"Prompt versions: {versions}")
        lines.append(f"Models: {models}; config hash {provenance.config_hash[:12]}")
    return "\n".join(lines)
