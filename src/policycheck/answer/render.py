"""S9: plain-text rendering of retrieval and verdict results for `policycheck ask`."""

from __future__ import annotations

from collections.abc import Sequence

from policycheck.answer.context import ClauseRow
from policycheck.answer.verdict import VerdictRun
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
    lines.append(f"Top {TOP_SHOWN} clauses (merged):")
    for item in result.ranked[:TOP_SHOWN]:
        clause = clauses.get(item.clause_id)
        heading = clause.heading if clause is not None else "(not in clause table)"
        lines.append(f"  {item.rank:>2}. {item.clause_id} | {_pages(clause)} | {heading}")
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


def render_verdict(
    run: VerdictRun,
    clauses: dict[str, ClauseRow],
    timings: dict[str, float],
) -> str:
    """Verdict, summary, findings with pages, params, missing facts, drop count and timings."""
    out = run.output
    lines = [f"Verdict: {out.verdict}", "", f"Summary: {out.summary}", "", "Findings:"]
    if not out.findings:
        lines.append("  none")
    for f in out.findings:
        clause = clauses.get(f.clause_id)
        lines.append(f"  - [{f.facet_type}] {f.clause_id} ({_pages(clause)}) effect={f.effect}")
        lines.append(f'      quote: "{f.quote}"')
        lines.append(f"      why: {f.explanation}")
    lines.append("")
    lines.append("Params:")
    p = out.params
    param_values = [
        ("room_rent_cap_pct_of_si", p.room_rent_cap_pct_of_si),
        ("room_rent_cap_inr_per_day", p.room_rent_cap_inr_per_day),
        ("copay_pct", p.copay_pct),
        ("applicable_waiting_months", p.applicable_waiting_months),
        ("sublimit_inr", p.sublimit_inr),
    ]
    shown = [f"{name}={value}" for name, value in param_values if value is not None]
    lines.append("  " + (", ".join(shown) if shown else "none"))
    lines.extend(f"  note: {n}" for n in p.notes)
    lines.append("")
    lines.append("Missing facts:")
    if out.missing_facts:
        lines.extend(f"  - {m}" for m in out.missing_facts)
    else:
        lines.append("  none")
    lines.append("")
    lines.append(f"Findings dropped (clause_id not in context): {len(run.dropped_findings)}")
    lines.append(f"Timings (ms): {_timings(timings)}, verdict llm {run.meta.latency_ms:.1f}")
    lines.append(
        f"Tokens: input {run.meta.input_tokens}, output {run.meta.output_tokens}, "
        f"cache read {run.meta.cache_read_tokens}"
    )
    return "\n".join(lines)
