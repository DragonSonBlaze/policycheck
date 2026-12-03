"""P3 Phase-0 gap metrics: what the retrieved context misses, and whether the graph could have recovered it.

For one case:
- N = gold_clause_ids + gold_dependency_ids (the clauses needed to decide)
- R = the clauses of the final context (primary plus expansions)
- G = one-hop graph neighbours of the primary clauses: every out-edge, plus in-edges of OVERRIDES, EXCEPTION_OF
  and PART_OF (the same edges expansion can follow into a primary)
- missed = N - R; recoverable = missed & G; noise_added = (context - primary) - N

The go/no-go line is the pooled share of missed clauses that are recoverable, against config eval.gap_go_threshold.
Pure functions over the trace fields (primary_clause_ids, context_clause_ids, gap_neighbour_ids, clause_types), so a
saved run can be re-scored without the database.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, Field

from policycheck.eval.trace import CaseTrace
from policycheck.index.graph import Graph

GRAPH_IN_TYPES: tuple[str, ...] = ("OVERRIDES", "EXCEPTION_OF", "PART_OF")
UNKNOWN_TYPE = "unknown"


def graph_neighbours(graph: Graph, primary_ids: Sequence[str]) -> list[str]:
    """One-hop neighbours G of the primary clauses, excluding the primaries themselves. Order: first seen."""
    primaries = set(primary_ids)
    found: dict[str, None] = {}
    for clause_id in primary_ids:
        for edge in graph.out_edges(clause_id):
            found.setdefault(edge.dst, None)
        for edge in graph.in_edges(clause_id, GRAPH_IN_TYPES):
            found.setdefault(edge.src, None)
    return [cid for cid in found if cid not in primaries]


class CaseGap(BaseModel):
    """The gap of one case. Lists keep the order of the gold labels (missed, recoverable) or of the context (noise)."""

    n_targets: int
    context_size: int
    missed: list[str] = Field(default_factory=list)
    recoverable: list[str] = Field(default_factory=list)
    noise_added: list[str] = Field(default_factory=list)

    @property
    def missed_rate(self) -> float | None:
        return len(self.missed) / self.n_targets if self.n_targets else None

    @property
    def recoverable_share(self) -> float | None:
        return len(self.recoverable) / len(self.missed) if self.missed else None

    @property
    def noise_rate(self) -> float | None:
        return len(self.noise_added) / self.context_size if self.context_size else None


def case_gap(
    gold_clause_ids: Sequence[str],
    gold_dependency_ids: Sequence[str],
    primary_ids: Sequence[str],
    context_ids: Sequence[str],
    neighbour_ids: Iterable[str],
) -> CaseGap:
    """The gap of one case from its labels and its retrieved sets (see the module docstring for the definitions)."""
    targets = list(dict.fromkeys([*gold_clause_ids, *gold_dependency_ids]))
    context = list(dict.fromkeys(context_ids))
    context_set = set(context)
    primary_set = set(primary_ids)
    target_set = set(targets)
    neighbours = set(neighbour_ids)
    missed = [cid for cid in targets if cid not in context_set]
    return CaseGap(
        n_targets=len(targets),
        context_size=len(context),
        missed=missed,
        recoverable=[cid for cid in missed if cid in neighbours],
        noise_added=[cid for cid in context if cid not in primary_set and cid not in target_set],
    )


def trace_gap(trace: CaseTrace) -> CaseGap | None:
    """The gap of a trace, or None when the trace predates P3 (gap_ready False) or has no context to measure."""
    if not trace.gap_ready:
        return None
    return case_gap(
        trace.gold.gold_clause_ids,
        trace.gold.gold_dependency_ids,
        trace.primary_clause_ids,
        trace.context_clause_ids,
        trace.gap_neighbour_ids,
    )


class GapSummary(BaseModel):
    """Phase-0 gap over the labelled cases of one run. Rates average per case; the go/no-go share pools the clauses."""

    n_cases: int
    n_cases_with_targets: int
    mean_missed_rate: float | None = None
    n_missed: int = 0
    n_recoverable: int = 0
    recoverable_share: float | None = None
    mean_recoverable_share: float | None = None
    mean_noise_added: float | None = None
    mean_noise_rate: float | None = None
    # clause_type -> {"missed", "recoverable", "not_recoverable"}; reachability -> {"graph_reachable", "not_reachable"}
    taxonomy_by_type: dict[str, dict[str, int]] = Field(default_factory=dict)
    reachability: dict[str, int] = Field(default_factory=dict)
    threshold: float = 0.5
    go_no_go: str = ""


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def go_no_go_line(recoverable: int, missed: int, threshold: float) -> str:
    """The one-line decision. GO when the pooled recoverable share reaches the threshold."""
    if missed == 0:
        return "Go/no-go: NO DATA (no missed clauses in this run)."
    share = recoverable / missed
    verdict = "GO" if share >= threshold else "NO-GO"
    return (
        f"Go/no-go (threshold {threshold * 100:.0f}% recoverable): {verdict}. "
        f"{share * 100:.1f}% of the {missed} missed clauses are one hop from a primary clause ({recoverable} recoverable)."
    )


def gap_summary(traces: Sequence[CaseTrace], threshold: float) -> GapSummary:
    """Gap over the given traces (callers pass the ok, labelled ones). Traces without gap_ready are skipped."""
    cases = [(t, trace_gap(t)) for t in traces]
    measured = [(t, g) for t, g in cases if g is not None]
    taxonomy: dict[str, Counter] = {}
    reachability: Counter = Counter()
    for trace, gap in measured:
        for cid in gap.missed:
            ctype = trace.clause_types.get(cid, UNKNOWN_TYPE)
            row = taxonomy.setdefault(ctype, Counter())
            row["missed"] += 1
            reachable = cid in gap.recoverable
            row["recoverable" if reachable else "not_recoverable"] += 1
            reachability["graph_reachable" if reachable else "not_reachable"] += 1
    n_missed = sum(len(g.missed) for _, g in measured)
    n_recoverable = sum(len(g.recoverable) for _, g in measured)
    summary = GapSummary(
        n_cases=len(measured),
        n_cases_with_targets=sum(1 for _, g in measured if g.n_targets),
        mean_missed_rate=_mean([g.missed_rate for _, g in measured]),
        n_missed=n_missed,
        n_recoverable=n_recoverable,
        recoverable_share=(n_recoverable / n_missed) if n_missed else None,
        mean_recoverable_share=_mean([g.recoverable_share for _, g in measured]),
        mean_noise_added=_mean([float(len(g.noise_added)) for _, g in measured]),
        mean_noise_rate=_mean([g.noise_rate for _, g in measured]),
        taxonomy_by_type={k: {c: v[c] for c in ("missed", "recoverable", "not_recoverable")} for k, v in sorted(taxonomy.items())},
        reachability={key: reachability.get(key, 0) for key in ("graph_reachable", "not_reachable")},
        threshold=threshold,
    )
    summary.go_no_go = go_no_go_line(n_recoverable, n_missed, threshold)
    return summary
