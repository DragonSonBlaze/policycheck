"""S3: metrics of the sufficiency check (gate 4) and the typed repair, computed from the traces alone (nothing is called).

Definitions (where the plan is silent, the choice is stated here):
- gate fired: the trace's gate 4 fired (gate mode only). Its false-abstention rate uses the cases whose gold verdict is
  not insufficient_information as the denominator, as the run's false_abstention_rate does.
- initial gap: a clause gap before repair (a failed pre-check, or a rater round 0 that is insufficient with a clause
  gap). Fact gaps are not clause gaps.
- repair attempted: the repair round ran (prechecks_after is set). Success: attempted and no clause gap after the
  re-check. Success rate is over attempted repairs.
- repair precision: repaired clauses that are in gold_clause_ids or gold_dependency_ids, over all repaired clauses.
- context recall before / after repair: share of the gold clause ids in the context without the repaired clauses, and
  in the final context. Cases without gold clause ids are left out.
- recovered share (the link to the Phase-0 gap): of the graph-recoverable misses (gold or dependency targets that are
  missing before repair and one hop from a primary clause), the share that a repair added.
- cost and latency are the sufficiency calls only (rater round 0 and round 1); the verdict's cost is in the run's usage.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from policycheck.answer.abstain import ABSTAIN
from policycheck.answer.sufficiency import SufficiencyTrace
from policycheck.config import Settings
from policycheck.eval.gap import case_gap
from policycheck.eval.trace import CaseTrace
from policycheck.llm.client import estimate_cost

SUFFICIENCY_ROLE = "sufficiency"


class SufficiencySummary(BaseModel):
    """Every number of the sufficiency section. None where the denominator is empty."""

    n_cases: int = 0
    n_gate_fired: int = 0
    gate_fire_rate: float | None = None
    n_gate_denominator: int = 0
    gate_false_abstention_rate: float | None = None
    n_initial_gap: int = 0
    n_repair_attempted: int = 0
    n_repair_success: int = 0
    repair_success_rate: float | None = None
    n_repairs: int = 0
    n_repairs_correct: int = 0
    repair_precision: float | None = None
    repair_tokens_mean: float | None = None
    context_recall_before: float | None = None
    context_recall_after: float | None = None
    n_recall_cases: int = 0
    n_recoverable_before: int = 0
    n_recovered: int = 0
    recovered_recoverable_share: float | None = None
    rater_calls_mean: float | None = None
    latency_ms_mean: float | None = None
    cost_usd_mean: float | None = None
    repair_types: dict[str, int] = Field(default_factory=dict)


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def initial_gap(suff: SufficiencyTrace) -> bool:
    """A clause gap before repair: a failed pre-check, or an insufficient round 0 with a clause gap (or with no item)."""
    if any(c.evaluated and not c.ok for c in suff.prechecks):
        return True
    round0 = suff.round0
    if round0 is None or round0.sufficient:
        return False
    return any(m.type != "fact" for m in round0.missing) or not round0.missing


def repair_attempted(suff: SufficiencyTrace) -> bool:
    return suff.prechecks_after is not None


def sufficiency_summary(traces: Sequence[CaseTrace], settings: Settings) -> SufficiencySummary | None:
    """The sufficiency section over the labelled ok traces that carry a sufficiency record. None when there are none."""
    checked = [t for t in traces if t.sufficiency is not None]
    if not checked:
        return None
    fired = [t for t in checked if t.sufficiency.gate.fired]
    not_abstain = [t for t in checked if t.gold.gold_verdict is not None and t.gold.gold_verdict != ABSTAIN]
    false_abstain = [t for t in fired if t.gold.gold_verdict is not None and t.gold.gold_verdict != ABSTAIN]
    initial = [t for t in checked if initial_gap(t.sufficiency)]
    attempted = [t for t in checked if repair_attempted(t.sufficiency)]
    succeeded = [t for t in attempted if t.sufficiency.sufficient]

    repairs = [(t, r) for t in checked for r in t.sufficiency.repairs]
    correct = [
        (t, r) for t, r in repairs
        if r.clause_id in set(t.gold.gold_clause_ids) | set(t.gold.gold_dependency_ids)
    ]
    type_counts: dict[str, int] = {}
    for _, r in repairs:
        type_counts[r.type] = type_counts.get(r.type, 0) + 1

    with_gold = [t for t in checked if t.gold.gold_clause_ids]
    before_recall: list[float | None] = []
    after_recall: list[float | None] = []
    recoverable_total = 0
    recovered_total = 0
    for t in with_gold:
        gold = set(t.gold.gold_clause_ids)
        repaired = {r.clause_id for r in t.sufficiency.repairs}
        context = list(dict.fromkeys(t.context_clause_ids))
        before = [cid for cid in context if cid not in repaired]
        before_recall.append(len(gold & set(before)) / len(gold))
        after_recall.append(len(gold & set(context)) / len(gold))
    for t in checked:
        repaired = [r.clause_id for r in t.sufficiency.repairs]
        if not repaired or not t.gap_ready:
            continue
        before = [cid for cid in t.context_clause_ids if cid not in set(repaired)]
        gap = case_gap(
            t.gold.gold_clause_ids, t.gold.gold_dependency_ids, t.primary_clause_ids, before, t.gap_neighbour_ids
        )
        recoverable_total += len(gap.recoverable)
        recovered_total += sum(1 for cid in gap.recoverable if cid in set(repaired))

    cost = sum(estimate_cost(c.meta, settings) for t in checked for c in t.llm_calls if c.role == SUFFICIENCY_ROLE)
    n = len(checked)
    return SufficiencySummary(
        n_cases=n,
        n_gate_fired=len(fired),
        gate_fire_rate=_rate(len(fired), n),
        n_gate_denominator=len(not_abstain),
        gate_false_abstention_rate=_rate(len(false_abstain), len(not_abstain)),
        n_initial_gap=len(initial),
        n_repair_attempted=len(attempted),
        n_repair_success=len(succeeded),
        repair_success_rate=_rate(len(succeeded), len(attempted)),
        n_repairs=len(repairs),
        n_repairs_correct=len(correct),
        repair_precision=_rate(len(correct), len(repairs)),
        repair_tokens_mean=_mean([float(t.sufficiency.repair_tokens) for t in attempted]),
        context_recall_before=_mean(before_recall),
        context_recall_after=_mean(after_recall),
        n_recall_cases=len(with_gold),
        n_recoverable_before=recoverable_total,
        n_recovered=recovered_total,
        recovered_recoverable_share=_rate(recovered_total, recoverable_total),
        rater_calls_mean=_mean([float(sum(1 for c in t.llm_calls if c.role == SUFFICIENCY_ROLE)) for t in checked]),
        latency_ms_mean=_mean([t.sufficiency.latency_ms for t in checked]),
        cost_usd_mean=(cost / n) if n else None,
        repair_types=type_counts,
    )
