"""S3: the selective accuracy curve, computed from existing traces (no call is made).

For each threshold tau in TAUS and each of two policies (suff off: gate 1 only; suff on: gate 1 plus gate 4), a labelled
case is:
- abstained when gate 1 would fire at tau (its best primary reranker score is below tau), or when suff is on and the
  trace's sufficiency check left a clause gap (the gate it would have fired);
- answered when the verdict call happened in the trace and the system gave a verdict (not insufficient_information);
- unknown otherwise: the trace never reached the verdict call (it was abstained at the run's own tau or gate), so its
  answer at this tau cannot be known without a re-run. Unknown cases are reported and left out of coverage/accuracy.

coverage = answered / (answered + abstained). accuracy = answered cases whose verdict equals the gold verdict / answered.
Traces without reranker scores (setups a and b) never fire gate 1 here, so the curve is only meaningful for base c.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from policycheck.answer.abstain import ABSTAIN
from policycheck.eval.trace import CaseTrace

TAUS: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5)
ANSWERED = "answered"
ABSTAINED = "abstained"
UNKNOWN = "unknown"


class SelectivePoint(BaseModel):
    """One point of the curve: a threshold, whether suff gate 4 is applied, and the counts behind coverage/accuracy."""

    tau: float
    suff: bool
    n_cases: int
    n_answered: int
    n_abstained: int
    n_unknown: int
    coverage: float | None
    accuracy: float | None


def best_primary_score(trace: CaseTrace) -> float | None:
    """The best reranker score among the primary clauses (None when the setup has no reranker scores)."""
    scores = [trace.rerank_scores[cid] for cid in trace.primary_clause_ids if cid in trace.rerank_scores]
    return max(scores) if scores else None


def outcome(trace: CaseTrace, tau: float, suff: bool) -> str:
    """answered, abstained or unknown for one case at one threshold (see the module docstring)."""
    score = best_primary_score(trace)
    if score is not None and score < tau:
        return ABSTAINED
    if suff and trace.sufficiency is not None and trace.sufficiency.gaps:
        return ABSTAINED
    if trace.model_verdict is None:
        return UNKNOWN
    if trace.system_verdict == ABSTAIN:
        return ABSTAINED
    return ANSWERED


def selective_points(traces: Sequence[CaseTrace], taus: Sequence[float] = TAUS) -> list[SelectivePoint]:
    """One point per (tau, suff off/on) over the labelled ok traces. Empty when no trace has reranker scores."""
    labelled = [t for t in traces if t.status == "ok" and t.gold.gold_verdict is not None]
    if not any(best_primary_score(t) is not None for t in labelled):
        return []
    points: list[SelectivePoint] = []
    for suff in (False, True):
        for tau in taus:
            outcomes = [(t, outcome(t, tau, suff)) for t in labelled]
            answered = [t for t, o in outcomes if o == ANSWERED]
            abstained = sum(1 for _, o in outcomes if o == ABSTAINED)
            unknown = sum(1 for _, o in outcomes if o == UNKNOWN)
            correct = sum(1 for t in answered if t.system_verdict == t.gold.gold_verdict)
            known = len(answered) + abstained
            points.append(SelectivePoint(
                tau=tau,
                suff=suff,
                n_cases=len(labelled),
                n_answered=len(answered),
                n_abstained=abstained,
                n_unknown=unknown,
                coverage=(len(answered) / known) if known else None,
                accuracy=(correct / len(answered)) if answered else None,
            ))
    return points
