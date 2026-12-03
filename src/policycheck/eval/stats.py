"""P3 statistics: seeded bootstrap 95% CIs over cases, and paired bootstrap differences between two runs.

Case-level values come from metrics.case_rows, so a CI describes the same cases the headline number averages over.
Resampling uses random.Random(seed): the same traces and seed always give the same interval.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from pydantic import BaseModel

from policycheck.eval.trace import CaseTrace

ALPHA = 0.05
# Headline metrics with a CI in summary.md and in the results table, keyed as in Metrics.
CI_METRICS: tuple[str, ...] = (
    "recall@5",
    "recall@10",
    "verdict_accuracy",
    "citation_precision",
    "citation_recall",
    "unsupported_combined",
    "exception_recall",
)
# Metrics compared paired in `eval compare`.
PAIRED_METRICS: tuple[str, ...] = (
    "recall@5",
    "recall@10",
    "verdict_accuracy",
    "citation_precision",
    "unsupported_combined",
    "exception_recall",
)


class Interval(BaseModel):
    """A mean with its bootstrap percentile interval."""

    point: float
    lo: float
    hi: float


class PairedDelta(BaseModel):
    """Difference run B minus run A over the cases both runs share. significant when the CI excludes 0."""

    metric: str
    n: int
    delta: float
    lo: float
    hi: float

    @property
    def significant(self) -> bool:
        return self.lo > 0 or self.hi < 0


def _percentile_bounds(means: list[float], resamples: int) -> tuple[float, float]:
    """Nearest-rank 2.5% and 97.5% of the sorted resampled statistics."""
    ordered = sorted(means)
    lo_index = max(0, math.floor(ALPHA / 2 * resamples))
    hi_index = min(resamples - 1, math.ceil((1 - ALPHA / 2) * resamples) - 1)
    return ordered[lo_index], ordered[hi_index]


def bootstrap_interval(values: Sequence[float], *, resamples: int, seed: int) -> Interval | None:
    """Mean of the values with a percentile bootstrap 95% interval. None for an empty sequence."""
    if not values:
        return None
    n = len(values)
    point = sum(values) / n
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    lo, hi = _percentile_bounds(means, resamples)
    return Interval(point=point, lo=lo, hi=hi)


def paired_delta(
    metric: str,
    a: Sequence[float],
    b: Sequence[float],
    *,
    resamples: int,
    seed: int,
) -> PairedDelta | None:
    """Mean(b) - mean(a) over aligned cases, with the same resampled case indices for both sides. None when empty."""
    if len(a) != len(b):
        raise ValueError("paired values must be aligned: same length and same case order")
    if not a:
        return None
    n = len(a)
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            index = rng.randrange(n)
            total += b[index] - a[index]
        diffs.append(total / n)
    lo, hi = _percentile_bounds(diffs, resamples)
    delta = sum(b) / n - sum(a) / n
    return PairedDelta(metric=metric, n=n, delta=delta, lo=lo, hi=hi)


def case_values(traces: Sequence[CaseTrace]) -> dict[str, dict[str, float]]:
    """Per metric in CI_METRICS / PAIRED_METRICS: case_id -> the case's 0/1 or rate value, over the labelled ok cases
    where the metric is defined (same denominators as metrics.compute_metrics)."""
    from policycheck.eval.metrics import case_rows  # local import: metrics imports this module's constants lazily

    values: dict[str, dict[str, float]] = {metric: {} for metric in CI_METRICS}
    for trace, row in case_rows(traces):
        cid = trace.case_id
        for k in (5, 10):
            value = row[f"recall@{k}"]
            if value is not None:
                values[f"recall@{k}"][cid] = float(value)
        if row["has_verdict"]:
            values["verdict_accuracy"][cid] = 1.0 if row["correct"] else 0.0
            values["unsupported_combined"][cid] = 1.0 if row["unsupported_any"] else 0.0
            if row["citation_precision"] is not None:
                values["citation_precision"][cid] = float(row["citation_precision"])
            if row["citation_recall"] is not None:  # None for a case with no gold clause
                values["citation_recall"][cid] = float(row["citation_recall"])
        if row["exc_recall"] is not None:
            values["exception_recall"][cid] = float(row["exc_recall"])
    return values


def metric_intervals(traces: Sequence[CaseTrace], *, resamples: int, seed: int) -> dict[str, list[float]]:
    """metric -> [point, lo, hi] for every CI metric that has at least one case. Keys absent when undefined."""
    out: dict[str, list[float]] = {}
    for metric, by_case in case_values(traces).items():
        interval = bootstrap_interval(list(by_case.values()), resamples=resamples, seed=seed)
        if interval is not None:
            out[metric] = [interval.point, interval.lo, interval.hi]
    return out


def paired_deltas(
    base: Sequence[CaseTrace],
    other: Sequence[CaseTrace],
    *,
    resamples: int,
    seed: int,
    metrics: Sequence[str] = PAIRED_METRICS,
) -> list[PairedDelta]:
    """Paired differences (other minus base) per metric over the case_ids both runs have a value for."""
    base_values = case_values(base)
    other_values = case_values(other)
    out: list[PairedDelta] = []
    for metric in metrics:
        shared = sorted(set(base_values[metric]) & set(other_values[metric]))
        a = [base_values[metric][cid] for cid in shared]
        b = [other_values[metric][cid] for cid in shared]
        result = paired_delta(metric, a, b, resamples=resamples, seed=seed)
        if result is not None:
            out.append(result)
    return out
