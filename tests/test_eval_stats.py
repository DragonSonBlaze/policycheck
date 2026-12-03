"""P3 statistics: seeded bootstrap intervals, paired differences and their sign, and the case values behind them."""

from __future__ import annotations

import pytest

from policycheck.config import load_settings
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.stats import (
    CI_METRICS,
    PairedDelta,
    bootstrap_interval,
    case_values,
    metric_intervals,
    paired_delta,
    paired_deltas,
)
from policycheck.eval.trace import CaseTrace, GoldLabel


def _trace(case_id: str, *, correct: bool, recall_hit: bool, setup: str = "c") -> CaseTrace:
    gold = ["G1"]
    return CaseTrace(
        run_id="r", setup=setup, split="dev", case_id=case_id, policy_id="p", category="copay", scenario="s",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=gold, acceptable_clause_ids=[], gold_payable_inr=None),
        status="ok",
        system_verdict="covered" if correct else "not_covered",
        merged_clause_ids=["G1"] if recall_hit else ["X"],
        context_clause_ids=["G1"] if recall_hit else ["X"],
        primary_clause_ids=["G1"] if recall_hit else ["X"],
    )


def test_bootstrap_is_deterministic_for_a_seed_and_brackets_the_mean() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    first = bootstrap_interval(values, resamples=1000, seed=1)
    again = bootstrap_interval(values, resamples=1000, seed=1)
    assert first == again
    assert first.point == pytest.approx(5 / 8)
    assert first.lo <= first.point <= first.hi
    assert 0.0 <= first.lo and first.hi <= 1.0


def test_a_different_seed_can_move_the_bounds_but_not_the_point() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    other = bootstrap_interval(values, resamples=1000, seed=2)
    assert other.point == pytest.approx(5 / 8)


def test_constant_values_have_a_degenerate_interval() -> None:
    interval = bootstrap_interval([1.0] * 5, resamples=200, seed=1)
    assert (interval.point, interval.lo, interval.hi) == (1.0, 1.0, 1.0)


def test_empty_values_have_no_interval() -> None:
    assert bootstrap_interval([], resamples=100, seed=1) is None


def test_paired_difference_has_the_sign_of_the_gap() -> None:
    a = [0.0] * 20
    b = [1.0] * 20
    up = paired_delta("m", a, b, resamples=500, seed=1)
    assert up.delta == pytest.approx(1.0)
    assert up.significant is True
    assert up.lo > 0
    down = paired_delta("m", b, a, resamples=500, seed=1)
    assert down.delta == pytest.approx(-1.0)
    assert down.significant is True
    assert down.hi < 0


def test_paired_difference_of_identical_runs_is_zero_and_not_significant() -> None:
    same = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    result = paired_delta("m", same, same, resamples=300, seed=1)
    assert result.delta == 0.0
    assert (result.lo, result.hi) == (0.0, 0.0)
    assert result.significant is False


def test_paired_difference_needs_aligned_cases() -> None:
    with pytest.raises(ValueError, match="aligned"):
        paired_delta("m", [1.0, 0.0], [1.0], resamples=10, seed=1)


def test_significance_is_an_interval_that_excludes_zero() -> None:
    assert PairedDelta(metric="m", n=3, delta=0.1, lo=-0.1, hi=0.3).significant is False
    assert PairedDelta(metric="m", n=3, delta=-0.1, lo=-0.3, hi=-0.01).significant is True


def test_case_values_use_the_metric_denominators() -> None:
    traces = [
        _trace("a", correct=True, recall_hit=True),
        _trace("b", correct=False, recall_hit=False),
    ]
    values = case_values(traces)
    assert values["verdict_accuracy"] == {"a": 1.0, "b": 0.0}
    assert values["recall@5"] == {"a": 1.0, "b": 0.0}
    assert set(CI_METRICS) == set(values)


def test_metric_intervals_are_stored_on_metrics_and_deterministic() -> None:
    settings = load_settings()
    traces = [_trace(f"c{i}", correct=i % 2 == 0, recall_hit=True) for i in range(6)]
    metrics = compute_metrics(traces, settings)
    assert set(metrics.ci) >= {"verdict_accuracy", "recall@5"}
    point, lo, hi = metrics.ci["verdict_accuracy"]
    assert point == pytest.approx(0.5)
    assert lo <= point <= hi
    assert metric_intervals(traces, resamples=settings.eval.bootstrap_resamples, seed=settings.eval.bootstrap_seed) == metrics.ci


def test_paired_deltas_use_only_the_shared_cases() -> None:
    base = [_trace("a", correct=False, recall_hit=True), _trace("b", correct=False, recall_hit=True)]
    other = [_trace("a", correct=True, recall_hit=True), _trace("c", correct=True, recall_hit=True)]
    deltas = paired_deltas(base, other, resamples=200, seed=1, metrics=("verdict_accuracy",))
    assert len(deltas) == 1
    assert deltas[0].n == 1  # only case a is shared
    assert deltas[0].delta == pytest.approx(1.0)
