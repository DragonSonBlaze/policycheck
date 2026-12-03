"""P3 report sections: the Phase-0 gap section with its go/no-go line, the CI cells, and the paired-difference table."""

from __future__ import annotations

from policycheck.config import load_settings
from policycheck.eval.gap import gap_summary
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.report import gap_section, paired_section, render_summary
from policycheck.eval.stats import PairedDelta
from policycheck.eval.trace import CaseTrace, GoldLabel


def _trace(case_id: str, *, merged: list[str], correct: bool = True) -> CaseTrace:
    return CaseTrace(
        run_id="r", setup="c", split="dev", case_id=case_id, policy_id="p", category="copay", scenario="s",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=["G1", "G2"], acceptable_clause_ids=[],
                       gold_payable_inr=None, gold_dependency_ids=["D1"]),
        status="ok", system_verdict="covered" if correct else "not_covered",
        merged_clause_ids=merged, context_clause_ids=merged, primary_clause_ids=merged,
        gap_ready=True, gap_neighbour_ids=["G2"], clause_types={"G1": "benefit", "G2": "exclusion", "D1": "definition"},
    )


def test_summary_has_the_gap_section_and_the_go_no_go_line() -> None:
    settings = load_settings()
    traces = [_trace("a", merged=["G1"])]
    metrics = compute_metrics(traces, settings)
    text = render_summary("r", traces, metrics, settings, retrieval_only=False)
    assert "## Phase-0 gap" in text
    assert "| exclusion | 1 | 1 | 0 |" in text  # G2 is missed and one hop from the primary
    assert "| definition | 1 | 0 | 1 |" in text  # D1 is missed and not reachable
    assert "Go/no-go (threshold 50% recoverable): GO." in text


def test_gap_section_without_measured_cases_says_so() -> None:
    assert "No gap measured" in gap_section(gap_summary([], threshold=0.5))
    assert "No gap measured" in gap_section(None)


def test_headline_shares_show_their_interval_in_the_summary() -> None:
    settings = load_settings()
    traces = [_trace(f"c{i}", merged=["G1"], correct=i % 2 == 0) for i in range(4)]
    text = render_summary("r", traces, compute_metrics(traces, settings), settings, retrieval_only=False)
    line = next(row for row in text.splitlines() if row.startswith("| verdict accuracy |"))
    assert "50.0% [" in line and line.endswith("] |")


def test_paired_section_marks_significance_and_signs_the_delta() -> None:
    text = paired_section("run-a", [("run-b", [
        PairedDelta(metric="verdict_accuracy", n=30, delta=0.2, lo=0.05, hi=0.35),
        PairedDelta(metric="recall@5", n=30, delta=0.01, lo=-0.04, hi=0.06),
    ])])
    assert "Paired differences against `run-a`" in text
    assert "| run-b | verdict_accuracy | 30 | +20.0 pts | [+5.0, +35.0] | significant |" in text
    assert "| run-b | recall@5 | 30 | +1.0 pts | [-4.0, +6.0] | no |" in text
