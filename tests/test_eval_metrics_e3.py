"""E3 metrics on toy traces: closure and exception recall, failure taxonomy, tokens added, via contribution,
and the aggregates in compute_metrics. Pure functions; no DB, no LLM."""

from __future__ import annotations

import pytest

from policycheck.config import load_settings
from policycheck.eval.metrics import (
    classify_failure,
    compute_metrics,
    dependency_closure_recall,
    exception_recall,
    via_contribution,
)
from policycheck.eval.trace import CaseTrace, GoldLabel
from policycheck.retrieve.expand import Expansion


def test_dependency_closure_recall_is_share_of_gold_dependencies_in_context() -> None:
    assert dependency_closure_recall(["D1", "D2"], ["P", "D1"]) == pytest.approx(0.5)
    assert dependency_closure_recall([], ["P"]) is None


def test_exception_recall_only_counts_decided_by_exception_cases() -> None:
    assert exception_recall(["X1"], ["X1"], True) == pytest.approx(1.0)
    assert exception_recall(["X1"], [], True) == pytest.approx(0.0)
    assert exception_recall(["X1"], [], False) is None
    assert exception_recall([], ["X1"], True) is None


def test_classify_missing_primary_wins_over_everything() -> None:
    assert (
        classify_failure(["P"], ["D"], {"D": "definition"}, True, context_ids=["X"]) == "missing_primary"
    )


def test_classify_missing_definition() -> None:
    assert classify_failure(["P"], ["D"], {"D": "definition"}, False, ["P"]) == "missing_definition"


def test_classify_missing_exception_when_decided_by_exception() -> None:
    assert classify_failure(["P"], ["X"], {"X": "exclusion"}, True, ["P"]) == "missing_exception"


def test_classify_missing_table_row() -> None:
    assert classify_failure(["P"], ["T"], {"T": "table_row"}, False, ["P"]) == "missing_table"


def test_classify_misread_when_every_needed_clause_was_in_context() -> None:
    assert classify_failure(["P"], ["D"], {"D": "definition"}, True, ["P", "D"]) == "misread"


def test_via_contribution_counts_shown_and_cited_per_via_type() -> None:
    expansions = [
        {"clause_id": "A", "via_type": "OVERRIDES"},
        {"clause_id": "B", "via_type": "OVERRIDES"},
        {"clause_id": "C", "via_type": "USES_DEFINITION"},
    ]
    assert via_contribution(expansions, cited_ids=["B", "C", "P"]) == {
        "OVERRIDES": (2, 1),
        "USES_DEFINITION": (1, 1),
    }


def _trace(case_id: str, verdict: str | None, gold: str, context: list[str], **extra: object) -> CaseTrace:
    gold_label = GoldLabel(
        gold_verdict=gold,
        gold_clause_ids=extra.pop("gold_clause_ids", ["P"]),  # type: ignore[arg-type]
        acceptable_clause_ids=[],
        gold_payable_inr=None,
        gold_dependency_ids=extra.pop("gold_dependency_ids", []),  # type: ignore[arg-type]
        decided_by_exception=extra.pop("decided_by_exception", False),  # type: ignore[arg-type]
    )
    return CaseTrace(
        run_id="r",
        setup="d",
        split="dev",
        case_id=case_id,
        policy_id="pol",
        category="exclusion",
        scenario="s",
        gold=gold_label,
        status="ok",
        system_verdict=verdict,
        findings=[],
        merged_clause_ids=context,
        context_clause_ids=context,
        **extra,  # type: ignore[arg-type]
    )


def test_compute_metrics_reports_e3_fields_on_toy_cases() -> None:
    expansion = Expansion(
        clause_id="D", via_type="OVERRIDES", via_clause="P", direction="in", evidence="e", score=1.0, hop=1, rel=0.5, tokens=40
    )
    traces = [
        # decided by exception: gold dependency X is in context, verdict right
        _trace(
            "c1", "not_covered", "not_covered", ["P", "X"],
            gold_dependency_ids=["X"], decided_by_exception=True,
            dependency_clause_types={"X": "exclusion"}, expansions=[expansion], expansion_tokens=40,
        ),
        # decided by exception: gold dependency missing and verdict wrong
        _trace(
            "c2", "covered", "not_covered", ["P"],
            gold_dependency_ids=["X"], decided_by_exception=True,
            dependency_clause_types={"X": "exclusion"}, expansion_tokens=0,
        ),
        # no dependencies: left out of the dependency averages
        _trace("c3", "covered", "covered", ["P"], expansion_tokens=0),
    ]
    metrics = compute_metrics(traces, load_settings())
    assert metrics.n_dependency_cases == 2
    assert metrics.dependency_closure_recall == pytest.approx(0.5)
    assert metrics.n_exception_cases == 2
    assert metrics.exception_recall == pytest.approx(0.5)
    assert metrics.verdict_accuracy_exception == pytest.approx(0.5)
    assert metrics.tokens_added_mean == pytest.approx(40 / 3)
    assert metrics.failure_taxonomy["missing_exception"] == 1
    assert metrics.failure_taxonomy["misread"] == 0
    assert sum(metrics.failure_taxonomy.values()) == 1
    assert metrics.via_contribution == {"OVERRIDES": {"shown": 1, "cited": 0}}


def test_retrieval_only_run_has_no_failure_taxonomy_and_no_dependency_metrics_without_gold_deps() -> None:
    traces = [_trace("c1", None, "covered", ["P"])]
    metrics = compute_metrics(traces, load_settings())
    assert metrics.failure_taxonomy == {
        "missing_primary": 0,
        "missing_definition": 0,
        "missing_exception": 0,
        "missing_table": 0,
        "misread": 0,
    }
    assert metrics.dependency_closure_recall is None
    assert metrics.exception_recall is None
