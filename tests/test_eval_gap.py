"""P3 Phase-0 gap metrics on toy cases (no database, no LLM)."""

from __future__ import annotations

import pytest

from policycheck.eval.gap import GRAPH_IN_TYPES, case_gap, gap_summary, go_no_go_line, graph_neighbours, trace_gap
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.trace import CaseTrace, GoldLabel
from policycheck.index.graph import Graph
from policycheck.ingest.link import Edge
from policycheck.config import load_settings


def _edge(src: str, dst: str, edge_type: str) -> Edge:
    return Edge(src=src, dst=dst, type=edge_type, evidence="e", method="rule", confidence=1.0)


def _graph() -> Graph:
    graph = Graph(policy_id="p")
    graph.add(_edge("P", "D", "USES_DEFINITION"))      # out-edge of the primary
    graph.add(_edge("P", "X", "REFERS_TO"))            # out-edge, any type counts
    graph.add(_edge("E", "P", "EXCEPTION_OF"))         # in-edge of an override type into the primary
    graph.add(_edge("L", "P", "PART_OF"))              # in-edge PART_OF counts too
    graph.add(_edge("Q", "P", "REFERS_TO"))            # in-edge of a non-override type does not count
    graph.add(_edge("Z", "W", "OVERRIDES"))            # not touching a primary
    return graph


def test_graph_neighbours_are_one_hop_out_edges_and_override_in_edges() -> None:
    neighbours = graph_neighbours(_graph(), ["P"])
    assert neighbours == ["D", "X", "E", "L"]
    assert "Q" not in neighbours
    assert "W" not in neighbours


def test_graph_neighbours_exclude_the_primaries_themselves() -> None:
    graph = Graph(policy_id="p")
    graph.add(_edge("P", "R", "SUBJECT_TO"))
    graph.add(_edge("R", "P", "OVERRIDES"))
    assert graph_neighbours(graph, ["P", "R"]) == []


def test_in_edge_types_are_the_override_and_part_of_types() -> None:
    assert set(GRAPH_IN_TYPES) == {"OVERRIDES", "EXCEPTION_OF", "PART_OF"}


def test_case_gap_splits_missed_recoverable_and_noise() -> None:
    gap = case_gap(
        gold_clause_ids=["G1", "G2"],
        gold_dependency_ids=["D1", "D2"],
        primary_ids=["P1", "P2"],
        context_ids=["P1", "P2", "D1", "N1"],
        neighbour_ids=["G2", "D2", "N1", "OTHER"],
    )
    assert gap.n_targets == 4
    assert gap.missed == ["G1", "G2", "D2"]
    assert gap.recoverable == ["G2", "D2"]
    assert gap.noise_added == ["N1"]
    assert gap.missed_rate == pytest.approx(3 / 4)
    assert gap.recoverable_share == pytest.approx(2 / 3)
    assert gap.noise_rate == pytest.approx(1 / 4)


def test_gold_clause_that_is_also_primary_is_not_noise_and_not_missed() -> None:
    gap = case_gap(["G1"], [], ["G1"], ["G1"], [])
    assert gap.missed == []
    assert gap.noise_added == []
    assert gap.recoverable_share is None


def test_case_without_targets_has_no_missed_rate() -> None:
    gap = case_gap([], [], ["P"], ["P"], [])
    assert gap.missed_rate is None
    assert gap.noise_rate == 0.0


def _trace(case_id: str, *, gap_ready: bool = True, **overrides) -> CaseTrace:
    fields = dict(
        run_id="r",
        setup="c",
        split="dev",
        case_id=case_id,
        policy_id="p",
        category="copay",
        scenario="s",
        gold=GoldLabel(
            gold_verdict="covered",
            gold_clause_ids=["G1", "G2"],
            acceptable_clause_ids=[],
            gold_payable_inr=None,
            gold_dependency_ids=["D1"],
        ),
        status="ok",
        primary_clause_ids=["G1"],
        context_clause_ids=["G1"],
        gap_neighbour_ids=["G2"],
        clause_types={"G1": "benefit", "G2": "exclusion", "D1": "definition"},
        gap_ready=gap_ready,
    )
    fields.update(overrides)
    return CaseTrace(**fields)


def test_trace_gap_is_none_for_a_pre_p3_trace() -> None:
    assert trace_gap(_trace("old", gap_ready=False)) is None


def test_gap_summary_taxonomy_and_go_no_go() -> None:
    # Missed: G2 (exclusion, reachable), D1 (definition, not reachable).
    summary = gap_summary([_trace("a")], threshold=0.5)
    assert summary.n_cases == 1
    assert summary.n_missed == 2
    assert summary.n_recoverable == 1
    assert summary.recoverable_share == pytest.approx(0.5)
    assert summary.taxonomy_by_type == {
        "definition": {"missed": 1, "recoverable": 0, "not_recoverable": 1},
        "exclusion": {"missed": 1, "recoverable": 1, "not_recoverable": 0},
    }
    assert summary.reachability == {"graph_reachable": 1, "not_reachable": 1}
    assert summary.go_no_go.startswith("Go/no-go (threshold 50% recoverable): GO.")


def test_go_no_go_flips_below_threshold_and_reports_no_data() -> None:
    assert "NO-GO" in go_no_go_line(recoverable=1, missed=4, threshold=0.5)
    assert ": GO. " in go_no_go_line(recoverable=2, missed=4, threshold=0.5)
    assert "NO DATA" in go_no_go_line(recoverable=0, missed=0, threshold=0.5)


def test_compute_metrics_carries_the_gap_and_lc_has_no_recall() -> None:
    settings = load_settings()
    traces = [_trace("a", merged_clause_ids=["G1"])]
    metrics = compute_metrics(traces, settings)
    assert metrics.gap is not None
    assert metrics.gap.n_missed == 2
    assert metrics.recall["recall@5"] == pytest.approx(0.5)  # G1 of [G1, G2] is ranked; G2 is not
    lc = [_trace("b", setup="lc", merged_clause_ids=["G1"])]
    lc_metrics = compute_metrics(lc, settings)
    assert lc_metrics.recall["recall@5"] is None
