"""E3: dependency-closed expansion on hand-built graphs (no DB, no LLM)."""

from __future__ import annotations

import pytest

from policycheck.config import ExpansionConfig
from policycheck.index.graph import Graph
from policycheck.ingest.link import Edge
from policycheck.retrieve.expand import expand, inline_exception_notes


def _edge(src: str, dst: str, etype: str, evidence: str = "evidence text") -> Edge:
    method = "term" if etype == "USES_DEFINITION" else "rule"
    return Edge(src=src, dst=dst, type=etype, evidence=evidence, method=method)  # type: ignore[arg-type]


def _graph(edges: list[Edge], indegree: dict[str, int] | None = None) -> Graph:
    graph = Graph(policy_id="pol")
    for edge in edges:
        graph.add(edge)
    if indegree:
        graph.indegree.update(indegree)
    return graph


def _cfg(**overrides: object) -> ExpansionConfig:
    return ExpansionConfig(**overrides)  # type: ignore[arg-type]


def test_out_edges_of_primary_become_candidates_with_via_and_evidence() -> None:
    graph = _graph([_edge("P", "Q", "SUBJECT_TO", "subject to the table")])
    out = expand(["P"], graph, [], _cfg())
    assert [(e.clause_id, e.via_type, e.via_clause, e.direction, e.hop) for e in out] == [("Q", "SUBJECT_TO", "P", "out", 1)]
    assert out[0].evidence == "subject to the table"
    assert out[0].via_label() == "SUBJECT_TO P"


def test_primary_clauses_are_never_expansions() -> None:
    graph = _graph([_edge("P", "R", "REFERS_TO"), _edge("R", "P", "REFERS_TO")])
    out = expand(["P", "R"], graph, [], _cfg())
    assert out == []


def test_in_edge_override_pulls_in_the_clause_that_switches_off_the_primary() -> None:
    """The exclusion E is primary; B.2.3 OVERRIDES E. Retrieving E must also bring B.2.3 in."""
    graph = _graph([_edge("B23", "E", "OVERRIDES", "shall not apply to this Cover")])
    out = expand(["E"], graph, [], _cfg())
    assert len(out) == 1
    assert out[0].clause_id == "B23"
    assert out[0].direction == "in"
    assert out[0].via_type == "OVERRIDES"
    assert out[0].via_clause == "E"


def test_in_edges_can_be_switched_off_by_ablation() -> None:
    graph = _graph([_edge("B23", "E", "OVERRIDES")])
    assert expand(["E"], graph, [], _cfg(use_in_edges=False)) == []


def test_in_edges_only_follow_override_and_exception_types() -> None:
    graph = _graph([_edge("X", "E", "REFERS_TO"), _edge("Y", "E", "SUBJECT_TO")])
    assert expand(["E"], graph, [], _cfg()) == []


def test_must_include_reserves_override_slots_even_when_score_is_low() -> None:
    """Five SUBJECT_TO neighbours outscore the override, which points at a hub (in-degree 50). Budget 2 with one
    reserved slot: the override is kept, plus the best neighbour."""
    edges = [_edge("P", f"S{i}", "SUBJECT_TO") for i in range(5)] + [_edge("OV", "P", "OVERRIDES")]
    graph = _graph(edges, indegree={"OV": 50})
    out = expand(["P"], graph, [], _cfg(max_clauses=2, must_include_max=1))
    ids = [e.clause_id for e in out]
    assert "OV" in ids
    assert len(out) == 2


def test_without_reserved_slots_the_low_scoring_override_is_cut() -> None:
    edges = [_edge("P", f"S{i}", "SUBJECT_TO") for i in range(5)] + [_edge("OV", "P", "OVERRIDES")]
    graph = _graph(edges, indegree={"OV": 50})
    out = expand(["P"], graph, [], _cfg(max_clauses=2, must_include_max=0))
    assert "OV" not in [e.clause_id for e in out]


def test_hub_damping_orders_a_generic_clause_below_a_specific_one() -> None:
    graph = _graph(
        [_edge("P", "SPECIFIC", "USES_DEFINITION"), _edge("P", "HUB", "USES_DEFINITION")],
        indegree={"HUB": 100, "SPECIFIC": 0},
    )
    out = expand(["P"], graph, [], _cfg())
    assert [e.clause_id for e in out] == ["SPECIFIC", "HUB"]
    assert out[0].score > out[1].score


def test_weights_order_types_before_damping() -> None:
    graph = _graph([_edge("P", "A", "REFERS_TO"), _edge("P", "B", "OVERRIDES")])
    out = expand(["P"], graph, [], _cfg())
    assert [e.clause_id for e in out] == ["B", "A"]


def test_clause_count_budget_cuts_the_tail() -> None:
    graph = _graph([_edge("P", f"C{i}", "SUBJECT_TO") for i in range(6)])
    assert len(expand(["P"], graph, [], _cfg(max_clauses=3))) == 3


def test_token_budget_skips_clauses_that_do_not_fit_and_keeps_filling() -> None:
    graph = _graph([_edge("P", "BIG", "OVERRIDES"), _edge("P", "SMALL", "SUBJECT_TO")])
    tokens = {"BIG": 900, "SMALL": 100}
    out = expand(["P"], graph, [], _cfg(max_tokens=500), token_count=lambda cid: tokens[cid])
    assert [e.clause_id for e in out] == ["SMALL"]
    assert sum(e.tokens for e in out) == 100


def test_second_hop_only_along_overrides_and_exceptions() -> None:
    graph = _graph(
        [
            _edge("P", "Q", "REFERS_TO"),
            _edge("Q", "DEF", "USES_DEFINITION"),  # never on hop 2
            _edge("Q", "SUB", "SUBJECT_TO"),  # never on hop 2
            _edge("Q", "REF", "REFERS_TO"),  # never on hop 2
            _edge("Q", "EXC", "EXCEPTION_OF"),  # allowed on hop 2
            _edge("EXC", "DEEP", "OVERRIDES"),  # hop 3: never
        ]
    )
    out = {e.clause_id: e for e in expand(["P"], graph, [], _cfg())}
    assert set(out) == {"Q", "EXC"}
    assert out["Q"].hop == 1
    assert out["EXC"].hop == 2
    assert out["EXC"].via_clause == "Q"
    assert out["EXC"].path == ["P", "Q", "EXC"]
    assert out["EXC"].via_label() == "EXCEPTION_OF P -> Q"


def test_hop_two_definitions_are_blocked_even_when_reached_from_an_exception() -> None:
    graph = _graph([_edge("P", "Q", "OVERRIDES"), _edge("Q", "DEF", "USES_DEFINITION")])
    out = expand(["P"], graph, [], _cfg(), clause_types={"DEF": "definition"})
    assert [e.clause_id for e in out] == ["Q"]


def test_a_definition_primary_does_not_expand_through_uses_definition() -> None:
    graph = _graph([_edge("D", "T1", "USES_DEFINITION"), _edge("D", "R", "REFERS_TO")])
    out = expand(["D"], graph, [], _cfg(), clause_types={"D": "definition"})
    assert [e.clause_id for e in out] == ["R"]
    benefit = expand(["B"], _graph([_edge("B", "T1", "USES_DEFINITION")]), [], _cfg(), clause_types={"B": "benefit"})
    assert [e.clause_id for e in benefit] == ["T1"]


def test_definition_flood_is_capped_at_the_uses_definition_cap() -> None:
    graph = _graph([_edge("P", f"DEF{i}", "USES_DEFINITION") for i in range(10)])
    out = expand(["P"], graph, [], _cfg())
    assert len(out) == 3
    assert all(e.via_type == "USES_DEFINITION" for e in out)


def test_type_caps_do_not_limit_override_or_subject_to() -> None:
    graph = _graph([_edge("P", f"S{i}", "SUBJECT_TO") for i in range(6)])
    assert len(expand(["P"], graph, [], _cfg())) == 6


def test_zero_cap_switches_a_type_off() -> None:
    graph = _graph([_edge("P", "SUM", "SUMMARISED_BY"), _edge("P", "R", "REFERS_TO")])
    out = expand(["P"], graph, [], _cfg())
    assert [e.clause_id for e in out] == ["R"]


def test_shared_definition_referenced_by_two_primaries_gets_the_bonus() -> None:
    graph = _graph(
        [
            _edge("P1", "SHARED", "SUBJECT_TO"),
            _edge("P2", "SHARED", "SUBJECT_TO"),
            _edge("P1", "ONCE", "SUBJECT_TO"),
        ]
    )
    types = {"SHARED": "definition", "ONCE": "other"}
    scores = {e.clause_id: e.score for e in expand(["P1", "P2"], graph, [], _cfg(), clause_types=types)}
    assert scores["SHARED"] == pytest.approx(scores["ONCE"] * 1.3, rel=1e-4)
    no_types = {e.clause_id: e.score for e in expand(["P1", "P2"], graph, [], _cfg())}
    assert no_types["SHARED"] == pytest.approx(no_types["ONCE"], rel=1e-4)


def test_relevance_is_min_max_normalised_per_case_and_max_over_queries() -> None:
    graph = _graph([_edge("P", "X", "SUBJECT_TO"), _edge("P", "Y", "SUBJECT_TO"), _edge("P", "Z", "SUBJECT_TO")])
    raw = {
        ("q1", "X"): 0.2, ("q1", "Y"): 0.6, ("q1", "Z"): 1.0,
        ("q2", "X"): 0.1, ("q2", "Y"): 0.2, ("q2", "Z"): 0.3,
    }
    out = {e.clause_id: e for e in expand(["P"], graph, ["q1", "q2"], _cfg(), relevance=lambda q, c: raw[(q, c)])}
    assert out["Z"].rel == pytest.approx(1.0)
    assert out["Y"].rel == pytest.approx(0.5)
    assert out["X"].rel == pytest.approx(0.0)


def test_relevance_range_spans_zero_to_one_regardless_of_cosine_level() -> None:
    graph = _graph([_edge("P", "X", "SUBJECT_TO"), _edge("P", "Y", "SUBJECT_TO")])
    flat = {"X": 0.70, "Y": 0.80}  # bge-like cosines in a narrow band
    out = {e.clause_id: e.rel for e in expand(["P"], graph, ["q"], _cfg(), relevance=lambda q, c: flat[c])}
    assert out == {"X": pytest.approx(0.0), "Y": pytest.approx(1.0)}


def test_weak_types_below_threshold_include_uses_definition() -> None:
    graph = _graph([_edge("P", "LOW", "USES_DEFINITION"), _edge("P", "HIGH", "USES_DEFINITION")])
    rel = {"LOW": 0.0, "HIGH": 1.0}
    out = expand(["P"], graph, ["q"], _cfg(), relevance=lambda q, c: rel[c])
    assert [e.clause_id for e in out] == ["HIGH"]


def test_inline_exception_primary_is_reported_not_expanded() -> None:
    notes = inline_exception_notes(
        ["EXC", "PLAIN"],
        {"EXC": "Intro words. Investigative treatment is excluded except for fractures. Other text.", "PLAIN": "Nothing here."},
        {"EXC": True, "PLAIN": False},
    )
    assert [n.clause_id for n in notes] == ["EXC"]
    assert notes[0].sentence == "Investigative treatment is excluded except for fractures."
    assert notes[0].label().startswith("inline exception in EXC: ")


def test_types_enabled_narrows_the_edge_types_considered() -> None:
    graph = _graph([_edge("P", "A", "SUBJECT_TO"), _edge("P", "B", "REFERS_TO")])
    out = expand(["P"], graph, [], _cfg(types_enabled=["REFERS_TO"]))
    assert [e.clause_id for e in out] == ["B"]


def test_weak_types_below_relevance_threshold_are_dropped() -> None:
    graph = _graph([_edge("P", "LOW", "REFERS_TO"), _edge("P", "HIGH", "REFERS_TO")])
    rel = {"LOW": 0.05, "HIGH": 0.9}
    out = expand(["P"], graph, ["q"], _cfg(), relevance=lambda q, cid: rel[cid])
    assert [e.clause_id for e in out] == ["HIGH"]


def test_strong_types_are_not_dropped_by_the_weak_threshold() -> None:
    graph = _graph([_edge("P", "OV", "EXCEPTION_OF")])
    out = expand(["P"], graph, ["q"], _cfg(), relevance=lambda q, cid: 0.01)
    assert [e.clause_id for e in out] == ["OV"]


def test_a_clause_reached_by_several_edges_keeps_the_strongest_one() -> None:
    graph = _graph([_edge("P", "X", "REFERS_TO", "weak link"), _edge("P", "X", "OVERRIDES", "strong link")])
    out = expand(["P"], graph, [], _cfg())
    assert len(out) == 1
    assert out[0].via_type == "OVERRIDES"
    assert out[0].evidence == "strong link"


def test_neutral_relevance_without_a_function() -> None:
    graph = _graph([_edge("P", "X", "SUBJECT_TO")])
    assert expand(["P"], graph, ["q1"], _cfg())[0].rel == pytest.approx(0.5)


def test_unknown_edge_type_in_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        ExpansionConfig(types_enabled=["NOT_A_TYPE"])


def test_top_decile_definition_hubs_are_dropped_even_when_shared() -> None:
    # Background terms like "Sum Insured" are used by most clauses; with 10+ linked clauses the top decile is cut.
    indegree = {f"D{i}": i for i in range(1, 12)}
    indegree["HUB"] = 500
    graph = _graph(
        [
            _edge("P1", "HUB", "USES_DEFINITION"),
            _edge("P2", "HUB", "USES_DEFINITION"),
            _edge("P1", "D2", "USES_DEFINITION"),
        ],
        indegree=indegree,
    )
    out = expand(["P1", "P2"], graph, [], _cfg())
    ids = [e.clause_id for e in out]
    assert "HUB" not in ids
    assert "D2" in ids
