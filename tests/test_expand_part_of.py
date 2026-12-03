"""P2 Part 0a: PART_OF in-edges into a primary (list items) are candidates, capped per primary, scored by relevance,
tagged via PART_OF with the list item's own text as evidence. Fake graph, no DB."""

from __future__ import annotations

from policycheck.config import ExpansionConfig
from policycheck.index.graph import Graph
from policycheck.ingest.link import Edge
from policycheck.retrieve.expand import expand

GOV = "pol:wording:Excl02"
GOV2 = "pol:wording:Excl03"


def part_of(item: str, governing: str) -> Edge:
    return Edge(src=item, dst=governing, type="PART_OF", evidence=f"{item} text", method="structure", confidence=0.9)


def graph_with(*edges: Edge) -> Graph:
    graph = Graph(policy_id="pol")
    for edge in edges:
        graph.add(edge)
    return graph


def rel_from(scores: dict[str, float]):  # noqa: ANN201
    return lambda query, cid: scores.get(cid, 0.0)


ITEMS = [f"pol:wording:C.t7i{n}" for n in range(1, 6)]


def test_the_most_relevant_list_items_are_taken_and_tagged_via_part_of() -> None:
    graph = graph_with(*(part_of(item, GOV) for item in ITEMS))
    scores = {ITEMS[0]: 0.2, ITEMS[1]: 0.9, ITEMS[2]: 0.5, ITEMS[3]: 0.1, ITEMS[4]: 0.4}
    cfg = ExpansionConfig(type_caps={**ExpansionConfig().type_caps, "PART_OF": 10})
    cfg = cfg.model_copy(update={"part_of_in_cap": 2})
    result = expand([GOV], graph, ["q"], cfg, relevance=rel_from(scores))
    chosen = [e for e in result if e.via_type == "PART_OF"]
    assert [e.clause_id for e in chosen] == [ITEMS[1], ITEMS[2]]
    first = chosen[0]
    assert first.direction == "in"
    assert first.via_clause == GOV
    assert first.path == [GOV, ITEMS[1]]
    assert first.evidence == f"{ITEMS[1]} text"
    assert first.via_label() == f"PART_OF {GOV}"


def test_the_cap_is_per_primary_not_global() -> None:
    graph = graph_with(*(part_of(item, GOV) for item in ITEMS[:3]), *(part_of(item, GOV2) for item in ITEMS[3:]))
    scores = {cid: 0.5 + i / 100 for i, cid in enumerate(ITEMS)}
    cfg = ExpansionConfig(type_caps={**ExpansionConfig().type_caps, "PART_OF": 10})
    result = expand([GOV, GOV2], graph, ["q"], cfg, relevance=rel_from(scores))
    per_anchor: dict[str, int] = {}
    for e in result:
        if e.via_type == "PART_OF":
            per_anchor[e.via_clause] = per_anchor.get(e.via_clause, 0) + 1
    assert per_anchor == {GOV: 2, GOV2: 2}


def test_a_single_list_item_is_kept_when_it_is_the_only_one() -> None:
    graph = graph_with(part_of(ITEMS[0], GOV))
    result = expand([GOV], graph, ["q"], ExpansionConfig(), relevance=rel_from({ITEMS[0]: 0.3}))
    assert [e.clause_id for e in result] == [ITEMS[0]]


def test_use_in_edges_false_switches_the_list_items_off() -> None:
    graph = graph_with(part_of(ITEMS[0], GOV))
    cfg = ExpansionConfig(use_in_edges=False)
    assert expand([GOV], graph, ["q"], cfg, relevance=rel_from({ITEMS[0]: 0.9})) == []


def test_part_of_can_be_left_out_of_types_enabled() -> None:
    graph = graph_with(part_of(ITEMS[0], GOV))
    types = [t for t in ExpansionConfig().types_enabled if t != "PART_OF"]
    cfg = ExpansionConfig(types_enabled=types)
    assert expand([GOV], graph, ["q"], cfg, relevance=rel_from({ITEMS[0]: 0.9})) == []


def test_the_cap_setting_is_read_from_config() -> None:
    from policycheck.config import load_settings

    assert load_settings().expansion.part_of_in_cap == 2
