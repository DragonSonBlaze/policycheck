"""E3: retrieve() for setups a0 and a is unchanged (regression), setup d adds expansions over the final_k primary
clauses, and --facets-file style facets replace the LLM call. The DB, embedder and LLM are replaced by fakes."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from policycheck.config import load_settings
from policycheck.index.graph import Graph
from policycheck.ingest.link import Edge
from policycheck.retrieve import pipeline as pipeline_mod
from policycheck.retrieve.dense import ClauseHit
from policycheck.retrieve.facets import Facet, Facts, FacetOutput
from policycheck.llm.client import CallMeta
from policycheck.retrieve.merge import round_robin_merge

FACTS = Facts(
    age=62, sex="male", procedure_or_diagnosis="knee replacement", planned=None, months_since_policy_start=18,
    pre_existing_conditions=[], ped_declared=None, room_type="private", room_rent_per_day_inr=7000,
    sum_insured_inr=500000, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
)
FACETS = FacetOutput(
    facts=FACTS,
    facets=[Facet(facet_type="room_rent", query="room rent cap"), Facet(facet_type="pre_existing", query="ped wait")],
)
HITS = {
    "room rent cap": [ClauseHit(clause_id="P1", rank=1, score=0.9), ClauseHit(clause_id="P2", rank=2, score=0.8)],
    "ped wait": [ClauseHit(clause_id="P3", rank=1, score=0.7), ClauseHit(clause_id="P1", rank=2, score=0.6)],
    "scenario": [ClauseHit(clause_id="P1", rank=1, score=0.9), ClauseHit(clause_id="P2", rank=2, score=0.8)],
}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Each query text gets its own one-hot vector, so the fake search can return that query's hits."""
    calls: dict[str, list] = {"llm": [], "graph": [], "search": []}
    query_of_index: dict[int, str] = {}
    index_of_query: dict[str, int] = {}

    @contextmanager
    def fake_open(settings, conn):  # noqa: ANN001
        yield object()

    def fake_embed(text, cfg, model=None):  # noqa: ANN001
        if text not in index_of_query:
            index_of_query[text] = len(index_of_query)
            query_of_index[index_of_query[text]] = text
        vector = np.zeros(16, dtype=np.float32)
        vector[index_of_query[text]] = 1.0
        return vector

    def fake_search(db, vector, policy_id, pool_k):  # noqa: ANN001
        calls["search"].append(policy_id)
        return HITS[query_of_index[int(np.argmax(vector))]]

    def fake_facets(scenario):  # noqa: ANN001
        calls["llm"].append(scenario)
        return FACETS, CallMeta(model="claude-haiku-5-5")

    def fake_graph(db, policy_id):  # noqa: ANN001
        calls["graph"].append(policy_id)
        graph = Graph(policy_id=policy_id)
        graph.add(Edge(src="P2", dst="E1", type="SUBJECT_TO", evidence="subject to E1", method="rule"))
        graph.add(Edge(src="E2", dst="P3", type="OVERRIDES", evidence="shall not apply to P3", method="rule"))
        return graph

    monkeypatch.setattr(pipeline_mod, "_open_connection", fake_open)
    monkeypatch.setattr(pipeline_mod, "embed_query", fake_embed)
    monkeypatch.setattr(pipeline_mod, "search_dense", fake_search)
    monkeypatch.setattr(pipeline_mod, "extract_facets", fake_facets)
    monkeypatch.setattr(pipeline_mod, "load_graph", fake_graph)
    monkeypatch.setattr(pipeline_mod, "_relevance_fn", lambda db, vectors: (lambda q, cid: 0.6))
    monkeypatch.setattr(pipeline_mod, "_token_fn", lambda db, cfg, model: (lambda cid: 50))
    monkeypatch.setattr(pipeline_mod, "_clause_types", lambda db, policy_id: {})
    monkeypatch.setattr(pipeline_mod, "fetch_clauses", lambda db, ids: {})
    return calls


def test_a0_is_the_raw_scenario_merge_with_no_llm_and_no_expansion(fakes: dict[str, list]) -> None:
    settings = load_settings()
    result = pipeline_mod.retrieve("scenario", "pol", "a0", settings=settings)
    expected = round_robin_merge({"scenario": HITS["scenario"]}, settings.retrieval.pool_k)
    assert [r.clause_id for r in result.ranked] == [r.clause_id for r in expected]
    assert result.expansions == []
    assert result.expansion_tokens == 0
    assert fakes["llm"] == [] and fakes["graph"] == []


def test_a_merges_facet_hits_with_no_expansion(fakes: dict[str, list]) -> None:
    settings = load_settings()
    result = pipeline_mod.retrieve("claim", "pol", "a", settings=settings)
    expected = round_robin_merge(
        {"room rent cap": HITS["room rent cap"], "ped wait": HITS["ped wait"]}, settings.retrieval.pool_k
    )
    assert [r.clause_id for r in result.ranked] == [r.clause_id for r in expected]
    assert result.expansions == []
    assert fakes["graph"] == []
    assert len(fakes["llm"]) == 1


def test_d_expands_the_final_k_primary_clauses_over_the_graph(fakes: dict[str, list]) -> None:
    settings = load_settings()
    result = pipeline_mod.retrieve("claim", "pol", "d", settings=settings)
    primary = [r.clause_id for r in result.ranked[: settings.retrieval.final_k]]
    assert fakes["graph"] == ["pol"]
    by_id = {e.clause_id: e for e in result.expansions}
    assert "E1" in by_id and by_id["E1"].via_type == "SUBJECT_TO" and by_id["E1"].via_clause == "P2"
    assert "E2" in by_id and by_id["E2"].direction == "in"
    assert not set(by_id) & set(primary)
    assert result.expansion_tokens == sum(e.tokens for e in result.expansions) == 50 * len(result.expansions)


def test_facets_override_replaces_the_llm_call(fakes: dict[str, list]) -> None:
    result = pipeline_mod.retrieve("claim", "pol", "d", settings=load_settings(), facets_override=FACETS)
    assert fakes["llm"] == []
    assert result.llm_meta == []
    assert [f.facet_type for f in result.facets or []] == ["room_rent", "pre_existing"]


def test_facets_override_is_refused_for_a0(fakes: dict[str, list]) -> None:
    with pytest.raises(ValueError):
        pipeline_mod.retrieve("claim", "pol", "a0", settings=load_settings(), facets_override=FACETS)


def test_load_facets_file_reads_the_demo_file() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "cases" / "demo_facets_knee.json"
    output = pipeline_mod.load_facets_file(path)
    assert output.facts.room_rent_per_day_inr == 7000
    assert output.facts.sum_insured_inr == 500000
    assert [f.facet_type for f in output.facets] == ["specific_waiting", "room_rent", "pre_existing"]
