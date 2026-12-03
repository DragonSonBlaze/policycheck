"""P1 setup c and d on base c: each facet's fused pool is reranked and merged by reranker score; d on base c uses the
reranker score as expansion rel; a0, a and b never touch the reranker. The DB, embedder, LLM, BM25 and reranker are
replaced by fakes."""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pytest

from policycheck.config import load_settings
from policycheck.index.graph import Graph
from policycheck.ingest.link import Edge
from policycheck.llm.client import CallMeta
from policycheck.retrieve import pipeline as pipeline_mod
from policycheck.retrieve.dense import ClauseHit
from policycheck.retrieve.facets import Facet, Facts, FacetOutput
from policycheck.retrieve.merge import round_robin_merge
from policycheck.retrieve.rerank import sigmoid

FACTS = Facts(
    age=62, sex="male", procedure_or_diagnosis="knee replacement", planned=None, months_since_policy_start=18,
    pre_existing_conditions=[], ped_declared=None, room_type="private", room_rent_per_day_inr=7000,
    sum_insured_inr=500000, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
)
FACETS = FacetOutput(
    facts=FACTS,
    facets=[Facet(facet_type="room_rent", query="room rent cap"), Facet(facet_type="pre_existing", query="ped wait")],
)
DENSE = {
    "room rent cap": [ClauseHit(clause_id="P1", rank=1, score=0.9), ClauseHit(clause_id="P2", rank=2, score=0.8)],
    "ped wait": [ClauseHit(clause_id="P3", rank=1, score=0.7), ClauseHit(clause_id="P1", rank=2, score=0.6)],
    "scenario": [ClauseHit(clause_id="P1", rank=1, score=0.9), ClauseHit(clause_id="P2", rank=2, score=0.8)],
}
SPARSE = {
    "room rent cap": [("P2", 3.0, 1), ("P9", 1.0, 2)],
    "ped wait": [("P3", 2.0, 1)],
}
# Fused (RRF, k=60): room rent cap -> P2, P1, P9 ; ped wait -> P3, P1.
# Reranker logits by (facet query, clause). Clauses not listed score -5.
LOGITS = {
    ("room rent cap", "P9"): 2.0,
    ("room rent cap", "P1"): 1.0,
    ("room rent cap", "P2"): -1.0,
    ("ped wait", "P1"): 3.0,
    ("ped wait", "P3"): -2.0,
    ("room rent cap", "E1"): 0.0,
    ("room rent cap", "E2"): 2.0,
}


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    calls: dict[str, list] = {"rerank": [], "llm": [], "graph": [], "expand": []}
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
        return DENSE[query_of_index[int(np.argmax(vector))]]

    def fake_facets(scenario):  # noqa: ANN001
        calls["llm"].append(scenario)
        return FACETS, CallMeta(model="claude-haiku-5-5")

    def fake_sparse(query, policy_id, k, conn=None, settings=None):  # noqa: ANN001
        return SPARSE.get(query, [])[:k]

    def fake_rerank(query, clause_ids, texts, **kwargs):  # noqa: ANN001
        calls["rerank"].append((query, list(clause_ids)))
        scored = [(cid, sigmoid(LOGITS.get((query, cid), -5.0))) for cid in clause_ids]
        return sorted(scored, key=lambda item: -item[1])

    def fake_graph(db, policy_id):  # noqa: ANN001
        graph = Graph(policy_id=policy_id)
        graph.add(Edge(src="P2", dst="E1", type="SUBJECT_TO", evidence="subject to E1", method="rule"))
        graph.add(Edge(src="E2", dst="P3", type="OVERRIDES", evidence="shall not apply to P3", method="rule"))
        return graph

    real_expand = pipeline_mod.expand

    def recording_expand(primary, graph, query_texts, cfg, **kwargs):  # noqa: ANN001
        calls["expand"].append({"query_texts": list(query_texts), "relevance": kwargs["relevance"]})
        return real_expand(primary, graph, query_texts, cfg, **kwargs)

    monkeypatch.setattr(pipeline_mod, "_open_connection", fake_open)
    monkeypatch.setattr(pipeline_mod, "embed_query", fake_embed)
    monkeypatch.setattr(pipeline_mod, "search_dense", fake_search)
    monkeypatch.setattr(pipeline_mod, "extract_facets", fake_facets)
    monkeypatch.setattr(pipeline_mod, "sparse_search", fake_sparse)
    monkeypatch.setattr(pipeline_mod, "rerank", fake_rerank)
    monkeypatch.setattr(pipeline_mod, "rerank_texts", lambda db, ids: {})
    monkeypatch.setattr(pipeline_mod, "load_graph", fake_graph)
    monkeypatch.setattr(pipeline_mod, "expand", recording_expand)
    monkeypatch.setattr(pipeline_mod, "_token_fn", lambda db, cfg, model: (lambda cid: 50))
    monkeypatch.setattr(pipeline_mod, "_clause_types", lambda db, policy_id: {})
    monkeypatch.setattr(pipeline_mod, "fetch_clauses", lambda db, ids: {})
    return calls


def _settings(**expansion_updates):  # noqa: ANN003
    settings = load_settings()
    if not expansion_updates:
        return settings
    return settings.model_copy(update={"expansion": settings.expansion.model_copy(update=expansion_updates)})


def test_c_reranks_each_fused_pool_and_merges_by_reranker_score(fakes: dict[str, list]) -> None:
    settings = load_settings()
    result = pipeline_mod.retrieve("claim", "pol", "c", settings=settings, facets_override=FACETS)
    assert result.fused_per_facet == {"room rent cap": ["P2", "P1", "P9"], "ped wait": ["P3", "P1"]}
    assert result.per_facet == {"room rent cap": ["P9", "P1", "P2"], "ped wait": ["P1", "P3"]}
    expected = round_robin_merge(
        {q: [ClauseHit(clause_id=c, rank=i + 1, score=sigmoid(LOGITS.get((q, c), -5.0))) for i, c in enumerate(ids)]
         for q, ids in result.per_facet.items()},
        settings.retrieval.pool_k,
    )
    assert [r.clause_id for r in result.ranked] == [r.clause_id for r in expected] == ["P9", "P1", "P3", "P2"]
    assert result.ranked[0].score == pytest.approx(sigmoid(2.0))


def test_c_keeps_the_best_reranker_score_per_clause(fakes: dict[str, list]) -> None:
    result = pipeline_mod.retrieve("claim", "pol", "c", settings=load_settings(), facets_override=FACETS)
    assert result.rerank_scores["P1"] == pytest.approx(sigmoid(3.0))  # max of 1.0 (room rent) and 3.0 (ped wait)
    assert result.rerank_scores["P9"] == pytest.approx(sigmoid(2.0))
    assert result.rerank_scores["P3"] == pytest.approx(sigmoid(-2.0))
    assert set(result.rerank_scores) == {"P1", "P2", "P3", "P9"}


def test_c_reports_rerank_timing_and_the_fused_and_dense_lists(fakes: dict[str, list]) -> None:
    result = pipeline_mod.retrieve("claim", "pol", "c", settings=load_settings(), facets_override=FACETS)
    assert {"sparse", "fuse", "rerank", "search", "merge"} <= set(result.timings_ms)
    assert result.dense_per_facet == {"room rent cap": ["P1", "P2"], "ped wait": ["P3", "P1"]}
    assert sorted(q for q, _ in fakes["rerank"]) == ["ped wait", "room rent cap"]


def test_c_reranks_only_the_rerank_pool(fakes: dict[str, list]) -> None:
    settings = load_settings()
    small = settings.model_copy(update={"rerank": settings.rerank.model_copy(update={"pool_k": 2})})
    pipeline_mod.retrieve("claim", "pol", "c", settings=small, facets_override=FACETS)
    scored_ids = {q: ids for q, ids in fakes["rerank"]}
    assert scored_ids["room rent cap"] == ["P2", "P1"]  # the first two of the fused list
    assert scored_ids["ped wait"] == ["P3", "P1"]


@pytest.mark.parametrize("setup", ["a0", "a", "b"])
def test_a0_a_and_b_never_call_the_reranker(fakes: dict[str, list], setup: str) -> None:
    facets = None if setup == "a0" else FACETS
    scenario = "scenario" if setup == "a0" else "claim"
    result = pipeline_mod.retrieve(scenario, "pol", setup, settings=load_settings(), facets_override=facets)
    assert fakes["rerank"] == []
    assert "rerank" not in result.timings_ms
    assert result.rerank_scores == {}
    assert result.rerank_cache_hits == result.rerank_cache_misses == 0


def test_b_is_unchanged_by_the_reranker_being_present(fakes: dict[str, list]) -> None:
    result = pipeline_mod.retrieve("claim", "pol", "b", settings=load_settings(), facets_override=FACETS)
    assert result.per_facet == {"room rent cap": ["P2", "P1", "P9"], "ped wait": ["P3", "P1"]}
    assert result.fused_per_facet == result.per_facet


def test_d_on_base_c_takes_expansion_rel_from_the_reranker(fakes: dict[str, list]) -> None:
    result = pipeline_mod.retrieve("claim", "pol", "d", settings=_settings(base_setup="c"), facets_override=FACETS)
    recorded = fakes["expand"][0]
    assert recorded["query_texts"] == [pipeline_mod.FACET_MAX_QUERY]
    # relevance = max over the facet queries of the reranker score; E2 is the strongest candidate, E1 the weakest.
    assert recorded["relevance"](pipeline_mod.FACET_MAX_QUERY, "E2") == pytest.approx(sigmoid(2.0))
    assert recorded["relevance"](pipeline_mod.FACET_MAX_QUERY, "E1") == pytest.approx(sigmoid(0.0))
    rel = {e.clause_id: e.rel for e in result.expansions}
    assert rel == {"E1": pytest.approx(0.0), "E2": pytest.approx(1.0)}  # min-max over the candidate set
    assert result.expansions and all(e.clause_id not in {"P1", "P2", "P3", "P9"} for e in result.expansions)


def test_d_on_base_a_and_b_keeps_the_embedding_relevance(fakes: dict[str, list], monkeypatch) -> None:  # noqa: ANN001
    used: list[str] = []

    def fake_relevance(db, query_vectors):  # noqa: ANN001
        used.append("embedding")
        return lambda query, clause_id: 0.5

    monkeypatch.setattr(pipeline_mod, "_relevance_fn", fake_relevance)
    for base in ("a", "b"):
        fakes["expand"].clear()
        pipeline_mod.retrieve("claim", "pol", "d", settings=_settings(base_setup=base), facets_override=FACETS)
        assert fakes["expand"][0]["query_texts"] == ["room rent cap", "ped wait"]
    assert used == ["embedding", "embedding"]
    assert fakes["rerank"] == []


def test_d_base_c_scores_each_candidate_once_per_facet_query(fakes: dict[str, list]) -> None:
    pipeline_mod.retrieve("claim", "pol", "d", settings=_settings(base_setup="c"), facets_override=FACETS)
    rel_calls = [q for q, ids in fakes["rerank"] if set(ids) <= {"E1", "E2"}]
    assert sorted(rel_calls) == ["ped wait", "room rent cap"]
