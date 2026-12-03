"""S8 + P1: retrieval pipeline for setups a0 (raw scenario, no LLM), a (LLM facets, dense per facet, merge), b (setup a
plus BM25 per facet, fused with RRF), c (setup b plus a cross-encoder rerank of each facet's fused pool, then the
merge by reranker score) and d (setup a, b or c, selected by expansion.base_setup, then E3 dependency-closed
expansion over the final_k primary clauses; under base c the expansion rel is the reranker score)."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from policycheck.answer.context import fetch_clauses
from policycheck.config import Settings, load_settings
from policycheck.index.db import connect
from policycheck.index.embed import embed_query, get_model
from policycheck.llm.client import CallMeta
from policycheck.retrieve.dense import ClauseHit, search_dense
from policycheck.index.graph import Graph, load_graph
from policycheck.retrieve.expand import (
    Expansion,
    InlineNote,
    collect_candidates,
    expand,
    inline_exception_notes,
    is_part_of_in,
)
from policycheck.retrieve.facets import Facet, Facts, FacetOutput, extract_facets
from policycheck.retrieve.fuse import rrf
from policycheck.retrieve.merge import RankedClause, round_robin_merge
from policycheck.retrieve.rerank import CacheStats, rerank
from policycheck.retrieve.sparse import doc_text, sparse_search

Setup = Literal["a0", "a", "b", "c", "d"]
SETUPS: tuple[Setup, ...] = ("a0", "a", "b", "c", "d")
# Name of the single pseudo-query under which setup d (base c) passes the facet-max reranker score to expand().
FACET_MAX_QUERY = "max over facet queries"


class RetrievalResult(BaseModel):
    """Everything one retrieval run produced. ranked is the merged clause list (pool_k items at most)."""

    setup: Setup
    facts: Facts | None = None
    facets: list[Facet] | None = None
    ranked: list[RankedClause]
    # per_facet is the list each facet contributes to the merge: dense for a0/a/d(base a), RRF-fused for b and d(base b),
    # reranked (by reranker score) for c and d(base c).
    per_facet: dict[str, list[str]]
    # Setups b and c (and d on base b or c): the dense and BM25 lists that were fused. Empty for a0, a and d(base a).
    dense_per_facet: dict[str, list[str]] = Field(default_factory=dict)
    sparse_per_facet: dict[str, list[str]] = Field(default_factory=dict)
    # The RRF-fused list per facet before any reranking: the candidate pool that the reranker ceiling is measured on.
    fused_per_facet: dict[str, list[str]] = Field(default_factory=dict)
    # Setup c (and d on base c) only: clause_id -> reranker score, max over the facets that retrieved it.
    rerank_scores: dict[str, float] = Field(default_factory=dict)
    # S1: setup c (and d on base c): facet query -> {clause_id: reranker score} for that facet's own pool. The
    # sufficiency pre-check reads it (a facet is covered by a primary clause that scores high on its own query).
    facet_rerank: dict[str, dict[str, float]] = Field(default_factory=dict)
    rerank_cache_hits: int = 0
    rerank_cache_misses: int = 0
    timings_ms: dict[str, float]
    llm_meta: list[CallMeta] = Field(default_factory=list)
    expansions: list[Expansion] = Field(default_factory=list)
    expansion_tokens: int = 0
    inline_notes: list[InlineNote] = Field(default_factory=list)


@contextmanager
def _open_connection(settings: Settings, conn: psycopg.Connection | None) -> Iterator[psycopg.Connection]:
    """Use the given connection, or open one for this call and close it afterwards."""
    if conn is not None:
        yield conn
        return
    owned = connect(settings.database_url)
    try:
        register_vector(owned)
        yield owned
    finally:
        owned.close()


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def load_facets_file(path: Path) -> FacetOutput:
    """Facts and facets written by hand (or saved from an earlier facets call), read instead of the LLM call."""
    return FacetOutput.model_validate_json(path.read_text(encoding="utf-8"))


def _as_array(value: Any) -> np.ndarray:
    """A pgvector value as a float32 vector (pgvector's Vector type, or anything array-like)."""
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return np.asarray(value, dtype=np.float32)


def _chunk_embeddings(db: psycopg.Connection, clause_id: str, cache: dict[str, np.ndarray]) -> np.ndarray:
    if clause_id not in cache:
        rows = db.execute("select embedding from chunk where clause_id = %s", (clause_id,)).fetchall()
        vectors = [_as_array(r[0]) for r in rows]
        cache[clause_id] = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
    return cache[clause_id]


def _relevance_fn(
    db: psycopg.Connection, query_vectors: dict[str, np.ndarray]
) -> Callable[[str, str], float]:
    """Raw relevance under base a/b: the max cosine over the clause's chunks. expand() normalises it per case."""
    cache: dict[str, np.ndarray] = {}

    def rel(query: str, clause_id: str) -> float:
        matrix = _chunk_embeddings(db, clause_id, cache)
        if matrix.size == 0:
            return -1.0
        return float(np.max(matrix @ query_vectors[query]))

    return rel


def rerank_texts(db: psycopg.Connection, clause_ids: list[str]) -> dict[str, str]:
    """The reranker input of each clause: its header line plus its text (the same text BM25 indexes)."""
    if not clause_ids:
        return {}
    rows = db.execute(
        "select c.clause_id, p.product, c.section_path, c.heading, c.text "
        "from clause c join policy p using (policy_id) where c.clause_id = any(%s)",
        (list(clause_ids),),
    ).fetchall()
    return {str(cid): doc_text(str(prod), str(sec), str(head), str(text)) for cid, prod, sec, head, text in rows}


def _clause_types(db: psycopg.Connection, policy_id: str) -> dict[str, str]:
    """clause_type of every clause of the policy (used to block USES_DEFINITION out of definitions)."""
    rows = db.execute("select clause_id, clause_type from clause where policy_id = %s", (policy_id,)).fetchall()
    return {str(cid): str(ctype) for cid, ctype in rows}


def _token_fn(db: psycopg.Connection, settings: Settings, embed_model: Any | None) -> Callable[[str], int]:
    """Tokens of a clause's text with the embedding model's own tokenizer (bge), cached per clause."""
    encoder = embed_model if embed_model is not None else get_model(settings)
    tokenizer = getattr(encoder, "tokenizer", None)
    cache: dict[str, int] = {}

    def count(clause_id: str) -> int:
        if clause_id not in cache:
            row = fetch_clauses(db, [clause_id]).get(clause_id)
            text = row.text if row is not None else ""
            if tokenizer is not None:
                cache[clause_id] = len(tokenizer.encode(text, add_special_tokens=False))
            else:
                cache[clause_id] = int(len(text.split()) * 1.3)
        return cache[clause_id]

    return count


def _fuse_facet(
    db: psycopg.Connection,
    cfg: Settings,
    query: str,
    policy_id: str,
    dense_hits: list[ClauseHit],
    timings: dict[str, float],
    dense_by_facet: dict[str, list[str]],
    sparse_by_facet: dict[str, list[str]],
) -> list[ClauseHit]:
    """Setups b and c, one facet: BM25 top pool_k, then RRF with the dense list, cut to pool_k. Records both lists."""
    pool_k = cfg.retrieval.pool_k
    started = time.perf_counter()
    sparse = sparse_search(query, policy_id, k=pool_k, conn=db, settings=cfg)
    timings["sparse"] += _elapsed_ms(started)

    started = time.perf_counter()
    dense_ids = [h.clause_id for h in dense_hits]
    sparse_ids = [cid for cid, _score, _rank in sparse]
    fused = rrf([dense_ids, sparse_ids], k=cfg.fusion.rrf_k)[:pool_k]
    timings["fuse"] += _elapsed_ms(started)

    dense_by_facet[query] = dense_ids
    sparse_by_facet[query] = sparse_ids
    return [ClauseHit(clause_id=cid, rank=rank, score=score) for cid, score, rank in fused]


def _rerank_facet(
    db: psycopg.Connection,
    cfg: Settings,
    query: str,
    fused: list[ClauseHit],
    timings: dict[str, float],
    stats: CacheStats,
) -> list[ClauseHit]:
    """Setup c, one facet: rerank the first rerank.pool_k fused clauses with the facet query. Ordered by score."""
    pool = fused[: cfg.rerank.pool_k]
    ids = [h.clause_id for h in pool]
    texts = rerank_texts(db, ids)
    started = time.perf_counter()
    scored = rerank(query, ids, [texts.get(cid, "") for cid in ids], settings=cfg, stats=stats)
    timings["rerank"] += _elapsed_ms(started)
    return [ClauseHit(clause_id=cid, rank=i + 1, score=score) for i, (cid, score) in enumerate(scored)]


def clause_headings(db: psycopg.Connection, clause_ids: list[str]) -> dict[str, str]:
    """The heading of each clause. For a list item the heading is its own name (e.g. "Joint replacement surgeries")."""
    if not clause_ids:
        return {}
    rows = db.execute("select clause_id, heading from clause where clause_id = any(%s)", (list(clause_ids),)).fetchall()
    return {str(cid): str(head) for cid, head in rows}


def _rerank_relevance(
    db: psycopg.Connection,
    cfg: Settings,
    queries: list[str],
    candidate_ids: list[str],
    stats: CacheStats,
    list_item_ids: Sequence[str] = (),
) -> Callable[[str, str], float]:
    """Setup d on base c: rel for expand() is the reranker score of (facet query, candidate), max over the facets.
    Scores are computed once per facet query for all candidates, so the cache and batching apply.

    P2: a list item (PART_OF in-edge into a primary) is scored on its own heading. Its header line repeats the
    governing rule's text, which every sibling shares, so the full text ranks siblings almost at random."""
    texts = rerank_texts(db, candidate_ids)
    texts.update(clause_headings(db, list(list_item_ids)))
    scores: dict[str, dict[str, float]] = {}
    for query in queries:
        ranked = rerank(query, candidate_ids, [texts.get(cid, "") for cid in candidate_ids], settings=cfg, stats=stats)
        scores[query] = dict(ranked)

    def rel(_query: str, clause_id: str) -> float:
        return max(scores[q].get(clause_id, 0.0) for q in queries)

    return rel


def fused_candidates(
    db: psycopg.Connection, cfg: Settings, query: str, policy_id: str, embed_model: Any | None = None
) -> list[ClauseHit]:
    """BM25 + dense fused list for one free-text query (the candidate pool of setup c), for the rerank debug command."""
    vector = embed_query(query, cfg, model=embed_model)
    hits = search_dense(db, vector, policy_id, cfg.retrieval.pool_k)
    return _fuse_facet(db, cfg, query, policy_id, hits, {"sparse": 0.0, "fuse": 0.0}, {}, {})


def retrieve(
    scenario: str,
    policy_id: str,
    setup: Setup,
    settings: Settings | None = None,
    conn: psycopg.Connection | None = None,
    embed_model: Any | None = None,
    facets_override: FacetOutput | None = None,
) -> RetrievalResult:
    """Run one retrieval setup for a claim scenario against one policy.

    a0: the raw scenario is the single dense query. No LLM call.
    a : the facets LLM call yields facts and queries; each query is searched densely; results are merged.
    b : setup a, but each facet also gets a BM25 list; the two lists are fused with RRF (config fusion.rrf_k).
    c : setup b, then each facet's fused pool (pool_k) is reranked by the cross-encoder with that facet query; the
        per-facet lists are ordered by reranker score and merged round-robin.
    d : setup a, b or c (expansion.base_setup), then dependency-closed expansion of the final_k primary clauses.
    facets_override replaces the facets LLM call (a, b, c and d only); used by `ask --facets-file`.
    """
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}; expected one of {SETUPS}")
    if facets_override is not None and setup == "a0":
        raise ValueError("facets are used by setups a and d only, not a0")
    cfg = settings or load_settings()
    total_started = time.perf_counter()
    base = cfg.expansion.base_setup if setup == "d" else setup
    use_sparse = base in ("b", "c")
    use_rerank = base == "c"
    timings: dict[str, float] = {"facets": 0.0, "embed": 0.0, "search": 0.0, "merge": 0.0}
    if use_sparse:
        timings.update({"sparse": 0.0, "fuse": 0.0})
    if use_rerank:
        timings["rerank"] = 0.0
    dense_by_facet: dict[str, list[str]] = {}
    sparse_by_facet: dict[str, list[str]] = {}
    fused_by_facet: dict[str, list[str]] = {}
    rerank_stats = CacheStats()
    llm_meta: list[CallMeta] = []

    facts: Facts | None = None
    facets: list[Facet] | None = None
    queries: list[str]
    if setup == "a0":
        queries = [scenario]
    else:
        if facets_override is not None:
            output = facets_override
        else:
            started = time.perf_counter()
            output, meta = extract_facets(scenario)
            timings["facets"] = _elapsed_ms(started)
            llm_meta.append(meta)
        facts = output.facts
        facets = output.facets[: cfg.retrieval.max_facets]
        if not facets:
            raise ValueError("facets call returned no facets")
        queries = [f.query for f in facets]

    per_facet_hits: dict[str, list[ClauseHit]] = {}
    query_vectors: dict[str, np.ndarray] = {}
    expansions: list[Expansion] = []
    expansion_tokens = 0
    inline_notes: list[InlineNote] = []
    with _open_connection(cfg, conn) as db:
        for query in queries:
            started = time.perf_counter()
            vector = embed_query(query, cfg, model=embed_model)
            timings["embed"] += _elapsed_ms(started)
            query_vectors[query] = vector

            started = time.perf_counter()
            hits = search_dense(db, vector, policy_id, cfg.retrieval.pool_k)
            timings["search"] += _elapsed_ms(started)
            if use_sparse:
                hits = _fuse_facet(db, cfg, query, policy_id, hits, timings, dense_by_facet, sparse_by_facet)
                fused_by_facet[query] = [h.clause_id for h in hits]
            if use_rerank:
                hits = _rerank_facet(db, cfg, query, hits, timings, rerank_stats)
            per_facet_hits[query] = hits

        started = time.perf_counter()
        ranked = round_robin_merge(per_facet_hits, cfg.retrieval.pool_k)
        timings["merge"] = _elapsed_ms(started)
        rerank_scores: dict[str, float] = {}
        facet_rerank: dict[str, dict[str, float]] = {}
        if use_rerank:
            for query, hits in per_facet_hits.items():
                facet_rerank[query] = {hit.clause_id: hit.score for hit in hits}
                for hit in hits:
                    rerank_scores[hit.clause_id] = max(hit.score, rerank_scores.get(hit.clause_id, 0.0))

        if setup == "d":
            started = time.perf_counter()
            primary = [item.clause_id for item in ranked[: cfg.retrieval.final_k]]
            graph: Graph = load_graph(db, policy_id)
            clause_types = _clause_types(db, policy_id)
            token_count = _token_fn(db, cfg, embed_model)
            if use_rerank:
                candidates_map = collect_candidates(primary, graph, cfg.expansion, clause_types)
                items = [cid for cid, cand in candidates_map.items() if is_part_of_in(cand)]
                relevance = _rerank_relevance(
                    db, cfg, queries, list(candidates_map), rerank_stats, list_item_ids=items
                )
                rel_queries = [FACET_MAX_QUERY]
            else:
                relevance = _relevance_fn(db, query_vectors)
                rel_queries = queries
            expansions = expand(
                primary,
                graph,
                rel_queries,
                cfg.expansion,
                relevance=relevance,
                token_count=token_count,
                clause_types=clause_types,
            )
            primary_rows = fetch_clauses(db, primary)
            inline_notes = inline_exception_notes(
                primary,
                {cid: row.text for cid, row in primary_rows.items()},
                {cid: row.has_inline_exception for cid, row in primary_rows.items()},
            )
            expansion_tokens = sum(e.tokens for e in expansions)
            timings["expand"] = _elapsed_ms(started)

    timings["total"] = _elapsed_ms(total_started)
    for key in ("embed", "search", "sparse", "fuse", "rerank"):
        if key in timings:
            timings[key] = round(timings[key], 1)

    return RetrievalResult(
        setup=setup,
        facts=facts,
        facets=facets,
        ranked=ranked,
        per_facet={q: [h.clause_id for h in hits] for q, hits in per_facet_hits.items()},
        dense_per_facet=dense_by_facet,
        sparse_per_facet=sparse_by_facet,
        fused_per_facet=fused_by_facet,
        rerank_scores=rerank_scores,
        facet_rerank=facet_rerank,
        rerank_cache_hits=rerank_stats.hits,
        rerank_cache_misses=rerank_stats.misses,
        timings_ms=timings,
        llm_meta=llm_meta,
        expansions=expansions,
        expansion_tokens=expansion_tokens,
        inline_notes=inline_notes,
    )
