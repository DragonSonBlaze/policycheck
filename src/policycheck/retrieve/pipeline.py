"""S8: retrieval pipeline for setups a0 (raw scenario, no LLM) and a (LLM facets, dense per facet, merge)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from policycheck.config import Settings, load_settings
from policycheck.index.db import connect
from policycheck.index.embed import embed_query
from policycheck.llm.client import CallMeta
from policycheck.retrieve.dense import ClauseHit, search_dense
from policycheck.retrieve.facets import Facet, Facts, extract_facets
from policycheck.retrieve.merge import RankedClause, round_robin_merge

Setup = Literal["a0", "a"]
SETUPS: tuple[Setup, ...] = ("a0", "a")


class RetrievalResult(BaseModel):
    """Everything one retrieval run produced. ranked is the merged clause list (pool_k items at most)."""

    setup: Setup
    facts: Facts | None = None
    facets: list[Facet] | None = None
    ranked: list[RankedClause]
    per_facet: dict[str, list[str]]
    timings_ms: dict[str, float]
    llm_meta: list[CallMeta] = Field(default_factory=list)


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


def retrieve(
    scenario: str,
    policy_id: str,
    setup: Setup,
    settings: Settings | None = None,
    conn: psycopg.Connection | None = None,
    embed_model: Any | None = None,
) -> RetrievalResult:
    """Run one retrieval setup for a claim scenario against one policy.

    a0: the raw scenario is the single dense query. No LLM call.
    a : the facets LLM call yields facts and queries; each query is searched densely; results are merged.
    """
    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}; expected one of {SETUPS}")
    cfg = settings or load_settings()
    total_started = time.perf_counter()
    timings: dict[str, float] = {"facets": 0.0, "embed": 0.0, "search": 0.0, "merge": 0.0}
    llm_meta: list[CallMeta] = []

    facts: Facts | None = None
    facets: list[Facet] | None = None
    queries: list[str]
    if setup == "a0":
        queries = [scenario]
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
    with _open_connection(cfg, conn) as db:
        for query in queries:
            started = time.perf_counter()
            vector = embed_query(query, cfg, model=embed_model)
            timings["embed"] += _elapsed_ms(started)

            started = time.perf_counter()
            hits = search_dense(db, vector, policy_id, cfg.retrieval.pool_k)
            timings["search"] += _elapsed_ms(started)
            per_facet_hits[query] = hits

    started = time.perf_counter()
    ranked = round_robin_merge(per_facet_hits, cfg.retrieval.pool_k)
    timings["merge"] = _elapsed_ms(started)
    timings["total"] = _elapsed_ms(total_started)
    for key in ("embed", "search"):
        timings[key] = round(timings[key], 1)

    return RetrievalResult(
        setup=setup,
        facts=facts,
        facets=facets,
        ranked=ranked,
        per_facet={q: [h.clause_id for h in hits] for q, hits in per_facet_hits.items()},
        timings_ms=timings,
        llm_meta=llm_meta,
    )

