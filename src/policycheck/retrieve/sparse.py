"""V2 sparse search: one BM25 index per policy over its CLAUSES (not chunks), built in memory from the clause table.

Document text is the same header the chunks use: "{product} | {section_path} | {heading}\\n{text}". Indexes are
cached per (policy_id, corpus_version). corpus_version is a hash of (clause_id, length(text)) over the policy's
clauses, so a rebuilt corpus gets a new index and the old one is dropped. No clause type is excluded: table rows
can be valid hits.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import psycopg
from policycheck.config import Settings, load_settings
from policycheck.index.bm25 import BM25Index
from policycheck.index.db import connect

VERSION_SQL = "select clause_id, length(text) from clause where policy_id = %s order by clause_id"
DOCS_SQL = """
select c.clause_id, p.product, c.section_path, c.heading, c.text
from clause c join policy p using (policy_id)
where c.policy_id = %s
order by c.clause_id
"""


@dataclass(frozen=True)
class CachedIndex:
    """One policy's BM25 index and the time it took to build."""

    policy_id: str
    corpus_version: str
    index: BM25Index
    build_ms: float


_CACHE: dict[tuple[str, str], CachedIndex] = {}


def doc_text(product: str, section_path: str, heading: str, text: str) -> str:
    """Document text for BM25: the chunk header line, then the clause text."""
    return f"{product} | {section_path} | {heading}\n{text}"


def corpus_version(rows: list[tuple[str, int]]) -> str:
    """Hash of (clause_id, length(text)) pairs, ordered by clause_id."""
    digest = hashlib.sha256()
    for clause_id, length in rows:
        digest.update(f"{clause_id}\t{length}\n".encode("utf-8"))
    return digest.hexdigest()[:16]


def _open(settings: Settings, conn: psycopg.Connection | None) -> tuple[psycopg.Connection, bool]:
    if conn is not None:
        return conn, False
    return connect(settings.database_url), True


def load_index(
    policy_id: str,
    conn: psycopg.Connection | None = None,
    settings: Settings | None = None,
) -> CachedIndex:
    """The BM25 index of one policy, from the cache when the corpus version is unchanged."""
    cfg = settings or load_settings()
    db, owned = _open(cfg, conn)
    try:
        version_rows = [(str(cid), int(length)) for cid, length in db.execute(VERSION_SQL, (policy_id,)).fetchall()]
        version = corpus_version(version_rows)
        key = (policy_id, version)
        if key in _CACHE:
            return _CACHE[key]
        started = time.perf_counter()
        rows = db.execute(DOCS_SQL, (policy_id,)).fetchall()
        docs = [
            (str(cid), doc_text(str(product), str(section), str(heading), str(text)))
            for cid, product, section, heading, text in rows
        ]
        index = BM25Index(docs, k1=cfg.sparse.k1, b=cfg.sparse.b)
        entry = CachedIndex(
            policy_id=policy_id,
            corpus_version=version,
            index=index,
            build_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        # Keep one version per policy: a rebuilt corpus replaces the old index.
        for stale in [k for k in _CACHE if k[0] == policy_id and k != key]:
            del _CACHE[stale]
        _CACHE[key] = entry
        return entry
    finally:
        if owned:
            db.close()


def sparse_search(
    query: str,
    policy_id: str,
    k: int = 30,
    conn: psycopg.Connection | None = None,
    settings: Settings | None = None,
) -> list[tuple[str, float, int]]:
    """Top k clauses of one policy by BM25 for the query: (clause_id, score, rank), rank 1-based.

    Clauses with no query term score 0 and are not returned.
    """
    entry = load_index(policy_id, conn=conn, settings=settings)
    ranked = entry.index.top(query, k)
    return [(cid, score, i + 1) for i, (cid, score) in enumerate(ranked)]


def clear_cache() -> None:
    """Forget all cached indexes (used by tests and after a rebuild in the same process)."""
    _CACHE.clear()
