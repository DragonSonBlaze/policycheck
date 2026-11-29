"""S8: dense (cosine) search over chunk embeddings, deduplicated to clause level."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import psycopg
from pydantic import BaseModel

DENSE_SQL = """
select c.clause_id, ch.chunk_id, 1 - (ch.embedding <=> %s) as score
from chunk ch join clause c using(clause_id)
where c.policy_id = %s
order by ch.embedding <=> %s
limit %s
"""


class ClauseHit(BaseModel):
    """One clause in a ranked list. rank is 1-based."""

    clause_id: str
    rank: int
    score: float


def dedupe_to_clauses(rows: Iterable[tuple[str, str, float]]) -> list[ClauseHit]:
    """Collapse (clause_id, chunk_id, score) rows to one hit per clause, keeping the best chunk score.

    Clauses are ordered by their best score (highest first); ties keep first-seen order.
    """
    best: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for clause_id, _chunk_id, score in rows:
        if clause_id not in best:
            best[clause_id] = float(score)
            first_seen[clause_id] = len(first_seen)
        elif float(score) > best[clause_id]:
            best[clause_id] = float(score)
    ordered = sorted(best, key=lambda cid: (-best[cid], first_seen[cid]))
    return [ClauseHit(clause_id=cid, rank=i + 1, score=best[cid]) for i, cid in enumerate(ordered)]


def search_dense(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    policy_id: str,
    pool_k: int,
) -> list[ClauseHit]:
    """Top pool_k chunks of one policy by cosine similarity, deduplicated to clauses."""
    rows = conn.execute(DENSE_SQL, (query_vector, policy_id, query_vector, pool_k)).fetchall()
    return dedupe_to_clauses((str(r[0]), str(r[1]), float(r[2])) for r in rows)
