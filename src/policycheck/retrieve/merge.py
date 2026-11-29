"""S8: round-robin merge of per-facet clause rankings, with per-facet provenance."""

from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel

from policycheck.retrieve.dense import ClauseHit


class FacetHit(BaseModel):
    """Which facet retrieved a clause, and the clause's rank inside that facet's list (1-based)."""

    facet_query: str
    facet_rank: int
    score: float


class RankedClause(BaseModel):
    """One clause in the merged list. rank is 1-based; score is the best score over the facets."""

    clause_id: str
    rank: int
    score: float
    facets: list[FacetHit]


def round_robin_merge(
    per_facet: Mapping[str, list[ClauseHit]],
    pool_k: int,
) -> list[RankedClause]:
    """Take rank-1 of facet 1, rank-1 of facet 2, ..., then rank-2 of each, and so on.

    A clause already taken is skipped (its facet slot is consumed). Stops at pool_k items.
    Provenance is taken from each facet's full list, so it is complete even for clauses that
    were skipped in the merge.
    """
    provenance: dict[str, list[FacetHit]] = {}
    for facet_query, hits in per_facet.items():
        for hit in hits:
            provenance.setdefault(hit.clause_id, []).append(
                FacetHit(facet_query=facet_query, facet_rank=hit.rank, score=hit.score)
            )

    merged: list[RankedClause] = []
    taken: set[str] = set()
    depth = max((len(hits) for hits in per_facet.values()), default=0)
    for position in range(depth):
        for hits in per_facet.values():
            if len(merged) >= pool_k:
                return merged
            if position >= len(hits):
                continue
            cid = hits[position].clause_id
            if cid in taken:
                continue
            taken.add(cid)
            facets = provenance[cid]
            merged.append(
                RankedClause(
                    clause_id=cid,
                    rank=len(merged) + 1,
                    score=max(f.score for f in facets),
                    facets=facets,
                )
            )
    return merged
