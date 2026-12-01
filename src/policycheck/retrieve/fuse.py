"""V2 setup b: reciprocal rank fusion (RRF) of ranked clause lists. Ranks, not scores, are used."""

from __future__ import annotations

from collections.abc import Sequence


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float, int]]:
    """Fuse ranked clause_id lists. score(c) = sum over lists of 1 / (k + rank), ranks 1-based.

    Returns (clause_id, fused_score, rank) best first. Ties on score go to the clause with the better best
    individual rank, then to the smaller clause_id.
    """
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for position, clause_id in enumerate(ranking, start=1):
            scores[clause_id] = scores.get(clause_id, 0.0) + 1.0 / (k + position)
            best_rank[clause_id] = min(best_rank.get(clause_id, position), position)
    ordered = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))
    return [(cid, scores[cid], i + 1) for i, cid in enumerate(ordered)]
