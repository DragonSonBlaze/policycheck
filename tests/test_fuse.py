"""V2 RRF: hand-computed example and tie rules."""

from __future__ import annotations

import pytest

from policycheck.retrieve.fuse import rrf


def test_rrf_hand_computed_example() -> None:
    """k = 60. Lists: dense = [A, B, C], sparse = [B, D, A].
    A: 1/61 (dense rank 1) + 1/63 (sparse rank 3) = 0.016393 + 0.015873 = 0.032266
    B: 1/62 (dense rank 2) + 1/61 (sparse rank 1) = 0.016129 + 0.016393 = 0.032522
    C: 1/63 (dense rank 3 only)                   = 0.015873
    D: 1/62 (sparse rank 2 only)                  = 0.016129
    Order: B (0.032522), A (0.032266), D (0.016129), C (0.015873).
    """
    fused = rrf([["A", "B", "C"], ["B", "D", "A"]], k=60)
    assert [cid for cid, _, _ in fused] == ["B", "A", "D", "C"]
    assert [rank for _, _, rank in fused] == [1, 2, 3, 4]
    scores = {cid: score for cid, score, _ in fused}
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 63)
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["C"] == pytest.approx(1 / 63)
    assert scores["D"] == pytest.approx(1 / 62)


def test_ties_go_to_the_better_best_rank_then_clause_id() -> None:
    # X and Y both score 1/61 (rank 1 in one list each). Same best rank, so the smaller id comes first.
    assert [cid for cid, _, _ in rrf([["Y"], ["X"]], k=60)] == ["X", "Y"]
    # Close scores: P = 1/61 + 1/63 = 0.032266 (ranks 1 and 3); Q = 1/62 + 1/62 = 0.032258 (ranks 2 and 2).
    # P leads on score alone. R = 1/61 = 0.016393 comes last.
    assert [cid for cid, _, _ in rrf([["P", "Q"], ["R", "Q", "P"]], k=60)] == ["P", "Q", "R"]


def test_single_list_keeps_its_order_and_empty_input_gives_nothing() -> None:
    assert [cid for cid, _, _ in rrf([["A", "B", "C"]])] == ["A", "B", "C"]
    assert rrf([]) == []
    assert rrf([[]]) == []
