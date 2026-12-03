"""V2 rank log: dense, BM25 and fused ranks per facet for each gold clause (setup b)."""

from __future__ import annotations

from policycheck.eval.runner import build_rank_log


def test_rank_log_records_dense_sparse_and_fused_ranks_per_facet() -> None:
    dense = {"q1": ["X", "G", "Y"], "q2": ["Z"]}
    sparse = {"q1": ["G", "Y"], "q2": []}
    fused = {"q1": ["G", "X", "Y"], "q2": ["Z"]}
    (entry,) = build_rank_log(
        ["G"], dense, merged_ids=["Z", "G"], context_ids=["G"], sparse_per_facet=sparse, fused_per_facet=fused
    )
    assert entry.per_facet == {"q1": 2, "q2": None}
    assert entry.sparse_per_facet == {"q1": 1, "q2": None}
    assert entry.fused_per_facet == {"q1": 1, "q2": None}
    assert entry.merged_rank == 2 and entry.in_final_context is True


def test_rank_log_without_sparse_lists_has_empty_sparse_and_fused_maps() -> None:
    (entry,) = build_rank_log(["G"], {"q1": ["G"]}, merged_ids=["G"], context_ids=[])
    assert entry.per_facet == {"q1": 1}
    assert entry.sparse_per_facet == {} and entry.fused_per_facet == {}
    assert entry.in_final_context is False
