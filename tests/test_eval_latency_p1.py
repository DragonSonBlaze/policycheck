"""P1 reporting: per-stage latency stats for every stage present, the recall@30 of the fused pool, the rerank cache
counts, and the reranked rank column of the rank log. Pure functions over toy traces; no DB, no LLM."""

from __future__ import annotations

from policycheck.config import load_settings
from policycheck.eval import metrics as m
from policycheck.eval import report
from policycheck.eval.runner import build_rank_log
from policycheck.eval.trace import CaseTrace, GoldLabel


def _trace(timings: dict[str, float], **fields) -> CaseTrace:  # noqa: ANN003
    base = dict(
        run_id="r", setup="c", split="dev", case_id="c1", policy_id="pol", category="definition", scenario="s",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=["G1", "G2"], acceptable_clause_ids=[],
                       gold_payable_inr=None),
        status="ok", timings_ms=timings,
    )
    base.update(fields)
    return CaseTrace(**base)


def test_stage_values_cover_every_pipeline_stage_present() -> None:
    timings = {"facets": 900.0, "embed": 5.0, "search": 3.0, "sparse": 2.0, "fuse": 0.5, "rerank": 120.0,
               "merge": 0.1, "expand": 40.0, "verdict": 2000.0, "total": 3000.0}
    values = m.stage_values([_trace(timings, system_verdict="covered")])
    for stage in ("facets", "embed", "search", "sparse", "fuse", "rerank", "merge", "expand", "verdict", "total"):
        assert values[stage] == [timings[stage]], stage


def test_latency_rows_appear_in_the_summary_table_for_present_stages_only() -> None:
    traces = [_trace({"embed": 5.0, "rerank": 100.0, "total": 200.0}), _trace({"embed": 7.0, "rerank": 300.0, "total": 400.0})]
    metrics = m.compute_metrics(traces, load_settings())
    assert metrics.latency_ms["rerank"]["p50"] == 100.0
    assert metrics.latency_ms["rerank"]["p95"] == 300.0
    table = report.metric_table(metrics)
    assert "latency rerank p50 / p95 (ms, n=2) | 100.0 / 300.0" in table
    assert "latency expand" not in table


def test_recall_at_30_of_the_fused_pool_is_the_reranker_ceiling() -> None:
    traces = [
        _trace({"total": 1.0}, merged_clause_ids=["G1"], fused_pool_clause_ids=["X", "G1", "G2"]),
        _trace({"total": 1.0}, merged_clause_ids=["X"], fused_pool_clause_ids=["X", "Y"]),
    ]
    metrics = m.compute_metrics(traces, load_settings())
    # case 1: both gold clauses are in the fused pool (1.0); case 2: neither is (0.0); the mean is 0.5.
    assert metrics.recall_fused_pool == 0.5


def test_fused_pool_recall_is_not_cut_at_30_and_ignores_the_reranked_merge() -> None:
    pool = [f"N{i}" for i in range(40)] + ["G1"]
    trace = _trace({"total": 1.0}, merged_clause_ids=["X"], fused_pool_clause_ids=pool)
    assert m.pool_recall(["G1"], pool) == 1.0
    assert m.recall_at_k(["G1"], trace.merged_clause_ids, 30) == 0.0


def test_rerank_cache_counts_are_summed_over_traces() -> None:
    traces = [_trace({"total": 1.0}, rerank_cache_hits=3, rerank_cache_misses=1),
              _trace({"total": 1.0}, rerank_cache_hits=0, rerank_cache_misses=4)]
    metrics = m.compute_metrics(traces, load_settings())
    assert metrics.rerank_cache == {"hits": 3, "misses": 5}
    assert "rerank cache hits / misses | 3 / 5" in report.metric_table(metrics)


def test_rank_log_records_the_reranked_rank_per_facet() -> None:
    entries = build_rank_log(
        ["G1"],
        per_facet={"q1": ["X", "G1"], "q2": ["G1"]},
        merged_ids=["X", "G1"],
        context_ids=["X", "G1"],
        sparse_per_facet={"q1": ["G1"]},
        fused_per_facet={"q1": ["X", "G1"]},
        reranked_per_facet={"q1": ["G1", "X"], "q2": ["G1"]},
    )
    assert entries[0].per_facet == {"q1": 2, "q2": 1}
    assert entries[0].reranked_per_facet == {"q1": 1, "q2": 1}
    assert entries[0].fused_per_facet == {"q1": 2}
    trace = _trace({"total": 1.0}, rank_log=entries)
    section = report.rank_log_section(trace)
    assert "reranked per-facet ranks" in section
    assert "q1: 1; q2: 1" in section
