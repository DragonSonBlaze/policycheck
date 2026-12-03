"""S10 report tests: worst-case selection, summary sections, and the side-by-side compare (from saved traces)."""

from __future__ import annotations

from pathlib import Path

from policycheck.config import load_settings
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.report import render_summary, worst_cases
from policycheck.eval.runner import compare_runs
from policycheck.eval.trace import CaseTrace, GoldLabel, RankEntry

G1, G2, G3 = "p:wording:B.1", "p:wording:B.2", "p:wording:B.3"


def _trace(case_id: str, gold: list[str], merged: list[str], run_id: str = "r1", verdict: str | None = None) -> CaseTrace:
    return CaseTrace(
        run_id=run_id,
        setup="a0",
        split="dev",
        case_id=case_id,
        policy_id="p",
        category="copay",
        scenario="scenario text",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=gold, acceptable_clause_ids=[], gold_payable_inr=None),
        status="ok",
        merged_clause_ids=merged,
        system_verdict=verdict,
        rank_log=[
            RankEntry(clause_id=g, per_facet={"scenario text": merged.index(g) + 1 if g in merged else None},
                      merged_rank=merged.index(g) + 1 if g in merged else None,
                      in_final_context=g in merged[:5])
            for g in gold
        ],
    )


def test_worst_cases_are_gold_missing_from_top_30_most_missing_first() -> None:
    filler = [f"p:wording:X.{i}" for i in range(40)]
    traces = [
        _trace("easy", [G1], [G1, *filler]),
        _trace("one-missing", [G1, G2], [G1, *filler[:30]]),
        _trace("two-missing", [G1, G2, G3], [*filler[:30]]),
        _trace("zz-ok", [G1], [G1]),
    ]
    picked = worst_cases(traces, limit=5)
    assert [t.case_id for t in picked] == ["two-missing", "one-missing"]


def test_summary_has_required_sections_and_rank_log() -> None:
    settings = load_settings()
    traces = [_trace("c1", [G1], [G2, G3], verdict="covered")]
    metrics = compute_metrics(traces, settings)
    text = render_summary("r1", traces, metrics, settings, retrieval_only=False)
    for heading in ("## Metrics", "## Per category", "## Verdict confusion matrix", "## Worst cases"):
        assert heading in text
    assert "| recall@5 | 0.0%" in text
    assert "| p:wording:B.1 |" in text  # rank log row for the worst case


def test_compare_prints_one_column_per_run(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    settings = load_settings()
    for run_id, merged in (("run-a", [G1]), ("run-b", [G2])):
        folder = tmp_path / run_id
        folder.mkdir()
        trace = _trace("c1", [G1], merged, run_id=run_id)
        (folder / "traces.jsonl").write_text(trace.model_dump_json() + "\n", encoding="utf-8")
    table = compare_runs(["run-a", "run-b"], settings, results_root=tmp_path)
    assert table.splitlines()[0] == "| metric | run-a | run-b |"
    recall_line = next(line for line in table.splitlines() if line.startswith("| recall@5 "))
    assert recall_line == "| recall@5 | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] |"  # headline shares carry a CI
