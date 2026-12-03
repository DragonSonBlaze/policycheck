"""P3 results table: the markdown rows from runs on disk, and the "no labelled cases" answer."""

from __future__ import annotations

from pathlib import Path

from policycheck.config import load_settings
from policycheck.eval.table import NO_LABELLED, discover_runs, results_table
from policycheck.eval.trace import CaseTrace, GoldLabel


def _write(run_dir: Path, traces: list[CaseTrace]) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "traces.jsonl").write_text("".join(t.model_dump_json() + "\n" for t in traces), encoding="utf-8")


def _labelled(case_id: str, correct: bool) -> CaseTrace:
    return CaseTrace(
        run_id="run-a", setup="c", split="dev", case_id=case_id, policy_id="p", category="copay", scenario="s",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=["G"], acceptable_clause_ids=[], gold_payable_inr=None),
        status="ok", system_verdict="covered" if correct else "not_covered",
        merged_clause_ids=["G"], context_clause_ids=["G"], primary_clause_ids=["G"],
    )


def _draft(case_id: str) -> CaseTrace:
    return CaseTrace(
        run_id="dry", setup="c", split="dev", case_id=case_id, policy_id="p", category="copay", scenario="s",
        gold=GoldLabel(gold_verdict=None, gold_clause_ids=[], acceptable_clause_ids=[], gold_payable_inr=None),
        status="dry_run",
    )


def test_no_runs_on_disk_says_no_labelled_cases(tmp_path: Path) -> None:
    settings = load_settings()
    assert results_table(None, settings, results_root=tmp_path) == NO_LABELLED
    assert discover_runs(tmp_path / "missing") == []


def test_a_dry_run_folder_has_no_labelled_cases(tmp_path: Path) -> None:
    settings = load_settings()
    _write(tmp_path / "dry", [_draft("d1")])
    assert discover_runs(tmp_path) == ["dry"]
    assert results_table(None, settings, results_root=tmp_path) == NO_LABELLED


def test_labelled_run_gives_a_row_with_the_headline_columns(tmp_path: Path) -> None:
    settings = load_settings()
    _write(tmp_path / "run-a", [_labelled("a", True), _labelled("b", False)])
    table = results_table(["run-a"], settings, results_root=tmp_path)
    header, _rule, row = table.splitlines()[:3]
    for column in ("recall@5", "recall@10", "verdict accuracy (95% CI)", "citation precision", "unsupported rate",
                   "exception recall", "tokens/case", "latency p50", "$/case", "prompt versions"):
        assert column in header
    assert row.startswith("| run-a | c |")
    assert "50.0% [" in row  # verdict accuracy with its interval
    assert "100.0%" in row  # recall@5 of a case that is always ranked


def test_mixed_runs_keep_only_the_labelled_ones(tmp_path: Path) -> None:
    settings = load_settings()
    _write(tmp_path / "run-a", [_labelled("a", True)])
    _write(tmp_path / "dry", [_draft("d1")])
    table = results_table(None, settings, results_root=tmp_path)
    assert "run-a" in table and "| dry |" not in table
