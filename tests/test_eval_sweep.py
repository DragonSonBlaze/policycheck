"""P1 k-sweep: `run_sweep` over fake cases and fake per-case runs. Checks the CSV shape, recall@k on the merged list,
that verdicts use final_k = k, and that retrieval-only sweeps run retrieval once. No DB, no LLM."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from policycheck.eval import runner as runner_mod
from policycheck.eval.cases import Case
from policycheck.eval.runner import SWEEP_COLUMNS, run_sweep
from policycheck.eval.trace import CaseTrace, GoldLabel

NOW = datetime(2026, 12, 3, 10, 0)
CASES = [
    Case(case_id="dev-1", policy_id="pol", split="dev", category="definition", scenario="s1",
         gold_verdict="covered", gold_clause_ids=["G1"], labelled_by="manav"),
    Case(case_id="dev-2", policy_id="pol", split="dev", category="definition", scenario="s2",
         gold_verdict="covered", gold_clause_ids=["G2"], labelled_by="manav"),
]
MERGED = {"dev-1": ["A", "G1", "B", "C"], "dev-2": ["X", "Y", "G2", "Z"]}


@pytest.fixture
def sweep_env(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    """Replaces the DB and the case loader; run_case returns a trace whose verdict is covered only when final_k >= 3."""
    calls: dict[str, list] = {"run_case": []}

    class NoDb:
        def close(self) -> None:
            pass

    monkeypatch.setattr(runner_mod, "connect", lambda url: NoDb())
    monkeypatch.setattr(runner_mod, "register_vector", lambda db: None)
    monkeypatch.setattr(runner_mod, "known_clause_ids", lambda db: set())
    monkeypatch.setattr(runner_mod, "load_cases", lambda path: CASES)
    monkeypatch.setattr(runner_mod, "validate_cases", lambda cases, known: cases)
    monkeypatch.setattr(runner_mod, "git_short_sha", lambda root: "abc1234")

    def fake_run_case(case, run_id, setup, settings, conn, retrieval_only, embed_model=None):  # noqa: ANN001
        calls["run_case"].append((case.case_id, settings.retrieval.final_k, retrieval_only))
        verdict = None
        if not retrieval_only:
            verdict = "covered" if settings.retrieval.final_k >= 3 else "not_covered"
        return CaseTrace(
            run_id=run_id, setup=setup, split=case.split, case_id=case.case_id, policy_id=case.policy_id,
            category=case.category, scenario=case.scenario,
            gold=GoldLabel(gold_verdict="covered", gold_clause_ids=case.gold_clause_ids,
                           acceptable_clause_ids=[], gold_payable_inr=None),
            status="ok", merged_clause_ids=MERGED[case.case_id], system_verdict=verdict,
        )

    monkeypatch.setattr(runner_mod, "run_case", fake_run_case)
    return calls


def _csv_rows(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    return [dict(zip(header, line.split(","), strict=True)) for line in lines[1:]]


def test_retrieval_only_sweep_writes_the_csv_shape_and_recall_at_each_k(tmp_path: Path, sweep_env) -> None:  # noqa: ANN001
    result = run_sweep("c", "dev", [1, 3], retrieval_only=True, settings=None, results_root=tmp_path, now=NOW,
                       cases_path=tmp_path / "unused.jsonl")
    csv_path = result.run_dir / "k_sweep.csv"
    assert csv_path.read_text(encoding="utf-8").splitlines()[0] == ",".join(SWEEP_COLUMNS)
    rows = _csv_rows(csv_path)
    assert [r["k"] for r in rows] == ["1", "3"]
    assert [float(r["recall_at_k"]) for r in rows] == [0.0, 1.0]  # gold at ranks 2 and 3
    assert rows[0]["verdict_accuracy"] == ""  # retrieval only: no verdict metrics
    assert result.run_dir.name.endswith("_c-sweep_dev_abc1234")


def test_retrieval_only_sweep_runs_retrieval_once_for_non_d_setups(tmp_path: Path, sweep_env) -> None:  # noqa: ANN001
    run_sweep("c", "dev", [1, 3, 10], retrieval_only=True, results_root=tmp_path, now=NOW,
              cases_path=tmp_path / "unused.jsonl")
    assert len(sweep_env["run_case"]) == len(CASES)


def test_verdict_sweep_uses_final_k_equal_to_each_k(tmp_path: Path, sweep_env) -> None:  # noqa: ANN001
    result = run_sweep("c", "dev", [1, 3], retrieval_only=False, results_root=tmp_path, now=NOW,
                       cases_path=tmp_path / "unused.jsonl")
    assert sorted({k for _, k, _ in sweep_env["run_case"]}) == [1, 3]
    rows = _csv_rows(result.run_dir / "k_sweep.csv")
    assert float(rows[0]["verdict_accuracy"]) == 0.0  # k=1: verdicts say not_covered, gold is covered
    assert float(rows[1]["verdict_accuracy"]) == 1.0  # k=3: verdicts say covered
    assert (result.run_dir / "traces_k1.jsonl").is_file() and (result.run_dir / "traces_k3.jsonl").is_file()


def test_sweep_summary_has_the_markdown_table(tmp_path: Path, sweep_env) -> None:  # noqa: ANN001
    result = run_sweep("c", "dev", [1, 3], retrieval_only=True, results_root=tmp_path, now=NOW,
                       cases_path=tmp_path / "unused.jsonl")
    text = (result.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "## k-sweep" in text
    assert "| k | recall@k |" in text
    assert "| 3 | 100.0% |" in text


def test_sweep_refuses_bad_k_values(tmp_path: Path, sweep_env) -> None:  # noqa: ANN001
    with pytest.raises(ValueError):
        run_sweep("c", "dev", [0], retrieval_only=True, results_root=tmp_path, now=NOW,
                  cases_path=tmp_path / "unused.jsonl")
