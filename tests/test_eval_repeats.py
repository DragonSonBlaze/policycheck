"""P3 repeats: mean and sample sd, the aggregate over runs, the cache bypass during a repeat, and the repeats file.
run_eval is replaced by a fake, so no case is run."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from p3_fakes import tmp_settings
from policycheck.config import load_settings
from policycheck.eval import runner as runner_mod
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.repeats import aggregate, mean_sd, render_repeats
from policycheck.eval.trace import CaseTrace, GoldLabel
from policycheck.llm import client as llm_client


def test_mean_and_sample_standard_deviation() -> None:
    mean, sd = mean_sd([0.5, 0.7])
    assert mean == pytest.approx(0.6)
    assert sd == pytest.approx(math.sqrt(0.02))  # sample sd: squared deviations 0.01 + 0.01 over n - 1 = 1
    assert mean_sd([0.4]) == (0.4, 0.0)
    assert mean_sd([]) is None


def _trace(case_id: str, correct: bool) -> CaseTrace:
    return CaseTrace(
        run_id="r", setup="c", split="dev", case_id=case_id, policy_id="p", category="copay", scenario="s",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=["G"], acceptable_clause_ids=[], gold_payable_inr=None),
        status="ok", system_verdict="covered" if correct else "not_covered",
        merged_clause_ids=["G"], context_clause_ids=["G"], primary_clause_ids=["G"],
    )


def test_aggregate_over_runs_and_render() -> None:
    settings = load_settings()
    run_a = compute_metrics([_trace("a", True), _trace("b", True)], settings)  # accuracy 100%
    run_b = compute_metrics([_trace("a", True), _trace("b", False)], settings)  # accuracy 50%
    stats = aggregate([run_a, run_b])
    mean, sd, n = stats["verdict accuracy"]
    assert mean == pytest.approx(0.75)
    assert sd == pytest.approx(math.sqrt(0.125))
    assert n == 2
    text = render_repeats("grp", ["r1", "r2"], [run_a, run_b])
    assert "75.0% ± 35.4 pts" in text  # sample sd of 100% and 50% is 35.4 points
    assert "| verdict accuracy |" in text
    assert "runs: 2 (r1, r2)" in text


def test_a_repeat_bypasses_only_the_verdict_cache_and_restores_afterwards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = tmp_settings(tmp_path)
    seen: dict[str, list] = {"runs": []}

    def fake_run_eval(setup, split, **kwargs):  # noqa: ANN001
        seen["runs"].append((kwargs["run_suffix"], llm_client._bypasses_cache(settings, "verdict"),
                             llm_client._bypasses_cache(settings, "facets")))
        return SimpleNamespace(run_id=f"run{kwargs['run_suffix']}", run_dir=tmp_path, traces=[_trace("a", True)])

    monkeypatch.setattr(runner_mod, "run_eval", fake_run_eval)
    group = runner_mod.run_repeats("c", "dev", 3, settings=settings, results_root=tmp_path)
    assert [r[0] for r in seen["runs"]] == ["-r1", "-r2", "-r3"]
    assert all(verdict_bypassed for _, verdict_bypassed, _ in seen["runs"])
    assert not any(facets_bypassed for _, _, facets_bypassed in seen["runs"])
    assert llm_client._bypasses_cache(settings, "verdict") is False  # restored after the repeats
    assert (group.group_dir / "repeats.md").is_file()
    assert "x3" in group.group_id


def test_bypass_context_manager_restores_the_previous_set() -> None:
    settings = load_settings().model_copy(update={"no_cache": False})
    with llm_client.bypass_cache_roles(["verdict"]):
        assert llm_client._bypasses_cache(settings, "verdict")
        with llm_client.bypass_cache_roles(["judge"]):
            assert llm_client._bypasses_cache(settings, "judge")
            assert not llm_client._bypasses_cache(settings, "verdict")
        assert llm_client._bypasses_cache(settings, "verdict")
    assert not llm_client._bypasses_cache(settings, "verdict")


def test_repeats_must_be_positive() -> None:
    with pytest.raises(ValueError, match="positive"):
        runner_mod.run_repeats("c", "dev", 0, settings=load_settings())
