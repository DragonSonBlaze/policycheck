"""P3 LLM judge: claim splitting, per-claim faithfulness, sufficiency, the model guard and the run files. Every judge
call is mocked at call_structured (no API)."""

from __future__ import annotations

from pathlib import Path

import pytest

from policycheck.answer.verdict import Finding
from policycheck.config import ModelsConfig, load_settings
from policycheck.eval import judge as judge_mod
from policycheck.eval.trace import CaseTrace, GoldLabel
from policycheck.llm.client import CallMeta


def _meta() -> CallMeta:
    return CallMeta(model="claude-sonnet-5-5")


def _finding(clause_id: str) -> Finding:
    return Finding(facet_type="copay", clause_id=clause_id, effect="limits", quote="q", explanation=f"because {clause_id}")


def _trace(case_id: str, verdict: str | None = "covered") -> CaseTrace:
    return CaseTrace(
        run_id="r", setup="c", split="dev", case_id=case_id, policy_id="p", category="copay",
        scenario=f"scenario {case_id}",
        gold=GoldLabel(gold_verdict="covered", gold_clause_ids=["A"], acceptable_clause_ids=[],
                       gold_payable_inr=None),
        status="ok",
        system_verdict=verdict,
        system_summary="Summary sentence.",
        findings=[_finding("A")],
        context_clause_ids=["A", "B"],
    )


@pytest.fixture
def fake_judge(monkeypatch: pytest.MonkeyPatch):
    """Routes call_structured by schema: claims are "one", "two", "three"; "one" and "three" are supported."""
    calls: list[str] = []

    def fake(role, system, user, schema, max_tokens=4000):  # noqa: ANN001
        calls.append(schema.__name__)
        assert role == "judge"
        if schema is judge_mod.ClaimSplit:
            return judge_mod.ClaimSplit(claims=["claim one", "claim two", "claim three"]), _meta()
        if schema is judge_mod.ClaimJudgement:
            label = "not_supported" if "claim two" in user else "supported"
            return judge_mod.ClaimJudgement(label=label, reason="clause A says so"), _meta()
        if schema is judge_mod.SufficiencyJudgement:
            answer = "yes" if "<clause id=\"A\">" in user else "no"
            return judge_mod.SufficiencyJudgement(answer=answer, reason="r"), _meta()
        raise AssertionError(schema)

    monkeypatch.setattr(judge_mod, "call_structured", fake)
    return calls


TEXTS = {"A": "Clause A text.", "B": "Clause B text."}


def test_faithfulness_is_the_supported_share(fake_judge) -> None:
    case = judge_mod.judge_trace(_trace("c1"), TEXTS)
    assert [c.label for c in case.claims] == ["supported", "not_supported", "supported"]
    assert case.faithfulness == pytest.approx(2 / 3)
    assert case.sufficient == "yes"
    assert case.cited_clause_ids == ["A"]


def test_claims_are_judged_against_the_cited_clauses_only(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(role, system, user, schema, max_tokens=4000):  # noqa: ANN001
        if schema is judge_mod.ClaimSplit:
            return judge_mod.ClaimSplit(claims=["one"]), _meta()
        if schema is judge_mod.ClaimJudgement:
            seen.append(user)
            return judge_mod.ClaimJudgement(label="supported", reason="r"), _meta()
        return judge_mod.SufficiencyJudgement(answer="no", reason="r"), _meta()

    monkeypatch.setattr(judge_mod, "call_structured", fake)
    judge_mod.judge_trace(_trace("c2"), TEXTS)
    assert '<clause id="A">' in seen[0] and "Clause A text." in seen[0]
    assert "Clause B text." not in seen[0]  # B is context, not cited


def test_answer_with_no_claims_has_no_faithfulness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(judge_mod, "call_structured", lambda *a, **k: (judge_mod.ClaimSplit(claims=[]), _meta())
                        if a[3] is judge_mod.ClaimSplit else (judge_mod.SufficiencyJudgement(answer="no", reason="r"), _meta()))
    case = judge_mod.judge_trace(_trace("c3"), TEXTS)
    assert case.claims == []
    assert case.faithfulness is None


def test_judge_model_equal_to_verdict_model_is_refused() -> None:
    settings = load_settings()
    same = settings.model_copy(update={"models": ModelsConfig(facets="f", verdict="m", judge="m")})
    with pytest.raises(ValueError, match="must differ"):
        judge_mod.check_judge_model(same)
    judge_mod.check_judge_model(settings)  # the configured judge is a different model


def test_only_traces_with_a_verdict_are_judged(fake_judge) -> None:
    traces = [_trace("with"), _trace("without", verdict=None)]
    cases = judge_mod.judge_traces(traces, lambda ids: TEXTS)
    assert [c.case_id for c in cases] == ["with"]


def test_run_judge_writes_jsonl_and_replaces_the_summary_section(fake_judge, tmp_path: Path) -> None:
    settings = load_settings()
    (tmp_path / "summary.md").write_text("# Eval run x\n\n## Metrics\n\nbody\n", encoding="utf-8")
    traces = [_trace("c1")]
    judge_mod.run_judge(tmp_path, traces, settings, lookup=lambda ids: TEXTS)
    judge_mod.run_judge(tmp_path, traces, settings, lookup=lambda ids: TEXTS)  # second run replaces, not appends
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert summary.count(judge_mod.JUDGE_SECTION) == 1
    assert "## Metrics" in summary
    assert settings.models.judge in summary
    assert "66.7%" in summary  # faithfulness over the one case
    loaded = judge_mod.load_judge(tmp_path)
    assert len(loaded) == 1 and loaded[0].faithfulness == pytest.approx(2 / 3)


def test_judge_prompts_are_loaded_from_the_prompt_files() -> None:
    assert "atomic claims" in judge_mod.load_prompt("judge_claims")
    assert "not_supported" in judge_mod.load_prompt("judge_claim")
    assert "yes" in judge_mod.load_prompt("judge_sufficiency")
