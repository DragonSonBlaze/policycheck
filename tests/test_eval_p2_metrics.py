"""P2 metrics and reports over hand-built traces: quote verified rate, abstention and false abstention, payable match,
the calibration table, the compare warning on prompt-version differences, and the order of `ask` output."""

from __future__ import annotations

from policycheck.answer.abstain import GateResult
from policycheck.answer.answer import AnswerResult
from policycheck.answer.confidence import Confidence
from policycheck.answer.costmath import CostResult
from policycheck.answer.render import render_answer
from policycheck.answer.verdict import Finding, ReasoningStep
from policycheck.answer.verify import CheckedFinding
from policycheck.config import load_settings
from policycheck.eval import report
from policycheck.eval.metrics import compute_metrics, payable_matches
from policycheck.eval.trace import CaseTrace, GoldLabel
from policycheck.llm.provenance import Provenance
from policycheck.retrieve.merge import RankedClause
from policycheck.retrieve.pipeline import RetrievalResult

SETTINGS = load_settings()
ABSTAIN = "insufficient_information"


def finding(cid: str) -> Finding:
    return Finding(facet_type="exclusion", clause_id=cid, effect="excludes", quote="q", explanation="e")


def checked(cid: str, status: str, score: float = 95.0) -> CheckedFinding:
    return CheckedFinding(finding=finding(cid), score=score, status=status, supporting=status != "failed")


def trace(
    case_id: str,
    gold: str | None,
    system: str | None,
    *,
    checks: list[CheckedFinding] | None = None,
    level: str | None = None,
    payable: int | None = None,
    gold_payable: int | None = None,
) -> CaseTrace:
    checks = checks or []
    supporting = [c.finding for c in checks if c.supporting]
    return CaseTrace(
        run_id="r", setup="d", split="dev", case_id=case_id, policy_id="p", category="x", scenario="s",
        gold=GoldLabel(gold_verdict=gold, gold_clause_ids=[], acceptable_clause_ids=[], gold_payable_inr=gold_payable),
        status="ok", system_verdict=system, findings=supporting, checked_findings=checks,
        confidence=Confidence(level=level, points=0, reason="r") if level else None,
        cost=CostResult(payable_inr=payable) if payable is not None else None,
    )


def test_quote_verified_rate_counts_verified_over_all_checked() -> None:
    traces = [
        trace("a", "covered", "covered", checks=[checked("C1", "verified"), checked("C2", "partial", 80.0)]),
        trace("b", "covered", "covered", checks=[checked("C3", "failed", 40.0)]),
    ]
    metrics = compute_metrics(traces, SETTINGS)
    assert metrics.n_quotes == 3
    assert metrics.quote_verified_rate == 1 / 3


def test_unsupported_part2_uses_verified_quotes_only() -> None:
    # The only finding is partial: it is kept, but it is not verified, so the answer counts as unsupported.
    partial_only = trace("a", "covered", "covered", checks=[checked("C1", "partial", 80.0)])
    assert compute_metrics([partial_only], SETTINGS).unsupported_part2 == 1.0


def test_abstention_and_false_abstention_rates() -> None:
    traces = [
        trace("a", ABSTAIN, ABSTAIN),        # correct abstention
        trace("b", "covered", ABSTAIN),      # false abstention
        trace("c", "covered", "covered"),
        trace("d", "covered", "not_covered"),
    ]
    metrics = compute_metrics(traces, SETTINGS)
    assert metrics.abstention_rate == 2 / 4
    assert metrics.n_false_abstention_denominator == 3
    assert metrics.false_abstention_rate == 1 / 3


def test_payable_match_is_within_one_percent_and_none_payable_is_a_miss() -> None:
    assert payable_matches(114286, 114000) is True        # 0.25% off
    assert payable_matches(114286, 113000) is False       # 1.1% off
    assert payable_matches(None, 114000) is False
    assert payable_matches(5000, None) is None
    traces = [
        trace("a", "covered", "covered", payable=142857, gold_payable=142000),
        trace("b", "covered", "covered", payable=None, gold_payable=100),
    ]
    metrics = compute_metrics(traces, SETTINGS)
    assert metrics.payable_match == 0.5
    assert metrics.n_payable_cases == 2


def test_calibration_table_is_accuracy_per_confidence_level() -> None:
    traces = [
        trace("a", "covered", "covered", level="High"),
        trace("b", "covered", "not_covered", level="High"),
        trace("c", "not_covered", "not_covered", level="Low"),
    ]
    metrics = compute_metrics(traces, SETTINGS)
    assert metrics.calibration["High"] == {"n": 2, "correct": 1, "accuracy": 0.5}
    assert metrics.calibration["Medium"] == {"n": 0, "correct": 0, "accuracy": None}
    assert metrics.calibration["Low"] == {"n": 1, "correct": 1, "accuracy": 1.0}
    assert "| High | 2 | 1 | 50.0% |" in report.calibration_table(metrics)


def test_compare_warns_when_a_prompt_version_differs_between_runs() -> None:
    metrics = [compute_metrics([trace("a", "covered", "covered")], SETTINGS) for _ in range(2)]
    prov_a = Provenance(prompt_versions={"facets": "1", "verdict": "aaaaaaaaaaaa"}, config_hash="c")
    prov_b = Provenance(prompt_versions={"facets": "1", "verdict": "bbbbbbbbbbbb"}, config_hash="c")
    assert "WARNING: runs differ in prompt verdict" in report.render_compare(["r1", "r2"], metrics, [prov_a, prov_b])
    assert "WARNING" not in report.render_compare(["r1", "r2"], metrics, [prov_a, prov_a])


def _answer_for_render() -> AnswerResult:
    good = checked("P1", "verified", 96.0)
    bad = checked("P2", "failed", 40.0)
    return AnswerResult(
        verdict="partly_covered",
        model_verdict="partly_covered",
        summary="Payable with a co-pay.",
        reasoning=[ReasoningStep(step="facts_check", clause_ids=["P1"], note="the claim is a knee replacement")],
        reasoning_enabled=True,
        checked=[good, bad],
        findings=[good.finding],
        cost=CostResult(payable_inr=114286, deduction_inr=57143, steps=[], assumptions=[], missing=[]),
        gates=[GateResult(name="gate1_retrieval", evaluated=True, fired=False, reason="best 0.8 >= tau 0.30")],
        confidence=Confidence(level="High", points=7, reason="every signal is at its strongest"),
        context_clause_ids=["P1"],
    )


def test_ask_output_order_is_facts_clauses_reasoning_verdict_findings_cost_missing_timings() -> None:
    result = RetrievalResult(
        setup="c",
        ranked=[RankedClause(clause_id="P1", rank=1, score=0.9, facets=[])],
        per_facet={},
        timings_ms={"embed": 1.0, "total": 2.0},
    )
    provenance = Provenance(prompt_versions={"facets": "abc", "verdict": "def"}, model_ids={"verdict": "m"},
                            config_hash="0123456789abcdef")
    text = render_answer(result, _answer_for_render(), {}, provenance)
    order = ["Facts:", "Clauses (merged", "Reasoning steps:", "Verdict:", "Findings:", "Cost math:", "Missing facts:",
             "Timings (ms):", "Prompt versions:"]
    positions = [text.index(marker) for marker in order]
    assert positions == sorted(positions)
    assert "[verified 96]" in text
    assert "[failed 40]" in text and "not supporting" in text
    assert "1. facts_check [P1]: the claim is a knee replacement" in text
    assert "Confidence: High" in text
    assert "payable_inr: 114286" in text
