"""P2 confidence rule: each signal's points, the High/Medium/Low thresholds, abstention and the reasons."""

from __future__ import annotations

from policycheck.answer.confidence import ConfidenceSignals, confidence


def sig(**kw) -> ConfidenceSignals:  # noqa: ANN003
    return ConfidenceSignals(**kw)


def test_everything_at_its_strongest_is_high() -> None:
    result = confidence(sig(max_rerank=0.9, margin=0.4, facet_share=1.0, quote_rate=1.0))
    assert result.points == 7
    assert result.level == "High"
    assert result.reason == "every signal is at its strongest"


def test_high_needs_a_reranker_score_of_at_least_0_6() -> None:
    # 1 (max_rerank 0.35) + 1 (margin) + 2 + 2 = 6 points, but the best score is below 0.6: not High.
    result = confidence(sig(max_rerank=0.35, margin=0.3, facet_share=1.0, quote_rate=1.0))
    assert result.points == 6
    assert result.level == "Medium"
    assert "0.35" in result.reason


def test_no_reranker_score_caps_the_level_below_high() -> None:
    result = confidence(sig(max_rerank=None, margin=None, facet_share=1.0, quote_rate=1.0))
    assert result.points == 4
    assert result.level == "Medium"


def test_partial_support_and_partial_quotes_lower_the_points() -> None:
    result = confidence(sig(max_rerank=0.7, margin=0.25, facet_share=0.5, quote_rate=0.8))
    # 2 + 1 + 1 (facet >= 0.5) + 1 (quotes >= 0.8) = 5
    assert result.points == 5
    assert result.level == "Medium"
    assert result.reason == "80% of quotes verified"


def test_an_uncited_override_costs_two_points_and_is_the_main_reason_when_it_is_the_only_issue() -> None:
    result = confidence(sig(max_rerank=0.9, margin=0.4, facet_share=1.0, quote_rate=1.0, uncited_override=True))
    assert result.points == 5
    assert result.level == "Medium"
    assert result.reason.startswith("an OVERRIDES/EXCEPTION_OF clause")


def test_an_abstained_answer_is_always_low() -> None:
    result = confidence(sig(max_rerank=0.9, margin=0.4, facet_share=1.0, quote_rate=1.0, abstained=True))
    assert result.level == "Low"
    assert "the system abstained" in result.reasons


def test_no_findings_and_no_facets_is_low_with_the_reason_listed() -> None:
    result = confidence(sig(max_rerank=None, facet_share=None, quote_rate=None))
    assert result.level == "Low"
    assert "no findings to verify" in result.reasons
    assert "no facets (setup a0)" in result.reasons
