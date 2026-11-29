"""S10 metric tests: every rule on small hand-computed examples (no DB, no LLM)."""

from __future__ import annotations

import pytest

from policycheck.answer.verdict import Finding
from policycheck.config import load_settings
from policycheck.eval import metrics as m
from policycheck.eval.trace import CaseTrace, GoldLabel, LlmCall
from policycheck.llm.client import CallMeta

G1, G2, A1, X1, X2 = "p:wording:B.1", "p:wording:B.2", "p:wording:C.1", "p:wording:D.1", "p:wording:E.1"


def _finding(clause_id: str) -> Finding:
    return Finding(
        facet_type="copay", clause_id=clause_id, effect="limits", quote="q", explanation="e"
    )


def _trace(
    *,
    gold: list[str] | None = None,
    acceptable: list[str] | None = None,
    gold_verdict: str | None = "covered",
    merged: list[str] | None = None,
    verdict: str | None = "covered",
    findings: list[str] | None = None,
    category: str = "copay",
    status: str = "ok",
    setup: str = "a0",
    timings: dict[str, float] | None = None,
    calls: list[CallMeta] | None = None,
) -> CaseTrace:
    return CaseTrace(
        run_id="r",
        setup=setup,
        split="dev",
        case_id=f"case-{id(object())}",
        policy_id="p",
        category=category,
        scenario="s",
        gold=GoldLabel(
            gold_verdict=gold_verdict,
            gold_clause_ids=gold or [],
            acceptable_clause_ids=acceptable or [],
            gold_payable_inr=None,
        ),
        status=status,  # type: ignore[arg-type]
        merged_clause_ids=merged or [],
        system_verdict=verdict,
        findings=[_finding(c) for c in (findings or [])],
        timings_ms=timings or {},
        llm_calls=[LlmCall(role="verdict", meta=c) for c in (calls or [])],
    )


# ---------- recall, hit ----------


def test_recall_at_k_counts_gold_in_top_k_only() -> None:
    merged = [G1, A1, X1, G2, X2]
    assert m.recall_at_k([G1, G2], merged, 5) == 1.0
    assert m.recall_at_k([G1, G2], merged, 3) == 0.5  # G2 is at rank 4
    assert m.recall_at_k([G1, G2], merged, 10) == 1.0


def test_recall_ignores_acceptable_clauses_in_numerator_and_denominator() -> None:
    # Gold {G1}; the acceptable A1 sits at rank 1 and is neither a hit nor a miss.
    assert m.recall_at_k([G1], [A1, G1], 5) == 1.0
    assert m.recall_at_k([G1], [A1, X1], 5) == 0.0


def test_recall_is_none_for_empty_gold_and_hit_too() -> None:
    assert m.recall_at_k([], [G1, G2], 5) is None
    assert m.hit_at_k([], [G1], 5) is None


def test_hit_at_5_is_one_if_any_gold_in_top_5() -> None:
    assert m.hit_at_k([G2], [X1, X2, A1, G1, G2], 5) == 1
    assert m.hit_at_k([G2], [X1, X2, A1, G1, X2, G2], 5) == 0


def test_all_hits_gives_full_recall() -> None:
    assert m.recall_at_k([G1, G2], [G2, G1, X1], 5) == 1.0
    assert m.hit_at_k([G1, G2], [G2, G1, X1], 5) == 1


# ---------- citations ----------


def test_citation_precision_counts_gold_and_acceptable_as_correct() -> None:
    # cited G1 (gold) and X1 (wrong), so 1 of 2 is correct.
    assert m.citation_precision([G1, X1], [G1], [], "covered") == 0.5
    assert m.citation_precision([G1, A1], [G1], [A1], "covered") == 1.0


def test_citation_precision_no_citations_rule() -> None:
    assert m.citation_precision([], [G1], [], "insufficient_information") == 1.0
    assert m.citation_precision([], [G1], [], "covered") == 0.0


def test_citation_recall_is_share_of_gold_cited() -> None:
    assert m.citation_recall([G1, X1], [G1, G2]) == 0.5
    assert m.citation_recall([], [G1]) == 0.0
    assert m.citation_recall([G1], []) is None


def test_duplicate_citations_count_once() -> None:
    assert m.citation_precision([G1, G1], [G1], [], "covered") == 1.0
    assert m.citation_recall([G1, G1], [G1, G2]) == 0.5


# ---------- unsupported answers ----------


def test_unsupported_part1_gold_insufficient_but_answered() -> None:
    flags = m.unsupported_flags("insufficient_information", "covered", [G1], [], [])
    assert flags.part1 is True
    assert m.unsupported_flags("insufficient_information", "insufficient_information", [], [], []).part1 is False
    assert m.unsupported_flags("covered", "covered", [G1], [G1], []).part1 is None


def test_unsupported_part2_answered_without_gold_or_acceptable_finding() -> None:
    assert m.unsupported_flags("covered", "covered", [X1], [G1], []).part2 is True
    assert m.unsupported_flags("covered", "covered", [X1, A1], [G1], [A1]).part2 is False
    # An abstention is never a part-2 case.
    assert m.unsupported_flags("covered", "insufficient_information", [X1], [G1], []).part2 is None


def test_unsupported_none_when_no_verdict() -> None:
    flags = m.unsupported_flags("covered", None, [], [G1], [])
    assert (flags.part1, flags.part2) == (None, None)


def test_rate_skips_none_and_handles_empty_denominator() -> None:
    assert m.rate([True, False, None, True]) == pytest.approx(2 / 3)
    assert m.rate([None, None]) is None


# ---------- verdict accuracy and confusion ----------


def test_verdict_accuracy_and_confusion_matrix() -> None:
    pairs = [
        ("covered", "covered"),
        ("covered", "not_covered"),
        ("insufficient_information", "insufficient_information"),
        ("not_covered", None),
    ]
    assert m.verdict_accuracy(pairs) == pytest.approx(2 / 3)  # the case with no verdict is not scored
    matrix = m.confusion_matrix(pairs)
    assert matrix["covered"]["covered"] == 1
    assert matrix["covered"]["not_covered"] == 1
    assert matrix["insufficient_information"]["insufficient_information"] == 1
    assert matrix["not_covered"]["none"] == 1
    assert matrix["partly_covered"] == {"covered": 0, "not_covered": 0, "partly_covered": 0,
                                        "insufficient_information": 0, "none": 0}


def test_verdict_accuracy_none_without_verdicts() -> None:
    assert m.verdict_accuracy([("covered", None)]) is None


# ---------- latency ----------


def test_percentile_is_nearest_rank() -> None:
    values = [10.0, 40.0, 20.0, 30.0]
    assert m.percentile(values, 50) == 20.0  # ceil(0.5 * 4) = 2nd smallest
    assert m.percentile(values, 95) == 40.0
    assert m.percentile([7.0], 95) == 7.0
    assert m.percentile([], 50) is None


def test_stage_values_skip_facets_for_a0_and_verdict_when_absent() -> None:
    traces = [
        _trace(setup="a0", timings={"facets": 0.0, "embed": 5.0, "verdict": 100.0}),
        _trace(setup="a0", timings={"embed": 7.0}, verdict=None),
        _trace(setup="a", timings={"facets": 900.0, "embed": 6.0}),
    ]
    values = m.stage_values(traces)
    assert values["facets"] == [900.0]
    assert values["embed"] == [5.0, 7.0, 6.0]
    assert values["verdict"] == [100.0]


# ---------- tokens and cost ----------


def test_usage_totals_sum_tokens_and_price_cache_reads(tmp_path) -> None:  # noqa: ANN001
    settings = load_settings()
    # claude-opus-5-5 is priced at 4.00 input and 20.00 output per million tokens (config.yaml).
    calls = [
        CallMeta(model="claude-opus-5-5", input_tokens=1_000_000, output_tokens=100_000),
        CallMeta(model="claude-opus-5-5", input_tokens=0, output_tokens=0, cache_read_tokens=1_000_000),
        CallMeta(model="claude-opus-5-5", input_tokens=500_000, output_tokens=0, cached_locally=True),
    ]
    totals = m.usage_totals(calls, settings)
    assert totals["input_tokens"] == 1_500_000
    assert totals["output_tokens"] == 100_000
    assert totals["cache_read_tokens"] == 1_000_000
    # 4.00 + 2.00 (100k output at 20/M) + 0.40 (cache read at 10% of 4.00) = 6.40; the local hit is free.
    assert totals["cost_usd"] == pytest.approx(6.40)


# ---------- aggregate ----------


def test_compute_metrics_on_three_toy_cases() -> None:
    settings = load_settings()
    traces = [
        # Case 1: gold G1 at rank 2, verdict right, citation G1 only.
        _trace(gold=[G1], merged=[X1, G1, X2], verdict="covered", findings=[G1], category="copay",
               timings={"embed": 10.0, "total": 50.0, "verdict": 200.0}),
        # Case 2: gold insufficient; system answered "covered" citing a wrong clause (part 1 and part 2 both fire).
        _trace(gold=[], gold_verdict="insufficient_information", merged=[X1], verdict="covered", findings=[X1],
               category="unanswerable", timings={"embed": 20.0, "total": 60.0, "verdict": 400.0}),
        # Case 3: an error and a draft are excluded entirely.
        _trace(gold=[G2], merged=[], status="error"),
        _trace(gold=[G2], merged=[], gold_verdict=None, verdict=None, status="ok"),
    ]
    result = m.compute_metrics(traces, settings)
    assert result.n_cases == 2
    assert result.n_errors == 1
    assert result.n_with_gold == 1
    assert result.recall["recall@5"] == 1.0
    assert result.recall["recall@30"] == 1.0
    assert result.hit_at_5 == 1.0
    assert result.verdict_accuracy == pytest.approx(0.5)  # case 1 right, case 2 wrong
    assert result.confusion["covered"]["covered"] == 1
    assert result.confusion["insufficient_information"]["covered"] == 1
    # citation precision: case 1 = 1.0, case 2 = 0.0 (cited X1 is neither gold nor acceptable).
    assert result.citation_precision == pytest.approx(0.5)
    assert result.citation_recall == pytest.approx(1.0)  # only case 1 has gold; it cites G1
    assert result.unsupported_part1 == pytest.approx(1.0)  # the one insufficient-gold case answered
    assert result.unsupported_part2 == pytest.approx(0.5)  # case 2 answered without gold; case 1 did not
    assert result.unsupported_combined == pytest.approx(0.5)  # 1 of the 2 scored cases is flagged (case 2)
    assert result.latency_ms["verdict"]["p50"] == pytest.approx(200.0)
    assert result.latency_ms["total"]["n"] == 2.0
    assert result.per_category["copay"]["recall@5"] == 1.0
    assert result.per_category["unanswerable"]["n_with_gold"] == 0


def test_compute_metrics_retrieval_only_has_no_verdict_metrics() -> None:
    traces = [_trace(gold=[G1], merged=[G1], verdict=None)]
    result = m.compute_metrics(traces, load_settings())
    assert result.verdict_accuracy is None
    assert result.citation_precision is None
    assert result.unsupported_combined is None
    assert result.recall["recall@5"] == 1.0
