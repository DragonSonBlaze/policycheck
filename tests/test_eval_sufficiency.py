"""S3: sufficiency metrics, the selective accuracy curve, the report section, the table columns and the rater agreement,
all on toy traces (no database, no model, no LLM call)."""

from __future__ import annotations

import pytest

from policycheck.answer.abstain import GateResult
from policycheck.answer.sufficiency import Missing, PreCheck, RaterMissing, RepairRecord, SufficiencyOutput, SufficiencyTrace
from policycheck.config import load_settings
from policycheck.eval.agreement import RATER, agreement_rows, rater_items, rater_sample_items
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.report import sufficiency_section
from policycheck.eval.selective import outcome, selective_points
from policycheck.eval.suffmetrics import initial_gap, sufficiency_summary
from policycheck.eval.table import _sufficiency_cells
from policycheck.eval.trace import CaseTrace, GoldLabel, LlmCall
from policycheck.llm.client import CallMeta

SETTINGS = load_settings()


def gate(fired: bool, reason: str = "x") -> GateResult:
    return GateResult(name="gate4_sufficiency", evaluated=True, fired=fired, reason=reason)


def toy(
    case_id: str,
    *,
    gold_verdict: str | None = "covered",
    gold: list[str] | None = None,
    dependencies: list[str] | None = None,
    context: list[str] | None = None,
    primary: list[str] | None = None,
    scores: dict[str, float] | None = None,
    model_verdict: str | None = "covered",
    system_verdict: str | None = "covered",
    suff: SufficiencyTrace | None = None,
    gap_ready: bool = False,
    neighbours: list[str] | None = None,
    sufficiency_calls: int = 0,
) -> CaseTrace:
    return CaseTrace(
        run_id="toy", setup="s", split="dev", case_id=case_id, policy_id="p", category="copay", scenario="claim",
        gold=GoldLabel(gold_verdict=gold_verdict, gold_clause_ids=gold or [], acceptable_clause_ids=[],
                       gold_payable_inr=None, gold_dependency_ids=dependencies or []),
        status="ok", context_clause_ids=context or [], primary_clause_ids=primary or [],
        rerank_scores=scores or {}, model_verdict=model_verdict, system_verdict=system_verdict,
        sufficiency=suff, gap_ready=gap_ready, gap_neighbour_ids=neighbours or [],
        merged_clause_ids=primary or [],
        llm_calls=[LlmCall(role="sufficiency", meta=CallMeta(model="claude-haiku-5-5", input_tokens=1000,
                                                             output_tokens=100))] * sufficiency_calls,
    )


def suff(*, sufficient: bool, gaps: list[Missing] | None = None, repairs: list[RepairRecord] | None = None,
         attempted: bool = False, prechecks: list[PreCheck] | None = None, round0: SufficiencyOutput | None = None,
         fired: bool = False, tokens: int = 0) -> SufficiencyTrace:
    return SufficiencyTrace(
        mode="gate", repair=attempted, prechecks=prechecks or [], round0=round0,
        repairs=repairs or [], repair_tokens=tokens, prechecks_after=[] if attempted else None,
        gaps=gaps or [], sufficient=sufficient, gate=gate(fired), latency_ms=100.0,
    )


def repair(clause_id: str, rtype: str = "definition", tokens: int = 50) -> RepairRecord:
    return RepairRecord(type=rtype, clause_id=clause_id, route="term_index", via=f"REPAIR:{rtype}", tokens=tokens)


def _toy_run() -> list[CaseTrace]:
    # A: repaired clause r1 is gold; repair succeeded; r1 was a graph-recoverable neighbour of the primary.
    a = toy("A", gold=["r1"], context=["p1", "r1"], primary=["p1"], neighbours=["r1"], gap_ready=True,
            suff=suff(sufficient=True, repairs=[repair("r1")], attempted=True, tokens=50,
                      prechecks=[PreCheck(name="exclusion_override", ok=False, detail="x")]),
            sufficiency_calls=2)
    # B: repaired clause x is not gold; repair failed (still a gap); the gate fired on the gap.
    b = toy("B", gold=["g2"], context=["p2", "x"], primary=["p2"], gap_ready=True, neighbours=[],
            model_verdict=None, system_verdict="insufficient_information", gold_verdict="covered",
            suff=suff(sufficient=False, gaps=[Missing(type="table", what="limit table")], repairs=[repair("x", "table")],
                      attempted=True, fired=True, tokens=80),
            sufficiency_calls=2)
    # C: sufficient on the first check, no repair, verdict wrong (gold not_covered).
    c = toy("C", gold=["p3"], context=["p3"], primary=["p3"], scores={"p3": 0.45}, gold_verdict="not_covered",
            system_verdict="covered", suff=suff(sufficient=True), sufficiency_calls=1)
    # D: gate fired on a case whose gold is covered (a false abstention); no repair.
    d = toy("D", gold=["p4"], context=["p4"], primary=["p4"], scores={"p4": 0.9}, gold_verdict="covered",
            model_verdict=None, system_verdict="insufficient_information",
            suff=suff(sufficient=False, gaps=[Missing(type="primary", what="no rule")], fired=True), sufficiency_calls=1)
    # E: gate fired on a case whose gold is insufficient (a correct abstention).
    e = toy("E", gold=[], gold_verdict="insufficient_information", context=["p5"], primary=["p5"],
            model_verdict=None, system_verdict="insufficient_information",
            suff=suff(sufficient=False, gaps=[Missing(type="exception", what="override")], fired=True), sufficiency_calls=1)
    return [a, b, c, d, e]


def test_repair_success_and_precision_on_toy_traces() -> None:
    summary = sufficiency_summary(_toy_run(), SETTINGS)
    assert summary is not None
    assert summary.n_cases == 5
    assert summary.n_repair_attempted == 2 and summary.n_repair_success == 1
    assert summary.repair_success_rate == pytest.approx(0.5)
    assert summary.n_repairs == 2 and summary.n_repairs_correct == 1
    assert summary.repair_precision == pytest.approx(0.5)
    assert summary.repair_types == {"definition": 1, "table": 1}
    assert summary.repair_tokens_mean == pytest.approx((50 + 80) / 2)


def test_initial_gap_counts_failed_prechecks_and_insufficient_round0_only() -> None:
    failed = suff(sufficient=True, prechecks=[PreCheck(name="x", ok=False, detail="d")])
    rater_gap = suff(sufficient=True, round0=SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="table", what="t")]))
    facts_only = suff(sufficient=True, round0=SufficiencyOutput(sufficient=False,
                                                              missing=[RaterMissing(type="fact", what="ped")]))
    assert initial_gap(failed) and initial_gap(rater_gap)
    assert not initial_gap(facts_only)


def test_context_recall_before_and_after_repair() -> None:
    summary = sufficiency_summary(_toy_run(), SETTINGS)
    assert summary is not None
    assert summary.n_recall_cases == 4  # A, B, C, D have gold clause ids; E has none
    # before repair: A has no gold clause (r1 added), B none (x added), C yes, D yes -> (0 + 0 + 1 + 1) / 4
    assert summary.context_recall_before == pytest.approx(0.5)
    # after repair: A yes (r1), B no, C yes, D yes -> 3/4
    assert summary.context_recall_after == pytest.approx(0.75)


def test_gap_link_counts_recoverable_misses_that_repair_recovered() -> None:
    summary = sufficiency_summary(_toy_run(), SETTINGS)
    assert summary is not None
    assert summary.n_recoverable_before == 1 and summary.n_recovered == 1
    assert summary.recovered_recoverable_share == pytest.approx(1.0)


def test_gate_fire_rate_and_false_abstention_rate() -> None:
    summary = sufficiency_summary(_toy_run(), SETTINGS)
    assert summary is not None
    assert summary.n_gate_fired == 3  # B, D, E
    assert summary.gate_fire_rate == pytest.approx(3 / 5)
    # answerable (gold not insufficient_information): A, B, C, D = 4; the gate wrongly fired on D only
    assert summary.n_gate_denominator == 4
    assert summary.gate_false_abstention_rate == pytest.approx(2 / 4)  # B (gold covered) and D


def test_no_sufficiency_record_gives_no_section() -> None:
    plain = [toy("Z")]
    assert sufficiency_summary(plain, SETTINGS) is None
    metrics = compute_metrics(plain, SETTINGS)
    assert metrics.sufficiency is None
    assert "No sufficiency check ran" in sufficiency_section(metrics)
    assert _sufficiency_cells(metrics) == ["n/a", "n/a", "n/a", "n/a"]


# ---------------------------------------------------------------------------
# Selective accuracy curve
# ---------------------------------------------------------------------------


def _curve_traces() -> list[CaseTrace]:
    t1 = toy("T1", gold_verdict="covered", primary=["p1"], scores={"p1": 0.9}, model_verdict="covered",
             system_verdict="covered", suff=suff(sufficient=True))
    t2 = toy("T2", gold_verdict="covered", primary=["p2"], scores={"p2": 0.25}, model_verdict=None,
             system_verdict="insufficient_information", suff=None)
    t3 = toy("T3", gold_verdict="not_covered", primary=["p3"], scores={"p3": 0.45}, model_verdict="covered",
             system_verdict="covered",
             suff=suff(sufficient=False, gaps=[Missing(type="table", what="limit")], fired=False))
    return [t1, t2, t3]


def _point(points, tau: float, suff_on: bool):  # noqa: ANN001, ANN202
    return next(p for p in points if p.tau == pytest.approx(tau) and p.suff is suff_on)


def test_selective_curve_matches_hand_counts() -> None:
    points = selective_points(_curve_traces())
    assert len(points) == 8  # 4 taus x suff off/on
    # tau 0.2, suff off: T1 answered (right), T2 unknown (never reached the verdict), T3 answered (wrong)
    p = _point(points, 0.2, False)
    assert (p.n_answered, p.n_abstained, p.n_unknown) == (2, 0, 1)
    assert p.coverage == pytest.approx(1.0) and p.accuracy == pytest.approx(0.5)
    # tau 0.5, suff off: T3 scores 0.45 < 0.5 so gate 1 abstains; T2 abstains; T1 answered (right)
    p = _point(points, 0.5, False)
    assert (p.n_answered, p.n_abstained, p.n_unknown) == (1, 2, 0)
    assert p.coverage == pytest.approx(1 / 3) and p.accuracy == pytest.approx(1.0)
    # tau 0.3, suff on: T2 scores 0.25 (gate 1), T3 has a clause gap (gate 4); only T1 is answered, of 3 known cases
    p = _point(points, 0.3, True)
    assert (p.n_answered, p.n_abstained) == (1, 2)
    assert p.coverage == pytest.approx(1 / 3) and p.accuracy == pytest.approx(1.0)


def test_outcome_is_unknown_when_no_verdict_was_called_and_gate_one_passes() -> None:
    trace = toy("U", primary=["p"], scores={"p": 0.8}, model_verdict=None, system_verdict="insufficient_information")
    assert outcome(trace, 0.3, False) == "unknown"


def test_selective_curve_is_empty_without_reranker_scores() -> None:
    plain = [toy("N", primary=["p"], scores={})]
    assert selective_points(plain) == []


def test_compute_metrics_carries_the_section_and_the_curve() -> None:
    metrics = compute_metrics(_toy_run() + _curve_traces(), SETTINGS)
    assert metrics.sufficiency is not None and metrics.sufficiency.n_cases == 7  # T2 has no check
    assert len(metrics.selective) == 8
    text = sufficiency_section(metrics)
    assert "| repair attempted / successful |" in text
    assert "| tau | suff | coverage | accuracy |" in text
    cells = _sufficiency_cells(metrics)
    assert len(cells) == 4 and all(cell.endswith("%") or cell == "n/a" for cell in cells)


# ---------------------------------------------------------------------------
# Rater agreement with human labels (reuses the agreement table)
# ---------------------------------------------------------------------------


def test_rater_items_and_agreement_use_the_human_labels() -> None:
    traces = _toy_run()
    items = rater_items(traces)
    assert len(items) == 5
    assert {i["judge_type"] for i in items} == {RATER}
    labels = {i["item_id"]: i["judge_label"] for i in items}
    assert labels["A#rater"] == "sufficient" and labels["B#rater"] == "insufficient"
    # Two human labels: one agreement, one disagreement.
    filled = [dict(items[0], human="sufficient"), dict(items[1], human="sufficient")]
    stats = agreement_rows(filled)[RATER]
    assert stats["n_sampled"] == 2 and stats["n_labelled"] == 2
    assert stats["agreement"] == pytest.approx(0.5)


def test_rater_sample_is_seeded() -> None:
    items = rater_items(_toy_run())
    assert rater_sample_items(items, 3, seed=7) == rater_sample_items(items, 3, seed=7)
    assert len(rater_sample_items(items, 99, seed=1)) == len(items)
    with pytest.raises(ValueError):
        rater_sample_items(items, 0, seed=1)


def test_rater_items_skip_traces_without_a_check_and_errors() -> None:
    traces = [toy("Q"), toy("R", suff=suff(sufficient=True))]
    traces[1] = traces[1].model_copy(update={"status": "error"})
    assert rater_items(traces) == []
