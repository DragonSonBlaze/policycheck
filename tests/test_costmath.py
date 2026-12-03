"""P2 cost math: hand-computed cases, the knee example (142857 and 114286), missing inputs and the waiting period.
Pure functions, no DB, no LLM."""

from __future__ import annotations

from policycheck.answer.costmath import WAITING_REASON, compute_cost, round_rupee
from policycheck.answer.verdict import Params
from policycheck.retrieve.facets import Facts


def facts(**kw) -> Facts:  # noqa: ANN003
    base = dict(
        age=62, sex="male", procedure_or_diagnosis="knee replacement", planned=None, months_since_policy_start=None,
        pre_existing_conditions=[], ped_declared=None, room_type="private", room_rent_per_day_inr=None,
        sum_insured_inr=None, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
    )
    base.update(kw)
    return Facts(**base)


def params(**kw) -> Params:  # noqa: ANN003
    base = dict(
        room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
        applicable_waiting_months=None, sublimit_inr=None, notes=[],
    )
    base.update(kw)
    return Params(**base)


KNEE_FACTS = facts(room_rent_per_day_inr=7000, sum_insured_inr=500000, total_bill_inr=200000)


def test_knee_example_is_142857_then_114286_with_copay() -> None:
    # SI 500000, cap 1% = 5000/day, actual 7000/day: ratio 5000/7000 = 0.714286; 200000 * ratio = 142857.
    # 20% co-pay on top: 142857 * 0.8 = 114285.6, rounded to 114286.
    notes = ["Room rent above the cap is subject to a proportionate deduction."]
    result = compute_cost(KNEE_FACTS, params(room_rent_cap_pct_of_si=1, copay_pct=20, notes=notes))
    assert result.payable_inr == 114286
    assert result.deduction_inr == 200000 - 142857
    values = {step.name: step.value for step in result.steps}
    assert values["room-rent allowance"] == 5000
    assert values["proportionate deduction"] == 142857
    assert values["co-pay"] == 114286
    assert values["payable"] == 114286
    assert result.missing == []


def test_knee_example_without_copay_is_142857() -> None:
    result = compute_cost(KNEE_FACTS, params(room_rent_cap_pct_of_si=1, notes=["proportionate deduction"]))
    assert result.payable_inr == 142857


def test_proportionate_wording_in_clause_text_counts_as_well_as_in_notes() -> None:
    text = "Room rent is limited to 1% of the sum insured. A proportionate deduction applies on a higher room."
    result = compute_cost(KNEE_FACTS, params(room_rent_cap_pct_of_si=1), [text])
    assert result.payable_inr == 142857


def test_room_rent_within_allowance_has_no_deduction() -> None:
    result = compute_cost(facts(room_rent_per_day_inr=4000, sum_insured_inr=500000, total_bill_inr=200000),
                          params(room_rent_cap_pct_of_si=1))
    assert result.payable_inr == 200000
    assert result.deduction_inr == 0


def test_excess_room_rent_without_proportionate_wording_is_missing_not_guessed() -> None:
    result = compute_cost(KNEE_FACTS, params(room_rent_cap_pct_of_si=1))
    assert result.payable_inr is None
    assert any("proportionate" in m for m in result.missing)


def test_the_smaller_of_two_room_rent_caps_is_used() -> None:
    # 1% of 500000 = 5000, the per-day cap is 4000: the allowance is 4000 and 7000 exceeds it.
    result = compute_cost(KNEE_FACTS, params(room_rent_cap_pct_of_si=1, room_rent_cap_inr_per_day=4000,
                                             notes=["proportionate"]))
    allowance = next(s for s in result.steps if s.name == "room-rent allowance")
    assert allowance.value == 4000
    assert result.payable_inr == round_rupee(200000 * 4000 / 7000)


def test_cap_percentage_without_sum_insured_is_missing() -> None:
    result = compute_cost(facts(room_rent_per_day_inr=7000, total_bill_inr=200000), params(room_rent_cap_pct_of_si=1))
    assert result.payable_inr is None
    assert any("sum_insured_inr" in m for m in result.missing)


def test_missing_bill_makes_payable_none() -> None:
    result = compute_cost(facts(sum_insured_inr=500000), params(copay_pct=20))
    assert result.payable_inr is None
    assert result.missing == ["total_bill_inr"]


def test_within_waiting_period_pays_zero_with_reason() -> None:
    result = compute_cost(facts(months_since_policy_start=18, total_bill_inr=200000),
                          params(applicable_waiting_months=24, copay_pct=20))
    assert result.payable_inr == 0
    assert result.reason == WAITING_REASON


def test_after_waiting_period_the_bill_is_paid_and_missing_months_are_listed() -> None:
    result = compute_cost(facts(months_since_policy_start=30, total_bill_inr=200000),
                          params(applicable_waiting_months=24))
    assert result.payable_inr == 200000
    missing = compute_cost(facts(total_bill_inr=200000), params(applicable_waiting_months=24))
    assert missing.payable_inr is None
    assert missing.missing == ["months_since_policy_start"]


def test_sublimit_caps_the_payable() -> None:
    result = compute_cost(facts(total_bill_inr=200000), params(sublimit_inr=150000))
    assert result.payable_inr == 150000


def test_copay_rounds_to_nearest_rupee_half_up() -> None:
    # 1001 * 0.9 = 900.9 -> 901
    assert compute_cost(facts(total_bill_inr=1001), params(copay_pct=10)).payable_inr == 901
    assert round_rupee(179.5) == 180
    assert round_rupee(2.4) == 2


def test_no_limits_pays_the_bill() -> None:
    assert compute_cost(facts(total_bill_inr=5000), params()).payable_inr == 5000


def test_a_limit_number_absent_from_the_clause_text_is_recorded_as_an_assumption() -> None:
    result = compute_cost(facts(total_bill_inr=5000), params(copay_pct=20), ["The co-pay is ten percent."])
    assert any("copay_pct" in a and "not found" in a for a in result.assumptions)
    matched = compute_cost(facts(total_bill_inr=5000), params(copay_pct=20), ["A co-pay of 20 percent applies."])
    assert not any("copay_pct" in a for a in matched.assumptions)
