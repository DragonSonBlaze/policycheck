"""P2: answer_claim computes the cost math from the verdict's params and the facts, with the mocked verdict call."""

from __future__ import annotations

import pytest

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.answer import answer_claim
from policycheck.answer.context import ClauseRow
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.config import load_settings
from policycheck.llm.client import CallMeta
from policycheck.retrieve.facets import Facts

P = "pol:wording:A.41"
TEXT = "Room rent is limited to 1% of the sum insured per day. A proportionate deduction applies on a higher room."


def test_the_knee_example_flows_from_the_verdict_params_to_the_payable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        out = VerdictOutput(
            verdict="partly_covered",
            summary="Payable after the room-rent deduction and the co-pay.",
            findings=[Finding(facet_type="room_rent", clause_id=P, effect="limits",
                              quote="Room rent is limited to 1% of the sum insured per day", explanation="cap")],
            params=Params(room_rent_cap_pct_of_si=1, room_rent_cap_inr_per_day=None, copay_pct=20,
                          applicable_waiting_months=None, sublimit_inr=None, notes=[]),
            missing_facts=[],
        )
        return out, CallMeta(model="claude-opus-5-5", input_tokens=1)

    monkeypatch.setattr(verdict_mod, "call_structured", fake)
    facts = Facts(age=62, sex="male", procedure_or_diagnosis="knee", planned=None, months_since_policy_start=None,
                  pre_existing_conditions=[], ped_declared=None, room_type="private", room_rent_per_day_inr=7000,
                  sum_insured_inr=500000, hospital_city=None, network_hospital=None, total_bill_inr=200000,
                  other_facts=[])
    rows = [ClauseRow(clause_id=P, heading="Room rent", text=TEXT, page_start=1, page_end=1, clause_type="rule")]
    result = answer_claim("claim", facts, rows, [P], None, [], ["room_rent"], load_settings())
    assert result.cost is not None
    assert result.cost.payable_inr == 114286
    assert result.cost.deduction_inr == 57143
    assert result.verdict == "partly_covered"
