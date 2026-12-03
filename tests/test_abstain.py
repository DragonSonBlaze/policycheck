"""P2 abstention gates. gate1 must skip the verdict LLM call (the mock is asserted not called)."""

from __future__ import annotations

from typing import Any

import pytest

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.abstain import ABSTAIN, GATE1, GATE2, GATE3, citation_gate, model_gate, retrieval_gate
from policycheck.answer.answer import answer_claim
from policycheck.answer.context import ClauseRow
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.config import load_settings
from policycheck.llm.client import CallMeta
from policycheck.retrieve.facets import Facts

P = "pol:wording:P1"
TEXT = "Cataract surgery is excluded for the first 24 months of the policy."


def settings(tau: float = 0.30, reasoning: bool = True):  # noqa: ANN201
    cfg = load_settings()
    return cfg.model_copy(update={"answer": cfg.answer.model_copy(update={"tau": tau, "reasoning": reasoning})})


def rows() -> list[ClauseRow]:
    return [ClauseRow(clause_id=P, heading="Cataract", text=TEXT, page_start=1, page_end=1, clause_type="rule")]


def facts() -> Facts:
    return Facts(age=40, sex=None, procedure_or_diagnosis="cataract", planned=None, months_since_policy_start=5,
                 pre_existing_conditions=[], ped_declared=None, room_type=None, room_rent_per_day_inr=None,
                 sum_insured_inr=None, hospital_city=None, network_hospital=None, total_bill_inr=10000, other_facts=[])


def output(verdict: str, quote: str) -> VerdictOutput:
    return VerdictOutput(
        verdict=verdict,
        summary="s",
        findings=[Finding(facet_type="exclusion", clause_id=P, effect="excludes", quote=quote, explanation="e")],
        params=Params(room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
                      applicable_waiting_months=None, sublimit_inr=None, notes=[]),
        missing_facts=[],
    )


def install_model(monkeypatch: pytest.MonkeyPatch, answer: VerdictOutput) -> list[Any]:
    calls: list[Any] = []

    def fake(role: str, system: str, user: str, schema: type, max_tokens: int = 0):  # noqa: ANN202
        calls.append((role, schema))
        return schema(**answer.model_dump(exclude={"reasoning"})), CallMeta(model="claude-opus-5-5", input_tokens=5)

    monkeypatch.setattr(verdict_mod, "call_structured", fake)
    return calls


def test_gate1_fires_below_tau_and_the_verdict_call_is_never_made(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_model(monkeypatch, output("covered", "Cataract surgery is excluded"))
    result = answer_claim("claim", facts(), rows(), [P], {P: 0.12}, [], ["exclusion"], settings(tau=0.30))
    assert calls == []
    assert result.verdict == ABSTAIN
    assert result.model_verdict is None
    assert result.meta is None
    assert result.cost is None
    assert result.gates[0].name == GATE1 and result.gates[0].fired
    assert "0.120" in result.gates[0].reason
    assert result.confidence.level == "Low"


def test_gate1_passes_above_tau_and_the_call_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_model(monkeypatch, output("not_covered", "Cataract surgery is excluded for the first 24 months"))
    result = answer_claim("claim", facts(), rows(), [P], {P: 0.80}, [], ["exclusion"], settings(tau=0.30))
    assert [role for role, _ in calls] == ["verdict"]
    assert result.verdict == "not_covered"
    assert not result.gates[0].fired and result.gates[0].evaluated


def test_gate1_is_not_evaluated_without_reranker_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = install_model(monkeypatch, output("not_covered", "Cataract surgery is excluded for the first 24 months"))
    result = answer_claim("claim", facts(), rows(), [P], None, [], ["exclusion"], settings())
    assert len(calls) == 1
    assert result.gates[0].evaluated is False


def test_gate2_model_insufficient_information_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    install_model(monkeypatch, output(ABSTAIN, "Cataract surgery is excluded"))
    result = answer_claim("claim", facts(), rows(), [P], None, [], [], settings())
    assert result.verdict == ABSTAIN and result.model_verdict == ABSTAIN
    assert result.gates[1].name == GATE2 and result.gates[1].fired
    assert result.gates[2].evaluated is False


def test_gate3_all_quotes_failing_turns_the_verdict_into_insufficient(monkeypatch: pytest.MonkeyPatch) -> None:
    install_model(monkeypatch, output("not_covered", "the policy pays for knee replacement after one year"))
    result = answer_claim("claim", facts(), rows(), [P], None, [], [], settings())
    assert result.model_verdict == "not_covered"
    assert result.verdict == ABSTAIN
    assert result.gates[2].name == GATE3 and result.gates[2].fired
    assert result.findings == []
    assert [c.status for c in result.checked] == ["failed"]
    assert result.cost is None


def test_gate_helpers_on_their_own() -> None:
    assert retrieval_gate({"a": 0.29}, 0.30).fired
    assert not retrieval_gate({"a": 0.29, "b": 0.31}, 0.30).fired
    assert retrieval_gate(None, 0.30).evaluated is False
    assert retrieval_gate({}, 0.30).evaluated is False
    assert model_gate(ABSTAIN).fired and not model_gate("covered").fired
    assert citation_gate("covered", 0, 2).fired
    assert not citation_gate("covered", 1, 2).fired
    assert citation_gate(ABSTAIN, 0, 0).evaluated is False


def test_the_reasoning_flag_selects_the_schema_sent_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    from policycheck.answer.verdict import VerdictOutputNoReasoning

    calls = install_model(monkeypatch, output("not_covered", "Cataract surgery is excluded"))
    answer_claim("claim", facts(), rows(), [P], None, [], [], settings(reasoning=False))
    assert calls[-1][1] is VerdictOutputNoReasoning
    answer_claim("claim", facts(), rows(), [P], None, [], [], settings(reasoning=True))
    assert calls[-1][1] is VerdictOutput
