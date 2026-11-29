"""S9 tests: prompt shape, post-check drops hallucinated clause ids, verdict schema, prompt rules."""

from __future__ import annotations

from typing import Any

import pytest

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.context import ClauseRow
from policycheck.answer.verdict import (
    Finding,
    Params,
    VerdictOutput,
    build_verdict_user_prompt,
    drop_unsupported_findings,
    run_verdict,
)
from policycheck.config import load_settings
from policycheck.llm.client import CallMeta
from policycheck.llm.prompt_files import load_prompt
from policycheck.retrieve.facets import Facts

SCENARIO = "Knee replacement at 62, 18 months after policy start, private room at 7000 per day."


def _clause(i: int) -> ClauseRow:
    return ClauseRow(
        clause_id=f"hdfc-optima-secure:wording:B.{i}",
        heading=f"Heading {i}",
        text=f"Clause body number {i}. Room rent is limited as stated.",
        page_start=10 + i,
        page_end=10 + i,
        clause_type="benefit",
    )


def _facts() -> Facts:
    return Facts(
        age=62,
        sex=None,
        procedure_or_diagnosis="knee replacement",
        planned=None,
        months_since_policy_start=18,
        pre_existing_conditions=[],
        ped_declared=None,
        room_type="private",
        room_rent_per_day_inr=7000,
        sum_insured_inr=500000,
        hospital_city=None,
        network_hospital=None,
        total_bill_inr=None,
        other_facts=[],
    )


def _output(findings: list[Finding]) -> VerdictOutput:
    return VerdictOutput(
        verdict="partly_covered",
        summary="Payable but limited by the room rent cap.",
        findings=findings,
        params=Params(
            room_rent_cap_pct_of_si=1.0,
            room_rent_cap_inr_per_day=None,
            copay_pct=None,
            applicable_waiting_months=24,
            sublimit_inr=None,
            notes=[],
        ),
        missing_facts=[],
    )


def _finding(clause_id: str) -> Finding:
    return Finding(
        facet_type="room_rent",
        clause_id=clause_id,
        effect="limits",
        quote="Room rent is limited as stated.",
        explanation="The room rent cap applies.",
    )


def _meta() -> CallMeta:
    return CallMeta(model="claude-opus-5-5", input_tokens=100, output_tokens=50)


def test_hallucinated_clause_id_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    clauses = [_clause(1), _clause(2)]
    real = clauses[0].clause_id
    raw = _output([_finding(real), _finding("hdfc-optima-secure:wording:Z.9"), _finding(clauses[1].clause_id)])
    monkeypatch.setattr(verdict_mod, "call_structured", lambda *a, **k: (raw, _meta()))

    run = run_verdict(SCENARIO, _facts(), clauses)

    kept_ids = [f.clause_id for f in run.output.findings]
    assert kept_ids == [real, clauses[1].clause_id]
    assert [f.clause_id for f in run.dropped_findings] == ["hdfc-optima-secure:wording:Z.9"]
    assert run.context_clause_ids == [c.clause_id for c in clauses]
    assert run.output.verdict == "partly_covered"


def test_drop_helper_keeps_order_and_counts() -> None:
    out = _output([_finding("a"), _finding("x"), _finding("b"), _finding("y")])
    filtered, dropped = drop_unsupported_findings(out, {"a", "b"})
    assert [f.clause_id for f in filtered.findings] == ["a", "b"]
    assert [f.clause_id for f in dropped] == ["x", "y"]


def test_prompt_contains_exactly_final_k_clause_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    final_k = load_settings().retrieval.final_k
    clauses = [_clause(i) for i in range(final_k)]
    captured: dict[str, Any] = {}

    def fake_call(role: str, system: str, user: str, schema: type, max_tokens: int = 4000) -> tuple[Any, CallMeta]:
        captured.update(role=role, system=system, user=user)
        return _output([]), _meta()

    monkeypatch.setattr(verdict_mod, "call_structured", fake_call)
    run_verdict(SCENARIO, _facts(), clauses)

    assert captured["role"] == "verdict"
    assert captured["user"].count("<clause id=") == final_k
    assert captured["user"].count("</clause>") == final_k
    for c in clauses:
        assert f'<clause id="{c.clause_id}">\n{c.text}\n</clause>' in captured["user"]
    assert "Heading 1" not in captured["user"]  # headings are not part of the context
    assert captured["system"] == load_prompt("verdict")


def test_prompt_builder_without_facts_says_so() -> None:
    prompt = build_verdict_user_prompt(SCENARIO, None, [_clause(1)])
    assert "not available (setup a0)" in prompt
    assert prompt.count("<clause id=") == 1


def test_verdict_prompt_keeps_the_required_rules() -> None:
    text = load_prompt("verdict")
    for rule in (
        "using ONLY the clauses provided",
        "must cite a clause_id from the provided clauses and quote its exact words",
        "answer insufficient_information and list missing_facts",
        "never use outside knowledge of insurance",
        "Do not do arithmetic",
        "partly_covered = the claim is payable but limited",
    ):
        assert rule in text


def test_facets_prompt_keeps_the_required_rules() -> None:
    text = load_prompt("facets")
    for rule in (
        "Extract only facts the user stated",
        "never guess numbers",
        "5 lakh = 500000",
        "Write 2-6 facets",
        "policy wording",
        "Always include a facet for any waiting period",
        "room_rent facet when a room type or rent is given",
    ):
        assert rule in text
