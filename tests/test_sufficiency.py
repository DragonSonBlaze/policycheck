"""S1: the sufficiency check (pre-checks, rater, decision, gate 4, answer_claim wiring, provenance). The rater and the
verdict call are mocked; the one live test is skipped by default (marker live)."""

from __future__ import annotations

from typing import Any

import pytest

import policycheck.answer.sufficiency as suff_mod
import policycheck.answer.verdict as verdict_mod
from policycheck.answer.abstain import ABSTAIN, GATE4, sufficiency_gate
from policycheck.answer.answer import answer_claim
from policycheck.answer.context import ClauseRow
from policycheck.answer.render import render_prechecks
from policycheck.answer.sufficiency import (
    Missing,
    RaterMissing,
    SufficiencyOutput,
    decide,
    exclusion_overrides,
    facet_coverage,
    list_item_rules,
    resolve_mode,
    run_sufficiency_stage,
    sufficiency_hook,
)
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.config import load_settings
from policycheck.index.graph import Graph
from policycheck.llm.client import CallMeta
from policycheck.llm.provenance import build_provenance
from policycheck.retrieve.facets import Facet, Facts
from policycheck.eval.runner import ALL_SETUPS

POLICY = "p"


def clause(cid: str, ctype: str = "benefit", heading: str | None = None, text: str = "clause text") -> ClauseRow:
    return ClauseRow(
        clause_id=cid, heading=heading or cid, text=text, page_start=1, page_end=1, clause_type=ctype
    )


def edge(src: str, dst: str, etype: str) -> Any:
    from policycheck.ingest.link import Edge

    return Edge(src=src, dst=dst, type=etype, evidence=f"{src} {etype} {dst}", method="rule")


def graph_with(*edges: Any) -> Graph:
    graph = Graph(policy_id=POLICY)
    for item in edges:
        graph.add(item)
    return graph


def facts() -> Facts:
    return Facts.model_validate({
        "age": 62, "sex": "male", "procedure_or_diagnosis": "knee replacement", "planned": None,
        "months_since_policy_start": 18, "pre_existing_conditions": [], "ped_declared": None,
        "room_type": "private", "room_rent_per_day_inr": 7000, "sum_insured_inr": 500000,
        "hospital_city": None, "network_hospital": None, "total_bill_inr": None, "other_facts": [],
    })


FACETS = [
    Facet(facet_type="specific_waiting", query="specific waiting period for joint replacement"),
    Facet(facet_type="room_rent", query="room rent limit per day proportionate deduction"),
]


def settings_with(**suff: Any):
    base = load_settings()
    return base.model_copy(update={"suff": base.suff.model_copy(update=suff)})


# ---------------------------------------------------------------------------
# Deterministic pre-checks (hand-built graphs)
# ---------------------------------------------------------------------------


def test_exclusion_without_its_override_is_flagged() -> None:
    excl = clause("p:wording:E1", "exclusion", "Cosmetic surgery")
    graph = graph_with(edge("p:wording:O1", "p:wording:E1", "OVERRIDES"))
    check = exclusion_overrides([excl], graph)
    assert not check.ok
    assert check.clause_ids == ["p:wording:E1"]
    (item,) = check.missing
    assert item.type == "exception"
    assert item.hint_clause_ids == ["p:wording:O1"]
    assert item.search_query == "Cosmetic surgery"


def test_exclusion_with_its_override_in_context_passes() -> None:
    excl = clause("p:wording:E1", "exclusion", "Cosmetic surgery")
    over = clause("p:wording:O1", "benefit", "Reconstructive exception")
    graph = graph_with(edge("p:wording:O1", "p:wording:E1", "OVERRIDES"))
    check = exclusion_overrides([excl, over], graph)
    assert check.ok and check.missing == []


def test_exclusion_without_any_override_edge_is_not_checked() -> None:
    check = exclusion_overrides([clause("p:wording:E2", "exclusion")], Graph(policy_id=POLICY))
    assert check.ok and check.clause_ids == []


def test_list_item_without_its_rule_is_flagged() -> None:
    item = clause("p:wording:L1", "list_item", "Joint replacement surgeries")
    rule = "p:wording:W1"
    graph = graph_with(edge("p:wording:L1", rule, "PART_OF"))
    check = list_item_rules([item], graph)
    assert not check.ok
    (missing,) = check.missing
    assert missing.type == "primary"
    assert missing.hint_clause_ids == [rule]


def test_list_item_with_its_rule_in_context_passes() -> None:
    item = clause("p:wording:L1", "list_item", "Joint replacement surgeries")
    rule = clause("p:wording:W1", "waiting_period", "Specific waiting period")
    graph = graph_with(edge("p:wording:L1", "p:wording:W1", "PART_OF"))
    assert list_item_rules([item, rule], graph).ok


def test_facet_coverage_flags_a_facet_with_no_strong_primary() -> None:
    scores = {FACETS[0].query: {"p:1": 0.9}, FACETS[1].query: {"p:1": 0.05}}
    check = facet_coverage(["p:1"], FACETS, scores, min_rerank=0.30)
    assert not check.ok
    assert [m.search_query for m in check.missing] == [FACETS[1].query]
    assert check.missing[0].type == "primary"


def test_facet_coverage_is_not_evaluated_without_facet_scores() -> None:
    check = facet_coverage(["p:1"], FACETS, {}, min_rerank=0.30)
    assert check.evaluated is False and check.ok


def test_decide_treats_a_failed_precheck_as_a_gap_even_when_the_rater_says_sufficient() -> None:
    graph = graph_with(edge("p:wording:O1", "p:wording:E1", "OVERRIDES"))
    checks = [exclusion_overrides([clause("p:wording:E1", "exclusion", "Cosmetic")], graph)]
    decision = decide(checks, SufficiencyOutput(sufficient=True))
    assert [g.type for g in decision.gaps] == ["exception"]


def test_fact_gaps_are_reported_but_are_not_clause_gaps() -> None:
    output = SufficiencyOutput(
        sufficient=False,
        missing=[RaterMissing(type="fact", what="whether the knee condition was declared before the policy")],
    )
    decision = decide([], output)
    assert decision.gaps == [] and [f.type for f in decision.facts] == ["fact"]


def test_insufficient_rater_with_no_named_item_gets_a_primary_gap() -> None:
    decision = decide([], SufficiencyOutput(sufficient=False, reason="no room rent clause"))
    (gap,) = decision.gaps
    assert gap.type == "primary" and gap.search_query == "no room rent clause"


def test_missing_what_is_capped_at_25_words() -> None:
    item = Missing(type="table", what=" ".join(["word"] * 40))
    assert len(item.what.split()) == 25


def test_precheck_render_names_each_flag() -> None:
    graph = graph_with(edge("p:wording:O1", "p:wording:E1", "OVERRIDES"))
    text = render_prechecks([exclusion_overrides([clause("p:wording:E1", "exclusion", "Cosmetic")], graph)])
    assert "exclusion_override: FLAG" in text
    assert "missing exception" in text and "hint p:wording:O1" in text


# ---------------------------------------------------------------------------
# Rater (mocked call_structured) and the stage
# ---------------------------------------------------------------------------


class RaterFake:
    """Scripted rater: returns the outputs in order (the last one repeats). Records every user message."""

    def __init__(self, outputs: list[SufficiencyOutput]) -> None:
        self.outputs = list(outputs)
        self.users: list[str] = []

    def __call__(self, role: str, system: str, user: str, schema: type, max_tokens: int = 0):  # noqa: ANN202
        assert role == "sufficiency"
        self.users.append(user)
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return out, CallMeta(model="claude-haiku-5-5", input_tokens=10, output_tokens=5)


def _stage(monkeypatch: pytest.MonkeyPatch, rater_fake: RaterFake, mode: str, rows: list[ClauseRow],
           graph: Graph | None = None, scores: dict | None = None, **suff: Any):
    monkeypatch.setattr(suff_mod, "call_structured", rater_fake)
    settings = settings_with(mode=mode, **suff)
    return run_sufficiency_stage(
        scenario="knee claim",
        facts=facts(),
        facets=FACETS,
        rows=rows,
        primary_ids=[r.clause_id for r in rows],
        facet_scores=scores or {},
        graph=graph or Graph(policy_id=POLICY),
        settings=settings,
        mode=mode,
    )


def test_rater_sufficient_path_passes_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = RaterFake([SufficiencyOutput(sufficient=True, reason="all rules present")])
    run = _stage(monkeypatch, rater, "gate", [clause("p:1")])
    assert len(rater.users) == 1
    assert run.trace.sufficient is True
    assert run.gate.fired is False and run.gate.evaluated is True
    assert run.trace.round0 is not None and run.trace.round0.reason == "all rules present"
    assert run.trace.round1 is None and run.trace.repairs == []


def test_rater_insufficient_path_names_typed_missing_items(monkeypatch: pytest.MonkeyPatch) -> None:
    missing = [
        RaterMissing(type="definition", what="the definition of room rent is not in the context", search_query="room rent"),
        RaterMissing(type="fact", what="whether the knee condition was declared"),
    ]
    rater = RaterFake([SufficiencyOutput(sufficient=False, missing=missing, reason="definition missing")])
    run = _stage(monkeypatch, rater, "gate", [clause("p:1")], repair=False)
    assert [g.type for g in run.trace.gaps] == ["definition"]
    assert [f.type for f in run.trace.facts_missing] == ["fact"]
    assert run.gate.fired is True
    assert run.gate.reason.startswith("Insufficient: missing definition: the definition of room rent")


def test_rater_prompt_carries_claim_facts_facets_and_context_with_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = RaterFake([SufficiencyOutput(sufficient=True)])
    _stage(monkeypatch, rater, "signal", [clause("p:1", text="Room rent is capped.")])
    user = rater.users[0]
    assert "knee claim" in user and "knee replacement" in user
    assert "[room_rent] room rent limit per day" in user
    assert '<clause id="p:1">' in user and "Room rent is capped." in user


def test_signal_mode_records_the_gap_but_never_changes_the_verdict_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = RaterFake([SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="primary", what="no rule")])])
    run = _stage(monkeypatch, rater, "signal", [clause("p:1")])
    assert run.gate.evaluated is True and run.gate.fired is False
    assert "signal only" in run.gate.reason
    assert run.trace.gaps and run.trace.gaps[0].type == "primary"


def test_gate_reason_format_for_several_gaps() -> None:
    gate = sufficiency_gate("gate", ["missing exception: an override is missing", "missing table: the limit table"])
    assert gate.fired
    assert gate.reason == "Insufficient: missing exception: an override is missing; missing table: the limit table"
    assert sufficiency_gate("gate", []).fired is False


def test_rater_disabled_runs_prechecks_only(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = RaterFake([SufficiencyOutput(sufficient=True)])
    graph = graph_with(edge("p:wording:O1", "p:wording:E1", "OVERRIDES"))
    rows = [clause("p:wording:E1", "exclusion", "Cosmetic")]
    run = _stage(monkeypatch, fake, "gate", rows, graph=graph, rater=False)
    assert fake.users == []  # no LLM call
    assert [g.type for g in run.trace.gaps] == ["exception"]


# ---------------------------------------------------------------------------
# answer_claim wiring: gate 4 before the verdict call, signal never changes the verdict
# ---------------------------------------------------------------------------


class VerdictFake:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, role: str, system: str, user: Any, schema: type, max_tokens: int = 0):  # noqa: ANN202
        self.calls += 1
        finding = Finding(facet_type="room_rent", clause_id="p:1", effect="limits", quote="Room rent is capped.",
                          explanation="the cap applies")
        out = VerdictOutput(verdict="covered", summary="covered by the rule", findings=[finding], params=Params(
            room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
            applicable_waiting_months=None, sublimit_inr=None, notes=[]), missing_facts=[])
        return out, CallMeta(model="claude-opus-5-5")


def _answer(monkeypatch: pytest.MonkeyPatch, rater: RaterFake, mode: str, verdict: VerdictFake | None = None):
    verdict = verdict or VerdictFake()
    monkeypatch.setattr(verdict_mod, "call_structured", verdict)
    settings = settings_with(mode=mode)
    rows = [clause("p:1", text="Room rent is capped.")]
    graph = Graph(policy_id=POLICY)
    hook = sufficiency_hook(
        setup="d", scenario="knee claim", facts=facts(), facets=FACETS, primary_ids=["p:1"],
        facet_scores={}, graph=graph, settings=settings,
    )
    monkeypatch.setattr(suff_mod, "call_structured", rater)
    result = answer_claim("knee claim", facts(), rows, ["p:1"], None, [], [], settings, sufficiency=hook)
    return result, verdict


def test_gate_mode_abstains_before_the_verdict_call(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = RaterFake([SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="table", what="limit table absent")])])
    result, verdict = _answer(monkeypatch, rater, "gate")
    assert verdict.calls == 0
    assert result.verdict == ABSTAIN and result.model_verdict is None
    assert result.gates[-1].name == GATE4 and result.gates[-1].fired
    assert "Abstained before the verdict call" in result.summary


def test_signal_mode_never_changes_the_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = RaterFake([SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="table", what="limit table absent")])])
    result, verdict = _answer(monkeypatch, rater, "signal")
    assert verdict.calls == 1
    assert result.verdict == "covered" and result.model_verdict == "covered"
    assert result.gates[-1].name == GATE4 and not result.gates[-1].fired


def test_fact_only_gaps_do_not_block_the_answer_and_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = RaterFake([SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="fact", what="PED declared or not")])])
    result, verdict = _answer(monkeypatch, rater, "gate")
    assert verdict.calls == 1
    assert result.verdict == "covered"
    assert "PED declared or not" in result.missing_facts


def test_answer_without_a_check_keeps_the_three_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(verdict_mod, "call_structured", VerdictFake())
    settings = settings_with(mode="off")
    result = answer_claim("knee claim", facts(), [clause("p:1")], ["p:1"], None, [], [], settings)
    assert [g.name for g in result.gates] == ["gate1_retrieval", "gate2_model", "gate3_citations"]
    assert result.sufficiency is None


# ---------------------------------------------------------------------------
# Off means off: no hook for any setup, and provenance unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("setup", [name for name in ALL_SETUPS if name != "s"])
def test_mode_off_builds_no_check_for_any_setup(setup: str) -> None:
    settings = settings_with(mode="off")
    hook = sufficiency_hook(
        setup=setup, scenario="x", facts=None, facets=[], primary_ids=[], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=settings,
    )
    assert hook is None


def test_setup_s_builds_a_check_even_when_the_mode_is_off() -> None:
    settings = settings_with(mode="off")
    hook = sufficiency_hook(
        setup="s", scenario="x", facts=None, facets=[], primary_ids=[], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=settings,
    )
    assert hook is not None


def test_setup_s_is_always_gate_with_repair() -> None:
    settings = settings_with(mode="off")
    assert resolve_mode("s", settings.suff) == "gate"
    assert resolve_mode("d", settings_with(mode="signal").suff) == "signal"
    assert resolve_mode("c", settings.suff) == "off"


def test_provenance_records_the_sufficiency_prompt_only_when_it_runs() -> None:
    off = build_provenance(settings_with(mode="off"))
    assert "sufficiency" not in off.prompt_versions and "sufficiency" not in off.model_ids
    on = build_provenance(settings_with(mode="signal"))
    assert "sufficiency" in on.prompt_versions and on.model_ids["sufficiency"] == "claude-haiku-5-5"
    assert "sufficiency" in build_provenance(settings_with(mode="off"), setup="s").prompt_versions


def test_the_rater_prompt_has_the_required_instructions() -> None:
    from policycheck.llm.prompt_files import load_prompt

    text = load_prompt("sufficiency").lower()
    assert "context clauses" in text and "this claim" in text
    assert "outside knowledge" in text
    assert '"fact"' in text
    assert "indian" in text and "search_query" in text
    for kind in ("primary", "definition", "exception", "table", "list_item"):
        assert f'"{kind}"' in text


# ---------------------------------------------------------------------------
# Live (never run by default): one call through the real rater
# ---------------------------------------------------------------------------


@pytest.mark.live
def test_sufficiency_rater_live_returns_a_typed_output() -> None:
    rows = [clause("p:1", text="Room rent is capped at 1% of sum insured per day.")]
    settings = settings_with(mode="signal")
    output, meta = suff_mod.rate_sufficiency("knee claim", facts(), FACETS, rows, settings.suff)
    assert isinstance(output, SufficiencyOutput)
    assert meta.model == "claude-haiku-5-5"


@pytest.mark.parametrize("setup", ["a0", "a", "b", "c", "tm", "lc", "agent"])
def test_mode_on_never_checks_the_non_expansion_setups(setup: str) -> None:
    """The check runs on d and s only: every other setup keeps its verdict when suff.mode is on."""
    hook = sufficiency_hook(
        setup=setup, scenario="x", facts=None, facets=[], primary_ids=[], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=settings_with(mode="gate"),
    )
    assert hook is None


def test_provenance_for_a_non_checked_setup_has_no_sufficiency_prompt_even_when_mode_is_on() -> None:
    prov = build_provenance(settings_with(mode="gate"), setup="c")
    assert "sufficiency" not in prov.prompt_versions
    assert "sufficiency" in build_provenance(settings_with(mode="gate"), setup="d").prompt_versions
