"""S2: the typed repair round. Each gap type routes to the right graph lookup or search (fake graph and fake search),
budget caps hold, fact gaps are never repaired, and the stage runs at most one repair round (the rater is called exactly
twice when the first check is insufficient). The rater and the verdict call are mocked; no database, no model."""

from __future__ import annotations

from typing import Any

import pytest

import policycheck.answer.answer as answer_mod  # noqa: F401 - imported so the verdict wiring is loaded
import policycheck.answer.sufficiency as suff_mod
import policycheck.answer.verdict as verdict_mod
from policycheck.answer.abstain import ABSTAIN
from policycheck.answer.answer import answer_claim
from policycheck.answer.context import ClauseRow
from policycheck.answer.render import render_sufficiency
from policycheck.answer.sufficiency import (
    Missing,
    RaterMissing,
    RepairOutcome,
    SufficiencyOutput,
    run_sufficiency_stage,
    sufficiency_hook,
)
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.config import load_settings
from policycheck.ingest.link import Edge
from policycheck.index.graph import Graph
from policycheck.llm.client import CallMeta
from policycheck.retrieve.facets import Facet, Facts
from policycheck.retrieve.repair import Budget, candidate_terms, repair_gaps

POLICY = "p"


def row(cid: str, ctype: str = "benefit", heading: str | None = None, text: str = "text of the clause") -> ClauseRow:
    return ClauseRow(clause_id=cid, heading=heading or cid, text=text, page_start=3, page_end=3, clause_type=ctype)


def edge(src: str, dst: str, etype: str, evidence: str = "evidence sentence") -> Edge:
    return Edge(src=src, dst=dst, type=etype, evidence=evidence, method="rule")


def graph_of(*edges: Edge) -> Graph:
    graph = Graph(policy_id=POLICY)
    for item in edges:
        graph.add(item)
    return graph


class FakeSource:
    """A RepairSource with a fixed term index, clause table and token counts. Every call is recorded in calls."""

    def __init__(
        self,
        rows: list[ClauseRow],
        terms: dict[str, list[str]] | None = None,
        search_hits: list[str] | None = None,
        tokens: dict[str, int] | None = None,
    ) -> None:
        self.rows = {r.clause_id: r for r in rows}
        self.terms = terms or {}
        self.search_hits = search_hits or []
        self.tokens = tokens or {}
        self.calls: list[tuple] = []

    def term_clause_ids(self, terms):  # noqa: ANN001, ANN201
        self.calls.append(("term_index", tuple(terms)))
        found = [cid for term in terms for cid in self.terms.get(term, [])]
        return list(dict.fromkeys(found))

    def fetch(self, clause_ids):  # noqa: ANN001, ANN201
        return {cid: self.rows[cid] for cid in clause_ids if cid in self.rows}

    def token_count(self, clause_id):  # noqa: ANN001, ANN201
        return self.tokens.get(clause_id, 10)

    def search(self, query, clause_types, k):  # noqa: ANN001, ANN201
        self.calls.append(("search", query, None if clause_types is None else tuple(clause_types), k))
        pool = [cid for cid in self.search_hits if clause_types is None or self.rows[cid].clause_type in clause_types]
        return pool[:k]

    def rank(self, query, clause_ids):  # noqa: ANN001, ANN201
        self.calls.append(("rank", query, tuple(clause_ids)))
        return list(reversed(list(clause_ids)))


def routes(outcome: RepairOutcome) -> list[tuple[str, str, str]]:
    return [(r.type, r.clause_id, r.route) for r in outcome.records]


# ---------------------------------------------------------------------------
# candidate_terms and the routes
# ---------------------------------------------------------------------------


def test_candidate_terms_keep_hyphenated_words_and_drop_edge_stopwords() -> None:
    terms = candidate_terms("the definition of pre-existing disease", "")
    assert "pre-existing disease" in terms
    assert "pre-existing" in terms
    assert all(not t.startswith("the ") and not t.endswith(" of") for t in terms)


def test_definition_routes_through_the_term_index_first() -> None:
    context = [row("p:1", "benefit")]
    gap = Missing(type="definition", what="the definition of pre-existing disease is not in the context")
    source = FakeSource(
        [context[0], row("p:def", "definition", "Pre-existing disease")],
        terms={"pre-existing disease": ["p:def"]},
    )
    outcome = repair_gaps([gap], context, graph_of(), source, Budget(4, 1500))
    assert routes(outcome) == [("definition", "p:def", "term_index")]
    (added,) = outcome.rows
    assert added.via == "REPAIR:definition"
    assert added.evidence == gap.what


def test_definition_falls_back_to_uses_definition_neighbours_whose_term_is_named() -> None:
    context = [row("p:1", "benefit")]
    graph = graph_of(edge("p:1", "p:def", "USES_DEFINITION"), edge("p:1", "p:other", "USES_DEFINITION"))
    rows = [context[0], row("p:def", "definition", "Sum Insured"), row("p:other", "definition", "Hospital")]
    gap = Missing(type="definition", what="the sum insured definition is needed")
    outcome = repair_gaps([gap], context, graph, FakeSource(rows), Budget(4, 1500))
    assert routes(outcome) == [("definition", "p:def", "out-edge USES_DEFINITION")]


def test_exception_uses_hints_in_edges_and_a_restricted_search() -> None:
    excl = row("p:e", "exclusion", "Cosmetic surgery")
    override = row("p:o", "benefit", "Reconstructive exception")
    graph = graph_of(edge("p:o", "p:e", "OVERRIDES"))
    source = FakeSource([excl, override, row("p:s", "condition", "Accident")], search_hits=["p:s"])
    gap = Missing(type="exception", what="an override of cosmetic surgery", search_query="reconstructive surgery",
                  hint_clause_ids=["p:o"])
    outcome = repair_gaps([gap], [excl], graph, source, Budget(4, 1500))
    assert routes(outcome) == [("exception", "p:o", "hint"), ("exception", "p:s", "search")]
    assert ("search", "reconstructive surgery", ("exclusion", "benefit", "condition"), 3) in source.calls


def test_table_routes_through_limited_by_table_then_a_table_search() -> None:
    limit = row("p:l", "sublimit", "Room rent limit")
    table = row("p:t", "table_row", "Room rent table row")
    graph = graph_of(edge("p:l", "p:t", "LIMITED_BY_TABLE"))
    source = FakeSource([limit, table, row("p:x", "table_row", "Other row")], search_hits=["p:x"])
    gap = Missing(type="table", what="the room rent table", search_query="room rent per day table")
    outcome = repair_gaps([gap], [limit], graph, source, Budget(4, 1500))
    assert routes(outcome) == [("table", "p:t", "out-edge LIMITED_BY_TABLE"), ("table", "p:x", "search")]
    assert ("search", "room rent per day table", ("table_row", "list_item"), 3) in source.calls


def test_list_item_takes_part_of_in_edges_of_the_rule_and_ranks_only_when_there_are_many() -> None:
    rule = row("p:r", "waiting_period", "Specific waiting period")
    items = [row(f"p:i{n}", "list_item", f"Item {n}") for n in range(4)]
    graph = graph_of(*[edge(f"p:i{n}", "p:r", "PART_OF") for n in range(4)])
    source = FakeSource([rule, *items])
    gap = Missing(type="list_item", what="a joint replacement item", search_query="joint replacement surgery")
    outcome = repair_gaps([gap], [rule], graph, source, Budget(4, 1500))
    # Four items: ranked by the (reversing) fake reranker, the top three are kept.
    assert [r.clause_id for r in outcome.records] == ["p:i3", "p:i2", "p:i1"]
    assert any(call[0] == "rank" for call in source.calls)


def test_list_item_with_three_or_fewer_items_is_not_reranked() -> None:
    rule = row("p:r", "waiting_period", "Specific waiting period")
    items = [row("p:i0", "list_item"), row("p:i1", "list_item")]
    graph = graph_of(edge("p:i0", "p:r", "PART_OF"), edge("p:i1", "p:r", "PART_OF"))
    source = FakeSource([rule, *items])
    gap = Missing(type="list_item", what="an item", search_query="joint replacement surgery")
    outcome = repair_gaps([gap], [rule], graph, source, Budget(4, 1500))
    assert routes(outcome) == [("list_item", "p:i0", "in-edge PART_OF"), ("list_item", "p:i1", "in-edge PART_OF")]
    assert not any(call[0] == "rank" for call in source.calls)


def test_primary_uses_the_rule_hint_then_a_search_with_no_type_limit() -> None:
    item = row("p:i", "list_item", "Joint replacement surgeries")
    rule = row("p:r", "waiting_period", "Specific waiting period")
    source = FakeSource([item, rule], search_hits=["p:r"])
    gap = Missing(type="primary", what="the rule for the item", search_query="specific waiting period joint",
                  hint_clause_ids=["p:r"])
    outcome = repair_gaps([gap], [item], Graph(policy_id=POLICY), source, Budget(4, 1500))
    assert routes(outcome) == [("primary", "p:r", "hint")]
    assert ("search", "specific waiting period joint", None, 3) in source.calls


# ---------------------------------------------------------------------------
# Budget, skips and fact gaps
# ---------------------------------------------------------------------------


def test_clause_budget_caps_the_round() -> None:
    rows = [row("p:1"), *[row(f"p:h{n}", "benefit") for n in range(5)]]
    source = FakeSource(rows, search_hits=[f"p:h{n}" for n in range(5)])
    gap = Missing(type="primary", what="a rule", search_query="rule")
    outcome = repair_gaps([gap], [rows[0]], Graph(policy_id=POLICY), source, Budget(2, 1500))
    assert len(outcome.records) == 2


def test_token_budget_caps_the_round() -> None:
    rows = [row("p:1"), row("p:a"), row("p:b")]
    source = FakeSource(rows, search_hits=["p:a", "p:b"], tokens={"p:a": 600, "p:b": 600})
    gap = Missing(type="primary", what="a rule", search_query="rule")
    outcome = repair_gaps([gap], [rows[0]], Graph(policy_id=POLICY), source, Budget(4, 1000))
    assert [r.clause_id for r in outcome.records] == ["p:a"]
    assert outcome.tokens == 600


def test_context_clauses_unknown_clauses_and_fact_gaps_are_skipped() -> None:
    context = [row("p:1")]
    graph = graph_of(edge("p:1", "p:ghost", "PART_OF"))
    source = FakeSource(context)
    outcome = repair_gaps(
        [Missing(type="fact", what="whether the condition was declared"),
         Missing(type="primary", what="x", hint_clause_ids=["p:1", "p:ghost"])],
        context, graph, source, Budget(4, 1500),
    )
    assert outcome.records == []
    assert not any(call[0] == "search" for call in source.calls)


# ---------------------------------------------------------------------------
# The stage: one repair round, rater called exactly twice, gate after repair
# ---------------------------------------------------------------------------

FACETS = [Facet(facet_type="room_rent", query="room rent limit per day proportionate deduction")]
FACTS = Facts.model_validate({
    "age": 62, "sex": "male", "procedure_or_diagnosis": "knee replacement", "planned": None,
    "months_since_policy_start": 18, "pre_existing_conditions": [], "ped_declared": None, "room_type": "private",
    "room_rent_per_day_inr": 7000, "sum_insured_inr": 500000, "hospital_city": None, "network_hospital": None,
    "total_bill_inr": None, "other_facts": [],
})


class Rater:
    def __init__(self, outputs: list[SufficiencyOutput]) -> None:
        self.outputs = list(outputs)
        self.users: list[str] = []

    def __call__(self, role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN201
        self.users.append(user)
        out = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return out, CallMeta(model="claude-haiku-5-5", input_tokens=7, output_tokens=3)


def _settings(mode: str = "gate"):  # noqa: ANN202
    base = load_settings()
    return base.model_copy(update={"suff": base.suff.model_copy(update={"mode": mode})})


def test_one_repair_round_and_the_rater_is_called_exactly_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    context = [row("p:1", "benefit", "Room rent", text="Room rent is capped.")]
    source = FakeSource([*context, row("p:def", "definition", "Sum Insured", text="Sum insured means the cover.")],
                        terms={"sum insured": ["p:def"]})
    rater = Rater([
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="definition", what="the sum insured definition",
                                                             search_query="sum insured")]),
        SufficiencyOutput(sufficient=True, reason="repaired"),
    ])
    monkeypatch.setattr(suff_mod, "call_structured", rater)
    repairs: list[int] = []

    def repairer(gaps, rows):  # noqa: ANN001, ANN202
        repairs.append(len(gaps))
        return repair_gaps(gaps, rows, Graph(policy_id=POLICY), source, Budget(4, 1500))

    run = run_sufficiency_stage(
        scenario="knee claim", facts=FACTS, facets=FACETS, rows=context, primary_ids=["p:1"], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=_settings("gate"), mode="gate", repair=True, repairer=repairer,
    )
    assert len(rater.users) == 2
    assert repairs == [1]
    assert run.trace.sufficient is True and run.gate.fired is False
    assert [r.clause_id for r in run.trace.repairs] == ["p:def"]
    assert '<clause id="p:def" via="REPAIR:definition" evidence="the sum insured definition">' in rater.users[1]
    assert [r.clause_id for r in run.rows] == ["p:1", "p:def"]


def test_insufficient_after_repair_abstains_in_gate_mode_without_a_second_repair(monkeypatch: pytest.MonkeyPatch) -> None:
    context = [row("p:1")]
    rater = Rater([
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="table", what="the limit table", search_query="t")]),
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="table", what="still no table", search_query="t")]),
    ])
    monkeypatch.setattr(suff_mod, "call_structured", rater)
    calls: list[int] = []

    def repairer(gaps, rows):  # noqa: ANN001, ANN202
        calls.append(1)
        return RepairOutcome()

    run = run_sufficiency_stage(
        scenario="claim", facts=FACTS, facets=FACETS, rows=context, primary_ids=["p:1"], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=_settings("gate"), mode="gate", repair=True, repairer=repairer,
    )
    assert calls == [1] and len(rater.users) == 2
    assert run.gate.fired
    assert run.gate.reason == "Insufficient: missing table: still no table"
    assert [g.what for g in run.trace.gaps] == ["still no table"]


def test_sufficient_first_check_never_repairs(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = Rater([SufficiencyOutput(sufficient=True)])
    monkeypatch.setattr(suff_mod, "call_structured", rater)

    def repairer(gaps, rows):  # noqa: ANN001, ANN202
        raise AssertionError("no repair when the context is sufficient")

    run = run_sufficiency_stage(
        scenario="claim", facts=FACTS, facets=FACETS, rows=[row("p:1")], primary_ids=["p:1"], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=_settings("gate"), mode="gate", repair=True, repairer=repairer,
    )
    assert len(rater.users) == 1 and run.trace.round1 is None


def test_setup_d_gate_without_repair_calls_the_rater_once(monkeypatch: pytest.MonkeyPatch) -> None:
    rater = Rater([SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="primary", what="no rule", search_query="r")])])
    monkeypatch.setattr(suff_mod, "call_structured", rater)
    run = run_sufficiency_stage(
        scenario="claim", facts=FACTS, facets=FACETS, rows=[row("p:1")], primary_ids=["p:1"], facet_scores={},
        graph=Graph(policy_id=POLICY), settings=_settings("gate"), mode="gate", repair=False, repairer=None,
    )
    assert len(rater.users) == 1 and run.trace.repairs == [] and run.gate.fired


def test_a_precheck_gap_is_repaired_by_its_hint_without_the_rater_naming_it(monkeypatch: pytest.MonkeyPatch) -> None:
    excl = row("p:e", "exclusion", "Cosmetic surgery", text="Cosmetic surgery is excluded.")
    override = row("p:o", "benefit", "Reconstructive exception", text="Reconstructive surgery is covered.")
    graph = graph_of(edge("p:o", "p:e", "OVERRIDES"))
    source = FakeSource([excl, override])
    rater = Rater([SufficiencyOutput(sufficient=True), SufficiencyOutput(sufficient=True)])
    monkeypatch.setattr(suff_mod, "call_structured", rater)

    def repairer(gaps, rows):  # noqa: ANN001, ANN202
        return repair_gaps(gaps, rows, graph, source, Budget(4, 1500))

    run = run_sufficiency_stage(
        scenario="claim", facts=FACTS, facets=FACETS, rows=[excl], primary_ids=["p:e"], facet_scores={},
        graph=graph, settings=_settings("gate"), mode="gate", repair=True, repairer=repairer,
    )
    assert [r.clause_id for r in run.trace.repairs] == ["p:o"]
    assert run.trace.prechecks_after is not None and all(c.ok for c in run.trace.prechecks_after if c.evaluated)
    assert len(rater.users) == 2 and run.gate.fired is False


# ---------------------------------------------------------------------------
# Answer and render: the repaired clause is cited and shown with its route
# ---------------------------------------------------------------------------


def test_end_to_end_with_mocks_repair_feeds_the_verdict_and_the_citation(monkeypatch: pytest.MonkeyPatch) -> None:
    context = [row("p:1", "benefit", "Room rent", text="Room rent is capped at one percent.")]
    source = FakeSource([*context, row("p:def", "definition", "Sum Insured", text="Sum insured means the cover amount.")],
                        terms={"sum insured": ["p:def"]})
    rater = Rater([
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="definition", what="sum insured definition",
                                                             search_query="sum insured")]),
        SufficiencyOutput(sufficient=True),
    ])
    monkeypatch.setattr(suff_mod, "call_structured", rater)
    seen: dict[str, Any] = {}
    finding = Finding(facet_type="room_rent", clause_id="p:def", effect="covers", quote="Sum insured means the cover amount.",
                      explanation="the defined term")

    def fake_verdict(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        seen["user"] = user
        out = VerdictOutput(verdict="covered", summary="s", findings=[finding], params=Params(
            room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
            applicable_waiting_months=None, sublimit_inr=None, notes=[]), missing_facts=[])
        return out, CallMeta(model="claude-opus-5-5")

    monkeypatch.setattr(verdict_mod, "call_structured", fake_verdict)
    settings = _settings("gate")

    def repairer(gaps, rows):  # noqa: ANN001, ANN202
        return repair_gaps(gaps, rows, Graph(policy_id=POLICY), source, Budget(4, 1500))

    hook = sufficiency_hook(setup="s", scenario="claim", facts=FACTS, facets=FACETS, primary_ids=["p:1"],
                            facet_scores={}, graph=Graph(policy_id=POLICY), settings=settings, repairer=repairer)
    result = answer_claim("claim", FACTS, context, ["p:1"], None, [], [], settings, dependency_tags=True, sufficiency=hook)
    assert result.verdict == "covered"
    assert 'via="REPAIR:definition"' in seen["user"]
    assert "p:def" in result.context_clause_ids
    assert result.verified_clause_ids() == ["p:def"]
    text = render_sufficiency(result.sufficiency.trace, {"p:def": row("p:def", "definition", "Sum Insured")})
    assert "+ p:def" in text
    assert "via REPAIR:definition | route term_index" in text
    assert "gate4_sufficiency: passed" in text


def test_gate_abstention_after_repair_names_the_gap_and_never_calls_the_verdict(monkeypatch: pytest.MonkeyPatch) -> None:
    context = [row("p:1")]
    rater = Rater([SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="table", what="the limit table", search_query="t")])])
    monkeypatch.setattr(suff_mod, "call_structured", rater)
    called: list[int] = []
    monkeypatch.setattr(verdict_mod, "call_structured", lambda *a, **k: called.append(1))
    settings = _settings("gate")
    hook = sufficiency_hook(setup="d", scenario="claim", facts=FACTS, facets=FACETS, primary_ids=["p:1"],
                            facet_scores={}, graph=Graph(policy_id=POLICY), settings=settings)
    result = answer_claim("claim", FACTS, context, ["p:1"], None, [], [], settings, sufficiency=hook)
    assert called == []
    assert result.verdict == ABSTAIN
    assert "Insufficient: missing table: the limit table" in result.gates[-1].reason
