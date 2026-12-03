"""S2: `eval --setup s` end to end with the facets, the rater and the verdict mocked. Retrieval runs on the real clause
table and term index (docker-compose Postgres); the reranker is a fake that ties every score; the graph is in memory.
The repair goes through the real term_index lookup. Also the regression: setup d with suff.mode off runs no check.
No network, no model, no live LLM call."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pgvector.psycopg import register_vector

import policycheck.answer.sufficiency as suff_mod
from policycheck.answer import verdict as verdict_mod
from policycheck.answer.sufficiency import RaterMissing, SufficiencyOutput
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.config import DEFAULT_DATABASE_URL, load_settings
from policycheck.eval import runner as runner_mod
from policycheck.index.db import connect
from policycheck.index.graph import Graph
from policycheck.llm.client import CallMeta
from policycheck.retrieve import facets as facets_mod
from policycheck.retrieve import pipeline as pipeline_mod
from policycheck.retrieve import repair as repair_mod
from policycheck.retrieve.facets import Facet, Facts, FacetOutput

POLICY = "hdfc-optima-secure"
NOW = datetime(2026, 12, 3, 9, 0)


@pytest.fixture(autouse=True)
def no_live_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse() -> None:
        raise AssertionError("a live LLM client was constructed in an eval test")

    monkeypatch.setattr("policycheck.llm.client._new_client", refuse)


@pytest.fixture
def db() -> psycopg.Connection:
    try:
        conn = connect(DEFAULT_DATABASE_URL)
    except psycopg.OperationalError as exc:  # pragma: no cover - depends on the local container
        pytest.skip(f"Postgres not reachable: {exc}")
    register_vector(conn)
    yield conn
    conn.close()


def _facts() -> Facts:
    return Facts(
        age=62, sex="male", procedure_or_diagnosis="knee replacement", planned=None, months_since_policy_start=18,
        pre_existing_conditions=[], ped_declared=None, room_type="private", room_rent_per_day_inr=7000,
        sum_insured_inr=500000, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
    )


def _cases(tmp_path: Path, scenario: str, primary: str) -> Path:
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps({
            "case_id": "s-1", "policy_id": POLICY, "split": "dev", "category": "copay", "scenario": scenario,
            "gold_verdict": "covered", "gold_clause_ids": [primary], "acceptable_clause_ids": [],
            "gold_dependency_ids": [], "decided_by_exception": False, "gold_payable_inr": None,
            "needs_xref": False, "source": "manual", "notes": "", "labelled_by": "manav", "draft": False,
        }) + "\n",
        encoding="utf-8",
    )
    return cases


def _new_seen() -> dict[str, Any]:
    return {"rater": 0, "verdict": 0, "verdict_user": "", "cite": "", "quote": ""}


def _patch_llm(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any], rater_outputs: list[SufficiencyOutput],
               facet_query: str) -> None:
    """Facets, rater and verdict are scripted. The rater pops rater_outputs; the verdict cites seen["cite"] with the
    quote seen["quote"]. The reranker ties every score and the token counter is fixed (no model is loaded)."""
    facet_output = FacetOutput(facts=_facts(), facets=[Facet(facet_type="room_rent", query=facet_query)])

    def fake_facets(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        return facet_output, CallMeta(model="claude-haiku-5-5", input_tokens=10, output_tokens=5)

    def fake_rater(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        assert role == "sufficiency"
        seen["rater"] += 1
        out = rater_outputs.pop(0) if len(rater_outputs) > 1 else rater_outputs[0]
        return out, CallMeta(model="claude-haiku-5-5", input_tokens=20, output_tokens=8)

    def fake_verdict(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        seen["verdict"] += 1
        seen["verdict_user"] = user
        out = VerdictOutput(
            verdict="covered", summary="Covered.",
            findings=[Finding(facet_type="room_rent", clause_id=seen["cite"], effect="covers", quote=seen["quote"],
                              explanation="e")],
            params=Params(room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
                          applicable_waiting_months=None, sublimit_inr=None, notes=[]),
            missing_facts=[],
        )
        return out, CallMeta(model="claude-opus-5-5", input_tokens=100, output_tokens=20)

    monkeypatch.setattr(facets_mod, "call_structured", fake_facets)
    monkeypatch.setattr(suff_mod, "call_structured", fake_rater)
    monkeypatch.setattr(verdict_mod, "call_structured", fake_verdict)
    monkeypatch.setattr(pipeline_mod, "rerank", lambda query, ids, texts, **kwargs: [(cid, 0.5) for cid in ids])
    monkeypatch.setattr(pipeline_mod, "_token_fn", lambda db, settings, model: (lambda clause_id: 10))
    monkeypatch.setattr(repair_mod, "_token_fn", lambda db, settings, model: (lambda clause_id: 10))
    monkeypatch.setattr(repair_mod, "load_graph", lambda conn, policy_id: Graph(policy_id=policy_id))
    monkeypatch.setattr(pipeline_mod, "load_graph", lambda conn, policy_id: Graph(policy_id=policy_id))


def test_setup_s_repairs_through_the_term_index_and_passes_the_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: psycopg.Connection
) -> None:
    settings = load_settings()
    scenario = "knee replacement claim under the room rent limit, 18 months after policy start"
    seen = _new_seen()
    rater_outputs: list[SufficiencyOutput] = []
    _patch_llm(monkeypatch, seen, rater_outputs, scenario[:120])
    primary = db.execute(
        "select clause_id from clause where policy_id = %s and clause_type = 'benefit' order by clause_id limit 1",
        (POLICY,),
    ).fetchone()[0]
    facets = FacetOutput(facts=_facts(), facets=[Facet(facet_type="room_rent", query=scenario[:120])])
    probe = pipeline_mod.retrieve(scenario, POLICY, "d", settings=settings, conn=db, facets_override=facets)
    in_context = [item.clause_id for item in probe.ranked[: settings.retrieval.final_k]]
    term_norm, term_clause = db.execute(
        "select term_norm, clause_id from term_index where policy_id = %s and clause_id <> all(%s) "
        "order by clause_id limit 1",
        (POLICY, in_context),
    ).fetchone()
    assert term_clause not in in_context
    seen["cite"] = term_clause
    seen["quote"] = db.execute("select text from clause where clause_id = %s", (term_clause,)).fetchone()[0][:60]
    rater_outputs.extend([
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="definition",
                                                                 what=f"the definition of {term_norm}",
                                                                 search_query=term_norm)]),
        SufficiencyOutput(sufficient=True, reason="the defined term is now in the context"),
    ])

    cases = _cases(tmp_path, scenario, primary)
    run = runner_mod.run_eval(
        "s", "dev", settings=settings, conn=db, results_root=tmp_path / "results", cases_path=cases, now=NOW,
    )
    (trace,) = run.traces
    assert trace.status == "ok", trace.error
    assert trace.setup == "s"
    assert trace.sufficiency is not None
    assert [(r.type, r.clause_id, r.route) for r in trace.sufficiency.repairs] == [
        ("definition", term_clause, "term_index")
    ]
    assert term_clause in trace.context_clause_ids
    assert trace.sufficiency.gate.fired is False and trace.system_verdict == "covered"
    assert seen["rater"] == 2 and seen["verdict"] == 1
    assert 'via="REPAIR:definition"' in seen["verdict_user"]
    assert [c.role for c in trace.llm_calls].count("sufficiency") == 2
    assert "sufficiency" in trace.provenance.prompt_versions


def test_setup_d_with_the_check_off_runs_no_check_and_records_no_sufficiency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: psycopg.Connection
) -> None:
    settings = load_settings()
    assert settings.suff.mode == "off"
    scenario = "knee replacement claim under the room rent limit"
    seen = _new_seen()
    rater_outputs = [SufficiencyOutput(sufficient=False)]
    _patch_llm(monkeypatch, seen, rater_outputs, scenario[:120])
    primary, text = db.execute(
        "select clause_id, text from clause where policy_id = %s and clause_type = 'benefit' order by clause_id limit 1",
        (POLICY,),
    ).fetchone()
    seen["cite"] = primary
    seen["quote"] = " ".join(text.split()[:6])
    cases = _cases(tmp_path, scenario, primary)
    run = runner_mod.run_eval(
        "d", "dev", settings=settings, conn=db, results_root=tmp_path / "results", cases_path=cases, now=NOW,
    )
    (trace,) = run.traces
    assert trace.status == "ok", trace.error
    assert trace.sufficiency is None
    assert seen["rater"] == 0 and seen["verdict"] == 1
    assert "sufficiency" not in trace.provenance.prompt_versions
    assert "gate4_sufficiency" not in [g.name for g in trace.gates]
