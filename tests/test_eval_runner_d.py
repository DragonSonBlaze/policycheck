"""E3: `eval --setup d` end to end with the facets and verdict LLM calls mocked. A graph edge is built in memory
from a real clause to the primary clause, so the expansion, the via tag in the verdict prompt, and the gold
dependency metrics are all exercised. No network."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from pgvector.psycopg import register_vector

from policycheck.config import DEFAULT_DATABASE_URL, load_settings
from policycheck.index.db import connect
from policycheck.eval import runner as runner_mod
from policycheck.index.graph import Graph
from policycheck.ingest.link import Edge
from policycheck.llm.client import CallMeta
from policycheck.retrieve import facets as facets_mod
from policycheck.retrieve import pipeline as pipeline_mod
from policycheck.retrieve.facets import Facet, Facts, FacetOutput

POLICY = "hdfc-optima-secure"
NOW = datetime(2026, 11, 30, 9, 0)


@pytest.fixture(autouse=True)
def no_live_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any attempt to build the real Anthropic client fails the test."""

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


def test_setup_d_runs_expansion_tags_the_prompt_and_scores_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: psycopg.Connection
) -> None:
    settings = load_settings()
    primary_clause, text = db.execute(
        "select clause_id, text from clause where policy_id = %s and clause_type = 'definition' order by clause_id limit 1",
        (POLICY,),
    ).fetchone()
    dependency = db.execute(
        "select clause_id from clause where policy_id = %s and clause_id <> %s order by clause_id limit 1",
        (POLICY, primary_clause),
    ).fetchone()[0]
    scenario = " ".join(text.split())[:300]
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {
                "case_id": "d-1",
                "policy_id": POLICY,
                "split": "dev",
                "category": "definition",
                "scenario": scenario,
                "gold_verdict": "covered",
                "gold_clause_ids": [primary_clause],
                "acceptable_clause_ids": [],
                "gold_dependency_ids": [dependency],
                "decided_by_exception": True,
                "gold_payable_inr": None,
                "needs_xref": False,
                "source": "manual",
                "notes": "",
                "labelled_by": "manav",
                "draft": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    facts = Facts(
        age=62, sex="male", procedure_or_diagnosis=None, planned=None, months_since_policy_start=None,
        pre_existing_conditions=[], ped_declared=None, room_type=None, room_rent_per_day_inr=None,
        sum_insured_inr=None, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
    )
    facet_output = FacetOutput(facts=facts, facets=[Facet(facet_type="definition", query=scenario[:120])])
    seen: dict[str, Any] = {}

    def fake_facets(role: str, system: str, user: str, schema: type, max_tokens: int = 0):  # noqa: ANN001
        return facet_output, CallMeta(model="claude-haiku-5-5", input_tokens=10, output_tokens=5)

    def fake_verdict(role: str, system: str, user: str, schema: type, max_tokens: int = 0):  # noqa: ANN001
        seen["user"] = user
        output = VerdictOutput(
            verdict="covered",
            summary="Covered.",
            findings=[Finding(facet_type="definition", clause_id=primary_clause, effect="covers", quote="q", explanation="e")],
            params=Params(
                room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
                applicable_waiting_months=None, sublimit_inr=None, notes=[],
            ),
            missing_facts=[],
        )
        return output, CallMeta(model="claude-opus-5-5", input_tokens=100, output_tokens=20)

    def fake_graph(conn, policy_id):  # noqa: ANN001
        graph = Graph(policy_id=policy_id)
        graph.add(Edge(src=dependency, dst=primary_clause, type="OVERRIDES", evidence="shall not apply here", method="rule"))
        return graph

    monkeypatch.setattr(facets_mod, "call_structured", fake_facets)
    monkeypatch.setattr(verdict_mod, "call_structured", fake_verdict)
    monkeypatch.setattr(pipeline_mod, "load_graph", fake_graph)
    # Setup d runs on base c (expansion.base_setup), so it would load the cross-encoder. P2: a fake reranker that ties
    # every score (the order is unchanged); the real model is covered by the one `model` test.
    monkeypatch.setattr(pipeline_mod, "rerank", lambda query, ids, texts, **kwargs: [(cid, 0.5) for cid in ids])

    run = runner_mod.run_eval(
        "d", "dev", settings=settings, conn=db, results_root=tmp_path / "results", cases_path=cases, now=NOW,
    )
    (trace,) = run.traces
    assert trace.status == "ok", trace.error
    assert trace.setup == "d"
    assert primary_clause in trace.context_clause_ids
    assert dependency in [e.clause_id for e in trace.expansions]
    assert f'via="OVERRIDES {primary_clause}"' in seen["user"]
    assert 'evidence="shall not apply here"' in seen["user"]
    assert trace.gold.gold_dependency_ids == [dependency]
    assert dependency in trace.dependency_clause_types
    assert trace.expansion_tokens > 0
    summary = (run.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "Expansion contribution (setup d)" in summary
    assert "OVERRIDES" in summary
