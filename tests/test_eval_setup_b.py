"""V2 eval with setup b: the runner accepts it, the rank log carries dense, BM25 and fused ranks, and `eval compare`
reads the run back. Facets are mocked; retrieval is real (Postgres index, bge query embedding); no verdict call."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pgvector.psycopg import register_vector

from policycheck.config import DEFAULT_DATABASE_URL, Settings, load_settings
from policycheck.eval import runner as runner_mod
from policycheck.index.db import connect
from policycheck.llm.client import CallMeta
from policycheck.retrieve import facets as facets_mod
from policycheck.retrieve.facets import Facet, Facts, FacetOutput

POLICY = "hdfc-optima-secure"
NOW = datetime(2026, 12, 1, 9, 0)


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


def test_setup_b_run_writes_rank_log_with_sparse_and_fused_ranks_and_compares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: psycopg.Connection
) -> None:
    settings: Settings = load_settings()
    gold = str(db.execute(
        "select clause_id from clause where policy_id = %s and clause_type = 'exclusion' order by clause_id limit 1",
        (POLICY,),
    ).fetchone()[0])
    scenario = "knee replacement within the first 30 days of the policy"
    case = {
        "case_id": "tiny-b", "policy_id": POLICY, "split": "dev", "category": "specific_waiting", "scenario": scenario,
        "gold_verdict": "not_covered", "gold_clause_ids": [gold], "acceptable_clause_ids": [],
        "gold_payable_inr": None, "needs_xref": False, "source": "manual",
        "notes": "TEST FIXTURE, not a real label", "labelled_by": "manav", "draft": False,
    }
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    facts = Facts(
        age=62, sex="male", procedure_or_diagnosis="knee replacement", planned=None, months_since_policy_start=0,
        pre_existing_conditions=[], ped_declared=None, room_type=None, room_rent_per_day_inr=None,
        sum_insured_inr=None, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
    )
    queries = ["specified waiting period for knee replacement", "30-day waiting period from policy commencement"]
    facet_output = FacetOutput(facts=facts, facets=[Facet(facet_type="copay", query=q) for q in queries])

    def fake_facets(role: str, system: str, user: str, schema: type, max_tokens: int = 0) -> tuple[Any, CallMeta]:
        return facet_output, CallMeta(model="claude-haiku-5-5")

    monkeypatch.setattr(facets_mod, "call_structured", fake_facets)

    run = runner_mod.run_eval(
        "b", "dev", settings=settings, conn=db, results_root=tmp_path / "results",
        cases_path=cases, now=NOW, retrieval_only=True,
    )
    (trace,) = run.traces
    assert trace.status == "ok", trace.error
    assert trace.setup == "b"
    assert "sparse" in trace.timings_ms and "fuse" in trace.timings_ms
    (entry,) = trace.rank_log
    assert set(entry.per_facet) == set(queries)
    assert set(entry.sparse_per_facet) == set(queries)
    assert set(entry.fused_per_facet) == set(queries)

    text = runner_mod.compare_runs([run.run_id], settings, results_root=tmp_path / "results")
    assert run.run_id in text
