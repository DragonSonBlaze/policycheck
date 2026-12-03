"""S10 runner tests: dry run end to end (no LLM), a tiny labelled case with --retrieval-only on a0 checked against a
real DB query, and setup a with the facets and verdict calls mocked. No test can reach the live API: the Anthropic
client constructor is replaced by a function that fails the test."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import psycopg
import pytest
from pgvector.psycopg import register_vector

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.config import DEFAULT_DATABASE_URL, Settings, load_settings
from policycheck.eval import runner as runner_mod
from policycheck.eval.metrics import compute_metrics, recall_at_k
from policycheck.eval.runner import make_run_id, run_eval, select_cases
from policycheck.index.db import connect
from policycheck.llm.client import CallMeta
from policycheck.retrieve import facets as facets_mod
from policycheck.retrieve.dense import search_dense
from policycheck.retrieve.facets import Facet, Facts, FacetOutput
from policycheck.index.embed import embed_query

POLICY = "hdfc-optima-secure"
NOW = datetime(2026, 11, 29, 9, 30)
CASES_DIR = Path(__file__).resolve().parents[1] / "data" / "cases"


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


def _settings() -> Settings:
    return load_settings()


def _first_definition(conn: psycopg.Connection) -> tuple[str, str]:
    row = conn.execute(
        "select clause_id, text from clause where policy_id = %s and clause_type = 'definition' "
        "order by clause_id limit 1",
        (POLICY,),
    ).fetchone()
    assert row is not None, "the index has no definition clause for the test policy"
    return str(row[0]), str(row[1])


def _write_cases(path: Path, *rows: dict[str, Any]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _labelled_case(case_id: str, clause_id: str, scenario: str) -> dict[str, Any]:
    """A tiny fake labelled case for tests only. It lives in a tmp file, never in data/cases/cases.jsonl."""
    return {
        "case_id": case_id,
        "policy_id": POLICY,
        "split": "dev",
        "category": "definition",
        "scenario": scenario,
        "gold_verdict": "covered",
        "gold_clause_ids": [clause_id],
        "acceptable_clause_ids": [],
        "gold_payable_inr": None,
        "needs_xref": False,
        "source": "manual",
        "notes": "TEST FIXTURE, not a real label",
        "labelled_by": "manav",
        "draft": False,
    }


def test_make_run_id_format() -> None:
    assert make_run_id("a0", "dev", "b3fc63e", NOW) == "20261129-0930_a0_dev_b3fc63e"


def test_select_cases_filters_split_drafts_and_limit() -> None:
    from policycheck.eval.cases import Case

    labelled = Case.model_validate(_labelled_case("x", f"{POLICY}:wording:A.1", "scenario"))
    draft = Case.model_validate(
        {**_labelled_case("d", f"{POLICY}:wording:A.1", "scenario"), "draft": True, "labelled_by": None, "gold_verdict": None, "gold_clause_ids": []}
    )
    test_split = Case.model_validate({**_labelled_case("t", f"{POLICY}:wording:A.1", "scenario"), "split": "test"})
    cases = [draft, labelled, test_split]
    assert [c.case_id for c in select_cases(cases, "dev", False, None)] == ["x"]
    assert [c.case_id for c in select_cases(cases, "dev", True, None)] == ["d", "x"]
    assert [c.case_id for c in select_cases(cases, "dev", True, 1)] == ["d"]


def test_dry_run_with_drafts_writes_traces_and_makes_no_retrieval_or_llm_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: psycopg.Connection
) -> None:
    def no_retrieval(*args: object, **kwargs: object) -> None:
        raise AssertionError("retrieve must not run in a dry run")

    monkeypatch.setattr(runner_mod, "retrieve", no_retrieval)
    run = run_eval(
        "a0",
        "dev",
        include_drafts=True,
        dry_run=True,
        settings=_settings(),
        conn=db,
        results_root=tmp_path,
        now=NOW,
    )
    traces = (run.run_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(traces) == 3
    records = [json.loads(line) for line in traces]
    assert {r["status"] for r in records} == {"dry_run"}
    assert all(r["llm_calls"] == [] and r["merged_clause_ids"] == [] for r in records)
    assert not (run.run_dir / "summary.md").exists()


@pytest.mark.model  # the one integration test that loads the real embedding model (deselected by default)
def test_retrieval_only_a0_recall_matches_a_direct_db_query(
    tmp_path: Path, db: psycopg.Connection
) -> None:
    settings = _settings()
    clause_id, text = _first_definition(db)
    scenario = " ".join(text.split())[:300]
    cases = _write_cases(tmp_path / "tiny_cases.jsonl", _labelled_case("tiny-001", clause_id, scenario))

    run = run_eval(
        "a0",
        "dev",
        retrieval_only=True,
        settings=settings,
        conn=db,
        results_root=tmp_path / "results",
        cases_path=cases,
        now=NOW,
    )
    (trace,) = run.traces
    assert trace.status == "ok"
    assert trace.system_verdict is None and trace.llm_calls == []

    # Independent check: the same dense query, run directly against the DB.
    vector = embed_query(scenario, settings)
    expected_ids = [h.clause_id for h in search_dense(db, vector, POLICY, settings.retrieval.pool_k)]
    assert trace.merged_clause_ids == expected_ids

    metrics = compute_metrics(run.traces, settings)
    assert metrics.recall["recall@5"] == recall_at_k([clause_id], expected_ids, 5)
    assert metrics.recall["recall@30"] == recall_at_k([clause_id], expected_ids, 30)
    (entry,) = trace.rank_log
    expected_rank = expected_ids.index(clause_id) + 1 if clause_id in expected_ids else None
    assert entry.merged_rank == expected_rank
    assert entry.in_final_context == (expected_rank is not None and expected_rank <= settings.retrieval.final_k)
    assert (run.run_dir / "summary.md").read_text(encoding="utf-8").startswith(f"# Eval run {run.run_id}")
    assert "verdict accuracy" in (run.run_dir / "summary.md").read_text(encoding="utf-8")


def test_setup_a_with_mocked_facets_and_verdict_writes_full_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, db: psycopg.Connection
) -> None:
    settings = _settings()
    clause_id, text = _first_definition(db)
    scenario = " ".join(text.split())[:300]
    cases = _write_cases(tmp_path / "tiny_cases.jsonl", _labelled_case("tiny-a", clause_id, scenario))
    facts = Facts(
        age=62,
        sex="female",
        procedure_or_diagnosis="knee replacement",
        planned=True,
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
    queries = [scenario[:120], "room rent limit per day"]
    facet_output = FacetOutput(facts=facts, facets=[Facet(facet_type="definition", query=q) for q in queries])
    calls: list[str] = []

    def fake_facets(role: str, system: str, user: str, schema: type, max_tokens: int = 0) -> tuple[Any, CallMeta]:
        calls.append(role)
        return facet_output, CallMeta(model="claude-haiku-5-5", input_tokens=500, output_tokens=100)

    # P2: the quote must be verbatim in the clause (quote verification), so take the first words of its text.
    clause_text = db.execute("select text from clause where clause_id = %s", (clause_id,)).fetchone()[0]
    verbatim = " ".join(clause_text.split())[:60]

    def fake_verdict(role: str, system: str, user: str, schema: type, max_tokens: int = 0) -> tuple[Any, CallMeta]:
        calls.append(role)
        output = VerdictOutput(
            verdict="covered",
            summary="Covered as worded.",
            findings=[
                Finding(facet_type="definition", clause_id=clause_id, effect="covers", quote=verbatim, explanation="e"),
                Finding(
                    facet_type="copay",
                    clause_id=f"{POLICY}:wording:ZZ.9",
                    effect="limits",
                    quote="q",
                    explanation="cites a clause that is not in the context",
                ),
            ],
            params=Params(
                room_rent_cap_pct_of_si=None,
                room_rent_cap_inr_per_day=None,
                copay_pct=None,
                applicable_waiting_months=None,
                sublimit_inr=None,
                notes=[],
            ),
            missing_facts=[],
        )
        return output, CallMeta(model="claude-opus-5-5", input_tokens=2000, output_tokens=300)

    monkeypatch.setattr(facets_mod, "call_structured", fake_facets)
    monkeypatch.setattr(verdict_mod, "call_structured", fake_verdict)

    run = run_eval(
        "a",
        "dev",
        settings=settings,
        conn=db,
        results_root=tmp_path / "results",
        cases_path=cases,
        now=NOW,
    )
    assert calls == ["facets", "verdict"]
    (trace,) = run.traces
    assert trace.status == "ok", trace.error
    assert list(trace.per_facet) == queries
    assert [c.role for c in trace.llm_calls] == ["facets", "verdict"]
    assert [f.clause_id for f in trace.findings] == [clause_id]
    assert [f.clause_id for f in trace.dropped_findings] == [f"{POLICY}:wording:ZZ.9"]
    assert trace.system_verdict == "covered"
    assert [c.status for c in trace.checked_findings] == ["verified"]
    assert trace.provenance is not None and set(trace.provenance.prompt_versions) == {"facets", "verdict"}
    assert trace.reasoning_enabled is True
    assert trace.rank_log[0].per_facet.keys() == set(queries)
    summary = (run.run_dir / "summary.md").read_text(encoding="utf-8")
    assert "Verdict confusion matrix" in summary
    metrics = compute_metrics(run.traces, settings)
    assert metrics.usage["cost_usd"] > 0


def test_runner_refuses_to_overwrite_an_existing_run_folder(
    tmp_path: Path, db: psycopg.Connection
) -> None:
    settings = _settings()
    kwargs: dict[str, Any] = {"dry_run": True, "settings": settings, "conn": db, "results_root": tmp_path, "now": NOW}
    run_eval("a0", "dev", include_drafts=True, **kwargs)
    with pytest.raises(FileExistsError):
        run_eval("a0", "dev", include_drafts=True, **kwargs)


def test_shipped_case_file_dry_run_lists_three_drafts_and_no_metrics(
    tmp_path: Path, db: psycopg.Connection
) -> None:
    run = run_eval("a0", "dev", include_drafts=True, dry_run=True, settings=_settings(), conn=db, results_root=tmp_path, now=NOW)
    assert [t.case_id for t in run.traces] == ["draft-example-001", "draft-example-002", "draft-example-003"]
    assert all(t.gold.gold_verdict is None for t in run.traces)
