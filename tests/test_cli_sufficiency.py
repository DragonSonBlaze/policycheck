"""S1-S3: `policycheck ask --setup s` (the full path, LLM calls mocked) and the retrieval-only pre-check output.
Retrieval is a fixed fake; the rater and the verdict are scripted; the clause table and graph are the docker-compose
Postgres (the tests skip when it is unreachable). No model is loaded and no live call is made."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
import pytest
from typer.testing import CliRunner

import policycheck.answer.sufficiency as suff_mod
import policycheck.cli as cli_mod
from policycheck.answer import verdict as verdict_mod
from policycheck.answer.sufficiency import RaterMissing, SufficiencyOutput
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.cli import app
from policycheck.config import DEFAULT_DATABASE_URL
from policycheck.llm.client import CallMeta
from policycheck.retrieve.expand import Expansion
from policycheck.retrieve.facets import Facet, Facts, FacetOutput
from policycheck.retrieve.merge import RankedClause
from policycheck.retrieve.pipeline import RetrievalResult

HDFC = "hdfc-optima-secure"
runner = CliRunner()


def _db_ok() -> bool:
    try:
        with psycopg.connect(DEFAULT_DATABASE_URL, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


needs_db = pytest.mark.skipif(not _db_ok(), reason="Postgres on port 5434 is not reachable")


def _facets(tmp_path: Path) -> Path:
    facts = Facts(
        age=62, sex="male", procedure_or_diagnosis="knee replacement", planned=None, months_since_policy_start=18,
        pre_existing_conditions=[], ped_declared=None, room_type="private", room_rent_per_day_inr=7000,
        sum_insured_inr=500000, hospital_city=None, network_hospital=None, total_bill_inr=None, other_facts=[],
    )
    path = tmp_path / "facets.json"
    path.write_text(FacetOutput(facts=facts, facets=[Facet(facet_type="room_rent", query="room rent limit")])
                    .model_dump_json(), encoding="utf-8")
    return path


@pytest.fixture
def two_clauses() -> tuple[str, str, str]:
    with psycopg.connect(DEFAULT_DATABASE_URL) as conn:
        rows = conn.execute(
            "select clause_id, text from clause where policy_id = %s order by clause_id limit 2", (HDFC,)
        ).fetchall()
    if len(rows) < 2:
        pytest.skip("the clause table is empty")
    return rows[0][0], rows[1][0], rows[0][1]


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch, two_clauses: tuple[str, str, str]) -> dict[str, Any]:
    primary, expanded, text = two_clauses
    state: dict[str, Any] = {"rater": 0, "verdict": 0, "verdict_user": ""}
    raters = [
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="primary", what="no room rent rule in the context")]),
        SufficiencyOutput(sufficient=True, reason="the rule is now in the context"),
    ]

    def fake_retrieve(scenario, policy_id, setup, settings=None, conn=None, embed_model=None, facets_override=None):
        return RetrievalResult(
            setup=setup,
            facts=facets_override.facts,
            facets=facets_override.facets,
            ranked=[RankedClause(clause_id=primary, rank=1, score=0.9, facets=[])],
            per_facet={},
            rerank_scores={primary: 0.8},
            facet_rerank={},
            timings_ms={"facets": 0.0, "embed": 1.0, "search": 2.0, "merge": 0.1, "total": 3.0},
            expansions=[
                Expansion(clause_id=expanded, via_type="OVERRIDES", via_clause=primary, direction="out",
                          evidence="overrides the primary clause", score=0.5, hop=1, rel=0.7, tokens=10,
                          path=[primary, expanded])
            ],
        )

    def fake_rater(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        state["rater"] += 1
        out = raters.pop(0) if len(raters) > 1 else raters[0]
        return out, CallMeta(model="claude-haiku-5-5", input_tokens=10, output_tokens=5)

    def fake_verdict(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        state["verdict"] += 1
        state["verdict_user"] = user
        out = VerdictOutput(
            verdict="not_covered", summary="fixed",
            findings=[Finding(facet_type="room_rent", clause_id=primary, effect="limits",
                              quote=" ".join(text.split()[:8]), explanation="t")],
            params=Params(room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
                          applicable_waiting_months=None, sublimit_inr=None, notes=[]),
            missing_facts=[],
        )
        return out, CallMeta(model="claude-opus-5-5", input_tokens=10, output_tokens=5)

    monkeypatch.setattr(cli_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(suff_mod, "call_structured", fake_rater)
    monkeypatch.setattr(verdict_mod, "call_structured", fake_verdict)
    return state


@needs_db
def test_ask_setup_s_prints_the_check_the_repair_and_the_gate(tmp_path: Path, scripted: dict[str, Any]) -> None:
    result = runner.invoke(app, ["ask", "knee replacement claim", "--policy", HDFC, "--setup", "s",
                                 "--facets-file", str(_facets(tmp_path))])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "Sufficiency check (mode gate, repair on):" in out
    assert "Rater round 0: insufficient" in out
    assert "Rater round 1 (after repair): sufficient" in out
    assert "gate4_sufficiency: passed" in out
    assert "Verdict: not_covered" in out
    assert scripted["rater"] == 2 and scripted["verdict"] == 1


@needs_db
def test_ask_setup_s_retrieval_only_prints_the_deterministic_prechecks_and_no_model_call(
    tmp_path: Path, scripted: dict[str, Any]
) -> None:
    result = runner.invoke(app, ["ask", "knee replacement claim", "--policy", HDFC, "--setup", "s", "--retrieval-only",
                                 "--facets-file", str(_facets(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "Setup s: retrieval as setup d" in result.output
    assert "Pre-checks (deterministic, no model call):" in result.output
    assert "facet_coverage" in result.output and "exclusion_override" in result.output and "list_item_rule" in result.output
    assert scripted["rater"] == 0 and scripted["verdict"] == 0
