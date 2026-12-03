"""S2: the SSE stream of setup s. The sufficiency event sits between expansions and reasoning; it carries the pre-checks,
both rater rounds, the repairs, and gate 4. Retrieval is a fixed fake, the rater and the verdict are mocked, and the
clause table is the docker-compose Postgres (the test skips when it is unreachable). No model is loaded, no LLM is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

import policycheck.answer.sufficiency as suff_mod
from policycheck.answer import verdict as verdict_mod
from policycheck.answer.sufficiency import RaterMissing, SufficiencyOutput
from policycheck.answer.verdict import Finding, Params, VerdictOutput
from policycheck.api import ask as ask_mod
from policycheck.api.app import app
from policycheck.config import DEFAULT_DATABASE_URL
from policycheck.llm.client import CallMeta
from policycheck.retrieve.expand import Expansion
from policycheck.retrieve.facets import FacetOutput
from policycheck.retrieve.merge import RankedClause
from policycheck.retrieve.pipeline import RetrievalResult
from test_api import HDFC, KNEE_SCENARIO, needs_db, parse_sse

SSE_ORDER_WITH_SUFFICIENCY = ["facts", "clauses", "expansions", "sufficiency", "reasoning", "verdict", "cost", "done"]


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "answers"
    monkeypatch.setattr(ask_mod, "cache_root", lambda settings: directory)
    return directory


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
def fakes(monkeypatch: pytest.MonkeyPatch, two_clauses: tuple[str, str, str]) -> dict[str, Any]:
    primary, expanded, text = two_clauses
    state: dict[str, Any] = {"rater_calls": 0, "verdict_calls": 0}
    knee = FacetOutput.model_validate_json(
        (Path(__file__).resolve().parents[1] / "data" / "cases" / "demo_facets_knee.json").read_text(encoding="utf-8")
    )

    def fake_retrieve(scenario, policy_id, setup, settings=None, conn=None, embed_model=None, facets_override=None):
        return RetrievalResult(
            setup=setup,
            facts=facets_override.facts if facets_override is not None else None,
            facets=facets_override.facets if facets_override is not None else [],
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

    rater_outputs = [
        SufficiencyOutput(sufficient=False, missing=[RaterMissing(type="primary", what="the rule for the claim is absent")]),
        SufficiencyOutput(sufficient=True, reason="now sufficient"),
    ]

    def fake_rater(role, system, user, schema, max_tokens=0):  # noqa: ANN001, ANN202
        assert role == "sufficiency"
        state["rater_calls"] += 1
        out = rater_outputs.pop(0) if len(rater_outputs) > 1 else rater_outputs[0]
        return out, CallMeta(model="claude-haiku-5-5", input_tokens=10, output_tokens=5)

    def fake_verdict(role, system, user, schema, max_tokens=4000):  # noqa: ANN001, ANN202
        state["verdict_calls"] += 1
        output = VerdictOutput(
            verdict="not_covered",
            summary="fixed",
            findings=[Finding(facet_type="room_rent", clause_id=primary, effect="limits",
                              quote=" ".join(text.split()[:8]), explanation="t")],
            params=Params(room_rent_cap_pct_of_si=None, room_rent_cap_inr_per_day=None, copay_pct=None,
                          applicable_waiting_months=None, sublimit_inr=None, notes=[]),
            missing_facts=[],
        )
        return output, CallMeta(model="claude-opus-5-5", input_tokens=10, output_tokens=5, latency_ms=1.0)

    state["knee"] = knee
    monkeypatch.setattr(ask_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(suff_mod, "call_structured", fake_rater)
    monkeypatch.setattr(verdict_mod, "call_structured", fake_verdict)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    return state


def _ask(client: TestClient, **body: Any) -> list[tuple[str, dict[str, Any]]]:
    response = client.post("/api/ask", json=body)
    assert response.status_code == 200, response.text
    return parse_sse(response.text)


@needs_db
def test_setup_s_streams_sufficiency_between_expansions_and_reasoning(
    client: TestClient, fakes: dict[str, Any], cache_dir: Path
) -> None:
    events = _ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="s", facets=fakes["knee"].model_dump(mode="json"),
                  nocache=True)
    names = [name for name, _ in events]
    assert names == SSE_ORDER_WITH_SUFFICIENCY
    payload = dict(events)["sufficiency"]
    assert payload["mode"] == "gate" and payload["repair"] is True
    assert payload["round0"]["sufficient"] is False
    assert payload["round1"]["sufficient"] is True
    assert payload["gaps"] == [] and payload["sufficient"] is True
    assert payload["gate"]["name"] == "gate4_sufficiency" and payload["gate"]["fired"] is False
    assert [c["name"] for c in payload["prechecks"]] == ["facet_coverage", "exclusion_override", "list_item_rule"]
    assert fakes["rater_calls"] == 2 and fakes["verdict_calls"] == 1


@needs_db
def test_setup_d_without_the_check_keeps_the_original_stage_order(
    client: TestClient, fakes: dict[str, Any], cache_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = _ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="d", facets=fakes["knee"].model_dump(mode="json"),
                  nocache=True)
    assert [name for name, _ in events] == ["facts", "clauses", "expansions", "reasoning", "verdict", "cost", "done"]
    assert fakes["rater_calls"] == 0
