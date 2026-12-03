"""P4: FastAPI routes, the SSE stage order, the exact answer cache and compare rows.

The DB is the docker-compose Postgres (port 5434); DB tests skip when it is unreachable. The retrieval pipeline is
replaced by a fake that returns a fixed RetrievalResult, the verdict LLM call (call_structured) is replaced by a fake
that counts calls, and the answer cache writes to a temporary directory. No model is loaded and no LLM is called.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.verdict import Finding, Params, ReasoningStep, VerdictOutput
from policycheck.api import ask as ask_mod
from policycheck.api.answer_cache import AnswerCache, answer_key, clause_table_version
from policycheck.api.app import app
from policycheck.config import DEFAULT_DATABASE_URL
from policycheck.llm.client import CallMeta
from policycheck.retrieve.expand import Expansion
from policycheck.retrieve.facets import FacetOutput
from policycheck.retrieve.merge import RankedClause
from policycheck.retrieve.pipeline import RetrievalResult

HDFC = "hdfc-optima-secure"
KNEE_SCENARIO = (
    "My father is 62, admitted for knee replacement 18 months after we bought the policy, took a private room "
    "at 7000 per day, sum insured 5 lakh"
)
EXPECTED_ORDER = ["facts", "clauses", "expansions", "reasoning", "verdict", "cost", "done"]


def _db_ok() -> bool:
    try:
        with psycopg.connect(DEFAULT_DATABASE_URL, connect_timeout=2):
            return True
    except psycopg.Error:
        return False


needs_db = pytest.mark.skipif(not _db_ok(), reason="Postgres on port 5434 is not reachable")


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def knee_facets() -> FacetOutput:
    path = Path(__file__).resolve().parents[1] / "data" / "cases" / "demo_facets_knee.json"
    return FacetOutput.model_validate_json(path.read_text(encoding="utf-8"))


@pytest.fixture
def cache_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "answers"
    monkeypatch.setattr(ask_mod, "cache_root", lambda settings: directory)
    return directory


@pytest.fixture
def clause_ids() -> list[str]:
    """Two real clause ids of the hdfc policy: the first is the primary, the second the expansion."""
    with psycopg.connect(DEFAULT_DATABASE_URL) as conn:
        rows = conn.execute(
            "select clause_id, text from clause where policy_id = %s order by clause_id limit 2", (HDFC,)
        ).fetchall()
    if len(rows) < 2:
        pytest.skip("the clause table is empty")
    return [r[0] for r in rows]


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch, clause_ids: list[str]) -> dict[str, Any]:
    """retrieve() returns a fixed result (one primary, one expansion); call_structured() returns a fixed verdict
    whose quote is a verbatim slice of the primary clause, and counts its calls."""
    state: dict[str, Any] = {"llm_calls": 0, "retrieve_calls": 0}
    primary, expanded = clause_ids
    with psycopg.connect(DEFAULT_DATABASE_URL) as conn:
        text = conn.execute("select text from clause where clause_id = %s", (primary,)).fetchone()[0]
    quote = " ".join(text.split()[:8])

    def fake_retrieve(scenario, policy_id, setup, settings=None, conn=None, embed_model=None, facets_override=None):
        state["retrieve_calls"] += 1
        facts = facets_override.facts if facets_override is not None else None
        facets = facets_override.facets if facets_override is not None else []
        return RetrievalResult(
            setup=setup,
            facts=facts,
            facets=facets,
            ranked=[RankedClause(clause_id=primary, rank=1, score=0.9, facets=[])],
            per_facet={},
            rerank_scores={primary: 0.8},
            timings_ms={"facets": 0.0, "embed": 1.0, "search": 2.0, "merge": 0.1, "total": 3.0},
            expansions=[
                Expansion(
                    clause_id=expanded,
                    via_type="OVERRIDES",
                    via_clause=primary,
                    direction="out",
                    evidence="overrides the primary clause",
                    score=0.5,
                    hop=1,
                    rel=0.7,
                    tokens=10,
                    path=[primary, expanded],
                )
            ],
        )

    def fake_call(role, system, user, schema, max_tokens=4000):
        state["llm_calls"] += 1
        output = VerdictOutput(
            reasoning=[ReasoningStep(step="conclusion", clause_ids=[primary], note="fixed test verdict")],
            verdict="not_covered",
            summary="fixed test summary",
            findings=[Finding(facet_type="room_rent", clause_id=primary, effect="limits", quote=quote, explanation="t")],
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
        return output, CallMeta(model="claude-opus-5-5", input_tokens=10, output_tokens=5, latency_ms=1.0)

    monkeypatch.setattr(ask_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(verdict_mod, "call_structured", fake_call)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-used")
    return state


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        assert name is not None and data is not None, block
        events.append((name, data))
    return events


def ask(client: TestClient, **body: Any) -> list[tuple[str, dict[str, Any]]]:
    response = client.post("/api/ask", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    return parse_sse(response.text)


@needs_db
def test_policies_lists_the_six_indexed_policies(client: TestClient) -> None:
    response = client.get("/api/policies")
    assert response.status_code == 200
    policies = response.json()
    assert len(policies) == 6
    assert {p["policy_id"] for p in policies} >= {HDFC, "icici-elevate", "uiic-ihip"}
    assert set(policies[0]) == {"policy_id", "insurer", "product", "uin"}


@needs_db
def test_clause_returns_200_and_404(client: TestClient, clause_ids: list[str]) -> None:
    found = client.get(f"/api/clause/{clause_ids[0]}")
    assert found.status_code == 200
    body = found.json()
    assert body["id"] == clause_ids[0]
    assert set(body) == {"id", "heading", "section_path", "pages", "clause_type", "text"}
    assert client.get("/api/clause/no-such-policy:wording:none").status_code == 404


@needs_db
def test_ask_streams_stages_in_order(client: TestClient, fake_pipeline, cache_dir, knee_facets) -> None:
    events = ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="d", facets=knee_facets.model_dump(mode="json"))
    assert [name for name, _ in events] == EXPECTED_ORDER
    verdict = dict(events)["verdict"]
    assert verdict["verdict"] == "not_covered"
    assert verdict["confidence"]["level"] in {"High", "Medium", "Low"}
    assert verdict["findings"][0]["status"] == "verified"
    assert dict(events)["expansions"]["items"][0]["via_type"] == "OVERRIDES"
    assert fake_pipeline["llm_calls"] == 1


@needs_db
def test_ask_without_credentials_stops_at_verdict_stage(
    client: TestClient, fake_pipeline, cache_dir, knee_facets, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    events = ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="d", facets=knee_facets.model_dump(mode="json"))
    assert [name for name, _ in events] == ["facts", "clauses", "expansions", "error"]
    assert events[-1][1]["stage"] == "verdict"
    assert "LLM not configured" in events[-1][1]["message"]
    assert fake_pipeline["llm_calls"] == 0


@needs_db
def test_ask_unknown_policy_is_404(client: TestClient) -> None:
    response = client.post("/api/ask", json={"policy_id": "nope", "scenario": "x", "setup": "d"})
    assert response.status_code == 404


@needs_db
def test_compare_rows_have_the_documented_shape(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    response = client.post(
        "/api/compare", json={"policy_ids": [HDFC, "icici-elevate"], "scenario": KNEE_SCENARIO, "setup": "d"}
    )
    assert response.status_code == 200
    rows = response.json()
    assert [r["policy_id"] for r in rows] == [HDFC, "icici-elevate"]
    for row in rows:
        assert set(row) == {"policy_id", "verdict", "confidence", "payable_inr", "key_clauses", "error"}
        assert row["verdict"] is None and row["error"] and "LLM not configured" in row["error"]


@needs_db
def test_compare_reports_verdict_per_policy(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_events(policy_id, scenario, setup, facets=None, nocache=False):
        yield "verdict", {
            "verdict": "covered",
            "confidence": {"level": "High"},
            "findings": [
                {"clause_id": "c1", "status": "verified"},
                {"clause_id": "c1", "status": "verified"},
                {"clause_id": "c2", "status": "failed"},
            ],
        }
        yield "cost", {"payable_inr": 114286}

    monkeypatch.setattr("policycheck.api.app.answer_events", fake_events)
    rows = client.post("/api/compare", json={"policy_ids": [HDFC], "scenario": KNEE_SCENARIO}).json()
    assert rows == [
        {"policy_id": HDFC, "verdict": "covered", "confidence": "High", "payable_inr": 114286,
         "key_clauses": ["c1"], "error": None}
    ]


@needs_db
def test_second_identical_request_is_a_cache_hit(client: TestClient, fake_pipeline, cache_dir, knee_facets) -> None:
    payload = {"policy_id": HDFC, "scenario": KNEE_SCENARIO, "setup": "d", "facets": knee_facets.model_dump(mode="json")}
    first = ask(client, **payload)
    second = ask(client, **payload)
    assert fake_pipeline["llm_calls"] == 1
    assert dict(first)["done"]["cached"] is False
    assert dict(second)["done"]["cached"] is True
    assert [n for n, _ in second] == EXPECTED_ORDER
    assert dict(second)["verdict"] == dict(first)["verdict"]


@needs_db
def test_changed_facts_miss_the_cache(client: TestClient, fake_pipeline, cache_dir, knee_facets) -> None:
    ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="d", facets=knee_facets.model_dump(mode="json"))
    changed = knee_facets.model_dump(mode="json")
    changed["facts"]["months_since_policy_start"] = 26
    events = ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="d", facets=changed)
    assert dict(events)["done"]["cached"] is False
    assert fake_pipeline["llm_calls"] == 2


@needs_db
def test_nocache_bypasses_the_cache(client: TestClient, fake_pipeline, cache_dir, knee_facets) -> None:
    payload = {"policy_id": HDFC, "scenario": KNEE_SCENARIO, "setup": "d", "facets": knee_facets.model_dump(mode="json")}
    ask(client, **payload)
    events = ask(client, **payload, nocache=True)
    assert dict(events)["done"]["cached"] is False
    assert fake_pipeline["llm_calls"] == 2


@needs_db
def test_scenario_wording_does_not_change_the_cache_key(
    client: TestClient, fake_pipeline, cache_dir, knee_facets
) -> None:
    facets = knee_facets.model_dump(mode="json")
    first = ask(client, policy_id=HDFC, scenario=KNEE_SCENARIO, setup="d", facets=facets)
    reworded = ask(
        client,
        policy_id=HDFC,
        scenario="Knee surgery for a 62 year old father, private room 7000 a day, cover 5 lakh, 18 months in",
        setup="d",
        facets=facets,
    )
    assert dict(first)["done"]["cache_key"] == dict(reworded)["done"]["cache_key"]
    assert dict(reworded)["done"]["cached"] is True
    assert fake_pipeline["llm_calls"] == 1


def test_answer_key_depends_on_facts_not_on_scenario(knee_facets: FacetOutput) -> None:
    version = clause_table_version(3157, "uiic-ihip:wording:front")
    versions = {"facets": "aaaaaaaaaaaa", "verdict": "bbbbbbbbbbbb"}
    base = dict(policy_id=HDFC, setup="d", prompt_versions=versions, config_hash="c" * 64, clause_table=version)
    key = answer_key(facts=knee_facets.facts, **base)
    assert key == answer_key(facts=knee_facets.facts.model_copy(), **base)
    other_facts = knee_facets.facts.model_copy(update={"room_rent_per_day_inr": 9000})
    assert answer_key(facts=other_facts, **base) != key
    assert answer_key(facts=knee_facets.facts, **{**base, "setup": "c"}) != key
    assert answer_key(facts=knee_facets.facts, **{**base, "prompt_versions": {**versions, "verdict": "cccccccccccc"}}) != key
    assert answer_key(facts=knee_facets.facts, **{**base, "clause_table": clause_table_version(3158, "x")}) != key


def test_answer_cache_round_trip_and_corrupt_entry_is_a_miss(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path)
    cache.put("ab" + "0" * 62, [("facts", {"x": 1})])
    assert cache.get("ab" + "0" * 62) == [["facts", {"x": 1}]]
    bad = tmp_path / "cd" / ("cd" + "1" * 62 + ".json")
    bad.parent.mkdir(parents=True)
    bad.write_text("{not json", encoding="utf-8")
    assert cache.get("cd" + "1" * 62) is None
    assert cache.get("ef" + "2" * 62) is None


def test_llm_configured_reads_environment_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert ask_mod.llm_configured() is False
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert ask_mod.llm_configured() is True


