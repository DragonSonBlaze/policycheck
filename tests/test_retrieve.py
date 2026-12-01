"""S8 tests: round-robin merge, clause dedupe, facets parsing, a0 with zero LLM calls, dense search in the DB."""

from __future__ import annotations

from typing import Any

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector
from pydantic import ValidationError

from policycheck.config import DEFAULT_DATABASE_URL, Settings, load_settings
from policycheck.index.db import connect
from policycheck.llm.client import CallMeta
from policycheck.retrieve import facets as facets_mod
from policycheck.retrieve import pipeline as pipeline_mod
from policycheck.retrieve.dense import ClauseHit, dedupe_to_clauses, search_dense
from policycheck.retrieve.facets import FacetOutput
from policycheck.retrieve.merge import round_robin_merge
from policycheck.retrieve.pipeline import retrieve

KNEE_SCENARIO = (
    "My father is 62, admitted for knee replacement 18 months after we bought the policy, "
    "took a private room at 7000 per day, sum insured 5 lakh"
)

FACETS_JSON = """
{
  "facts": {
    "age": 62, "sex": null, "procedure_or_diagnosis": "knee replacement", "planned": null,
    "months_since_policy_start": 18, "pre_existing_conditions": [], "ped_declared": null,
    "room_type": "private", "room_rent_per_day_inr": 7000, "sum_insured_inr": 500000,
    "hospital_city": null, "network_hospital": null, "total_bill_inr": null, "other_facts": []
  },
  "facets": [
    {"facet_type": "specific_waiting", "query": "specific waiting period joint replacement 24 months"},
    {"facet_type": "room_rent", "query": "room rent limit per day percentage of sum insured proportionate deduction"}
  ]
}
"""


def _hits(*ids: str, start_score: float = 0.9) -> list[ClauseHit]:
    return [ClauseHit(clause_id=cid, rank=i + 1, score=start_score - 0.01 * i) for i, cid in enumerate(ids)]


def _meta() -> CallMeta:
    return CallMeta(model="claude-haiku-5-5", input_tokens=10, output_tokens=5)


class FakeConn:
    """Stands in for psycopg.Connection: returns the next canned row list for each execute()."""

    def __init__(self, row_sets: list[list[tuple[str, str, float]]]) -> None:
        self.row_sets = list(row_sets)
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> "FakeConn":
        self.calls.append((sql, params))
        self._rows = self.row_sets.pop(0) if self.row_sets else []
        return self

    def fetchall(self) -> list[tuple[str, str, float]]:
        return self._rows


def _fake_embed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace embed_query so no model loads; records which texts were embedded."""
    seen: list[str] = []

    def fake(text: str, settings: Settings, model: Any | None = None) -> np.ndarray:
        seen.append(text)
        return np.zeros(768, dtype=np.float32)

    monkeypatch.setattr(pipeline_mod, "embed_query", fake)
    return seen


# ---------- merge ----------


def test_round_robin_merge_three_facets_with_overlaps_gives_exact_order() -> None:
    per_facet = {
        "F1": _hits("A", "B", "C", "D"),
        "F2": _hits("B", "E", "A"),
        "F3": _hits("C", "F"),
    }
    # Pass 1: A (F1), B (F2), C (F3). Pass 2: B skipped (taken), E (F2), F (F3).
    # Pass 3: C and A skipped, nothing left in F3. Pass 4: D (F1). Stops at pool_k = 6.
    merged = round_robin_merge(per_facet, pool_k=6)
    assert [m.clause_id for m in merged] == ["A", "B", "C", "E", "F", "D"]
    assert [m.rank for m in merged] == [1, 2, 3, 4, 5, 6]


def test_round_robin_merge_records_provenance_for_every_facet() -> None:
    per_facet = {"F1": _hits("A", "B"), "F2": _hits("B", "A")}
    merged = round_robin_merge(per_facet, pool_k=10)
    by_id = {m.clause_id: m for m in merged}
    assert [(f.facet_query, f.facet_rank) for f in by_id["B"].facets] == [("F1", 2), ("F2", 1)]
    assert [(f.facet_query, f.facet_rank) for f in by_id["A"].facets] == [("F1", 1), ("F2", 2)]
    assert by_id["A"].score == pytest.approx(0.9)


def test_round_robin_merge_respects_pool_k() -> None:
    merged = round_robin_merge({"F1": _hits("A", "B", "C"), "F2": _hits("D", "E", "F")}, pool_k=4)
    assert [m.clause_id for m in merged] == ["A", "D", "B", "E"]


# ---------- dedupe ----------


def test_clause_dedupe_keeps_best_chunk_score() -> None:
    rows = [
        ("clause-a", "clause-a::0", 0.50),
        ("clause-b", "clause-b::0", 0.70),
        ("clause-a", "clause-a::1", 0.85),
        ("clause-a", "clause-a::2", 0.60),
        ("clause-b", "clause-b::1", 0.40),
    ]
    hits = dedupe_to_clauses(rows)
    assert [h.clause_id for h in hits] == ["clause-a", "clause-b"]
    assert hits[0].score == pytest.approx(0.85)
    assert hits[1].score == pytest.approx(0.70)
    assert [h.rank for h in hits] == [1, 2]


# ---------- facets ----------


def test_facets_output_parses_into_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_call(role: str, system: str, user: str, schema: type, max_tokens: int = 4000) -> tuple[Any, CallMeta]:
        captured.update(role=role, system=system, user=user, schema=schema)
        return schema.model_validate_json(FACETS_JSON), _meta()

    monkeypatch.setattr(facets_mod, "call_structured", fake_call)
    output, meta = facets_mod.extract_facets(KNEE_SCENARIO)

    assert captured["role"] == "facets"
    assert captured["schema"] is FacetOutput
    assert captured["user"] == KNEE_SCENARIO
    assert "Convert lakhs to rupees" in captured["system"]
    assert output.facts.age == 62
    assert output.facts.room_rent_per_day_inr == 7000
    assert output.facts.sum_insured_inr == 500000
    assert [f.facet_type for f in output.facets] == ["specific_waiting", "room_rent"]
    assert meta.model == "claude-haiku-5-5"


def test_facets_rejects_unknown_facet_type() -> None:
    bad = FACETS_JSON.replace('"specific_waiting"', '"waiting_stuff"')
    with pytest.raises(ValidationError):
        FacetOutput.model_validate_json(bad)


# ---------- pipeline ----------


def test_a0_makes_zero_llm_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a0 must not call the LLM")

    monkeypatch.setattr(facets_mod, "call_structured", boom)
    monkeypatch.setattr(pipeline_mod, "extract_facets", boom)
    embedded = _fake_embed(monkeypatch)
    conn = FakeConn([[("p:wording:A", "p:wording:A::0", 0.8), ("p:wording:B", "p:wording:B::0", 0.6)]])

    result = retrieve(KNEE_SCENARIO, "p", "a0", settings=load_settings(), conn=conn)  # type: ignore[arg-type]

    assert embedded == [KNEE_SCENARIO]
    assert result.setup == "a0"
    assert result.facts is None and result.facets is None
    assert result.llm_meta == []
    assert [r.clause_id for r in result.ranked] == ["p:wording:A", "p:wording:B"]
    assert list(result.per_facet) == [KNEE_SCENARIO]
    assert set(result.timings_ms) >= {"facets", "embed", "search", "merge", "total"}


def test_setup_a_runs_one_dense_search_per_facet_then_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(facets_mod, "call_structured", lambda *a, **k: (FacetOutput.model_validate_json(FACETS_JSON), _meta()))
    embedded = _fake_embed(monkeypatch)
    conn = FakeConn(
        [
            [("p:wording:A", "p:wording:A::0", 0.9), ("p:wording:B", "p:wording:B::0", 0.5)],
            [("p:wording:B", "p:wording:B::1", 0.8), ("p:wording:C", "p:wording:C::0", 0.7)],
        ]
    )

    result = retrieve(KNEE_SCENARIO, "p", "a", settings=load_settings(), conn=conn)  # type: ignore[arg-type]

    assert embedded == [
        "specific waiting period joint replacement 24 months",
        "room rent limit per day percentage of sum insured proportionate deduction",
    ]
    assert result.facts is not None and result.facts.age == 62
    assert result.facets is not None and len(result.facets) == 2
    assert [r.clause_id for r in result.ranked] == ["p:wording:A", "p:wording:B", "p:wording:C"]
    assert len(result.llm_meta) == 1
    assert len(conn.calls) == 2  # one dense SQL per facet, each scoped by policy_id
    assert all(params[1] == "p" for _, params in conn.calls)


def test_setup_a_keeps_at_most_max_facets(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings()
    seven = FacetOutput.model_validate_json(FACETS_JSON)
    seven.facets = seven.facets * 4  # 8 facets; config allows max_facets
    assert len(seven.facets) > settings.retrieval.max_facets
    monkeypatch.setattr(facets_mod, "call_structured", lambda *a, **k: (seven, _meta()))
    embedded = _fake_embed(monkeypatch)
    conn = FakeConn([[] for _ in range(settings.retrieval.max_facets)])

    result = retrieve(KNEE_SCENARIO, "p", "a", settings=settings, conn=conn)  # type: ignore[arg-type]

    assert len(embedded) == settings.retrieval.max_facets
    assert result.facets is not None and len(result.facets) == settings.retrieval.max_facets


def test_unknown_setup_is_rejected() -> None:
    with pytest.raises(ValueError):
        retrieve(KNEE_SCENARIO, "p", "z")  # type: ignore[arg-type]


# ---------- DB-backed ----------


@pytest.mark.db
def test_dense_search_returns_only_clauses_of_requested_policy() -> None:
    try:
        conn = connect(DEFAULT_DATABASE_URL)
    except psycopg.OperationalError as exc:  # pragma: no cover - depends on the local container
        pytest.skip(f"Postgres not reachable: {exc}")
    try:
        register_vector(conn)
        rng = np.random.default_rng(7)
        vector = rng.standard_normal(768).astype(np.float32)
        vector /= np.linalg.norm(vector)
        settings = load_settings()
        hits = search_dense(conn, vector, "hdfc-optima-secure", settings.retrieval.pool_k)
        assert hits, "the indexed policy should return clauses"
        assert len(hits) <= settings.retrieval.pool_k
        assert all(h.clause_id.startswith("hdfc-optima-secure:") for h in hits)
        assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
        assert len({h.clause_id for h in hits}) == len(hits)
    finally:
        conn.close()


# ---------- live (skipped by default; run manually with: uv run pytest -m live) ----------


@pytest.mark.live
def test_live_setup_a0_knee_scenario() -> None:
    result = retrieve(KNEE_SCENARIO, "hdfc-optima-secure", "a0")
    assert result.llm_meta == []
    assert len(result.ranked) > 0


@pytest.mark.live
def test_live_setup_a_knee_scenario() -> None:
    result = retrieve(KNEE_SCENARIO, "hdfc-optima-secure", "a")
    assert result.facts is not None
    assert result.facts.age == 62
    assert result.facets and len(result.facets) >= 2
    assert len(result.ranked) > 0
