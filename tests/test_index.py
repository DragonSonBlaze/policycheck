"""Tests for the S7 pgvector index: embeddings (mocked model), manifest selection and a DB round trip."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np
import psycopg
import pytest

from policycheck.config import DEFAULT_DATABASE_URL, load_settings
from policycheck.index import embed as embed_mod
from policycheck.index.db import apply_schema, connect, count_rows
from policycheck.index.load import CorpusRows, PolicyRow, load_corpus, select_policies
from policycheck.ingest.chunk import Chunk
from policycheck.ingest.fetch import ManifestRow
from policycheck.ingest.segment import Clause

DIM = 768


class RecordingModel:
    """Stands in for SentenceTransformer: records every text it is asked to encode."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], **kwargs: Any) -> np.ndarray:
        self.calls.append(list(texts))
        return np.zeros((len(texts), DIM), dtype=np.float32)


def test_query_prefix_is_applied_only_to_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings()
    created: list[RecordingModel] = []

    def fake_constructor(*args: Any, **kwargs: Any) -> RecordingModel:
        model = RecordingModel(*args, **kwargs)
        created.append(model)
        return model

    monkeypatch.setattr(embed_mod, "SentenceTransformer", fake_constructor)
    embed_mod._load_model.cache_clear()
    try:
        model = embed_mod.get_model(settings)
        passages = embed_mod.embed_passages(["Room rent is capped at 1% of sum insured."], settings, model=model)
        query = embed_mod.embed_query("room rent limit per day", settings, model=model)
    finally:
        embed_mod._load_model.cache_clear()

    prefix = settings.embedding.query_prefix
    assert prefix == "Represent this sentence for searching relevant passages: "
    assert len(created) == 1
    assert created[0].calls[0] == ["Room rent is capped at 1% of sum insured."]
    assert created[0].calls[1] == [prefix + "room rent limit per day"]
    assert not created[0].calls[0][0].startswith(prefix)
    assert passages.shape == (1, DIM)
    assert query.shape == (DIM,)


def test_device_is_mps_when_available_else_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embed_mod.torch.backends.mps, "is_available", lambda: True)
    assert embed_mod.pick_device() == "mps"
    monkeypatch.setattr(embed_mod.torch.backends.mps, "is_available", lambda: False)
    assert embed_mod.pick_device() == "cpu"


def test_select_policies_keeps_ok_rows_and_one_per_policy() -> None:
    def row(policy_id: str, doc_type: str, status: str, uin: str) -> ManifestRow:
        return ManifestRow(
            policy_id=policy_id,
            insurer="Insurer",
            product="Product",
            doc_type=doc_type,
            uin=uin,
            file=f"raw/{policy_id}_{doc_type}.pdf",
            sha256="abc",
            source_url="https://example.invalid/x.pdf",
            downloaded="2026-11-29",
            status=status,
        )

    rows = [
        row("cis-first", "cis", "ok-uin-differs-from-wording", "CIS-UIN"),
        row("cis-first", "wording", "ok", "WORD-UIN"),
        row("deferred", "wording", "deferred-v2 (502)", ""),
        row("cis-only", "cis", "ok-manual-download", "CIS-ONLY"),
    ]
    policies = select_policies(rows)
    by_id = {p.policy_id: p for p in policies}
    assert sorted(by_id) == ["cis-first", "cis-only"]
    assert by_id["cis-first"].uin == "WORD-UIN"


def _clause(clause_id: str) -> Clause:
    return Clause(
        clause_id=clause_id,
        policy_id="test-policy",
        doc_type="wording",
        section_no=clause_id.split(":")[-1],
        section_path=clause_id.split(":")[-1],
        heading=clause_id.split(":")[-1],
        text=f"Text of {clause_id}",
        page_start=1,
        page_end=1,
        clause_type="benefit",
    )


def _unit(i: int, j: int | None = None, w: float = 1.0) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    if j is not None:
        v[j] = w
    return v / np.linalg.norm(v)


@pytest.mark.db
def test_cosine_order_in_temporary_schema() -> None:
    # Pinned to the docker-compose container: other tests may set DATABASE_URL in os.environ.
    url = DEFAULT_DATABASE_URL
    try:
        conn = connect(url)
    except psycopg.OperationalError as exc:  # pragma: no cover - depends on the local container
        pytest.skip(f"Postgres not reachable: {exc}")

    schema = f"s7_test_{uuid.uuid4().hex[:8]}"
    clauses = [_clause("test-policy:wording:a"), _clause("test-policy:wording:b"), _clause("test-policy:wording:c")]
    # Vectors: a = e0, b = e1, c = (e0 + e1)/sqrt(2). The query is close to e0, so the order is a, c, b.
    vectors = np.stack([_unit(0), _unit(1), _unit(0, 1)])
    chunks = [
        Chunk(
            chunk_id=f"{cl.clause_id}::0",
            clause_id=cl.clause_id,
            policy_id=cl.policy_id,
            doc_type=cl.doc_type,
            ord=0,
            text=cl.text,
            page_start=1,
            page_end=1,
        )
        for cl in clauses
    ]
    rows = CorpusRows(
        policies=[PolicyRow("test-policy", "Insurer", "Product", "UIN", "https://example.invalid", "abc")],
        clauses=clauses,
        chunks=chunks,
        terms=[],
        unresolved=[],
    )
    query = _unit(0, 1, 0.1)
    try:
        conn.execute(f"create schema {schema}")
        conn.execute(f"set search_path to {schema}, public")
        apply_schema(conn)
        load_corpus(conn, rows, vectors)
        load_corpus(conn, rows, vectors)  # second load must leave the same counts (idempotent)
        assert count_rows(conn, "clause") == 3
        assert count_rows(conn, "chunk") == 3

        order = [
            r[0]
            for r in conn.execute(
                "select clause_id from chunk order by embedding <=> %s",
                (query,),
            ).fetchall()
        ]
        assert order == ["test-policy:wording:a", "test-policy:wording:c", "test-policy:wording:b"]
    finally:
        conn.rollback()
        conn.execute(f"drop schema if exists {schema} cascade")
        conn.commit()
        conn.close()
