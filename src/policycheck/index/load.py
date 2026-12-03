"""S7: idempotent rebuild of the Postgres index from data/processed/*.jsonl and data/manifest.csv.

The rebuild runs in ONE transaction: schema (idempotent), truncate, then inserts. Any failure rolls
everything back, so the tables are never left half loaded.
"""

from __future__ import annotations

import csv
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from policycheck.config import Settings
from policycheck.index.db import TABLES, apply_schema, connect, count_rows
from policycheck.index.embed import embed_passages, get_model
from policycheck.ingest.chunk import Chunk
from policycheck.ingest.fetch import ManifestRow, load_manifest
from policycheck.ingest.link import Edge
from policycheck.ingest.refs import TermEntry, Unresolved
from policycheck.ingest.segment import Clause

OK_STATUS_PREFIX = "ok"
CHUNKS_FILE = "chunks.jsonl"
EDGES_FILE = "edges.jsonl"


@dataclass
class PolicyRow:
    policy_id: str
    insurer: str
    product: str
    uin: str
    source_url: str
    sha256: str


@dataclass
class CorpusRows:
    """Everything that goes into the index, except the embeddings."""

    policies: list[PolicyRow] = field(default_factory=list)
    clauses: list[Clause] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    terms: list[TermEntry] = field(default_factory=list)
    unresolved: list[Unresolved] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)


def select_policies(rows: Iterable[ManifestRow]) -> list[PolicyRow]:
    """One policy row per policy_id from manifest rows whose status starts with "ok".

    The wording row is preferred (its uin and sha256 describe the policy); a CIS row is used only when no
    wording row is ok.
    """
    chosen: dict[str, ManifestRow] = {}
    for row in rows:
        if not row.status.startswith(OK_STATUS_PREFIX):
            continue
        current = chosen.get(row.policy_id)
        if current is None or (row.doc_type == "wording" and current.doc_type != "wording"):
            chosen[row.policy_id] = row
    return [
        PolicyRow(
            policy_id=row.policy_id,
            insurer=row.insurer,
            product=row.product,
            uin=row.uin,
            source_url=row.source_url,
            sha256=row.sha256,
        )
        for row in chosen.values()
    ]


def _read_jsonl(path: Path, model: type[Any]) -> list[Any]:
    with path.open("r", encoding="utf-8") as fh:
        return [model.model_validate(json.loads(line)) for line in fh if line.strip()]


def _read_terms(path: Path) -> list[TermEntry]:
    return _read_jsonl(path, TermEntry)


def _read_unresolved(path: Path) -> list[Unresolved]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [
            Unresolved(
                clause_id=row["clause_id"],
                policy_id=row["policy_id"],
                doc_type=row["doc_type"],
                ref_type=row["ref_type"],
                raw=row["raw"],
                reason=row["reason"],
            )
            for row in csv.DictReader(fh)
        ]


def read_corpus(settings: Settings) -> CorpusRows:
    """Read the processed files and the manifest from the paths in config.yaml."""
    processed = settings.resolve_path(settings.paths.processed)
    manifest = settings.resolve_path(settings.paths.raw).parent / "manifest.csv"
    return CorpusRows(
        policies=select_policies(load_manifest(manifest)),
        clauses=_read_jsonl(processed / "clauses.jsonl", Clause),
        chunks=_read_jsonl(processed / CHUNKS_FILE, Chunk),
        terms=_read_terms(processed / "term_index.jsonl"),
        unresolved=_read_unresolved(processed / "unresolved_refs.csv"),
        edges=_read_jsonl(processed / EDGES_FILE, Edge),
    )


def _insert_policies(cur: psycopg.Cursor[Any], rows: list[PolicyRow]) -> None:
    cur.executemany(
        "insert into policy (policy_id, insurer, product, uin, source_url, sha256) "
        "values (%s, %s, %s, %s, %s, %s)",
        [(p.policy_id, p.insurer, p.product, p.uin, p.source_url, p.sha256) for p in rows],
    )


def _insert_clauses(cur: psycopg.Cursor[Any], clauses: list[Clause]) -> None:
    cur.executemany(
        "insert into clause (clause_id, policy_id, doc_type, section_no, section_path, heading, text, "
        "page_start, page_end, clause_type, defines_term, refs_raw, refs_out, has_inline_exception) "
        "values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
        [
            (
                c.clause_id,
                c.policy_id,
                c.doc_type,
                c.section_no,
                c.section_path,
                c.heading,
                c.text,
                c.page_start,
                c.page_end,
                c.clause_type,
                c.defines_term,
                Jsonb([r.model_dump() for r in c.refs_raw]),
                list(c.refs_out),
                c.has_inline_exception,
            )
            for c in clauses
        ],
    )


def _insert_chunks(cur: psycopg.Cursor[Any], chunks: list[Chunk], vectors: np.ndarray) -> None:
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} embeddings")
    cur.executemany(
        "insert into chunk (chunk_id, clause_id, ord, text, embedding) values (%s, %s, %s, %s, %s)",
        [
            (ch.chunk_id, ch.clause_id, ch.ord, ch.text, vectors[i])
            for i, ch in enumerate(chunks)
        ],
    )


def _insert_terms(cur: psycopg.Cursor[Any], terms: list[TermEntry]) -> None:
    cur.executemany(
        "insert into term_index (policy_id, term_norm, term, clause_id) values (%s, %s, %s, %s)",
        [(t.policy_id, t.term_norm, t.term, t.clause_id) for t in terms],
    )


def _insert_edges(cur: psycopg.Cursor[Any], edges: list[Edge]) -> None:
    cur.executemany(
        "insert into clause_edge (src, dst, type, evidence, method, confidence) values (%s, %s, %s, %s, %s, %s)",
        [(e.src, e.dst, e.type, e.evidence, e.method, e.confidence) for e in edges],
    )


def _insert_unresolved(cur: psycopg.Cursor[Any], rows: list[Unresolved]) -> None:
    cur.executemany(
        "insert into unresolved_ref (clause_id, policy_id, doc_type, ref_type, raw, reason) "
        "values (%s, %s, %s, %s, %s, %s)",
        [(u.clause_id, u.policy_id, u.doc_type, u.ref_type, u.raw, u.reason) for u in rows],
    )


def load_corpus(conn: psycopg.Connection, rows: CorpusRows, vectors: np.ndarray) -> None:
    """Truncate the index tables and insert all rows. Does not commit: the caller owns the transaction.

    The connection must already have the vector type registered (see db.apply_schema).
    """
    with conn.cursor() as cur:
        cur.execute(f"truncate {', '.join(TABLES)} restart identity cascade")
        _insert_policies(cur, rows.policies)
        _insert_clauses(cur, rows.clauses)
        _insert_chunks(cur, rows.chunks, vectors)
        _insert_terms(cur, rows.terms)
        _insert_unresolved(cur, rows.unresolved)
        _insert_edges(cur, rows.edges)


def expected_counts(rows: CorpusRows) -> dict[str, int]:
    """Row counts the tables must reach, from the input files."""
    return {
        "policy": len(rows.policies),
        "clause": len(rows.clauses),
        "chunk": len(rows.chunks),
        "term_index": len(rows.terms),
        "unresolved_ref": len(rows.unresolved),
        "clause_edge": len(rows.edges),
    }


@dataclass(frozen=True)
class RebuildResult:
    counts: dict[str, int]
    expected: dict[str, int]
    embed_seconds: float


def rebuild(settings: Settings) -> RebuildResult:
    """Embed every chunk and rebuild the whole index in one transaction."""
    rows = read_corpus(settings)
    model = get_model(settings)
    started = time.perf_counter()
    vectors = embed_passages([ch.text for ch in rows.chunks], settings, model=model)
    embed_seconds = time.perf_counter() - started

    with connect(settings.database_url) as conn:
        apply_schema(conn)
        load_corpus(conn, rows, vectors)
        counts = {table: count_rows(conn, table) for table in TABLES}
    return RebuildResult(counts=counts, expected=expected_counts(rows), embed_seconds=embed_seconds)
