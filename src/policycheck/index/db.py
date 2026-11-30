"""Database connection and schema helpers for the S7 index."""

from __future__ import annotations

from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
TABLES = ("policy", "clause", "chunk", "term_index", "unresolved_ref", "clause_edge")


def connect(database_url: str) -> psycopg.Connection:
    """Open a connection (autocommit off). The caller owns the transaction."""
    return psycopg.connect(database_url)


def apply_schema(conn: psycopg.Connection, schema_path: Path = SCHEMA_PATH) -> None:
    """Create the extension, tables and indexes (all statements are idempotent)."""
    conn.execute(schema_path.read_text(encoding="utf-8"))
    register_vector(conn)


def count_rows(conn: psycopg.Connection, table: str) -> int:
    """Row count of one of the index tables."""
    if table not in TABLES:
        raise ValueError(f"unknown table: {table}")
    row = conn.execute(f"select count(*) from {table}").fetchone()
    assert row is not None
    return int(row[0])
