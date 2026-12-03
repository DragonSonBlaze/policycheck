"""V2 sparse search: per-policy BM25 over clauses, header in the document text, cache keyed by corpus version.
The database is replaced by a small fake that answers the two SQL statements the module runs."""

from __future__ import annotations

from typing import Any

import pytest

from policycheck.config import load_settings
from policycheck.retrieve import sparse as sparse_mod

CLAUSES = {
    # clause_id: (product, section_path, heading, text)
    "pol:wording:C.1": ("Plan X", "C > C.1", "Waiting Periods", "Pre-existing disease waiting period is 36 months."),
    "pol:wording:Excl02": ("Plan X", "C > Excl02", "Specified waiting", "Joint replacement waits 24 months."),
    "pol:wording:D.1": ("Plan X", "D > D.1", "Room rent", "Room rent is capped at 1% of sum insured."),
    "pol:cis:row1": ("Plan X", "CIS > row1", "Table row", "Knee surgery 24 months"),  # a table row is a valid hit
}


class FakeResult:
    def __init__(self, rows: list[tuple]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple]:
        return self._rows


class FakeConn:
    """Answers VERSION_SQL and DOCS_SQL from CLAUSES. `lengths` lets a test change a clause's length."""

    def __init__(self, clauses: dict[str, tuple[str, str, str, str]]) -> None:
        self.clauses = clauses
        self.docs_queries = 0

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> FakeResult:
        if sql == sparse_mod.VERSION_SQL:
            return FakeResult([(cid, len(row[3])) for cid, row in sorted(self.clauses.items())])
        if sql == sparse_mod.DOCS_SQL:
            self.docs_queries += 1
            return FakeResult([(cid, *row) for cid, row in sorted(self.clauses.items())])
        raise AssertionError(f"unexpected SQL: {sql[:40]}")


@pytest.fixture(autouse=True)
def fresh_cache() -> None:
    sparse_mod.clear_cache()


def test_document_text_uses_the_chunk_header() -> None:
    assert sparse_mod.doc_text("Plan X", "C > C.1", "Waiting", "body") == "Plan X | C > C.1 | Waiting\nbody"


def test_search_returns_ranked_clause_ids_with_scores_and_ranks() -> None:
    conn = FakeConn(CLAUSES)
    hits = sparse_mod.sparse_search("joint replacement", "pol", k=10, conn=conn, settings=load_settings())
    assert [cid for cid, _, _ in hits] == ["pol:wording:Excl02"]
    assert hits[0][1] > 0 and hits[0][2] == 1


def test_table_rows_and_every_clause_type_are_searchable() -> None:
    conn = FakeConn(CLAUSES)
    hits = sparse_mod.sparse_search("knee surgery", "pol", k=10, conn=conn, settings=load_settings())
    assert [cid for cid, _, _ in hits] == ["pol:cis:row1"]


def test_header_terms_are_searchable() -> None:
    """The product name and heading are part of the document text, as they are in the chunks."""
    conn = FakeConn(CLAUSES)
    hits = sparse_mod.sparse_search("room rent", "pol", k=1, conn=conn, settings=load_settings())
    assert hits[0][0] == "pol:wording:D.1"
    # The product name is in every header, so it matches every clause of the policy.
    plan = sparse_mod.sparse_search("plan", "pol", k=10, conn=FakeConn(CLAUSES), settings=load_settings())
    assert len(plan) == len(CLAUSES)
    assert sparse_mod.sparse_search("waiting", "pol", k=10, conn=conn, settings=load_settings())[0][0] == "pol:wording:C.1"


def test_index_is_cached_per_corpus_version_and_rebuilt_when_a_clause_changes() -> None:
    settings = load_settings()
    conn = FakeConn(dict(CLAUSES))
    sparse_mod.sparse_search("room", "pol", conn=conn, settings=settings)
    sparse_mod.sparse_search("room", "pol", conn=conn, settings=settings)
    assert conn.docs_queries == 1  # second call reused the cached index

    first = sparse_mod.load_index("pol", conn=conn, settings=settings).corpus_version
    conn.clauses["pol:wording:D.1"] = ("Plan X", "D > D.1", "Room rent", "Room rent is capped at two percent of sum insured.")
    rebuilt = sparse_mod.load_index("pol", conn=conn, settings=settings)
    assert conn.docs_queries == 2
    assert rebuilt.corpus_version != first


def test_stale_version_is_dropped_from_the_cache() -> None:
    settings = load_settings()
    conn = FakeConn(dict(CLAUSES))
    sparse_mod.load_index("pol", conn=conn, settings=settings)
    conn.clauses["pol:wording:C.1"] = ("Plan X", "C > C.1", "Waiting Periods", "Changed text.")
    sparse_mod.load_index("pol", conn=conn, settings=settings)
    assert len([k for k in sparse_mod._CACHE if k[0] == "pol"]) == 1


def test_corpus_version_depends_on_ids_and_lengths_only() -> None:
    assert sparse_mod.corpus_version([("a", 3), ("b", 4)]) == sparse_mod.corpus_version([("a", 3), ("b", 4)])
    assert sparse_mod.corpus_version([("a", 3), ("b", 4)]) != sparse_mod.corpus_version([("a", 3), ("b", 5)])
    assert sparse_mod.corpus_version([("a", 3)]) != sparse_mod.corpus_version([("c", 3)])
