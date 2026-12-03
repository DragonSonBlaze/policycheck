"""S10 label helper tests: keyword words, keyword ranking and dense top list against the real DB, formatting."""

from __future__ import annotations

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector

from policycheck.config import DEFAULT_DATABASE_URL, load_settings
from policycheck.eval.labelhelper import (
    Candidate,
    bm25_candidates,
    clause_by_id,
    dense_candidates,
    format_candidate,
    format_full,
    format_listing,
    query_tokens,
)
from policycheck.index.db import connect

POLICY = "hdfc-optima-secure"
PHRASE = "knee replacement waiting period"


@pytest.fixture
def db() -> psycopg.Connection:
    try:
        conn = connect(DEFAULT_DATABASE_URL)
    except psycopg.OperationalError as exc:  # pragma: no cover - depends on the local container
        pytest.skip(f"Postgres not reachable: {exc}")
    register_vector(conn)
    yield conn
    conn.close()


def test_query_tokens_are_the_index_tokens_without_repeats() -> None:
    assert query_tokens("Knee replacement, knee pre-existing 30 days") == [
        "knee", "replacement", "preexisting", "30", "day",
    ]


def test_bm25_list_is_ranked_by_score_and_stays_in_the_policy(db: psycopg.Connection) -> None:
    hits = bm25_candidates(db, PHRASE, POLICY, load_settings())
    assert 0 < len(hits) <= 15
    assert len({c.clause_id for c in hits}) == len(hits)
    assert all(c.clause_id.startswith(f"{POLICY}:") for c in hits)


def test_bm25_puts_waiting_period_clauses_first_not_grace_period(db: psycopg.Connection) -> None:
    """Before V2 the keyword count returned Grace Period, Migration and Portability first. BM25 weights the rarer
    words, so the waiting-period clauses lead."""
    top5 = [c.clause_id for c in bm25_candidates(db, PHRASE, POLICY, load_settings())[:5]]
    assert f"{POLICY}:wording:A.g2.30" in top5  # "Waiting Period" definition
    # Specified-disease waiting period: either the Excl02 rule itself or, since list grids became per-cell
    # list items (review fix R4), its "Joint replacement surgeries" item, which is PART_OF Excl02.
    specified_wp = {f"{POLICY}:wording:Excl02", f"{POLICY}:wording:C.t7i14"}
    assert specified_wp & set(top5)
    assert f"{POLICY}:wording:A.17" not in top5  # Grace Period


class _FakeEncoder:
    """Deterministic stand-in for the bge model: a fixed unit vector per input text (no model download)."""

    def encode(self, texts, **_kwargs):  # noqa: ANN001, ANN201
        rows = []
        for text in texts:
            rng = np.random.default_rng(sum(map(ord, text)))
            vec = rng.standard_normal(768).astype(np.float32)
            rows.append(vec / np.linalg.norm(vec))
        return np.vstack(rows)


def test_dense_list_has_at_most_fifteen_clauses_of_the_policy(db: psycopg.Connection) -> None:
    hits = dense_candidates(db, PHRASE, POLICY, load_settings(), embed_model=_FakeEncoder())
    assert 0 < len(hits) <= 15
    assert all(c.clause_id.startswith(f"{POLICY}:") for c in hits)


def test_show_returns_full_clause_and_none_for_unknown_id(db: psycopg.Connection) -> None:
    (clause_id,) = db.execute("select clause_id from clause where policy_id = %s order by clause_id limit 1", (POLICY,)).fetchone()
    clause = clause_by_id(db, clause_id)
    assert clause is not None and clause.clause_id == clause_id
    assert clause_by_id(db, f"{POLICY}:wording:NOPE.0") is None
    assert format_full(clause).startswith(clause_id)


def test_candidate_line_has_id_path_type_page_and_short_snippet() -> None:
    long_text = "word " * 100
    cand = Candidate("p:wording:B.1", "B.1 > B.1.2", "benefit", 12, 13, long_text)
    line = format_candidate(3, cand)
    assert line.startswith(" 3. p:wording:B.1 | B.1 > B.1.2 | benefit | pp.12-13 | ")
    assert len(line.split(" | ")[-1]) == 200


def test_empty_listing_says_no_results() -> None:
    assert format_listing("DENSE", []) == "DENSE: no results"
