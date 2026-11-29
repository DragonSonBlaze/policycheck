"""S10: label helper. Lists candidate clauses for a phrase so Manav can pick gold clause ids quickly.

Two lists: dense (bge query embedding, the same path as retrieval) and keyword (case-insensitive ILIKE on each
word of 4+ letters, ranked by how many of those words the clause contains). No LLM call.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import psycopg

from policycheck.config import Settings
from policycheck.index.embed import embed_query
from policycheck.retrieve.dense import search_dense

TOP_N = 15
SNIPPET_CHARS = 200
KEYWORD_RE = re.compile(r"[A-Za-z]{4,}")


@dataclass(frozen=True)
class Candidate:
    """One clause in the helper output."""

    clause_id: str
    section_path: str
    clause_type: str
    page_start: int
    page_end: int
    text: str


def keywords(phrase: str) -> list[str]:
    """Distinct lowercase words of 4+ letters, in order of first appearance."""
    seen: dict[str, None] = {}
    for word in KEYWORD_RE.findall(phrase):
        seen.setdefault(word.lower(), None)
    return list(seen)


def _to_candidates(conn: psycopg.Connection, clause_ids: list[str]) -> list[Candidate]:
    """Clause rows for the ids, in the order given."""
    if not clause_ids:
        return []
    rows = conn.execute(
        "select clause_id, section_path, clause_type, page_start, page_end, text from clause "
        "where clause_id = any(%s)",
        (clause_ids,),
    ).fetchall()
    by_id = {str(r[0]): Candidate(str(r[0]), r[1], r[2], r[3], r[4], r[5]) for r in rows}
    return [by_id[cid] for cid in clause_ids if cid in by_id]


def dense_candidates(
    conn: psycopg.Connection,
    phrase: str,
    policy_id: str,
    settings: Settings,
    embed_model: object | None = None,
) -> list[Candidate]:
    """Top TOP_N clauses by dense similarity to the phrase (query prefix applied, as in retrieval)."""
    vector = embed_query(phrase, settings, model=embed_model)
    hits = search_dense(conn, vector, policy_id, settings.retrieval.pool_k)
    return _to_candidates(conn, [h.clause_id for h in hits][:TOP_N])


def keyword_candidates(conn: psycopg.Connection, phrase: str, policy_id: str) -> list[Candidate]:
    """Top TOP_N clauses of one policy by the number of keyword words (4+ letters) they contain (ILIKE)."""
    words = keywords(phrase)
    if not words:
        return []
    patterns = [f"%{w}%" for w in words]
    count_expr = " + ".join("(text ilike %s)::int" for _ in words)
    where_expr = " or ".join("text ilike %s" for _ in words)
    sql = (
        f"select clause_id from clause where policy_id = %s and ({where_expr}) "
        f"order by ({count_expr}) desc, clause_id limit %s"
    )
    rows = conn.execute(sql, [policy_id, *patterns, *patterns, TOP_N]).fetchall()
    return _to_candidates(conn, [str(r[0]) for r in rows])


def clause_by_id(conn: psycopg.Connection, clause_id: str) -> Candidate | None:
    """One full clause, or None when the id is unknown."""
    found = _to_candidates(conn, [clause_id])
    return found[0] if found else None


def _pages(c: Candidate) -> str:
    return f"p.{c.page_start}" if c.page_start == c.page_end else f"pp.{c.page_start}-{c.page_end}"


def format_candidate(rank: int, c: Candidate) -> str:
    snippet = " ".join(c.text.split())[:SNIPPET_CHARS]
    return f"{rank:>2}. {c.clause_id} | {c.section_path} | {c.clause_type} | {_pages(c)} | {snippet}"


def format_listing(title: str, candidates: list[Candidate]) -> str:
    if not candidates:
        return f"{title}: no results"
    lines = [f"{title} (top {len(candidates)}):"]
    lines += [format_candidate(i, c) for i, c in enumerate(candidates, start=1)]
    return "\n".join(lines)


def format_full(c: Candidate) -> str:
    return f"{c.clause_id}\npath: {c.section_path}\ntype: {c.clause_type}\npage: {_pages(c)}\n\n{c.text}"
