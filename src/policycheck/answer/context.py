"""S9: clause rows from the DB, used as the only text the verdict LLM reads."""

from __future__ import annotations

from collections.abc import Sequence

import psycopg
from pydantic import BaseModel

from policycheck.retrieve.expand import Expansion


class ClauseRow(BaseModel):
    """The clause fields shown to the verdict model and to the user.

    via and evidence are set only for setup-d expansions (why the clause was added); has_inline_exception marks a
    clause whose own text carries an exception cue (E1).
    """

    clause_id: str
    heading: str
    text: str
    page_start: int
    page_end: int
    clause_type: str
    has_inline_exception: bool = False
    via: str | None = None
    evidence: str | None = None


def fetch_clauses(conn: psycopg.Connection, clause_ids: list[str]) -> dict[str, ClauseRow]:
    """Clause rows keyed by clause_id. Unknown ids are simply absent from the result."""
    if not clause_ids:
        return {}
    rows = conn.execute(
        "select clause_id, heading, text, page_start, page_end, clause_type, has_inline_exception "
        "from clause where clause_id = any(%s)",
        (list(clause_ids),),
    ).fetchall()
    found = [
        ClauseRow(
            clause_id=r[0],
            heading=r[1],
            text=r[2],
            page_start=r[3],
            page_end=r[4],
            clause_type=r[5],
            has_inline_exception=bool(r[6]),
        )
        for r in rows
    ]
    return {c.clause_id: c for c in found}


def context_rows(
    conn: psycopg.Connection, primary_ids: Sequence[str], expansions: Sequence[Expansion]
) -> list[ClauseRow]:
    """Primary clauses in rank order, then expansions (with via and evidence), skipping ids missing from the clause table."""
    expansion_ids = [e.clause_id for e in expansions if e.clause_id not in primary_ids]
    rows = fetch_clauses(conn, [*primary_ids, *expansion_ids])
    out = [rows[cid] for cid in primary_ids if cid in rows]
    for expansion in expansions:
        row = rows.get(expansion.clause_id)
        if row is not None and expansion.clause_id not in primary_ids:
            out.append(row.model_copy(update={"via": expansion.via_label(), "evidence": expansion.evidence}))
    return out
