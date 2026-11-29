"""S9: clause rows from the DB, used as the only text the verdict LLM reads."""

from __future__ import annotations

import psycopg
from pydantic import BaseModel


class ClauseRow(BaseModel):
    """The clause fields shown to the verdict model and to the user."""

    clause_id: str
    heading: str
    text: str
    page_start: int
    page_end: int
    clause_type: str


def fetch_clauses(conn: psycopg.Connection, clause_ids: list[str]) -> dict[str, ClauseRow]:
    """Clause rows keyed by clause_id. Unknown ids are simply absent from the result."""
    if not clause_ids:
        return {}
    rows = conn.execute(
        "select clause_id, heading, text, page_start, page_end, clause_type "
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
        )
        for r in rows
    ]
    return {c.clause_id: c for c in found}
