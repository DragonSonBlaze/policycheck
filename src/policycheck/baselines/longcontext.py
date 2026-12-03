"""Long-context baseline (setup lc). No retrieval: every wording clause of the policy, in document order, goes into one
cached user block. The verdict prompt and schema are the same as every other setup; citations are clause ids."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg

from policycheck.answer.context import ClauseRow, fetch_clauses
from policycheck.answer.verdict import clause_block

POLICY_HEADER = "Policy clauses (the only text you may rely on):"
CLAIM_HEADER = "Claim described by the user:"
FACTS_NOTE = "not available (setup lc: no facets call, no retrieval)"


def wording_clause_ids(conn: psycopg.Connection, policy_id: str) -> list[str]:
    """Clause ids of the policy's wording (CIS rows are summaries and are not in the long context)."""
    rows = conn.execute(
        "select clause_id from clause where policy_id = %s and doc_type = 'wording'", (policy_id,)
    ).fetchall()
    return [str(row[0]) for row in rows]


def document_order(clause_ids: Sequence[str], processed_file: Path | None) -> list[str]:
    """clause_ids in the order of data/processed/clauses.jsonl (the segmenter's document order). Ids the file does not
    list, or every id when the file is missing, follow in page-then-id order (the DB has no ordinal column)."""
    wanted = list(dict.fromkeys(clause_ids))
    position: dict[str, int] = {}
    if processed_file is not None and processed_file.is_file():
        with processed_file.open(encoding="utf-8") as fh:
            for index, line in enumerate(fh):
                if line.strip():
                    position.setdefault(json.loads(line)["clause_id"], index)
    listed = sorted((cid for cid in wanted if cid in position), key=lambda cid: position[cid])
    unlisted = sorted(cid for cid in wanted if cid not in position)
    return [*listed, *unlisted]


def policy_rows(conn: psycopg.Connection, policy_id: str, processed_file: Path | None) -> list[ClauseRow]:
    """Every wording clause of the policy as a ClauseRow, in document order."""
    ids = document_order(wording_clause_ids(conn, policy_id), processed_file)
    found = fetch_clauses(conn, ids)
    return [found[cid] for cid in ids if cid in found]


def policy_user_blocks(scenario: str, rows: Sequence[ClauseRow]) -> list[dict[str, Any]]:
    """The user message as two content blocks. The first holds the whole policy and is marked with cache_control, so
    every question on the same policy reads it from the provider cache (the system prompt is the stable prefix)."""
    clauses = "\n\n".join(clause_block(row) for row in rows)
    return [
        {
            "type": "text",
            "text": f"{POLICY_HEADER}\n{clauses}\n",
            "cache_control": {"type": "ephemeral"},
        },
        {
            "type": "text",
            "text": f"{CLAIM_HEADER}\n{scenario}\n\nFacts (JSON):\n{FACTS_NOTE}\n",
        },
    ]

