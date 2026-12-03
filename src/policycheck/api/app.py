"""P4: FastAPI app. Run with: uv run uvicorn policycheck.api.app:app --reload --port 8000

Routes: GET /api/policies, GET /api/clause/{clause_id}, POST /api/ask (SSE stage events), POST /api/compare.
Blocking work runs in the threadpool (sync routes and the sync event generator), so each stage is flushed as it ends.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Literal

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from policycheck.api.ask import Event, answer_events
from policycheck.config import load_settings
from policycheck.index.db import connect
from policycheck.retrieve.facets import FacetOutput

app = FastAPI(title="PolicyCheck API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

SetupName = Literal["a0", "a", "b", "c", "d", "s"]


class AskRequest(BaseModel):
    policy_id: str
    scenario: str = Field(min_length=1)
    setup: SetupName = "d"
    facets: FacetOutput | None = None
    nocache: bool = False


class CompareRequest(BaseModel):
    policy_ids: list[str] = Field(min_length=1)
    scenario: str = Field(min_length=1)
    setup: SetupName = "d"


class CompareRow(BaseModel):
    policy_id: str
    verdict: str | None = None
    confidence: str | None = None
    payable_inr: int | None = None
    key_clauses: list[str] = Field(default_factory=list)
    error: str | None = None


def _db() -> psycopg.Connection:
    conn = connect(load_settings().database_url)
    register_vector(conn)
    return conn


def _policy_exists(policy_id: str) -> bool:
    conn = _db()
    try:
        return conn.execute("select 1 from policy where policy_id = %s", (policy_id,)).fetchone() is not None
    finally:
        conn.close()


def _sse(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _sse_stream(events: Iterator[Event]) -> Iterator[str]:
    for name, data in events:
        yield _sse(name, data)


@app.get("/api/policies")
def list_policies() -> list[dict[str, str]]:
    conn = _db()
    try:
        rows = conn.execute("select policy_id, insurer, product, uin from policy order by policy_id").fetchall()
    finally:
        conn.close()
    return [{"policy_id": r[0], "insurer": r[1], "product": r[2], "uin": r[3]} for r in rows]


@app.get("/api/clause/{clause_id:path}")
def get_clause(clause_id: str) -> dict[str, Any]:
    conn = _db()
    try:
        row = conn.execute(
            "select clause_id, heading, section_path, page_start, page_end, clause_type, text "
            "from clause where clause_id = %s",
            (clause_id,),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail=f"unknown clause: {clause_id}")
    return {
        "id": row[0],
        "heading": row[1],
        "section_path": row[2],
        "pages": [row[3], row[4]],
        "clause_type": row[5],
        "text": row[6],
    }


@app.post("/api/ask")
def ask(req: AskRequest) -> StreamingResponse:
    if not _policy_exists(req.policy_id):
        raise HTTPException(status_code=404, detail=f"unknown policy_id: {req.policy_id}")
    events = answer_events(req.policy_id, req.scenario, req.setup, req.facets, req.nocache)
    return StreamingResponse(
        _sse_stream(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _row_from_events(policy_id: str, events: list[Event]) -> CompareRow:
    row = CompareRow(policy_id=policy_id)
    for name, data in events:
        if name == "error":
            row.error = str(data.get("message", "error"))
        elif name == "verdict":
            row.verdict = data["verdict"]
            row.confidence = data["confidence"]["level"]
            row.key_clauses = list(
                dict.fromkeys(f["clause_id"] for f in data["findings"] if f.get("status") == "verified")
            )
        elif name == "cost":
            row.payable_inr = data.get("payable_inr")
    return row


@app.post("/api/compare")
def compare(req: CompareRequest) -> list[CompareRow]:
    for policy_id in req.policy_ids:
        if not _policy_exists(policy_id):
            raise HTTPException(status_code=404, detail=f"unknown policy_id: {policy_id}")
    rows: list[CompareRow] = []
    for policy_id in req.policy_ids:
        events = list(answer_events(policy_id, req.scenario, req.setup))
        rows.append(_row_from_events(policy_id, events))
    return rows
