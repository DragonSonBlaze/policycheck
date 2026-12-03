"""Agentic reference-following baseline (setup agent).

Starts from setup c's primary clauses and lets the verdict model look up more clauses with two tools. The loop is
manual: each turn goes through llm.client.create_turn (model, caching and usage logging as for every call), tool
results come back in ONE user message, tool_choice is "auto", and at most max_calls tool calls run. The verdict itself
is produced afterwards by the ordinary structured call over the primary clauses plus the clauses the loop fetched.

Lookup and search are injected, so the loop can be tested without the database.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from policycheck.llm.client import CallMeta, ToolTurn, create_turn

AGENT_SYSTEM = (
    "You are checking one health-insurance claim against the clauses of one policy wording. "
    "The primary clauses are given in the first message. Use get_clause to read the full text of a clause that a "
    "primary clause refers to (a definition, an exception, a limit, a waiting period), and search_clauses to find "
    "clauses by subject. Look up only what you need. Stop calling tools when you have enough; do not write the verdict."
)
GET_CLAUSE = "get_clause"
SEARCH_CLAUSES = "search_clauses"
SEARCH_TOP = 5
CAP_MESSAGE = "Tool call limit reached. No further lookups; the clauses you have are the ones you may rely on."

TOOLS: list[dict[str, Any]] = [
    {
        "name": GET_CLAUSE,
        "description": "Return the full text of one clause of this policy, given its clause_id.",
        "input_schema": {
            "type": "object",
            "properties": {"clause_id": {"type": "string", "description": "A clause_id, e.g. hdfc-optima-secure:wording:B.2.3"}},
            "required": ["clause_id"],
        },
    },
    {
        "name": SEARCH_CLAUSES,
        "description": f"Search this policy's clauses by query text. Returns the top {SEARCH_TOP} clause ids with headings.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Words describing the clause you need."}},
            "required": ["query"],
        },
    },
]

# Injected by the runner: clause_id -> full text (None when the clause is not in this policy), and query -> top hits
# as (clause_id, heading).
Lookup = Callable[[str], str | None]
Search = Callable[[str], list[tuple[str, str]]]


class ToolCall(BaseModel):
    """One tool call the model made. result_chars is the size of what it was given back."""

    name: str
    input: dict[str, Any]
    result_chars: int
    found: bool | None = None


class ToolLoopResult(BaseModel):
    """What the loop did: the calls, the clauses fetched with get_clause, the usage of each turn, and the stop reason."""

    calls: list[ToolCall] = Field(default_factory=list)
    fetched_ids: list[str] = Field(default_factory=list)
    metas: list[CallMeta] = Field(default_factory=list)
    latency_ms: float = 0.0
    stop_reason: str | None = None
    cap_reached: bool = False


def run_tool_loop(
    first_message: str,
    *,
    lookup: Lookup,
    search: Search,
    max_calls: int,
    system: str = AGENT_SYSTEM,
    turn: Callable[..., ToolTurn] = create_turn,
    model_role: str = "verdict",
) -> ToolLoopResult:
    """Run the tool loop until the model stops calling tools, or max_calls tool calls have run.

    Each tool_use block of a turn gets a tool_result in one user message. Calls past the cap are not executed; they get
    CAP_MESSAGE, and the loop ends without another model call."""
    result = ToolLoopResult()
    messages: list[dict[str, Any]] = [{"role": "user", "content": first_message}]
    response = _turn(turn, model_role, system, messages)
    _record(result, response)
    while response.stop_reason == "tool_use":
        blocks = [b for b in response.content if b.get("type") == "tool_use"]
        if not blocks:
            break
        messages.append({"role": "assistant", "content": response.content})
        results: list[dict[str, Any]] = []
        for block in blocks:
            if len(result.calls) >= max_calls:
                text = CAP_MESSAGE
                result.cap_reached = True
            else:
                text = _execute(block, result, lookup, search)
            results.append({"type": "tool_result", "tool_use_id": block["id"], "content": text})
        messages.append({"role": "user", "content": results})
        if len(result.calls) >= max_calls:
            result.cap_reached = True
            break
        response = _turn(turn, model_role, system, messages)
        _record(result, response)
    return result


def _turn(turn: Callable[..., ToolTurn], role: str, system: str, messages: list[dict[str, Any]]) -> ToolTurn:
    return turn(role, system, messages, TOOLS)


def _record(result: ToolLoopResult, response: ToolTurn) -> None:
    result.metas.append(response.meta)
    result.latency_ms += response.meta.latency_ms
    result.stop_reason = response.stop_reason


def _execute(block: dict[str, Any], result: ToolLoopResult, lookup: Lookup, search: Search) -> str:
    """Run one tool call, record it, and return the text the model gets back."""
    name = block.get("name", "")
    args = block.get("input") or {}
    if name == GET_CLAUSE:
        clause_id = str(args.get("clause_id", ""))
        text = lookup(clause_id)
        found = text is not None
        if found:
            result.fetched_ids.append(clause_id)
        content = text if text is not None else f"not found: {clause_id}"
        result.calls.append(ToolCall(name=name, input=dict(args), result_chars=len(content), found=found))
        return content
    if name == SEARCH_CLAUSES:
        hits = search(str(args.get("query", "")))[:SEARCH_TOP]
        content = "\n".join(f"{cid} | {heading}" for cid, heading in hits) or "no matches"
        result.calls.append(ToolCall(name=name, input=dict(args), result_chars=len(content)))
        return content
    content = f"unknown tool: {name}"
    result.calls.append(ToolCall(name=name, input=dict(args), result_chars=len(content), found=False))
    return content
