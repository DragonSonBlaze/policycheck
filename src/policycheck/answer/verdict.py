"""S9: minimal verdict (LLM-2, role "verdict") and the V1 post-check that drops unsupported findings."""

from __future__ import annotations

from html import escape
from typing import Literal

from pydantic import BaseModel

from policycheck.answer.context import ClauseRow
from policycheck.llm.client import CallMeta, call_structured
from policycheck.llm.prompt_files import load_prompt
from policycheck.retrieve.facets import Facts

VERDICT_MAX_TOKENS = 4000

Verdict = Literal["covered", "not_covered", "partly_covered", "insufficient_information"]
Effect = Literal["covers", "excludes", "limits", "conditional"]


class Finding(BaseModel):
    """One clause the verdict relies on. quote must be verbatim from that clause (max 40 words)."""

    facet_type: str
    clause_id: str
    effect: Effect
    quote: str
    explanation: str


class Params(BaseModel):
    """Limits exactly as written in the clauses. Nothing is computed by the model."""

    room_rent_cap_pct_of_si: float | None
    room_rent_cap_inr_per_day: int | None
    copay_pct: float | None
    applicable_waiting_months: int | None
    sublimit_inr: int | None
    notes: list[str]


class VerdictOutput(BaseModel):
    """LLM-2 output."""

    verdict: Verdict
    summary: str
    findings: list[Finding]
    params: Params
    missing_facts: list[str]


class VerdictRun(BaseModel):
    """A verdict after the post-check, with what was dropped and what the model saw."""

    output: VerdictOutput
    dropped_findings: list[Finding]
    context_clause_ids: list[str]
    meta: CallMeta


def clause_block(clause: ClauseRow, dependency_tags: bool = False) -> str:
    """One context block: the id and the exact clause text. With dependency_tags (setup d) also the via attribute
    of an expansion, its evidence sentence, and inline_exception="true" for clauses with an inline exception cue."""
    attrs = [f'id="{clause.clause_id}"']
    if dependency_tags:
        if clause.via is not None:
            attrs.append(f'via="{escape(clause.via, quote=True)}"')
        if clause.evidence is not None:
            attrs.append(f'evidence="{escape(clause.evidence, quote=True)}"')
        if clause.has_inline_exception:
            attrs.append('inline_exception="true"')
    return f"<clause {' '.join(attrs)}>\n{clause.text}\n</clause>"


def build_verdict_user_prompt(
    scenario: str, facts: Facts | None, clauses: list[ClauseRow], dependency_tags: bool = False
) -> str:
    """User message: the claim, the facts JSON (when available), then one block per clause (primary first)."""
    facts_text = facts.model_dump_json(indent=2) if facts is not None else "not available (setup a0)"
    blocks = "\n\n".join(clause_block(c, dependency_tags) for c in clauses)
    return (
        "Claim described by the user:\n"
        f"{scenario}\n\n"
        "Facts (JSON):\n"
        f"{facts_text}\n\n"
        "Policy clauses (the only text you may rely on):\n"
        f"{blocks}\n"
    )


def drop_unsupported_findings(
    output: VerdictOutput,
    context_ids: set[str],
) -> tuple[VerdictOutput, list[Finding]]:
    """Keep only findings whose clause_id is in the context. Returns the filtered output and the dropped findings."""
    kept = [f for f in output.findings if f.clause_id in context_ids]
    dropped = [f for f in output.findings if f.clause_id not in context_ids]
    return output.model_copy(update={"findings": kept}), dropped


def run_verdict(
    scenario: str, facts: Facts | None, clauses: list[ClauseRow], dependency_tags: bool = False
) -> VerdictRun:
    """One structured verdict call over the given clauses (primary clauses first, then setup-d expansions)."""
    user = build_verdict_user_prompt(scenario, facts, clauses, dependency_tags)
    raw, meta = call_structured(
        "verdict",
        load_prompt("verdict"),
        user,
        VerdictOutput,
        max_tokens=VERDICT_MAX_TOKENS,
    )
    context_ids = [c.clause_id for c in clauses]
    output, dropped = drop_unsupported_findings(raw, set(context_ids))
    return VerdictRun(
        output=output,
        dropped_findings=dropped,
        context_clause_ids=context_ids,
        meta=meta,
    )
