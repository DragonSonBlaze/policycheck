"""S9: minimal verdict (LLM-2, role "verdict") and the V1 post-check that drops unsupported findings."""

from __future__ import annotations

from html import escape
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from policycheck.answer.context import ClauseRow
from policycheck.llm.client import CallMeta, call_structured
from policycheck.llm.prompt_files import load_prompt
from policycheck.retrieve.facets import Facts

VERDICT_MAX_TOKENS = 4000
REASONING_NOTE_WORDS = 60
REASONING_SECTION = "## Reasoning steps"

Verdict = Literal["covered", "not_covered", "partly_covered", "insufficient_information"]
Effect = Literal["covers", "excludes", "limits", "conditional"]
StepName = Literal["facts_check", "rule_per_facet", "exceptions_check", "limits_and_amounts", "conclusion"]
REASONING_STEPS: tuple[str, ...] = ("facts_check", "rule_per_facet", "exceptions_check", "limits_and_amounts", "conclusion")


class ReasoningStep(BaseModel):
    """One structured reasoning step, written before the verdict field (P2). note is cut to 60 words."""

    step: StepName
    clause_ids: list[str]
    note: str

    @field_validator("note")
    @classmethod
    def _cap_words(cls, value: str) -> str:
        words = value.split()
        return value if len(words) <= REASONING_NOTE_WORDS else " ".join(words[:REASONING_NOTE_WORDS])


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


class VerdictOutputNoReasoning(BaseModel):
    """LLM-2 output without the reasoning field (the ablation schema, answer.reasoning: false)."""

    verdict: Verdict
    summary: str
    findings: list[Finding]
    params: Params
    missing_facts: list[str]


class VerdictOutput(BaseModel):
    """LLM-2 output. reasoning is the first field, so the model writes its steps before the verdict."""

    reasoning: list[ReasoningStep] = Field(default_factory=list)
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
    meta: CallMeta | None = None


def verdict_prompt(reasoning: bool) -> str:
    """The verdict system prompt. With reasoning off the reasoning-steps section is removed, since the schema has no
    reasoning field for it to fill."""
    text = load_prompt("verdict")
    if reasoning:
        return text
    head, _, _ = text.partition(REASONING_SECTION)
    return head.rstrip()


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
    scenario: str,
    facts: Facts | None,
    clauses: list[ClauseRow],
    dependency_tags: bool = False,
    reasoning: bool = True,
    prebuilt_user: str | list[dict] | None = None,
) -> VerdictRun:
    """One structured verdict call over the given clauses (primary clauses first, then setup-d expansions).
    reasoning=False uses the schema without the reasoning field and the prompt without the steps (ablation).
    prebuilt_user replaces the standard user message (P3 long-context baseline: a cached block of the whole policy);
    the clauses still define the ids the findings may cite."""
    user = prebuilt_user if prebuilt_user is not None else build_verdict_user_prompt(
        scenario, facts, clauses, dependency_tags
    )
    schema = VerdictOutput if reasoning else VerdictOutputNoReasoning
    raw, meta = call_structured(
        "verdict",
        verdict_prompt(reasoning),
        user,
        schema,
        max_tokens=VERDICT_MAX_TOKENS,
    )
    if not isinstance(raw, VerdictOutput):
        raw = VerdictOutput(**raw.model_dump())
    context_ids = [c.clause_id for c in clauses]
    output, dropped = drop_unsupported_findings(raw, set(context_ids))
    return VerdictRun(
        output=output,
        dropped_findings=dropped,
        context_clause_ids=context_ids,
        meta=meta,
    )
