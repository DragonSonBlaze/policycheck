"""E2: LLM pass for exception cues that have no resolved reference (docs/LINKING.md, step 4).

For each unresolved cue sentence (unresolved_cues.jsonl from `ingest link`), pick at most 12 candidate clauses
of the same policy and ask the facets model (Haiku) which one, if any, the sentence modifies. Only answers that
name a candidate, are not the source clause, and reach confidence >= 0.7 become edges (method "llm").

Nothing here calls the API unless `call` is the real call_structured; tests inject a fake.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from policycheck.config import Settings, load_settings
from policycheck.ingest.link import NOTE_STOPWORDS, Edge, UnresolvedCue
from policycheck.ingest.segment import Clause
from policycheck.llm.client import CallMeta, call_structured, estimate_cost
from policycheck.llm.prompt_files import load_prompt

MAX_CANDIDATES = 12
MIN_CONFIDENCE = 0.7
PROMPT_NAME = "link_exception"
ROLE = "facets"
REASON_MAX_WORDS = 40
EVIDENCE_MAX = 300
EST_CHARS_PER_TOKEN = 4
EST_OUTPUT_TOKENS = 80
PROPOSED_FILE = "edges_llm_proposed.jsonl"
EXCLUDED_TYPES = ("table_row", "cis_row")

Call = Callable[..., tuple["ExceptionLink", CallMeta]]


class ExceptionLink(BaseModel):
    """Structured answer for one cue sentence."""

    target_clause_id: str | None
    edge_type: Literal["OVERRIDES", "EXCEPTION_OF", "SUBJECT_TO", "NONE"]
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


def nouns(text: str) -> set[str]:
    """Lowercased words of at least 4 letters, minus stopwords."""
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in NOTE_STOPWORDS}


def _top(clause: Clause) -> str:
    return clause.section_path.split(" > ")[0]


def candidate_clauses(sentence: str, source: Clause, clauses: Iterable[Clause]) -> list[Clause]:
    """Up to MAX_CANDIDATES clauses of the source policy that the sentence could modify.

    Pool: exclusions; benefits and conditions in the same top-level section; any clause whose heading shares a
    noun with the sentence. Ranked by shared-noun count, then same top-level section, then clause_id.
    """
    sentence_nouns = nouns(sentence)
    scored: list[tuple[int, int, str, Clause]] = []
    for clause in clauses:
        if clause.policy_id != source.policy_id or clause.doc_type != "wording":
            continue
        if clause.clause_id == source.clause_id or clause.clause_type in EXCLUDED_TYPES:
            continue
        same_section = _top(clause) == _top(source)
        is_exclusion = clause.clause_type == "exclusion" or clause.section_no.startswith("Excl")
        is_benefit_or_condition = clause.clause_type in ("benefit", "condition") and same_section
        shared = len(sentence_nouns & nouns(clause.heading))
        if not (is_exclusion or is_benefit_or_condition or shared >= 1):
            continue
        scored.append((-shared, -int(same_section), clause.clause_id, clause))
    scored.sort(key=lambda row: row[:3])
    return [row[3] for row in scored[:MAX_CANDIDATES]]


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def build_user_prompt(cue: UnresolvedCue, source: Clause, candidates: list[Clause]) -> str:
    lines = [
        f'Sentence (from clause {source.clause_id}, heading "{_clip(source.heading, 120)}"):',
        f'"""{_clip(cue.sentence, 800)}"""',
        "",
        "Clause text for context:",
        f'"""{_clip(source.text, 1200)}"""',
        "",
        "Candidate clauses:",
    ]
    for c in candidates:
        lines.append(
            f"- id: {c.clause_id} | section: {c.section_no} | type: {c.clause_type} | "
            f"heading: {_clip(c.heading, 120)} | text: {_clip(c.text, 240)}"
        )
    return "\n".join(lines)


def _trim_reason(reason: str) -> str:
    return " ".join(reason.split()[:REASON_MAX_WORDS])


def accept_link(
    answer: ExceptionLink,
    cue: UnresolvedCue,
    source: Clause,
    candidates: list[Clause],
) -> Edge | None:
    """Keep an answer only if it names a candidate (not the source), its type is a real edge type, and
    its confidence is at least MIN_CONFIDENCE. Returns the llm edge or None."""
    if answer.edge_type == "NONE" or answer.target_clause_id is None:
        return None
    if answer.confidence < MIN_CONFIDENCE:
        return None
    candidate_ids = {c.clause_id for c in candidates}
    if answer.target_clause_id not in candidate_ids or answer.target_clause_id == source.clause_id:
        return None
    return Edge(
        src=source.clause_id,
        dst=answer.target_clause_id,
        type=answer.edge_type,
        evidence=" ".join(cue.sentence.split())[:EVIDENCE_MAX],
        method="llm",
        confidence=answer.confidence,
    )


@dataclass
class LlmStats:
    sentences: int = 0
    calls: int = 0
    accepted: int = 0
    none_answers: int = 0
    low_confidence: int = 0
    outside_candidates: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LlmResult:
    edges: list[Edge] = field(default_factory=list)
    stats: LlmStats = field(default_factory=LlmStats)


def run_link_llm(
    cues: list[UnresolvedCue],
    clauses: list[Clause],
    *,
    limit: int | None = None,
    call: Call | None = None,
    settings: Settings | None = None,
) -> LlmResult:
    """Ask the model about each cue (up to `limit`) and keep the accepted edges."""
    caller: Call = call or _default_call
    by_id = {c.clause_id: c for c in clauses}
    system = load_prompt(PROMPT_NAME)
    result = LlmResult()
    selected = cues if limit is None else cues[:limit]
    for cue in selected:
        source = by_id[cue.clause_id]
        candidates = candidate_clauses(cue.sentence, source, clauses)
        result.stats.sentences += 1
        if not candidates:
            continue
        answer, meta = caller(system, build_user_prompt(cue, source, candidates), settings=settings)
        result.stats.calls += 1
        result.stats.cost_usd += estimate_cost(meta, settings)
        result.stats.input_tokens += meta.input_tokens
        result.stats.output_tokens += meta.output_tokens
        if answer.edge_type == "NONE" or answer.target_clause_id is None:
            result.stats.none_answers += 1
            continue
        if answer.target_clause_id not in {c.clause_id for c in candidates}:
            result.stats.outside_candidates += 1
            continue
        edge = accept_link(answer, cue, source, candidates)
        if edge is None:
            result.stats.low_confidence += 1
            continue
        result.edges.append(edge)
        result.stats.accepted += 1
    return result


def _default_call(system: str, user: str, settings: Settings | None = None) -> tuple[ExceptionLink, CallMeta]:
    answer, meta = call_structured(ROLE, system, user, ExceptionLink)
    answer = answer.model_copy(update={"reason": _trim_reason(answer.reason)})
    return answer, meta


@dataclass(frozen=True)
class DryRun:
    sentences: int
    candidates_mean: float
    candidates_max: int
    est_input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    model: str


def dry_run(cues: list[UnresolvedCue], clauses: list[Clause], *, limit: int | None = None,
            settings: Settings | None = None) -> DryRun:
    """Counts and the cost estimate for the facets model. Makes no call."""
    cfg = settings or load_settings()
    by_id = {c.clause_id: c for c in clauses}
    system = load_prompt(PROMPT_NAME)
    selected = cues if limit is None else cues[:limit]
    counts: list[int] = []
    input_tokens = 0
    for cue in selected:
        source = by_id[cue.clause_id]
        candidates = candidate_clauses(cue.sentence, source, clauses)
        counts.append(len(candidates))
        if candidates:
            prompt = system + build_user_prompt(cue, source, candidates)
            input_tokens += len(prompt) // EST_CHARS_PER_TOKEN
    model = cfg.models[ROLE]
    cost = estimate_cost(
        CallMeta(model=model, input_tokens=input_tokens, output_tokens=EST_OUTPUT_TOKENS * len(counts)),
        cfg,
    )
    return DryRun(
        sentences=len(selected),
        candidates_mean=(sum(counts) / len(counts)) if counts else 0.0,
        candidates_max=max(counts) if counts else 0,
        est_input_tokens=input_tokens,
        est_output_tokens=EST_OUTPUT_TOKENS * len(counts),
        est_cost_usd=cost,
        model=model,
    )


def existing_keys(edges: Iterable[Edge]) -> set[tuple[str, str, str]]:
    return {(e.src, e.dst, e.type) for e in edges}


def write_proposed(edges: list[Edge], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for edge in edges:
            fh.write(edge.model_dump_json() + "\n")


def append_edges(new_edges: list[Edge], edges_path: Path) -> int:
    """Append edges whose (src, dst, type) is not already in edges.jsonl. Returns the number appended."""
    current = [Edge.model_validate_json(line) for line in edges_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    seen = existing_keys(current)
    fresh = [e for e in new_edges if (e.src, e.dst, e.type) not in seen]
    with edges_path.open("a", encoding="utf-8") as fh:
        for edge in fresh:
            fh.write(edge.model_dump_json() + "\n")
    return len(fresh)


def load_cues(path: Path) -> list[UnresolvedCue]:
    return [UnresolvedCue.model_validate(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
