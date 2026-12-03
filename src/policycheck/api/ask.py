"""P4: one answer as a stream of stage events, shared by /api/ask (SSE) and /api/compare (collected).

Stage order: facts -> clauses -> expansions -> sufficiency (setups s, or suff.mode not off) -> reasoning -> verdict
-> cost -> done. Any failure yields one `error`
event {stage, message} and the stream ends. Each stage reuses the existing pipeline functions (retrieve, answer_claim,
context_rows, fetch_clauses, build_provenance); nothing is re-implemented here.

Cache: the answer is replayed from the exact facts-keyed cache (answer_cache.py) when the key matches. The scenario
text is never part of the key.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import psycopg
from pgvector.psycopg import register_vector

from policycheck.answer.answer import answer_claim
from policycheck.answer.context import ClauseRow, context_rows, fetch_clauses
from policycheck.answer.sufficiency import SufficiencyTrace, sufficiency_hook
from policycheck.api.answer_cache import AnswerCache, answer_key, clause_table_version, facts_payload
from policycheck.config import Settings, load_settings
from policycheck.index.db import connect
from policycheck.index.graph import load_graph
from policycheck.llm.provenance import build_provenance
from policycheck.retrieve.facets import FacetOutput, extract_facets
from policycheck.retrieve.pipeline import retrieve
from policycheck.retrieve.repair import make_db_repairer

Event = tuple[str, dict[str, Any]]
Setup = Literal["a0", "a", "b", "c", "d", "s"]
CACHE_DIR = Path(".cache/answers")
LLM_MISSING = "LLM not configured: set ANTHROPIC_API_KEY"


def llm_configured() -> bool:
    """True when an API credential is in the environment. Checked without a network call."""
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def cache_root(settings: Settings) -> Path:
    """Directory of the exact answer cache (repo-relative unless absolute)."""
    return settings.resolve_path(CACHE_DIR)


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _error(stage: str, message: str) -> Event:
    return "error", {"stage": stage, "message": message}


def answer_events(
    policy_id: str,
    scenario: str,
    setup: Setup,
    facets: FacetOutput | None = None,
    nocache: bool = False,
) -> Iterator[Event]:
    """Yield the (event name, payload) pairs of one answer. Blocking; run it in a worker thread."""
    settings = load_settings()
    conn = connect(settings.database_url)
    try:
        register_vector(conn)
        yield from _run(conn, settings, policy_id, scenario, setup, facets, nocache)
    finally:
        conn.close()


def _run(
    conn: psycopg.Connection,
    settings: Settings,
    policy_id: str,
    scenario: str,
    setup: Setup,
    facets: FacetOutput | None,
    nocache: bool,
) -> Iterator[Event]:
    output, error = _facets_for(scenario, setup, facets, settings)
    if error is not None:
        yield _error("facets", error)
        return
    facts = output.facts if output is not None else None
    provenance = build_provenance(settings, setup=setup)
    count, max_id = conn.execute("select count(*), max(clause_id) from clause").fetchone() or (0, None)
    key = answer_key(
        facts=facts,
        policy_id=policy_id,
        setup=setup,
        prompt_versions=provenance.prompt_versions,
        config_hash=provenance.config_hash,
        clause_table=clause_table_version(int(count), max_id),
    )
    cache = AnswerCache(cache_root(settings))
    if not nocache:
        stored = cache.get(key)
        if stored is not None:
            for name, data in stored:
                yield name, ({**data, "cached": True} if name == "done" else data)
            return

    recorded: list[Event] = []

    def emit(name: str, data: dict[str, Any]) -> Event:
        recorded.append((name, data))
        return name, data

    shown_facets = output.facets[: settings.retrieval.max_facets] if output is not None else []
    yield emit(
        "facts",
        {
            "facts": facts_payload(facts),
            "facets": [f.model_dump(mode="json") for f in shown_facets],
        },
    )
    total_started = time.perf_counter()
    try:
        result = retrieve(
            scenario,
            policy_id,
            "d" if setup == "s" else setup,  # S1-S2: setup s retrieves as d, then checks and repairs
            settings=settings,
            conn=conn,
            facets_override=output if setup != "a0" else None,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the client as a stage error
        yield _error("retrieval", str(exc))
        return

    final_k = settings.retrieval.final_k
    primary_ids = [item.clause_id for item in result.ranked[:final_k]]
    primary_rows = fetch_clauses(conn, primary_ids)
    yield emit(
        "clauses",
        {
            "items": [
                {
                    "rank": item.rank,
                    "clause_id": item.clause_id,
                    "heading": primary_rows[item.clause_id].heading if item.clause_id in primary_rows else None,
                    "page_start": primary_rows[item.clause_id].page_start if item.clause_id in primary_rows else None,
                    "page_end": primary_rows[item.clause_id].page_end if item.clause_id in primary_rows else None,
                    "score": result.rerank_scores.get(item.clause_id),
                }
                for item in result.ranked[:final_k]
            ]
        },
    )

    expansion_rows = fetch_clauses(conn, [e.clause_id for e in result.expansions])
    yield emit(
        "expansions",
        {
            "items": [
                {
                    "clause_id": e.clause_id,
                    "heading": expansion_rows[e.clause_id].heading if e.clause_id in expansion_rows else None,
                    "page_start": expansion_rows[e.clause_id].page_start if e.clause_id in expansion_rows else None,
                    "via_type": e.via_type,
                    "via": e.via_label(),
                    "direction": e.direction,
                    "hop": e.hop,
                    "evidence": e.evidence,
                    "score": e.score,
                }
                for e in result.expansions
            ],
            "inline_notes": [n.model_dump(mode="json") for n in result.inline_notes],
        },
    )

    if not llm_configured():
        yield _error("verdict", LLM_MISSING)
        return

    try:
        context = context_rows(conn, primary_ids, result.expansions)
        hook = sufficiency_hook(
            setup=setup,
            scenario=scenario,
            facts=result.facts,
            facets=result.facets or [],
            primary_ids=primary_ids,
            facet_scores=result.facet_rerank,
            graph=load_graph(conn, policy_id),
            settings=settings,
            repairer=make_db_repairer(conn, settings, policy_id) if setup == "s" else None,
        )
        answer = answer_claim(
            scenario,
            result.facts,
            context,
            primary_ids,
            result.rerank_scores or None,
            result.expansions,
            [f.facet_type for f in result.facets or []],
            settings,
            dependency_tags=setup in ("d", "s"),
            sufficiency=hook,
        )
    except Exception as exc:  # noqa: BLE001 - reported to the client as a stage error
        yield _error("verdict", str(exc))
        return

    shown_rows = answer.sufficiency.rows if answer.sufficiency is not None else context
    headings = {row.clause_id: row.heading for row in shown_rows}
    if answer.sufficiency is not None:
        yield emit("sufficiency", sufficiency_payload(answer.sufficiency.trace, headings, {r.clause_id: r for r in shown_rows}))
    yield emit(
        "reasoning",
        {
            "enabled": answer.reasoning_enabled,
            "skipped": answer.model_verdict is None,
            "steps": [s.model_dump(mode="json") for s in answer.reasoning],
        },
    )
    yield emit(
        "verdict",
        {
            "verdict": answer.verdict,
            "model_verdict": answer.model_verdict,
            "summary": answer.summary,
            "confidence": answer.confidence.model_dump(mode="json"),
            "findings": [
                {
                    **c.finding.model_dump(mode="json"),
                    "heading": headings.get(c.finding.clause_id),
                    "status": c.status,
                    "score": c.score,
                    "supporting": c.supporting,
                }
                for c in answer.checked
            ],
            "dropped_findings": len(answer.dropped_findings),
            "missing_facts": answer.missing_facts,
            "gates": [g.model_dump(mode="json") for g in answer.gates],
        },
    )
    cost = answer.cost
    cost_data: dict[str, Any] = (
        cost.model_dump(mode="json")
        if cost is not None
        else {"payable_inr": None, "steps": [], "missing": [], "reason": "not computed"}
    )
    cost_data["params"] = answer.params.model_dump(mode="json") if answer.params is not None else None
    yield emit("cost", cost_data)

    timings = dict(result.timings_ms)
    timings["verdict_ms"] = answer.meta.latency_ms if answer.meta is not None else 0.0
    timings["total_ms"] = _ms(total_started)
    yield emit(
        "done",
        {
            "timings_ms": timings,
            "prompt_versions": provenance.prompt_versions,
            "model_ids": provenance.model_ids,
            "config_hash": provenance.config_hash,
            "cached": False,
            "cache_key": key,
        },
    )
    cache.put(key, [(name, data) for name, data in recorded])


def sufficiency_payload(
    trace: SufficiencyTrace,
    headings: dict[str, str],
    rows: dict[str, ClauseRow],
) -> dict[str, Any]:
    """The `sufficiency` event: pre-checks, rater round 0 and round 1, repairs (with heading and pages), gaps and gate 4."""
    repairs = []
    for record in trace.repairs:
        row = rows.get(record.clause_id)
        repairs.append(
            {
                **record.model_dump(mode="json"),
                "heading": headings.get(record.clause_id),
                "page_start": row.page_start if row is not None else None,
            }
        )
    return {
        "mode": trace.mode,
        "repair": trace.repair,
        "sufficient": trace.sufficient,
        "prechecks": [c.model_dump(mode="json") for c in trace.prechecks],
        "round0": trace.round0.model_dump(mode="json") if trace.round0 is not None else None,
        "repairs": repairs,
        "repair_tokens": trace.repair_tokens,
        "prechecks_after": (
            [c.model_dump(mode="json") for c in trace.prechecks_after] if trace.prechecks_after is not None else None
        ),
        "round1": trace.round1.model_dump(mode="json") if trace.round1 is not None else None,
        "gaps": [g.model_dump(mode="json") for g in trace.gaps],
        "facts_missing": [f.model_dump(mode="json") for f in trace.facts_missing],
        "gate": trace.gate.model_dump(mode="json"),
    }


def _facets_for(
    scenario: str, setup: Setup, facets: FacetOutput | None, settings: Settings
) -> tuple[FacetOutput | None, str | None]:
    """The facts and facets of the claim: none for a0, the supplied ones, or one LLM call. (output, error message)."""
    if setup == "a0":
        return None, None
    if facets is not None:
        return facets, None
    if not llm_configured():
        return None, LLM_MISSING
    try:
        output, _meta = extract_facets(scenario)
    except Exception as exc:  # noqa: BLE001 - reported to the client as a stage error
        return None, str(exc)
    return output, None
