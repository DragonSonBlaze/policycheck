"""S10: `policycheck eval` runner. Retrieve (a0, a, b, c or d), then verdict; one CaseTrace per case.

P3 adds three baselines: tm (setup c with a token-matched final_k), lc (the whole policy, no retrieval) and agent
(setup c's primary clauses plus a tool loop). Every setup writes the same trace, so the same metrics apply.

Every run writes results/<run_id>/traces.jsonl with everything the case produced, including the rank log for
each gold clause. Unless --dry-run, it also writes results/<run_id>/summary.md (see eval/report.py).
Dry runs make no retrieval call and no LLM call; they only check and list the selected cases.
"""

from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import psycopg
from pgvector.psycopg import register_vector

from policycheck.answer.abstain import retrieval_gate
from policycheck.answer.answer import AnswerResult, answer_claim
from policycheck.answer.context import ClauseRow, context_rows, fetch_clauses
from policycheck.answer.sufficiency import sufficiency_hook
from policycheck.retrieve.repair import make_db_repairer
from policycheck.answer.verdict import build_verdict_user_prompt
from policycheck.baselines.agentic import AGENT_SYSTEM, ToolLoopResult, run_tool_loop
from policycheck.baselines.longcontext import policy_rows, policy_user_blocks
from policycheck.baselines.tokenmatch import match_final_k
from policycheck.baselines.tokens import make_token_counter, tokens_of
from policycheck.config import Settings, load_settings
from policycheck.eval.cases import Case, known_clause_ids, load_cases, validate_cases
from policycheck.eval.gap import graph_neighbours
from policycheck.eval.metrics import LONG_CONTEXT_SETUP, compute_metrics
from policycheck.eval.report import render_compare, render_summary
from policycheck.eval.stats import paired_deltas
from policycheck.eval.trace import CaseTrace, GoldLabel, LlmCall, RankEntry
from policycheck.llm.client import bypass_cache_roles
from policycheck.llm.provenance import build_provenance
from policycheck.index.db import connect
from policycheck.index.graph import load_graph
from policycheck.retrieve.pipeline import SETUPS, RetrievalResult, clause_headings, fused_candidates, retrieve

Setup = Literal["a0", "a", "b", "c", "d", "s", "tm", "lc", "agent"]
BASELINE_SETUPS: tuple[str, ...] = ("tm", "lc", "agent")
# S1-S3: setup s is setup d (expansion) plus the sufficiency check with typed repair. It is the only setup that repairs.
SUFFICIENCY_SETUPS: tuple[str, ...] = ("s",)
ALL_SETUPS: tuple[str, ...] = (*SETUPS, *SUFFICIENCY_SETUPS, *BASELINE_SETUPS)
# Setups that retrieve with another setup first: tm re-cuts setup c's list by tokens, agent starts from setup c's primary
# clauses, s retrieves as d.
BASELINE_RETRIEVAL: dict[str, str] = {"tm": "c", "agent": "c", "s": "d"}
TRACES_NAME = "traces.jsonl"
SUMMARY_NAME = "summary.md"
PROCESSED_CLAUSES = "clauses.jsonl"
REPEAT_BYPASS_ROLES: tuple[str, ...] = ("verdict",)  # facets stay cached so retrieval is fixed across repeats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalRun:
    """What one run wrote: its id, folder and traces (summary.md is written unless dry_run)."""

    run_id: str
    run_dir: Path
    traces: list[CaseTrace]


def git_short_sha(repo_root: Path) -> str:
    """Short SHA of HEAD, or "nogit" when the folder is not a git checkout."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "nogit"


def make_run_id(setup: str, split: str, sha: str, now: datetime) -> str:
    """run_id = YYYYMMDD-HHMM_<setup>_<split>_<git sha>."""
    return f"{now:%Y%m%d-%H%M}_{setup}_{split}_{sha}"


def select_cases(cases: list[Case], split: str, include_drafts: bool, limit: int | None) -> list[Case]:
    """Cases of one split, drafts only with include_drafts, the first `limit` of them."""
    chosen = [c for c in cases if c.split == split and (include_drafts or not c.draft)]
    return chosen if limit is None else chosen[:limit]


def _ranks_in(clause_id: str, lists: dict[str, list[str]]) -> dict[str, int | None]:
    return {query: (ids.index(clause_id) + 1 if clause_id in ids else None) for query, ids in lists.items()}


def build_rank_log(
    gold_ids: list[str],
    per_facet: dict[str, list[str]],
    merged_ids: list[str],
    context_ids: list[str],
    sparse_per_facet: dict[str, list[str]] | None = None,
    fused_per_facet: dict[str, list[str]] | None = None,
    reranked_per_facet: dict[str, list[str]] | None = None,
) -> list[RankEntry]:
    """For each gold clause: its 1-based rank in each facet list (dense; plus BM25 and fused for setups b and c, and
    reranked for setup c), in the merged list, and whether it is in context."""
    entries: list[RankEntry] = []
    for clause_id in gold_ids:
        merged_rank = merged_ids.index(clause_id) + 1 if clause_id in merged_ids else None
        entries.append(
            RankEntry(
                clause_id=clause_id,
                per_facet=_ranks_in(clause_id, per_facet),
                merged_rank=merged_rank,
                in_final_context=clause_id in context_ids,
                sparse_per_facet=_ranks_in(clause_id, sparse_per_facet or {}),
                fused_per_facet=_ranks_in(clause_id, fused_per_facet or {}),
                reranked_per_facet=_ranks_in(clause_id, reranked_per_facet or {}),
            )
        )
    return entries


def fused_pool_ids(result: RetrievalResult) -> list[str]:
    """Union over facets of the candidate pool before reranking (RRF-fused for b, c and d on b/c; dense otherwise).
    This is the ceiling a reranker can reach: a gold clause outside it cannot be recovered by reordering."""
    source = result.fused_per_facet or result.per_facet
    return list(dict.fromkeys(cid for ids in source.values() for cid in ids))


def _gold(case: Case) -> GoldLabel:
    return GoldLabel(
        gold_verdict=case.gold_verdict,
        gold_clause_ids=case.gold_clause_ids,
        acceptable_clause_ids=case.acceptable_clause_ids,
        gold_payable_inr=case.gold_payable_inr,
        gold_dependency_ids=case.gold_dependency_ids,
        decided_by_exception=case.decided_by_exception,
    )


def _base_trace(case: Case, run_id: str, setup: str) -> dict:
    return {
        "run_id": run_id,
        "setup": setup,
        "split": case.split,
        "case_id": case.case_id,
        "policy_id": case.policy_id,
        "category": case.category,
        "scenario": case.scenario,
        "gold": _gold(case),
    }


def _retrieval_fields(result: RetrievalResult, settings: Settings) -> dict:
    merged_ids = [r.clause_id for r in result.ranked]
    primary_ids = merged_ids[: settings.retrieval.final_k]
    context_ids = [*primary_ids, *(e.clause_id for e in result.expansions if e.clause_id not in primary_ids)]
    return {
        "expansions": [e.model_dump(mode="json") for e in result.expansions],
        "expansion_tokens": result.expansion_tokens,
        "facts": result.facts.model_dump(mode="json") if result.facts is not None else None,
        "facets": [f.model_dump(mode="json") for f in result.facets] if result.facets is not None else None,
        "per_facet": result.per_facet,
        "merged_clause_ids": merged_ids,
        "merged": [r.model_dump(mode="json") for r in result.ranked],
        "context_clause_ids": context_ids,
        "timings_ms": dict(result.timings_ms),
        "llm_calls": [LlmCall(role="facets", meta=m) for m in result.llm_meta],
        "fused_pool_clause_ids": fused_pool_ids(result),
        "rerank_scores": dict(result.rerank_scores),
        "rerank_cache_hits": result.rerank_cache_hits,
        "rerank_cache_misses": result.rerank_cache_misses,
    }


def _sufficiency_trace(answer: AnswerResult):  # noqa: ANN202 - SufficiencyTrace | None
    run = getattr(answer, "sufficiency", None)
    return None if run is None else run.trace


def _verdict_fields(answer: AnswerResult) -> dict:
    return {
        "sufficiency": _sufficiency_trace(answer),
        "system_verdict": answer.verdict,
        "model_verdict": answer.model_verdict,
        "system_summary": answer.summary,
        "findings": answer.findings,
        "dropped_findings": answer.dropped_findings,
        "checked_findings": answer.checked,
        "reasoning": answer.reasoning,
        "reasoning_enabled": answer.reasoning_enabled,
        "gates": answer.gates,
        "cost": answer.cost,
        "confidence": answer.confidence,
    }


def _gap_fields(conn: psycopg.Connection, case: Case, primary_ids: list[str]) -> dict:
    """P3 gap inputs: the one-hop graph neighbours of the primaries and the clause_type of every gold clause and gold
    dependency (eval/gap.py turns them into missed, recoverable and noise)."""
    graph = load_graph(conn, case.policy_id)
    targets = [*case.gold_clause_ids, *case.gold_dependency_ids]
    types = fetch_clauses(conn, targets)
    return {
        "gap_ready": True,
        "primary_clause_ids": primary_ids,
        "gap_neighbour_ids": graph_neighbours(graph, primary_ids),
        "clause_types": {cid: row.clause_type for cid, row in types.items()},
    }


def _token_matched_primary(
    case: Case,
    result: RetrievalResult,
    conn: psycopg.Connection,
    settings: Settings,
    embed_model: object | None,
    match_contexts: Mapping[str, list[str]] | None,
) -> tuple[list[str], dict]:
    """tm: the target is the bge-token count of setup d's context for this case (from the match run, or computed by
    running setup d now). Setup c's merged list is cut at the smallest final_k that reaches it."""
    count = make_token_counter(settings, embed_model)
    ranked = [item.clause_id for item in result.ranked]
    if match_contexts is not None and case.case_id in match_contexts:
        target_ids = list(match_contexts[case.case_id])
    else:
        d_result = retrieve(case.scenario, case.policy_id, "d", settings=settings, conn=conn, embed_model=embed_model)
        d_primary = [item.clause_id for item in d_result.ranked[: settings.retrieval.final_k]]
        target_ids = [*d_primary, *(e.clause_id for e in d_result.expansions if e.clause_id not in d_primary)]
    texts = {cid: row.text for cid, row in fetch_clauses(conn, list(dict.fromkeys([*ranked, *target_ids]))).items()}
    target = tokens_of(target_ids, texts, count)
    match = match_final_k(ranked, texts, count, target, settings.retrieval.final_k, settings.eval.tm_cap_k)
    warnings = [] if match.reached else [
        f"tm: {case.case_id} did not reach the target of {target} tokens (k={match.k}, {match.tokens} tokens)"
    ]
    fields = {"tm_k": match.k, "tm_target_tokens": target, "context_tokens": match.tokens, "warnings": warnings}
    return ranked[: match.k], fields


def _agent_fields(
    case: Case,
    result: RetrievalResult,
    primary_ids: list[str],
    conn: psycopg.Connection,
    settings: Settings,
    embed_model: object | None,
) -> tuple[dict, list[ClauseRow]]:
    """agent: the tool loop over the primary clauses. Returns the trace fields and the rows of the clauses it fetched.
    When gate 1 would abstain, no loop runs (the verdict step abstains without a model call, as for every setup)."""
    primary_rows = context_rows(conn, primary_ids, [])
    scores = {cid: result.rerank_scores[cid] for cid in primary_ids if cid in result.rerank_scores}
    if retrieval_gate(scores or None, settings.answer.tau).fired:
        return {"agent_tool_calls": [], "agent_fetched_clause_ids": []}, []
    first_message = (
        build_verdict_user_prompt(case.scenario, result.facts, primary_rows)
        + "\nLook up clauses with the tools if you need them. When you have enough, stop calling tools."
    )

    def lookup(clause_id: str) -> str | None:
        if not clause_id.startswith(f"{case.policy_id}:"):
            return None
        row = fetch_clauses(conn, [clause_id]).get(clause_id)
        return None if row is None else f"{row.heading}\n{row.text}"

    def search(query: str) -> list[tuple[str, str]]:
        hits = fused_candidates(conn, settings, query, case.policy_id, embed_model=embed_model)[:5]
        ids = [hit.clause_id for hit in hits]
        headings = clause_headings(conn, ids)
        return [(cid, headings.get(cid, "")) for cid in ids]

    loop: ToolLoopResult = run_tool_loop(
        first_message,
        lookup=lookup,
        search=search,
        max_calls=settings.eval.agent_max_tool_calls,
        system=AGENT_SYSTEM,
    )
    fetched_ids = list(dict.fromkeys(cid for cid in loop.fetched_ids if cid not in primary_ids))
    fetched_rows = [row for cid, row in fetch_clauses(conn, fetched_ids).items()]
    fetched_rows.sort(key=lambda row: fetched_ids.index(row.clause_id))
    warnings = [f"agent: {case.case_id} reached the tool call cap ({settings.eval.agent_max_tool_calls})"] if loop.cap_reached else []
    fields = {
        "agent_tool_calls": [call.model_dump(mode="json") for call in loop.calls],
        "agent_fetched_clause_ids": loop.fetched_ids,
        "agent_latency_ms": round(loop.latency_ms, 1),
        "agent_llm_calls": [LlmCall(role="agent", meta=meta) for meta in loop.metas],
        "warnings": warnings,
    }
    return fields, fetched_rows


def _run_long_context(
    case: Case,
    base: dict,
    settings: Settings,
    conn: psycopg.Connection,
    retrieval_only: bool,
    embed_model: object | None,
) -> CaseTrace:
    """lc: the whole wording of the policy in one cached block. No retrieval, so no ranked list and no recall."""
    processed = settings.resolve_path(settings.paths.processed) / PROCESSED_CLAUSES
    rows = policy_rows(conn, case.policy_id, processed)
    ids = [row.clause_id for row in rows]
    count = make_token_counter(settings, embed_model)
    context_tokens = sum(count(row.text) for row in rows)
    warnings: list[str] = []
    if context_tokens > settings.eval.lc_warn_tokens:
        warnings.append(f"lc: context of {context_tokens} tokens is over {settings.eval.lc_warn_tokens}")
        logger.warning("lc context for %s is %d tokens", case.policy_id, context_tokens)
    fields: dict = {
        "context_clause_ids": ids,
        "merged_clause_ids": [],
        "per_facet": {},
        "timings_ms": {},
        "context_tokens": context_tokens,
        "warnings": warnings,
        **_gap_fields(conn, case, ids),
    }
    verdict_fields: dict = {}
    if not retrieval_only:
        started = time.perf_counter()
        answer = answer_claim(
            case.scenario,
            None,
            rows,
            ids,
            None,
            [],
            [],
            settings,
            prebuilt_user=policy_user_blocks(case.scenario, rows),
        )
        fields["timings_ms"]["verdict"] = round((time.perf_counter() - started) * 1000, 1)
        if answer.meta is not None:
            fields["llm_calls"] = [LlmCall(role="verdict", meta=answer.meta)]
        verdict_fields = _verdict_fields(answer)
    rank_log = build_rank_log(case.gold_clause_ids, {}, [], ids)
    return CaseTrace(**base, status="ok", rank_log=rank_log, **fields, **verdict_fields)


def run_case(
    case: Case,
    run_id: str,
    setup: Setup,
    settings: Settings,
    conn: psycopg.Connection,
    retrieval_only: bool,
    embed_model: object | None = None,
    match_contexts: Mapping[str, list[str]] | None = None,
) -> CaseTrace:
    """Retrieve for one case, then (unless retrieval_only) run the verdict. Errors are recorded, not raised.
    match_contexts (tm only): case_id -> the setup d context to match, read from a run; computed when absent."""
    base = {**_base_trace(case, run_id, setup), "provenance": build_provenance(settings, setup=setup)}
    try:
        if setup == LONG_CONTEXT_SETUP:
            return _run_long_context(case, base, settings, conn, retrieval_only, embed_model)
        retrieval_setup = BASELINE_RETRIEVAL.get(setup, setup)
        result = retrieve(
            case.scenario, case.policy_id, retrieval_setup, settings=settings, conn=conn, embed_model=embed_model
        )
        fields = _retrieval_fields(result, settings)
        primary_ids = fields["merged_clause_ids"][: settings.retrieval.final_k]
        expansions = list(result.expansions)
        extra_rows: list[ClauseRow] = []
        if setup == "tm":
            primary_ids, tm_fields = _token_matched_primary(case, result, conn, settings, embed_model, match_contexts)
            fields.update(tm_fields)
            expansions = []
            fields.update({"expansions": [], "expansion_tokens": 0, "context_clause_ids": primary_ids})
        if setup == "agent" and not retrieval_only:
            agent_fields, extra_rows = _agent_fields(case, result, primary_ids, conn, settings, embed_model)
            fields["llm_calls"] = [*fields["llm_calls"], *agent_fields.pop("agent_llm_calls", [])]
            fields["timings_ms"]["agent"] = agent_fields.pop("agent_latency_ms", 0.0)
            fields.update(agent_fields)
            fields["context_clause_ids"] = [*primary_ids, *(row.clause_id for row in extra_rows)]
        if case.gold_dependency_ids:
            types = fetch_clauses(conn, case.gold_dependency_ids)
            fields["dependency_clause_types"] = {cid: row.clause_type for cid, row in types.items()}
        fields.update(_gap_fields(conn, case, primary_ids))
        fields["context_clause_ids"] = list(dict.fromkeys(fields["context_clause_ids"]))
        verdict_fields: dict = {}
        if not retrieval_only:
            rows = context_rows(conn, primary_ids, expansions) + extra_rows
            hook = sufficiency_hook(
                setup=setup,
                scenario=case.scenario,
                facts=result.facts,
                facets=result.facets or [],
                primary_ids=primary_ids,
                facet_scores=result.facet_rerank,
                graph=load_graph(conn, case.policy_id),
                settings=settings,
                repairer=make_db_repairer(conn, settings, case.policy_id, embed_model) if setup == "s" else None,
            )
            started = time.perf_counter()
            answer = answer_claim(
                case.scenario,
                result.facts,
                rows,
                primary_ids,
                result.rerank_scores or None,
                expansions,
                [f.facet_type for f in result.facets or []],
                settings,
                dependency_tags=setup in ("d", *SUFFICIENCY_SETUPS),
                sufficiency=hook,
            )
            fields["timings_ms"]["verdict"] = round((time.perf_counter() - started) * 1000, 1)
            suff_run = getattr(answer, "sufficiency", None)
            if suff_run is not None:
                fields["llm_calls"].extend(LlmCall(role="sufficiency", meta=m) for m in suff_run.llm_meta)
                fields["timings_ms"]["sufficiency"] = suff_run.trace.latency_ms
                fields["context_clause_ids"] = list(answer.context_clause_ids)
            if answer.meta is not None:
                fields["llm_calls"].append(LlmCall(role="verdict", meta=answer.meta))
            verdict_fields = _verdict_fields(answer)
        reranked_source = result.per_facet if result.rerank_scores else None
        rank_log = build_rank_log(
            case.gold_clause_ids,
            result.dense_per_facet or result.per_facet,
            fields["merged_clause_ids"],
            fields["context_clause_ids"],
            sparse_per_facet=result.sparse_per_facet,
            fused_per_facet=result.fused_per_facet or None,
            reranked_per_facet=reranked_source,
        )
        return CaseTrace(**base, status="ok", rank_log=rank_log, **fields, **verdict_fields)
    except Exception as exc:  # one bad case must not stop the run; the error is in the trace
        return CaseTrace(**base, status="error", error=f"{type(exc).__name__}: {exc}")


def load_match_contexts(run_dir: Path) -> dict[str, list[str]]:
    """case_id -> context_clause_ids of a finished run (the setup d run that the tm baseline matches)."""
    return {t.case_id: list(t.context_clause_ids) for t in load_traces(run_dir) if t.status == "ok"}


def run_eval(
    setup: Setup,
    split: str,
    *,
    limit: int | None = None,
    include_drafts: bool = False,
    dry_run: bool = False,
    retrieval_only: bool = False,
    settings: Settings | None = None,
    conn: psycopg.Connection | None = None,
    embed_model: object | None = None,
    results_root: Path | None = None,
    cases_path: Path | None = None,
    now: datetime | None = None,
    match_run: str | None = None,
    run_suffix: str = "",
) -> EvalRun:
    """Run one setup on one split and write its folder under results/. match_run (tm only): the run whose setup d
    contexts the token match uses. run_suffix distinguishes the repeats of one setup in the same minute."""
    if setup not in ALL_SETUPS:
        raise ValueError(f"unknown setup {setup!r}")
    cfg = settings or load_settings()
    owned = conn is None
    db = conn or connect(cfg.database_url)
    try:
        register_vector(db)
        all_cases = validate_cases(
            load_cases(cases_path or cfg.resolve_path(cfg.paths.cases)), known_clause_ids(db)
        )
        selected = select_cases(all_cases, split, include_drafts, limit)
        root = results_root or cfg.resolve_path(cfg.paths.results)
        run_id = make_run_id(setup, split, git_short_sha(cfg.repo_root), now or datetime.now()) + run_suffix
        run_dir = root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        match_contexts = load_match_contexts(root / match_run) if (match_run and setup == "tm") else None

        traces: list[CaseTrace] = []
        for case in selected:
            if dry_run:
                traces.append(CaseTrace(**_base_trace(case, run_id, setup), status="dry_run"))
            else:
                traces.append(
                    run_case(case, run_id, setup, cfg, db, retrieval_only, embed_model, match_contexts=match_contexts)
                )

        (run_dir / TRACES_NAME).write_text(
            "".join(t.model_dump_json() + "\n" for t in traces), encoding="utf-8"
        )
        if not dry_run:
            metrics = compute_metrics(traces, cfg)
            summary = render_summary(run_id, traces, metrics, cfg, retrieval_only=retrieval_only)
            (run_dir / SUMMARY_NAME).write_text(summary, encoding="utf-8")
        return EvalRun(run_id=run_id, run_dir=run_dir, traces=traces)
    finally:
        if owned:
            db.close()



def load_traces(run_dir: Path) -> list[CaseTrace]:
    """Read results/<run_id>/traces.jsonl back into CaseTrace objects."""
    path = run_dir / TRACES_NAME
    return [CaseTrace.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_runs(run_ids: list[str], settings: Settings, results_root: Path | None = None) -> str:
    """Metrics for each run side by side (recomputed from the saved traces; nothing is re-run). The provenance of
    each run (first trace) is shown, and a warning names every prompt whose version differs between runs. Every later
    run is also compared paired with the first (bootstrap over the shared cases)."""
    root = results_root or settings.resolve_path(settings.paths.results)
    traces = {run_id: load_traces(root / run_id) for run_id in run_ids}
    metrics = [compute_metrics(traces[run_id], settings) for run_id in run_ids]
    provenances = [
        next((t.provenance for t in traces[run_id] if t.provenance is not None), None) for run_id in run_ids
    ]
    paired = [
        (
            run_id,
            paired_deltas(
                traces[run_ids[0]],
                traces[run_id],
                resamples=settings.eval.bootstrap_resamples,
                seed=settings.eval.bootstrap_seed,
            ),
        )
        for run_id in run_ids[1:]
    ]
    return render_compare(run_ids, metrics, provenances, paired=paired)


SWEEP_CSV_NAME = "k_sweep.csv"
SWEEP_COLUMNS: tuple[str, ...] = (
    "k",
    "recall_at_k",
    "n_with_gold",
    "n_scored",
    "verdict_accuracy",
    "citation_precision",
    "citation_recall",
    "unsupported_part1",
    "unsupported_part2",
    "unsupported_combined",
    "exception_recall",
)


@dataclass(frozen=True)
class SweepRun:
    """What the k-sweep wrote: its id, folder, one row per k (see metrics.sweep_row) and the traces per k."""

    run_id: str
    run_dir: Path
    rows: list[dict]
    traces_by_k: dict[int, list[CaseTrace]]


def run_sweep(
    setup: Setup,
    split: str,
    ks: list[int],
    *,
    retrieval_only: bool = False,
    settings: Settings | None = None,
    conn: psycopg.Connection | None = None,
    embed_model: object | None = None,
    results_root: Path | None = None,
    cases_path: Path | None = None,
    now: datetime | None = None,
) -> SweepRun:
    """Final-k sweep: for each k, recall@k of the merged list and (unless retrieval_only) the verdict metrics with
    final_k = k. Setup d re-retrieves per k (its expansion starts from the final_k primary clauses); the other setups
    rank the same merged list for every k, so the retrieval runs once and only the verdicts change. Writes
    results/<run_id>/k_sweep.csv, traces_k<k>.jsonl and summary.md."""
    from policycheck.eval.metrics import sweep_row  # local import keeps the metrics module free of runner state
    from policycheck.eval.report import render_sweep

    if setup not in SETUPS:
        raise ValueError(f"unknown setup {setup!r}")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("--k needs one or more positive integers")
    cfg = settings or load_settings()
    owned = conn is None
    db = conn or connect(cfg.database_url)
    try:
        register_vector(db)
        all_cases = validate_cases(
            load_cases(cases_path or cfg.resolve_path(cfg.paths.cases)), known_clause_ids(db)
        )
        selected = select_cases(all_cases, split, False, None)
        run_id = make_run_id(f"{setup}-sweep", split, git_short_sha(cfg.repo_root), now or datetime.now())
        run_dir = (results_root or cfg.resolve_path(cfg.paths.results)) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)

        def traces_for(k: int) -> list[CaseTrace]:
            k_settings = cfg.model_copy(update={"retrieval": cfg.retrieval.model_copy(update={"final_k": k})})
            return [
                run_case(case, run_id, setup, k_settings, db, retrieval_only, embed_model) for case in selected
            ]

        shared: list[CaseTrace] | None = None
        traces_by_k: dict[int, list[CaseTrace]] = {}
        for k in ks:
            if retrieval_only and setup != "d":
                if shared is None:
                    shared = traces_for(k)
                traces_by_k[k] = shared
            else:
                traces_by_k[k] = traces_for(k)
            (run_dir / f"traces_k{k}.jsonl").write_text(
                "".join(t.model_dump_json() + "\n" for t in traces_by_k[k]), encoding="utf-8"
            )

        rows = [sweep_row(k, traces_by_k[k], cfg) for k in ks]
        _write_sweep_csv(run_dir / SWEEP_CSV_NAME, rows)
        (run_dir / SUMMARY_NAME).write_text(
            render_sweep(run_id, setup, split, rows, retrieval_only), encoding="utf-8"
        )
        return SweepRun(run_id=run_id, run_dir=run_dir, rows=rows, traces_by_k=traces_by_k)
    finally:
        if owned:
            db.close()


def _write_sweep_csv(path: Path, rows: list[dict]) -> None:
    lines = [",".join(SWEEP_COLUMNS)]
    for row in rows:
        cells = ["" if row.get(col) is None else f"{row[col]:.6f}" if isinstance(row.get(col), float) else str(row[col])
                 for col in SWEEP_COLUMNS]
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class RepeatsRun:
    """P3 repeats: the group id and folder (repeats.md), and the runs (one folder each, suffix -r1 .. -rN)."""

    group_id: str
    group_dir: Path
    runs: list[EvalRun]


def run_repeats(
    setup: Setup,
    split: str,
    repeats: int,
    *,
    settings: Settings | None = None,
    results_root: Path | None = None,
    cases_path: Path | None = None,
    now: datetime | None = None,
    match_run: str | None = None,
    retrieval_only: bool = False,
    limit: int | None = None,
    include_drafts: bool = False,
) -> RepeatsRun:
    """Run the split `repeats` times. The verdict (and agent loop) responses are not read from the disk cache, so the
    runs can differ; facets stay cached, so retrieval is the same in every repeat. Writes results/<group>/repeats.md
    with the mean and sample standard deviation of each metric across the repeats."""
    from policycheck.eval.repeats import render_repeats  # local import: repeats only needs metrics

    if repeats < 1:
        raise ValueError("--repeats needs a positive integer")
    cfg = settings or load_settings()
    stamp = now or datetime.now()
    root = results_root or cfg.resolve_path(cfg.paths.results)
    group_id = make_run_id(f"{setup}-x{repeats}", split, git_short_sha(cfg.repo_root), stamp)
    group_dir = root / group_id
    group_dir.mkdir(parents=True, exist_ok=False)
    runs: list[EvalRun] = []
    with bypass_cache_roles(REPEAT_BYPASS_ROLES):
        for index in range(1, repeats + 1):
            runs.append(
                run_eval(
                    setup,
                    split,
                    settings=cfg,
                    results_root=root,
                    cases_path=cases_path,
                    now=stamp,
                    match_run=match_run,
                    retrieval_only=retrieval_only,
                    limit=limit,
                    include_drafts=include_drafts,
                    run_suffix=f"-r{index}",
                )
            )
    metrics = [compute_metrics(run.traces, cfg) for run in runs]
    (group_dir / "repeats.md").write_text(
        render_repeats(group_id, [run.run_id for run in runs], metrics), encoding="utf-8"
    )
    return RepeatsRun(group_id=group_id, group_dir=group_dir, runs=runs)
