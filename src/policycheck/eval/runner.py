"""S10: `policycheck eval` runner. Retrieve (a0 or a), then verdict; one CaseTrace per case.

Every run writes results/<run_id>/traces.jsonl with everything the case produced, including the rank log for
each gold clause. Unless --dry-run, it also writes results/<run_id>/summary.md (see eval/report.py).
Dry runs make no retrieval call and no LLM call; they only check and list the selected cases.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import psycopg
from pgvector.psycopg import register_vector

from policycheck.answer.answer import answer_claim
from policycheck.answer.context import context_rows, fetch_clauses
from policycheck.config import Settings, load_settings
from policycheck.eval.cases import Case, known_clause_ids, load_cases, validate_cases
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.report import render_compare, render_summary
from policycheck.eval.trace import CaseTrace, GoldLabel, LlmCall, RankEntry
from policycheck.llm.provenance import build_provenance
from policycheck.index.db import connect
from policycheck.retrieve.pipeline import SETUPS, RetrievalResult, retrieve

Setup = Literal["a0", "a", "b", "c", "d"]
TRACES_NAME = "traces.jsonl"
SUMMARY_NAME = "summary.md"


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


def run_case(
    case: Case,
    run_id: str,
    setup: Setup,
    settings: Settings,
    conn: psycopg.Connection,
    retrieval_only: bool,
    embed_model: object | None = None,
) -> CaseTrace:
    """Retrieve for one case, then (unless retrieval_only) run the verdict. Errors are recorded, not raised."""
    base = {**_base_trace(case, run_id, setup), "provenance": build_provenance(settings)}
    try:
        result = retrieve(
            case.scenario, case.policy_id, setup, settings=settings, conn=conn, embed_model=embed_model
        )
        fields = _retrieval_fields(result, settings)
        verdict_fields: dict = {}
        if case.gold_dependency_ids:
            types = fetch_clauses(conn, case.gold_dependency_ids)
            fields["dependency_clause_types"] = {cid: row.clause_type for cid, row in types.items()}
        if not retrieval_only:
            primary_ids = fields["merged_clause_ids"][: settings.retrieval.final_k]
            rows = context_rows(conn, primary_ids, result.expansions)
            started = time.perf_counter()
            answer = answer_claim(
                case.scenario,
                result.facts,
                rows,
                primary_ids,
                result.rerank_scores or None,
                result.expansions,
                [f.facet_type for f in result.facets or []],
                settings,
                dependency_tags=setup == "d",
            )
            fields["timings_ms"]["verdict"] = round((time.perf_counter() - started) * 1000, 1)
            if answer.meta is not None:
                fields["llm_calls"].append(LlmCall(role="verdict", meta=answer.meta))
            verdict_fields = {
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
) -> EvalRun:
    """Run one setup on one split and write its folder under results/."""
    if setup not in SETUPS:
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
        run_id = make_run_id(setup, split, git_short_sha(cfg.repo_root), now or datetime.now())
        run_dir = (results_root or cfg.resolve_path(cfg.paths.results)) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)

        traces: list[CaseTrace] = []
        for case in selected:
            if dry_run:
                traces.append(CaseTrace(**_base_trace(case, run_id, setup), status="dry_run"))
            else:
                traces.append(run_case(case, run_id, setup, cfg, db, retrieval_only, embed_model))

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
    each run (first trace) is shown, and a warning names every prompt whose version differs between runs."""
    root = results_root or settings.resolve_path(settings.paths.results)
    traces = {run_id: load_traces(root / run_id) for run_id in run_ids}
    metrics = [compute_metrics(traces[run_id], settings) for run_id in run_ids]
    provenances = [
        next((t.provenance for t in traces[run_id] if t.provenance is not None), None) for run_id in run_ids
    ]
    return render_compare(run_ids, metrics, provenances)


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
