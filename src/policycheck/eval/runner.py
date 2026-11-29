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

from policycheck.answer.context import fetch_clauses
from policycheck.answer.verdict import run_verdict
from policycheck.config import Settings, load_settings
from policycheck.eval.cases import Case, known_clause_ids, load_cases, validate_cases
from policycheck.eval.metrics import compute_metrics
from policycheck.eval.report import render_compare, render_summary
from policycheck.eval.trace import CaseTrace, GoldLabel, LlmCall, RankEntry
from policycheck.index.db import connect
from policycheck.retrieve.pipeline import RetrievalResult, retrieve

Setup = Literal["a0", "a"]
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


def build_rank_log(
    gold_ids: list[str],
    per_facet: dict[str, list[str]],
    merged_ids: list[str],
    context_ids: list[str],
) -> list[RankEntry]:
    """For each gold clause: its 1-based rank in each facet list, in the merged list, and whether it is in context."""
    entries: list[RankEntry] = []
    for clause_id in gold_ids:
        per = {query: (ids.index(clause_id) + 1 if clause_id in ids else None) for query, ids in per_facet.items()}
        merged_rank = merged_ids.index(clause_id) + 1 if clause_id in merged_ids else None
        entries.append(
            RankEntry(
                clause_id=clause_id,
                per_facet=per,
                merged_rank=merged_rank,
                in_final_context=clause_id in context_ids,
            )
        )
    return entries


def _gold(case: Case) -> GoldLabel:
    return GoldLabel(
        gold_verdict=case.gold_verdict,
        gold_clause_ids=case.gold_clause_ids,
        acceptable_clause_ids=case.acceptable_clause_ids,
        gold_payable_inr=case.gold_payable_inr,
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
    context_ids = merged_ids[: settings.retrieval.final_k]
    return {
        "facts": result.facts.model_dump(mode="json") if result.facts is not None else None,
        "facets": [f.model_dump(mode="json") for f in result.facets] if result.facets is not None else None,
        "per_facet": result.per_facet,
        "merged_clause_ids": merged_ids,
        "merged": [r.model_dump(mode="json") for r in result.ranked],
        "context_clause_ids": context_ids,
        "timings_ms": dict(result.timings_ms),
        "llm_calls": [LlmCall(role="facets", meta=m) for m in result.llm_meta],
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
    base = _base_trace(case, run_id, setup)
    try:
        result = retrieve(
            case.scenario, case.policy_id, setup, settings=settings, conn=conn, embed_model=embed_model
        )
        fields = _retrieval_fields(result, settings)
        verdict_fields: dict = {}
        if not retrieval_only:
            context_ids = fields["context_clause_ids"]
            clauses = fetch_clauses(conn, context_ids)
            rows = [clauses[cid] for cid in context_ids if cid in clauses]
            started = time.perf_counter()
            run = run_verdict(case.scenario, result.facts, rows)
            fields["timings_ms"]["verdict"] = round((time.perf_counter() - started) * 1000, 1)
            fields["llm_calls"].append(LlmCall(role="verdict", meta=run.meta))
            verdict_fields = {
                "system_verdict": run.output.verdict,
                "system_summary": run.output.summary,
                "findings": run.output.findings,
                "dropped_findings": run.dropped_findings,
            }
        rank_log = build_rank_log(
            case.gold_clause_ids, result.per_facet, fields["merged_clause_ids"], fields["context_clause_ids"]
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
    if setup not in ("a0", "a"):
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
    """Metrics for each run side by side (recomputed from the saved traces; nothing is re-run)."""
    root = results_root or settings.resolve_path(settings.paths.results)
    metrics = [compute_metrics(load_traces(root / run_id), settings) for run_id in run_ids]
    return render_compare(run_ids, metrics)
