"""S10: metrics over CaseTrace records. Pure functions; the per-metric rules are the ones in V1_PLAN.md.

Conventions (where the plan is silent, the choice is stated here and in the report):
- A case with an empty gold set has no recall, hit or citation recall value; it is left out of those averages.
- Verdict accuracy and the unsupported-answer rates use only cases that have a verdict (retrieval-only runs have none).
- Errored cases are counted in n_errors and left out of every metric.
- Latency percentiles are nearest-rank: the value at position ceil(p/100 * n) in the sorted list.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from policycheck.config import Settings
from policycheck.eval.gap import GapSummary, gap_summary
from policycheck.eval.selective import SelectivePoint, selective_points
from policycheck.eval.suffmetrics import SufficiencySummary, sufficiency_summary
from policycheck.eval.stats import metric_intervals
from policycheck.eval.trace import CaseTrace
from policycheck.answer.abstain import ABSTAIN
from policycheck.llm.client import CallMeta, estimate_cost

LONG_CONTEXT_SETUP = "lc"  # no ranking: recall@k is not defined for it (the whole policy is in context)

VERDICTS: tuple[str, ...] = ("covered", "not_covered", "partly_covered", "insufficient_information")
NO_VERDICT = "none"
KS: tuple[int, ...] = (5, 10, 30)
LATENCY_STAGES: tuple[str, ...] = (
    "facets", "embed", "search", "sparse", "fuse", "rerank", "merge", "expand", "verdict", "total"
)


# ---------- per-case rules ----------


def recall_at_k(gold: Sequence[str], merged: Sequence[str], k: int) -> float | None:
    """|gold ∩ merged[:k]| / |gold|. None when there is no gold. Acceptable clauses are not in the formula."""
    if not gold:
        return None
    return len(set(gold) & set(merged[:k])) / len(set(gold))


def hit_at_k(gold: Sequence[str], merged: Sequence[str], k: int = 5) -> int | None:
    """1 when any gold clause is in merged[:k], else 0. None when there is no gold."""
    if not gold:
        return None
    return int(bool(set(gold) & set(merged[:k])))


def pool_recall(gold: Sequence[str], pool: Sequence[str]) -> float | None:
    """|gold ∩ pool| / |gold| for a candidate pool with no cut-off (the union of per-facet fused lists, P1).
    None when there is no gold. A gold clause outside the pool cannot be recovered by reranking."""
    if not gold:
        return None
    return len(set(gold) & set(pool)) / len(set(gold))


def citation_precision(
    cited: Sequence[str],
    gold: Sequence[str],
    acceptable: Sequence[str],
    gold_verdict: str | None,
) -> float:
    """(cited ∩ (gold ∪ acceptable)) / cited. With no citations: 1 when gold is insufficient_information, else 0."""
    cited_set = set(cited)
    if not cited_set:
        return 1.0 if gold_verdict == ABSTAIN else 0.0
    allowed = set(gold) | set(acceptable)
    return len(cited_set & allowed) / len(cited_set)


def citation_recall(cited: Sequence[str], gold: Sequence[str]) -> float | None:
    """(cited ∩ gold) / gold. None when there is no gold."""
    if not gold:
        return None
    return len(set(cited) & set(gold)) / len(set(gold))


def dependency_closure_recall(gold_dependency_ids: Sequence[str], context_ids: Sequence[str]) -> float | None:
    """|gold dependencies ∩ final context| / |gold dependencies|. None when the case has no gold dependencies."""
    if not gold_dependency_ids:
        return None
    return len(set(gold_dependency_ids) & set(context_ids)) / len(set(gold_dependency_ids))


def exception_recall(
    gold_dependency_ids: Sequence[str], context_ids: Sequence[str], decided_by_exception: bool
) -> float | None:
    """dependency_closure_recall restricted to decided_by_exception cases. None for any other case."""
    if not decided_by_exception:
        return None
    return dependency_closure_recall(gold_dependency_ids, context_ids)


FAILURE_CATEGORIES: tuple[str, ...] = (
    "missing_primary",
    "missing_definition",
    "missing_exception",
    "missing_table",
    "misread",
)


def classify_failure(
    gold_clause_ids: Sequence[str],
    gold_dependency_ids: Sequence[str],
    dependency_clause_types: dict[str, str],
    decided_by_exception: bool,
    context_ids: Sequence[str],
) -> str:
    """Failure taxonomy for one wrong verdict, first matching rule wins:
    missing_primary (a gold clause is not in the context); missing_definition (a missing gold dependency is a
    definition); missing_exception (decided_by_exception and a gold dependency is missing); missing_table (a
    missing gold dependency is a table row); else misread (everything needed was in the context)."""
    context = set(context_ids)
    if any(cid not in context for cid in gold_clause_ids):
        return "missing_primary"
    missing = [cid for cid in gold_dependency_ids if cid not in context]
    if any(dependency_clause_types.get(cid) == "definition" for cid in missing):
        return "missing_definition"
    if decided_by_exception and missing:
        return "missing_exception"
    if any(dependency_clause_types.get(cid) == "table_row" for cid in missing):
        return "missing_table"
    return "misread"


def via_contribution(expansions: Sequence[dict], cited_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
    """Per via type: (expansions shown, expansions cited in the kept findings)."""
    cited = set(cited_ids)
    out: dict[str, tuple[int, int]] = {}
    for item in expansions:
        shown, hits = out.get(item["via_type"], (0, 0))
        out[item["via_type"]] = (shown + 1, hits + (1 if item["clause_id"] in cited else 0))
    return out


class UnsupportedFlags(BaseModel):
    """Per-case unsupported-answer flags. None means the case is outside that part's denominator."""

    part1: bool | None
    part2: bool | None


def unsupported_flags(
    gold_verdict: str | None,
    system_verdict: str | None,
    finding_clause_ids: Sequence[str],
    gold: Sequence[str],
    acceptable: Sequence[str],
) -> UnsupportedFlags:
    """Part 1: gold is insufficient_information but the system answered otherwise.
    Part 2: the system answered (not insufficient_information) but none of its kept findings is a gold or acceptable clause.
    """
    if system_verdict is None:
        return UnsupportedFlags(part1=None, part2=None)
    part1 = (system_verdict != ABSTAIN) if gold_verdict == ABSTAIN else None
    part2: bool | None = None
    if system_verdict != ABSTAIN:
        allowed = set(gold) | set(acceptable)
        part2 = not any(cid in allowed for cid in finding_clause_ids)
    return UnsupportedFlags(part1=part1, part2=part2)


PAYABLE_TOLERANCE = 0.01  # payable_match: within +-1% of the gold payable amount
CONFIDENCE_LEVELS: tuple[str, ...] = ("High", "Medium", "Low")


def payable_matches(payable: int | None, gold: int | None) -> bool | None:
    """Within +-1% of the gold payable amount (exact 0 when gold is 0). None when the case has no gold amount."""
    if gold is None:
        return None
    if payable is None:
        return False
    return abs(payable - gold) <= PAYABLE_TOLERANCE * abs(gold)


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0..100). None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return float(ordered[rank - 1])


# ---------- aggregate rules ----------


def mean(values: Iterable[float | None]) -> float | None:
    """Mean of the non-None values; None when there are none."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present) / len(present)


def verdict_accuracy(pairs: Sequence[tuple[str, str | None]]) -> float | None:
    """Exact match of (gold, system) verdicts. Pairs with no system verdict are not scored."""
    scored = [(g, s) for g, s in pairs if s is not None]
    if not scored:
        return None
    return sum(1 for g, s in scored if g == s) / len(scored)


def confusion_matrix(pairs: Sequence[tuple[str, str | None]]) -> dict[str, dict[str, int]]:
    """Rows are gold verdicts, columns system verdicts (plus "none" when the system gave no verdict)."""
    columns = (*VERDICTS, NO_VERDICT)
    matrix: dict[str, dict[str, int]] = {row: {col: 0 for col in columns} for row in VERDICTS}
    for gold, system in pairs:
        column = system if system is not None else NO_VERDICT
        row = matrix.setdefault(gold, {col: 0 for col in columns})
        row[column] = row.get(column, 0) + 1
    return matrix


def rate(flags: Sequence[bool | None]) -> float | None:
    """Share of True among the non-None flags. None when the denominator is empty."""
    present = [f for f in flags if f is not None]
    if not present:
        return None
    return sum(1 for f in present if f) / len(present)


def usage_totals(calls: Iterable[CallMeta], settings: Settings) -> dict[str, float]:
    """Summed tokens and estimated USD cost over LLM calls (cache hits cost nothing)."""
    totals: dict[str, float] = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cost_usd": 0.0}
    for meta in calls:
        totals["input_tokens"] += meta.input_tokens
        totals["output_tokens"] += meta.output_tokens
        totals["cache_read_tokens"] += meta.cache_read_tokens
        totals["cost_usd"] += estimate_cost(meta, settings)
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    return totals


def stage_values(traces: Sequence[CaseTrace]) -> dict[str, list[float]]:
    """Latency values (ms) per stage. The facets stage only counts runs that made a facets call."""
    values: dict[str, list[float]] = {stage: [] for stage in LATENCY_STAGES}
    for trace in traces:
        for stage in LATENCY_STAGES:
            if stage == "facets" and trace.setup == "a0":
                continue
            if stage == "verdict" and trace.system_verdict is None:
                continue
            if stage in trace.timings_ms:
                values[stage].append(float(trace.timings_ms[stage]))
    return values


class Metrics(BaseModel):
    """Every number in the summary table. Fields that need verdicts are None in retrieval-only runs."""

    n_cases: int
    n_errors: int
    n_with_gold: int
    n_scored: int
    recall: dict[str, float | None]
    # P1: recall of the RRF-fused candidate pool (union of per-facet top pool_k): the reranker's ceiling.
    recall_fused_pool: float | None = None
    rerank_cache: dict[str, int] = Field(default_factory=lambda: {"hits": 0, "misses": 0})
    hit_at_5: float | None
    verdict_accuracy: float | None
    confusion: dict[str, dict[str, int]]
    citation_precision: float | None
    citation_recall: float | None
    unsupported_part1: float | None
    unsupported_part2: float | None
    unsupported_combined: float | None
    latency_ms: dict[str, dict[str, float | None]]
    usage: dict[str, float]
    per_category: dict[str, dict[str, Any]] = Field(default_factory=dict)
    # E3 (setup d). Zero or None for setups a0/a, which carry no dependencies or expansions.
    dependency_closure_recall: float | None = None
    n_dependency_cases: int = 0
    exception_recall: float | None = None
    n_exception_cases: int = 0
    verdict_accuracy_exception: float | None = None
    tokens_added_mean: float | None = None
    failure_taxonomy: dict[str, int] = Field(default_factory=dict)
    via_contribution: dict[str, dict[str, int]] = Field(default_factory=dict)
    # P2 answer trust. quote_verified_rate: verified quotes / all checked quotes. abstention: insufficient_information
    # given (by any gate or the model); false_abstention: abstained while gold is not insufficient_information.
    quote_verified_rate: float | None = None
    n_quotes: int = 0
    abstention_rate: float | None = None
    false_abstention_rate: float | None = None
    n_false_abstention_denominator: int = 0
    payable_match: float | None = None
    n_payable_cases: int = 0
    # Confidence level -> {n, correct, accuracy}: accuracy is the exact verdict match within each level.
    calibration: dict[str, dict[str, float | int | None]] = Field(default_factory=dict)
    # P3. ci: metric -> [point, lo, hi], a seeded bootstrap 95% interval over cases (stats.CI_METRICS).
    # gap: the Phase-0 gap of the run (gap.py). Both are computed from the traces alone.
    ci: dict[str, list[float]] = Field(default_factory=dict)
    gap: GapSummary | None = None
    # S3 sufficiency check (gate 4) and typed repair: None when no case carries a sufficiency record. selective: the
    # accuracy-versus-coverage curve over tau and gate 4 (eval/selective.py), empty without reranker scores.
    sufficiency: SufficiencySummary | None = None
    selective: list[SelectivePoint] = Field(default_factory=list)


def _case_metrics(trace: CaseTrace) -> dict[str, Any]:
    gold = trace.gold.gold_clause_ids
    acceptable = trace.gold.acceptable_clause_ids
    cited = trace.cited_clause_ids()
    verdict = trace.system_verdict
    # P2: the unsupported-answer rate counts verified quotes only (a failed or partial quote does not support).
    verified = trace.verified_clause_ids()
    flags = unsupported_flags(trace.gold.gold_verdict, verdict, verified, gold, acceptable)
    ranked = trace.setup != LONG_CONTEXT_SETUP
    row: dict[str, Any] = {f"recall@{k}": recall_at_k(gold, trace.merged_clause_ids, k) if ranked else None for k in KS}
    row["hit@5"] = hit_at_k(gold, trace.merged_clause_ids, 5) if ranked else None
    row["fused_pool"] = pool_recall(gold, trace.fused_pool_clause_ids) if ranked else None
    row["has_verdict"] = verdict is not None
    row["verdict_pair"] = (trace.gold.gold_verdict, verdict)
    row["citation_precision"] = (
        citation_precision(cited, gold, acceptable, trace.gold.gold_verdict) if verdict is not None else None
    )
    row["citation_recall"] = citation_recall(cited, gold) if verdict is not None else None
    row["unsupported_part1"] = flags.part1
    row["unsupported_part2"] = flags.part2
    row["unsupported_any"] = None if verdict is None else bool(flags.part1 or flags.part2)
    context = trace.context_clause_ids
    row["dep_recall"] = dependency_closure_recall(trace.gold.gold_dependency_ids, context)
    row["exc_recall"] = exception_recall(trace.gold.gold_dependency_ids, context, trace.gold.decided_by_exception)
    row["decided_by_exception"] = trace.gold.decided_by_exception
    row["expansion_tokens"] = trace.expansion_tokens
    row["wrong"] = (
        classify_failure(
            gold,
            trace.gold.gold_dependency_ids,
            trace.dependency_clause_types,
            trace.gold.decided_by_exception,
            context,
        )
        if verdict is not None and trace.gold.gold_verdict is not None and verdict != trace.gold.gold_verdict
        else None
    )
    row["via"] = via_contribution([e.model_dump(mode="json") for e in trace.expansions], cited)
    row["quotes"] = trace.quote_counts() if verdict is not None else (0, 0)
    row["abstained"] = None if verdict is None else verdict == ABSTAIN
    row["gold_not_abstain"] = trace.gold.gold_verdict != ABSTAIN if verdict is not None else None
    row["payable_match"] = (
        payable_matches(trace.cost.payable_inr if trace.cost is not None else None, trace.gold.gold_payable_inr)
        if verdict is not None
        else None
    )
    row["confidence"] = trace.confidence.level if trace.confidence is not None and verdict is not None else None
    row["correct"] = None if verdict is None else verdict == trace.gold.gold_verdict
    return row


def labelled_ok(traces: Sequence[CaseTrace]) -> list[CaseTrace]:
    """The traces every metric is computed over: status ok and a gold verdict (drafts and errors are left out)."""
    return [t for t in traces if t.status == "ok" and t.gold.gold_verdict is not None]


def case_rows(traces: Sequence[CaseTrace]) -> list[tuple[CaseTrace, dict[str, Any]]]:
    """Each labelled ok trace with its per-case metric row (the rules of _case_metrics), in trace order."""
    return [(t, _case_metrics(t)) for t in labelled_ok(traces)]


def _summarize(traces: Sequence[CaseTrace], settings: Settings) -> dict[str, Any]:
    rows = [_case_metrics(t) for t in traces]
    gold_rows = [r for r, t in zip(rows, traces, strict=True) if t.gold.gold_clause_ids]
    scored = [r for r in rows if r["has_verdict"]]
    stage_lists = stage_values(traces)
    return {
        "n_cases": len(traces),
        "n_with_gold": len(gold_rows),
        "n_scored": len(scored),
        "recall": {f"recall@{k}": mean(r[f"recall@{k}"] for r in gold_rows) for k in KS},
        "hit_at_5": mean(r["hit@5"] for r in gold_rows),
        "verdict_accuracy": verdict_accuracy([r["verdict_pair"] for r in scored]),
        "confusion": confusion_matrix([r["verdict_pair"] for r in scored]),
        "citation_precision": mean(r["citation_precision"] for r in scored),
        "citation_recall": mean(r["citation_recall"] for r in scored),
        "unsupported_part1": rate([r["unsupported_part1"] for r in scored]),
        "unsupported_part2": rate([r["unsupported_part2"] for r in scored]),
        "unsupported_combined": rate([r["unsupported_any"] for r in scored]),
        "latency_ms": {
            stage: {
                "p50": percentile(values, 50),
                "p95": percentile(values, 95),
                "n": float(len(values)),
            }
            for stage, values in stage_lists.items()
        },
        "usage": usage_totals((c.meta for t in traces for c in t.llm_calls), settings),
        "recall_fused_pool": mean(r["fused_pool"] for r in gold_rows),
        "rerank_cache": {
            "hits": sum(t.rerank_cache_hits for t in traces),
            "misses": sum(t.rerank_cache_misses for t in traces),
        },
        "dependency_closure_recall": mean(r["dep_recall"] for r in rows),
        "n_dependency_cases": sum(1 for r in rows if r["dep_recall"] is not None),
        "exception_recall": mean(r["exc_recall"] for r in rows),
        "n_exception_cases": sum(1 for r in rows if r["exc_recall"] is not None),
        "verdict_accuracy_exception": verdict_accuracy(
            [r["verdict_pair"] for r in scored if r["decided_by_exception"]]
        ),
        "tokens_added_mean": mean(float(r["expansion_tokens"]) for r in rows),
        "failure_taxonomy": _taxonomy([r["wrong"] for r in scored]),
        "via_contribution": _via_totals([r["via"] for r in rows]),
        "quote_verified_rate": _quote_rate([r["quotes"] for r in scored]),
        "n_quotes": sum(r["quotes"][1] for r in scored),
        "abstention_rate": rate([r["abstained"] for r in scored]),
        "false_abstention_rate": rate([r["abstained"] for r in scored if r["gold_not_abstain"]]),
        "n_false_abstention_denominator": sum(1 for r in scored if r["gold_not_abstain"]),
        "payable_match": rate([r["payable_match"] for r in scored]),
        "n_payable_cases": sum(1 for r in scored if r["payable_match"] is not None),
        "calibration": _calibration(scored),
    }


def _quote_rate(counts: Sequence[tuple[int, int]]) -> float | None:
    checked = sum(total for _, total in counts)
    return None if checked == 0 else sum(verified for verified, _ in counts) / checked


def _calibration(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    """Accuracy per confidence level over the scored labelled cases that have a confidence."""
    table: dict[str, dict[str, float | int | None]] = {}
    for level in CONFIDENCE_LEVELS:
        subset = [r for r in rows if r["confidence"] == level]
        correct = sum(1 for r in subset if r["correct"])
        table[level] = {
            "n": len(subset),
            "correct": correct,
            "accuracy": (correct / len(subset)) if subset else None,
        }
    return table


def _taxonomy(labels: Sequence[str | None]) -> dict[str, int]:
    counts = {category: 0 for category in FAILURE_CATEGORIES}
    for label in labels:
        if label is not None:
            counts[label] += 1
    return counts


def _via_totals(per_case: Sequence[dict[str, tuple[int, int]]]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for case in per_case:
        for via_type, (shown, cited) in case.items():
            entry = totals.setdefault(via_type, {"shown": 0, "cited": 0})
            entry["shown"] += shown
            entry["cited"] += cited
    return totals


def compute_metrics(traces: Sequence[CaseTrace], settings: Settings) -> Metrics:
    """Metrics for one run. Only labelled cases that ran without error count (drafts have no gold, so they are
    left out); per-category rows use the same rules."""
    ok = labelled_ok(traces)
    summary = _summarize(ok, settings)
    per_category: dict[str, dict[str, Any]] = {}
    for category in sorted({t.category for t in ok}):
        subset = [t for t in ok if t.category == category]
        part = _summarize(subset, settings)
        per_category[category] = {
            "n": part["n_cases"],
            "n_with_gold": part["n_with_gold"],
            **part["recall"],
            "hit@5": part["hit_at_5"],
            "verdict_accuracy": part["verdict_accuracy"],
        }
    return Metrics(
        n_errors=sum(1 for t in traces if t.status == "error"),
        per_category=per_category,
        ci=metric_intervals(ok, resamples=settings.eval.bootstrap_resamples, seed=settings.eval.bootstrap_seed),
        gap=gap_summary(ok, settings.eval.gap_go_threshold),
        sufficiency=sufficiency_summary(ok, settings),
        selective=selective_points(ok),
        **summary,
    )


SWEEP_KEYS: tuple[str, ...] = ("n_with_gold", "n_scored", "verdict_accuracy", "citation_precision", "citation_recall",
                               "unsupported_part1", "unsupported_part2", "unsupported_combined", "exception_recall")


def sweep_row(k: int, traces: Sequence[CaseTrace], settings: Settings) -> dict[str, Any]:
    """One row of the k-sweep: recall@k of the merged list over the labelled cases with gold, and the verdict metrics
    of the same traces (None in retrieval-only runs). The traces must come from a run with final_k = k."""
    ok = [t for t in traces if t.status == "ok" and t.gold.gold_verdict is not None]
    metrics = compute_metrics(traces, settings)
    row: dict[str, Any] = {"k": k, "recall_at_k": mean(recall_at_k(t.gold.gold_clause_ids, t.merged_clause_ids, k) for t in ok)}
    for key in SWEEP_KEYS:
        row[key] = getattr(metrics, key, None)
    row["n_with_gold"] = metrics.n_with_gold
    row["n_scored"] = metrics.n_scored
    return row
