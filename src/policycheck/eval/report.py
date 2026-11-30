"""S10: summary.md for one run and the side-by-side `eval compare` table. Plain markdown, no LLM."""

from __future__ import annotations

from collections.abc import Sequence

from policycheck.config import Settings
from policycheck.eval.metrics import KS, LATENCY_STAGES, VERDICTS, Metrics
from policycheck.eval.trace import CaseTrace

WORST_CASES = 5
WORST_CUTOFF = 30


def pct(value: float | None) -> str:
    """0..1 share as a percentage, or n/a."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def ms(value: float | None) -> str:
    """Milliseconds, or n/a."""
    return "n/a" if value is None else f"{value:.1f}"


def metric_rows(metrics: Metrics) -> list[tuple[str, str]]:
    """Label and formatted value for each row of the metric table."""
    rows: list[tuple[str, str]] = [
        ("cases scored (labelled, no error)", str(metrics.n_cases)),
        ("cases with a non-empty gold set", str(metrics.n_with_gold)),
        ("cases with a verdict", str(metrics.n_scored)),
        ("errored cases (not scored)", str(metrics.n_errors)),
    ]
    for k in KS:
        rows.append((f"recall@{k}", pct(metrics.recall[f"recall@{k}"])))
    rows.append(("hit@5", pct(metrics.hit_at_5)))
    rows.append(("verdict accuracy", pct(metrics.verdict_accuracy)))
    rows.append(("citation precision", pct(metrics.citation_precision)))
    rows.append(("citation recall", pct(metrics.citation_recall)))
    rows.append(("unsupported answer, part 1 (gold insufficient, system answered)", pct(metrics.unsupported_part1)))
    rows.append(("unsupported answer, part 2 (answered, no gold or acceptable finding)", pct(metrics.unsupported_part2)))
    rows.append(("unsupported answer, combined", pct(metrics.unsupported_combined)))
    for stage in LATENCY_STAGES:
        info = metrics.latency_ms.get(stage)
        if info is None or not info.get("n"):
            continue
        rows.append((f"latency {stage} p50 / p95 (ms, n={int(info['n'])})", f"{ms(info['p50'])} / {ms(info['p95'])}"))
    if metrics.n_dependency_cases or metrics.via_contribution:
        rows.append(("dependency-closure recall", pct(metrics.dependency_closure_recall)))
        rows.append((f"exception recall (n={metrics.n_exception_cases})", pct(metrics.exception_recall)))
        rows.append(("verdict accuracy, decided-by-exception cases", pct(metrics.verdict_accuracy_exception)))
        rows.append(
            ("expansion tokens per case (mean)", "n/a" if metrics.tokens_added_mean is None else f"{metrics.tokens_added_mean:.0f}")
        )
        taxonomy = ", ".join(f"{name} {count}" for name, count in metrics.failure_taxonomy.items())
        rows.append(("failure taxonomy (wrong verdicts)", taxonomy or "none"))
    rows.append(("LLM input tokens", f"{int(metrics.usage['input_tokens'])}"))
    rows.append(("LLM output tokens", f"{int(metrics.usage['output_tokens'])}"))
    rows.append(("LLM cache-read tokens", f"{int(metrics.usage['cache_read_tokens'])}"))
    rows.append(("estimated LLM cost (USD)", f"{metrics.usage['cost_usd']:.4f}"))
    return rows


def metric_table(metrics: Metrics) -> str:
    lines = ["| metric | value |", "|---|---|"]
    lines += [f"| {label} | {value} |" for label, value in metric_rows(metrics)]
    return "\n".join(lines)


def via_table(metrics: Metrics) -> str:
    """Per via type: expansions shown to the verdict model and how many were cited in the kept findings."""
    if not metrics.via_contribution:
        return "_No expansions in this run (setups a0 and a add none)._"
    lines = ["| via type | expansions shown | cited in findings | cited share |", "|---|---|---|---|"]
    for via_type, counts in sorted(metrics.via_contribution.items()):
        share = counts["cited"] / counts["shown"] if counts["shown"] else None
        lines.append(f"| {via_type} | {counts['shown']} | {counts['cited']} | {pct(share)} |")
    return "\n".join(lines)


def category_table(metrics: Metrics) -> str:
    if not metrics.per_category:
        return "_No labelled cases in this run._"
    header = "| category | n | with gold | recall@5 | recall@10 | recall@30 | hit@5 | verdict accuracy |"
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for category, row in metrics.per_category.items():
        lines.append(
            f"| {category} | {row['n']} | {row['n_with_gold']} | {pct(row['recall@5'])} | {pct(row['recall@10'])} "
            f"| {pct(row['recall@30'])} | {pct(row['hit@5'])} | {pct(row['verdict_accuracy'])} |"
        )
    return "\n".join(lines)


def confusion_table(metrics: Metrics) -> str:
    columns = (*VERDICTS, "none")
    lines = ["| gold \\ system | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for gold in VERDICTS:
        row = metrics.confusion.get(gold, {})
        lines.append(f"| {gold} | " + " | ".join(str(row.get(c, 0)) for c in columns) + " |")
    return "\n".join(lines)


def missing_from_top(trace: CaseTrace, cutoff: int = WORST_CUTOFF) -> list[str]:
    """Gold clauses that are not in the merged top `cutoff`."""
    top = set(trace.merged_clause_ids[:cutoff])
    return [cid for cid in trace.gold.gold_clause_ids if cid not in top]


def worst_cases(traces: Sequence[CaseTrace], limit: int = WORST_CASES) -> list[CaseTrace]:
    """Labelled cases with a gold clause missing from the top 30, most missing first, then by case_id."""
    candidates = [
        t for t in traces if t.status == "ok" and t.gold.gold_verdict is not None and missing_from_top(t)
    ]
    candidates.sort(key=lambda t: (-len(missing_from_top(t)), t.case_id))
    return candidates[:limit]


def rank_log_section(trace: CaseTrace) -> str:
    lines = [
        f"#### {trace.case_id} ({trace.policy_id}, {trace.category})",
        "",
        f"Scenario: {trace.scenario}",
        "",
        "| gold clause | per-facet ranks | merged rank | in final context |",
        "|---|---|---|---|",
    ]
    for entry in trace.rank_log:
        per = "; ".join(
            f"{query[:60]}: {'-' if rank is None else rank}" for query, rank in entry.per_facet.items()
        )
        merged = "-" if entry.merged_rank is None else str(entry.merged_rank)
        lines.append(f"| {entry.clause_id} | {per} | {merged} | {'yes' if entry.in_final_context else 'no'} |")
    return "\n".join(lines)


def render_summary(
    run_id: str,
    traces: Sequence[CaseTrace],
    metrics: Metrics,
    settings: Settings,
    retrieval_only: bool,
) -> str:
    """The summary.md text: header, metric table, per-category table, confusion matrix, worst cases."""
    first = traces[0] if traces else None
    setup = first.setup if first else "?"
    split = first.split if first else "?"
    worst = worst_cases(traces)
    parts = [
        f"# Eval run {run_id}",
        "",
        f"- setup: {setup}; split: {split}; retrieval only: {'yes' if retrieval_only else 'no'}",
        f"- models: facets {settings.models.facets}, verdict {settings.models.verdict}",
        f"- retrieval: pool_k {settings.retrieval.pool_k}, final_k {settings.retrieval.final_k}, "
        f"max_facets {settings.retrieval.max_facets}",
        "",
        "## Metrics",
        "",
        metric_table(metrics),
        "",
        "## Per category",
        "",
        category_table(metrics),
        "",
        "## Expansion contribution (setup d)",
        "",
        via_table(metrics),
        "",
        "## Verdict confusion matrix",
        "",
        confusion_table(metrics),
        "",
        f"## Worst cases (gold clause missing from the top {WORST_CUTOFF})",
        "",
    ]
    if not worst:
        parts.append(f"No labelled case has a gold clause outside the top {WORST_CUTOFF}.")
    for trace in worst:
        parts += [rank_log_section(trace), "", f"Missing from top {WORST_CUTOFF}: {', '.join(missing_from_top(trace))}", ""]
    return "\n".join(parts).rstrip() + "\n"


def render_compare(run_ids: Sequence[str], metrics_by_run: Sequence[Metrics]) -> str:
    """Metrics side by side, one column per run."""
    header = "| metric | " + " | ".join(run_ids) + " |"
    lines = [header, "|---" * (len(run_ids) + 1) + "|"]
    per_run = [dict(metric_rows(m)) for m in metrics_by_run]
    labels = [label for label, _ in metric_rows(metrics_by_run[0])] if metrics_by_run else []
    for label in labels:
        lines.append(f"| {label} | " + " | ".join(row.get(label, "n/a") for row in per_run) + " |")
    return "\n".join(lines)
