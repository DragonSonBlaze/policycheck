"""S10: summary.md for one run and the side-by-side `eval compare` table. Plain markdown, no LLM."""

from __future__ import annotations

from collections.abc import Sequence

from policycheck.config import Settings
from policycheck.eval.gap import GapSummary
from policycheck.eval.metrics import KS, LATENCY_STAGES, VERDICTS, Metrics
from policycheck.eval.stats import PairedDelta
from policycheck.eval.trace import CaseTrace
from policycheck.llm.provenance import Provenance

WORST_CASES = 5
WORST_CUTOFF = 30


def pct(value: float | None) -> str:
    """0..1 share as a percentage, or n/a."""
    return "n/a" if value is None else f"{value * 100:.1f}%"


def ms(value: float | None) -> str:
    """Milliseconds, or n/a."""
    return "n/a" if value is None else f"{value:.1f}"


def pct_ci(metrics: Metrics, key: str, value: float | None) -> str:
    """A share with its bootstrap 95% interval when the run has one: "85.0% [70.0, 95.0]"."""
    if value is None or key not in metrics.ci:
        return pct(value)
    _point, lo, hi = metrics.ci[key]
    return f"{pct(value)} [{lo * 100:.1f}, {hi * 100:.1f}]"


def metric_rows(metrics: Metrics) -> list[tuple[str, str]]:
    """Label and formatted value for each row of the metric table. Headline shares carry their 95% CI."""
    rows: list[tuple[str, str]] = [
        ("cases scored (labelled, no error)", str(metrics.n_cases)),
        ("cases with a non-empty gold set", str(metrics.n_with_gold)),
        ("cases with a verdict", str(metrics.n_scored)),
        ("errored cases (not scored)", str(metrics.n_errors)),
    ]
    for k in KS:
        rows.append((f"recall@{k}", pct_ci(metrics, f"recall@{k}", metrics.recall[f"recall@{k}"])))
    rows.append(("recall@30, fused pool (reranker ceiling)", pct(metrics.recall_fused_pool)))
    rows.append(("hit@5", pct(metrics.hit_at_5)))
    rows.append(("verdict accuracy", pct_ci(metrics, "verdict_accuracy", metrics.verdict_accuracy)))
    rows.append(("citation precision", pct_ci(metrics, "citation_precision", metrics.citation_precision)))
    rows.append(("citation recall", pct_ci(metrics, "citation_recall", metrics.citation_recall)))
    rows.append(("unsupported answer, part 1 (gold insufficient, system answered)", pct(metrics.unsupported_part1)))
    rows.append(("unsupported answer, part 2 (answered, no gold or acceptable finding)", pct(metrics.unsupported_part2)))
    rows.append(("unsupported answer, combined", pct_ci(metrics, "unsupported_combined", metrics.unsupported_combined)))
    rows.append(("quote verified rate (verified / checked quotes)", pct(metrics.quote_verified_rate)))
    rows.append((f"quotes checked (n)", str(metrics.n_quotes)))
    rows.append(("abstention rate (insufficient_information given)", pct(metrics.abstention_rate)))
    rows.append((
        f"false abstention rate (gold not insufficient, n={metrics.n_false_abstention_denominator})",
        pct(metrics.false_abstention_rate),
    ))
    rows.append((f"payable match, within 1% (n={metrics.n_payable_cases})", pct(metrics.payable_match)))
    for stage in LATENCY_STAGES:
        info = metrics.latency_ms.get(stage)
        if info is None or not info.get("n"):
            continue
        rows.append((f"latency {stage} p50 / p95 (ms, n={int(info['n'])})", f"{ms(info['p50'])} / {ms(info['p95'])}"))
    if metrics.n_dependency_cases or metrics.via_contribution:
        rows.append(("dependency-closure recall", pct(metrics.dependency_closure_recall)))
        rows.append((f"exception recall (n={metrics.n_exception_cases})", pct_ci(metrics, "exception_recall", metrics.exception_recall)))
        rows.append(("verdict accuracy, decided-by-exception cases", pct(metrics.verdict_accuracy_exception)))
        rows.append(
            ("expansion tokens per case (mean)", "n/a" if metrics.tokens_added_mean is None else f"{metrics.tokens_added_mean:.0f}")
        )
        taxonomy = ", ".join(f"{name} {count}" for name, count in metrics.failure_taxonomy.items())
        rows.append(("failure taxonomy (wrong verdicts)", taxonomy or "none"))
    if metrics.rerank_cache["hits"] or metrics.rerank_cache["misses"]:
        rows.append(("rerank cache hits / misses", f"{metrics.rerank_cache['hits']} / {metrics.rerank_cache['misses']}"))
    rows.append(("LLM input tokens", f"{int(metrics.usage['input_tokens'])}"))
    rows.append(("LLM output tokens", f"{int(metrics.usage['output_tokens'])}"))
    rows.append(("LLM cache-read tokens", f"{int(metrics.usage['cache_read_tokens'])}"))
    rows.append(("estimated LLM cost (USD)", f"{metrics.usage['cost_usd']:.4f}"))
    return rows


def metric_table(metrics: Metrics) -> str:
    lines = ["| metric | value |", "|---|---|"]
    lines += [f"| {label} | {value} |" for label, value in metric_rows(metrics)]
    return "\n".join(lines)


def calibration_table(metrics: Metrics) -> str:
    """Accuracy (exact verdict match) per confidence level. A calibrated system is more accurate at High than at Low."""
    if not metrics.calibration:
        return "_No confidence levels in this run (retrieval-only runs have no verdict)._"
    lines = ["| confidence | n | correct | accuracy |", "|---|---|---|---|"]
    for level, row in metrics.calibration.items():
        lines.append(f"| {level} | {row['n']} | {row['correct']} | {pct(row['accuracy'])} |")
    return "\n".join(lines)


def provenance_lines(provenance: Provenance | None) -> list[str]:
    """The provenance block: prompt versions, model ids, config hash, reasoning flag."""
    if provenance is None:
        return ["- provenance: not recorded"]
    prompts = ", ".join(f"{name} {version}" for name, version in provenance.prompt_versions.items())
    models = ", ".join(f"{role} {model}" for role, model in provenance.model_ids.items())
    return [
        f"- prompt versions: {prompts or 'none'}",
        f"- models: {models or 'none'}",
        f"- config hash (sha256 of config.yaml): {provenance.config_hash[:16] or 'none'}",
        f"- structured reasoning: {'on' if provenance.reasoning else 'off' if provenance.reasoning is not None else 'n/a'}",
    ]


def via_table(metrics: Metrics) -> str:
    """Per via type: expansions shown to the verdict model and how many were cited in the kept findings."""
    if not metrics.via_contribution:
        return "_No expansions in this run (setups a0 and a add none)._"
    lines = ["| via type | expansions shown | cited in findings | cited share |", "|---|---|---|---|"]
    for via_type, counts in sorted(metrics.via_contribution.items()):
        share = counts["cited"] / counts["shown"] if counts["shown"] else None
        lines.append(f"| {via_type} | {counts['shown']} | {counts['cited']} | {pct(share)} |")
    return "\n".join(lines)


def gap_section(gap: GapSummary | None) -> str:
    """Phase-0 gap: rates, the taxonomy of missed clauses by clause_type and by graph reachability, the go/no-go line."""
    if gap is None or gap.n_cases == 0:
        return "_No gap measured: no labelled case with a retrieved context from this run._"

    def p(value: float | None) -> str:
        return pct(value)

    lines = [
        f"- cases measured: {gap.n_cases} ({gap.n_cases_with_targets} with a gold clause or dependency)",
        f"- missed share of gold + dependency clauses (mean per case): {p(gap.mean_missed_rate)}",
        f"- missed clauses: {gap.n_missed}; graph-reachable (one hop from a primary): {gap.n_recoverable}",
        f"- recoverable share, pooled over missed clauses: {p(gap.recoverable_share)}",
        f"- recoverable share, mean per case with a miss: {p(gap.mean_recoverable_share)}",
        f"- noise added (expansions not in the gold set), mean clauses per case: "
        f"{'n/a' if gap.mean_noise_added is None else f'{gap.mean_noise_added:.2f}'}",
        f"- noise share of the final context (mean per case): {p(gap.mean_noise_rate)}",
        "",
        "| clause_type | missed | graph-reachable | not reachable |",
        "|---|---|---|---|",
    ]
    for ctype, row in gap.taxonomy_by_type.items():
        lines.append(f"| {ctype} | {row['missed']} | {row['recoverable']} | {row['not_recoverable']} |")
    if not gap.taxonomy_by_type:
        lines.append("| none | 0 | 0 | 0 |")
    lines += ["", f"**{gap.go_no_go}**"]
    return "\n".join(lines)


def paired_section(base_id: str, deltas_by_run: Sequence[tuple[str, list[PairedDelta]]]) -> str:
    """Paired differences (run minus the base run) with the bootstrap 95% CI. significant: the CI excludes 0."""
    lines = [f"Paired differences against `{base_id}` (same cases; CI excludes 0 = significant).", ""]
    lines += ["| run | metric | n | delta | 95% CI | significant |", "|---|---|---|---|---|---|"]
    for run_id, deltas in deltas_by_run:
        for d in deltas:
            lines.append(
                f"| {run_id} | {d.metric} | {d.n} | {d.delta * 100:+.1f} pts | [{d.lo * 100:+.1f}, {d.hi * 100:+.1f}] "
                f"| {'significant' if d.significant else 'no'} |"
            )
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


def _facet_ranks(ranks: dict[str, int | None]) -> str:
    return "; ".join(f"{query[:60]}: {'-' if rank is None else rank}" for query, rank in ranks.items())


def rank_log_section(trace: CaseTrace) -> str:
    """The rank log of one case. Setups c and d (base c) add a column with the rank after reranking, per facet."""
    reranked = any(entry.reranked_per_facet for entry in trace.rank_log)
    lines = [
        f"#### {trace.case_id} ({trace.policy_id}, {trace.category})",
        "",
        f"Scenario: {trace.scenario}",
        "",
    ]
    if reranked:
        lines += ["| gold clause | per-facet ranks | reranked per-facet ranks | merged rank | in final context |", "|---|---|---|---|---|"]
    else:
        lines += ["| gold clause | per-facet ranks | merged rank | in final context |", "|---|---|---|---|"]
    for entry in trace.rank_log:
        merged = "-" if entry.merged_rank is None else str(entry.merged_rank)
        context = "yes" if entry.in_final_context else "no"
        if reranked:
            lines.append(
                f"| {entry.clause_id} | {_facet_ranks(entry.per_facet)} | {_facet_ranks(entry.reranked_per_facet)} "
                f"| {merged} | {context} |"
            )
        else:
            lines.append(f"| {entry.clause_id} | {_facet_ranks(entry.per_facet)} | {merged} | {context} |")
    return "\n".join(lines)


SWEEP_TABLE_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("k", "k", False),
    ("recall@k", "recall_at_k", True),
    ("verdict accuracy", "verdict_accuracy", True),
    ("citation precision", "citation_precision", True),
    ("unsupported, combined", "unsupported_combined", True),
    ("exception recall", "exception_recall", True),
    ("cases with a verdict", "n_scored", False),
)


def sweep_table(rows: Sequence[dict]) -> str:
    """Markdown table of the k-sweep: one row per k."""
    header = "| " + " | ".join(label for label, _, _ in SWEEP_TABLE_COLUMNS) + " |"
    lines = [header, "|" + "---|" * len(SWEEP_TABLE_COLUMNS)]
    for row in rows:
        cells = []
        for _label, key, is_pct in SWEEP_TABLE_COLUMNS:
            value = row.get(key)
            if is_pct:
                cells.append(pct(value))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def render_sweep(run_id: str, setup: str, split: str, rows: Sequence[dict], retrieval_only: bool) -> str:
    """summary.md of a k-sweep run: the table over k, with the note on what each column means."""
    note = (
        "Retrieval only: no verdict call. Only recall@k is measured."
        if retrieval_only
        else "Verdict metrics use final_k = k (the number of primary clauses in the verdict context)."
    )
    parts = [
        f"# k-sweep run {run_id}",
        "",
        f"- setup: {setup}; split: {split}; retrieval only: {'yes' if retrieval_only else 'no'}",
        f"- ks: {', '.join(str(r['k']) for r in rows)}",
        f"- {note}",
        "",
        "## k-sweep",
        "",
        sweep_table(rows),
        "",
    ]
    return "\n".join(parts)


def _ci_note(metrics: Metrics) -> list[str]:
    if not metrics.ci:
        return []
    return [
        "_Headline shares show a bootstrap 95% interval over cases (percentile, resamples and seed from config.yaml)._",
        "",
    ]


def _warnings_block(traces: Sequence[CaseTrace]) -> list[str]:
    seen: dict[str, None] = {}
    for trace in traces:
        for message in trace.warnings:
            seen.setdefault(message, None)
    if not seen:
        return []
    return ["## Warnings", "", *[f"- {message}" for message in seen], ""]


def _count_rate(n: int, rate: float | None) -> str:
    return f"{n} ({pct(rate)})"


def sufficiency_section(metrics: Metrics) -> str:
    """S3: the sufficiency check and the typed repair, then the selective accuracy curve. Empty text when no case
    carries a sufficiency record (the section says so)."""
    suff = metrics.sufficiency
    if suff is None:
        return "No sufficiency check ran in this run (suff.mode off, and not setup s)."
    rows = [
        ("cases with the check", str(suff.n_cases)),
        ("gate 4 fired (abstained before the verdict)", _count_rate(suff.n_gate_fired, suff.gate_fire_rate)),
        (f"gate 4 false abstention (of {suff.n_gate_denominator} answerable cases)", pct(suff.gate_false_abstention_rate)),
        ("initial clause gap (before repair)", str(suff.n_initial_gap)),
        ("repair attempted / successful", f"{suff.n_repair_attempted} / {suff.n_repair_success} "
                                          f"({pct(suff.repair_success_rate)} success)"),
        ("repaired clauses / correct (precision)", f"{suff.n_repairs} / {suff.n_repairs_correct} "
                                                    f"({pct(suff.repair_precision)})"),
        ("repaired tokens per attempted case (mean)", "n/a" if suff.repair_tokens_mean is None else f"{suff.repair_tokens_mean:.0f}"),
        (f"gold clause recall before -> after repair ({suff.n_recall_cases} cases)",
         f"{pct(suff.context_recall_before)} -> {pct(suff.context_recall_after)}"),
        ("graph-recoverable misses recovered by repair",
         f"{suff.n_recovered} of {suff.n_recoverable_before} ({pct(suff.recovered_recoverable_share)})"),
        ("rater calls per case (mean)", "n/a" if suff.rater_calls_mean is None else f"{suff.rater_calls_mean:.2f}"),
        ("rater latency per case, ms (mean)", "n/a" if suff.latency_ms_mean is None else f"{suff.latency_ms_mean:.0f}"),
        ("rater cost per case, USD (mean)", "n/a" if suff.cost_usd_mean is None else f"{suff.cost_usd_mean:.4f}"),
        ("repairs by missing type", ", ".join(f"{k} {v}" for k, v in sorted(suff.repair_types.items())) or "none"),
    ]
    lines = ["| measure | value |", "|---|---|", *(f"| {a} | {b} |" for a, b in rows)]
    if metrics.selective:
        lines += ["", "Selective accuracy (coverage and accuracy by tau; suff on applies gate 4 too):", "",
                  "| tau | suff | coverage | accuracy | answered | abstained | unknown |", "|---|---|---|---|---|---|---|"]
        for point in metrics.selective:
            lines.append(
                f"| {point.tau:.2f} | {'on' if point.suff else 'off'} | {pct(point.coverage)} | {pct(point.accuracy)} "
                f"| {point.n_answered} | {point.n_abstained} | {point.n_unknown} |"
            )
        lines.append("Unknown cases had no verdict call in this run, so their answer at that tau is not known (no re-run).")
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
        *provenance_lines(first.provenance if first else None),
        "",
        "## Metrics",
        "",
        metric_table(metrics),
        "",
        *_ci_note(metrics),
        "## Phase-0 gap (graph reachability of missed clauses)",
        "",
        gap_section(metrics.gap),
        "",
        *_warnings_block(traces),
        "## Calibration (accuracy per confidence level)",
        "",
        calibration_table(metrics),
        "",
        "## Per category",
        "",
        category_table(metrics),
        "",
        "## Expansion contribution (setup d)",
        "",
        via_table(metrics),
        "",
        "## Sufficiency check (gate 4) and typed repair",
        "",
        sufficiency_section(metrics),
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


def render_compare(
    run_ids: Sequence[str],
    metrics_by_run: Sequence[Metrics],
    provenances: Sequence[Provenance | None] | None = None,
    paired: Sequence[tuple[str, list[PairedDelta]]] | None = None,
) -> str:
    """Metrics side by side, one column per run. With provenances: the prompt versions, model ids and config hash of
    each run, and a warning for every prompt whose version differs between the runs (their numbers are not comparable).
    With paired: the paired differences of each later run against the first."""
    header = "| metric | " + " | ".join(run_ids) + " |"
    lines = [header, "|---" * (len(run_ids) + 1) + "|"]
    per_run = [dict(metric_rows(m)) for m in metrics_by_run]
    labels = [label for label, _ in metric_rows(metrics_by_run[0])] if metrics_by_run else []
    for label in labels:
        lines.append(f"| {label} | " + " | ".join(row.get(label, "n/a") for row in per_run) + " |")
    gap_lines = ["", "| gap | " + " | ".join(run_ids) + " |", "|---" * (len(run_ids) + 1) + "|"]
    gap_lines.append("| recoverable share (pooled) | " + " | ".join(
        pct(m.gap.recoverable_share) if m.gap else "n/a" for m in metrics_by_run) + " |")
    gap_lines.append("| missed clauses | " + " | ".join(str(m.gap.n_missed) if m.gap else "n/a" for m in metrics_by_run) + " |")
    lines += gap_lines
    if paired and len(paired) >= 1:
        lines += ["", paired_section(run_ids[0], paired)]
    if provenances is None:
        return "\n".join(lines)
    lines += ["", "| provenance | " + " | ".join(run_ids) + " |", "|---" * (len(run_ids) + 1) + "|"]
    lines.append("| prompt versions | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in (p.prompt_versions if p else {}).items()) or "n/a" for p in provenances) + " |")
    lines.append("| config hash | " + " | ".join(
        (p.config_hash[:16] if p and p.config_hash else "n/a") for p in provenances) + " |")
    lines.append("| models | " + " | ".join(
        ", ".join(f"{k} {v}" for k, v in (p.model_ids if p else {}).items()) or "n/a" for p in provenances) + " |")
    known = [p for p in provenances if p is not None]
    for first, other in zip(known, known[1:]):
        for diff in first.differences(other):
            lines.append("")
            lines.append(f"WARNING: runs differ in {diff}; their numbers are not directly comparable.")
    return "\n".join(lines)
