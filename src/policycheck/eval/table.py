"""P3 results table for the README: one row per run, from the traces on disk (nothing is re-run, nothing is called)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from policycheck.config import Settings
from policycheck.eval.metrics import Metrics, compute_metrics
from policycheck.eval.report import pct, pct_ci
from policycheck.eval.runner import TRACES_NAME, load_traces
from policycheck.eval.trace import CaseTrace

NO_LABELLED = "no labelled cases"
HEADER = (
    "| run | setup | recall@5 | recall@10 | verdict accuracy (95% CI) | citation precision | unsupported rate "
    "| exception recall | tokens/case | latency p50 (ms) | $/case | prompt versions "
    "| gate 4 fired | false abstention (gate 4) | repair success | repair precision |"
)


def discover_runs(root: Path) -> list[str]:
    """Run folders under root that have a traces file, sorted by name (run ids start with the timestamp)."""
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / TRACES_NAME).is_file())


def _prompt_versions(traces: Sequence[CaseTrace]) -> str:
    first = next((t.provenance for t in traces if t.provenance is not None), None)
    if first is None:
        return "n/a"
    return ", ".join(f"{name} {version}" for name, version in first.prompt_versions.items()) or "n/a"


def _sufficiency_cells(metrics: Metrics) -> list[str]:
    """S3 columns: gate 4 fired, its false-abstention rate, repair success and repair precision ("n/a" without a check)."""
    suff = metrics.sufficiency
    if suff is None:
        return ["n/a", "n/a", "n/a", "n/a"]
    return [
        pct(suff.gate_fire_rate),
        pct(suff.gate_false_abstention_rate),
        pct(suff.repair_success_rate),
        pct(suff.repair_precision),
    ]


def _row(run_id: str, traces: Sequence[CaseTrace], metrics: Metrics) -> str:
    setup = traces[0].setup if traces else "?"
    n = metrics.n_cases
    total_tokens = (
        metrics.usage["input_tokens"] + metrics.usage["output_tokens"] + metrics.usage["cache_read_tokens"]
    )
    total = metrics.latency_ms.get("total", {}).get("p50")
    cells = [
        run_id,
        setup,
        pct(metrics.recall["recall@5"]),
        pct(metrics.recall["recall@10"]),
        pct_ci(metrics, "verdict_accuracy", metrics.verdict_accuracy),
        pct_ci(metrics, "citation_precision", metrics.citation_precision),
        pct_ci(metrics, "unsupported_combined", metrics.unsupported_combined),
        pct_ci(metrics, "exception_recall", metrics.exception_recall),
        f"{total_tokens / n:.0f}" if n else "n/a",
        "n/a" if total is None else f"{total:.0f}",
        f"{metrics.usage['cost_usd'] / n:.4f}" if n else "n/a",
        _prompt_versions(traces),
        *_sufficiency_cells(metrics),
    ]
    return "| " + " | ".join(cells) + " |"


def results_table(run_ids: Sequence[str] | None, settings: Settings, results_root: Path | None = None) -> str:
    """Markdown table over the given runs (all runs on disk when run_ids is None). Runs with no labelled case are
    left out; when none is left, the answer is "no labelled cases"."""
    root = results_root or settings.resolve_path(settings.paths.results)
    ids = list(run_ids) if run_ids is not None else discover_runs(root)
    rows: list[str] = []
    for run_id in ids:
        traces = load_traces(root / run_id)
        metrics = compute_metrics(traces, settings)
        if metrics.n_cases == 0:
            continue
        rows.append(_row(run_id, traces, metrics))
    if not rows:
        return NO_LABELLED
    notes = [
        "tokens/case: input + output + cache-read tokens per labelled case. latency p50: total stage, per case.",
        "$/case: estimated from config.yaml prices. CIs are bootstrap 95% over cases.",
    ]
    return "\n".join([HEADER, "|" + "---|" * 16, *rows, "", *notes])
