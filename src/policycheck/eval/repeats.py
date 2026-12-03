"""P3 repeats: mean and sample standard deviation of each headline metric across repeated runs of one split."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from policycheck.eval.metrics import Metrics

# (label, value of one run's Metrics, is a share). Costs and tokens are per labelled case.
REPEAT_METRICS: tuple[tuple[str, Callable[[Metrics], float | None], bool], ...] = (
    ("recall@5", lambda m: m.recall.get("recall@5"), True),
    ("recall@10", lambda m: m.recall.get("recall@10"), True),
    ("verdict accuracy", lambda m: m.verdict_accuracy, True),
    ("citation precision", lambda m: m.citation_precision, True),
    ("unsupported answer, combined", lambda m: m.unsupported_combined, True),
    ("exception recall", lambda m: m.exception_recall, True),
    ("LLM tokens per case", lambda m: _per_case(m, m.usage.get("input_tokens", 0) + m.usage.get("output_tokens", 0)
                                              + m.usage.get("cache_read_tokens", 0)), False),
    ("estimated cost per case (USD)", lambda m: _per_case(m, m.usage.get("cost_usd", 0.0)), False),
)


def _per_case(metrics: Metrics, total: float) -> float | None:
    return total / metrics.n_cases if metrics.n_cases else None


def mean_sd(values: Sequence[float]) -> tuple[float, float] | None:
    """Mean and sample standard deviation (n - 1). None for no values; sd is 0 for a single value."""
    if not values:
        return None
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance)


def aggregate(metrics_list: Sequence[Metrics]) -> dict[str, tuple[float, float, int] | None]:
    """label -> (mean, sd, n) across the runs where the value is defined; None when no run has it."""
    out: dict[str, tuple[float, float, int] | None] = {}
    for label, getter, _share in REPEAT_METRICS:
        values = [v for v in (getter(m) for m in metrics_list) if v is not None]
        stats = mean_sd(values)
        out[label] = None if stats is None else (stats[0], stats[1], len(values))
    return out


def _format(value: tuple[float, float, int] | None, share: bool) -> str:
    if value is None:
        return "n/a"
    mean, sd, _n = value
    if share:
        return f"{mean * 100:.1f}% ± {sd * 100:.1f} pts"
    return f"{mean:.4f} ± {sd:.4f}" if mean < 1 else f"{mean:.1f} ± {sd:.1f}"


def render_repeats(group_id: str, run_ids: Sequence[str], metrics_list: Sequence[Metrics]) -> str:
    """repeats.md: the runs, then one row per metric with mean ± sd over the runs."""
    stats = aggregate(metrics_list)
    lines = [
        f"# Repeated runs {group_id}",
        "",
        f"- runs: {len(run_ids)} ({', '.join(run_ids)})",
        "- verdict (and agent loop) responses were not read from the disk cache; facets were (retrieval is fixed).",
        "- mean ± sample standard deviation across the runs (sd is 0 for a single run).",
        "",
        "| metric | mean ± sd | n runs |",
        "|---|---|---|",
    ]
    for label, _getter, share in REPEAT_METRICS:
        lines.append(f"| {label} | {_format(stats[label], share)} | {stats[label][2] if stats[label] else 0} |")
    cases = ", ".join(str(m.n_cases) for m in metrics_list)
    lines += ["", f"Labelled cases per run: {cases}."]
    return "\n".join(lines) + "\n"

