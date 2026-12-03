"""P3 human agreement with the judge: a seeded sample of judged items for a person to label, and agreement per judge
type (percent agreement and Cohen's kappa, computed here).

judge_sample.csv has one row per sampled item. The human column is empty; Manav fills it with the label the judge
should have given (supported / not_supported for faithfulness, yes / no for sufficient_context). Rows with an empty
human cell are not counted.
"""

from __future__ import annotations

import csv
import math
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from policycheck.eval.judge import JudgeCase

SAMPLE_CSV = "judge_sample.csv"
# S3: the sufficiency rater of the run (setup s or suff.mode on), labelled by a person in rater_sample.csv.
RATER_SAMPLE_CSV = "rater_sample.csv"
FAITHFULNESS = "faithfulness"
SUFFICIENT = "sufficient_context"
RATER = "sufficiency_rater"
JUDGE_TYPES: tuple[str, ...] = (FAITHFULNESS, SUFFICIENT)
ALL_TYPES: tuple[str, ...] = (*JUDGE_TYPES, RATER)
SAMPLE_COLUMNS: tuple[str, ...] = (
    "judge_type", "item_id", "case_id", "policy_id", "clause_ids", "text", "judge_label", "reason", "human",
)


def pool_items(cases: Sequence[JudgeCase]) -> dict[str, list[dict[str, str]]]:
    """Every judged item per judge type, in a fixed order (case order, then claim index)."""
    pools: dict[str, list[dict[str, str]]] = {FAITHFULNESS: [], SUFFICIENT: []}
    for case in cases:
        for claim in case.claims:
            pools[FAITHFULNESS].append({
                "judge_type": FAITHFULNESS,
                "item_id": f"{case.case_id}#claim{claim.index}",
                "case_id": case.case_id,
                "policy_id": case.policy_id,
                "clause_ids": " ".join(case.cited_clause_ids),
                "text": claim.text,
                "judge_label": claim.label,
                "reason": claim.reason,
                "human": "",
            })
        if case.sufficient is not None:
            pools[SUFFICIENT].append({
                "judge_type": SUFFICIENT,
                "item_id": f"{case.case_id}#sufficiency",
                "case_id": case.case_id,
                "policy_id": case.policy_id,
                "clause_ids": " ".join(case.context_clause_ids),
                "text": case.scenario,
                "judge_label": case.sufficient,
                "reason": case.sufficiency_reason,
                "human": "",
            })
    return pools


def rater_items(traces: Sequence[object]) -> list[dict[str, str]]:
    """One item per trace that carries a sufficiency record: the rater's final decision (sufficient or insufficient
    for the clause gaps), with the context it judged. Traces are CaseTrace objects (kept untyped to avoid an import)."""
    items: list[dict[str, str]] = []
    for trace in traces:
        suff = getattr(trace, "sufficiency", None)
        if suff is None or getattr(trace, "status", None) != "ok":
            continue
        last = suff.round1 if suff.round1 is not None else suff.round0
        reason = last.reason if last is not None else ""
        items.append({
            "judge_type": RATER,
            "item_id": f"{trace.case_id}#rater",
            "case_id": trace.case_id,
            "policy_id": trace.policy_id,
            "clause_ids": " ".join(suff.context_clause_ids),
            "text": trace.scenario,
            "judge_label": "sufficient" if suff.sufficient else "insufficient",
            "reason": reason,
            "human": "",
        })
    return items


def rater_sample_items(items: Sequence[dict[str, str]], n: int, seed: int) -> list[dict[str, str]]:
    """n rater items drawn with the seed (all of them when there are fewer). Same seed, same sample."""
    if n < 1:
        raise ValueError("--n needs a positive integer")
    return random.Random(seed).sample(list(items), min(n, len(items)))


def sample_items(cases: Sequence[JudgeCase], n: int, seed: int) -> list[dict[str, str]]:
    """n items in total, split evenly between the two judge types (faithfulness takes the extra one when n is odd).
    A type with fewer items than its share contributes all of them. Seeded, so the same run and seed give the same
    sample."""
    if n < 1:
        raise ValueError("--n needs a positive integer")
    pools = pool_items(cases)
    quotas = {FAITHFULNESS: (n + 1) // 2, SUFFICIENT: n // 2}
    rng = random.Random(seed)
    sampled: list[dict[str, str]] = []
    for judge_type in JUDGE_TYPES:
        pool = pools[judge_type]
        take = min(quotas[judge_type], len(pool))
        sampled += rng.sample(pool, take)
    return sampled


def write_sample_csv(path: Path, items: Sequence[dict[str, str]]) -> None:
    """judge_sample.csv with the human column empty."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(SAMPLE_COLUMNS))
        writer.writeheader()
        for item in items:
            writer.writerow({column: item.get(column, "") for column in SAMPLE_COLUMNS})


def read_sample_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def cohens_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two raters over the same items: (p_o - p_e) / (1 - p_e), where p_e uses each rater's own
    label frequencies. None when there are no pairs, or when p_e is 1 (both raters used one label; kappa is undefined)."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(1 for a, b in pairs if a == b) / n
    left = Counter(a for a, _ in pairs)
    right = Counter(b for _, b in pairs)
    expected = sum((left[label] / n) * (right[label] / n) for label in set(left) | set(right))
    if math.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)


def percent_agreement(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Share of items where the judge and the human gave the same label. None when there are no pairs."""
    if not pairs:
        return None
    return sum(1 for a, b in pairs if a == b) / len(pairs)


def agreement_rows(rows: Sequence[dict[str, str]]) -> dict[str, dict[str, object]]:
    """Per judge type: the labelled pairs (judge, human) that have a human label, the agreement and kappa."""
    out: dict[str, dict[str, object]] = {}
    for judge_type in ALL_TYPES:
        pairs = [
            (row["judge_label"], row["human"].strip())
            for row in rows
            if row.get("judge_type") == judge_type and row.get("human", "").strip()
        ]
        out[judge_type] = {
            "n_sampled": sum(1 for row in rows if row.get("judge_type") == judge_type),
            "n_labelled": len(pairs),
            "agreement": percent_agreement(pairs),
            "kappa": cohens_kappa(pairs),
        }
    return out


def agreement_table(rows: Sequence[dict[str, str]]) -> str:
    """Markdown table: one row per judge type."""
    stats = agreement_rows(rows)
    lines = ["| judge type | sampled | human-labelled | percent agreement | Cohen's kappa |", "|---|---|---|---|---|"]
    for judge_type in ALL_TYPES:
        row = stats[judge_type]
        agreement = row["agreement"]
        kappa = row["kappa"]
        lines.append(
            f"| {judge_type} | {row['n_sampled']} | {row['n_labelled']} | "
            f"{'n/a' if agreement is None else f'{agreement * 100:.1f}%'} | "
            f"{'n/a' if kappa is None else f'{kappa:.3f}'} |"
        )
    return "\n".join(lines)
