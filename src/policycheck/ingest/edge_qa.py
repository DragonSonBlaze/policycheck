"""E2: edge quality tools. Counts per type and method, hand-check samples written as CSV, precision from the
filled CSVs, and the in/out edges of one clause. All read data/processed/edges.jsonl and clauses.jsonl."""

from __future__ import annotations

import csv
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from policycheck.ingest.link import EDGE_TYPES, Edge
from policycheck.ingest.segment import Clause

QA_COLUMNS = ["src_id", "dst_id", "type", "method", "src_heading", "dst_heading", "evidence", "correct"]
VALID_MARKS = ("y", "n")


def policy_of(clause_id: str) -> str:
    return clause_id.split(":", 1)[0]


def filter_policy(edges: Iterable[Edge], policy: str | None) -> list[Edge]:
    return [e for e in edges if policy is None or policy_of(e.src) == policy]


def stats_table(edges: list[Edge]) -> str:
    """Counts per type with the method split, in EDGE_TYPES order, plus totals."""
    by_type: Counter[str] = Counter(e.type for e in edges)
    by_method: Counter[tuple[str, str]] = Counter((e.type, e.method) for e in edges)
    methods = sorted({e.method for e in edges})
    lines = ["| type | " + " | ".join(methods) + " | total |", "|---|" + "---|" * (len(methods) + 1)]
    for edge_type in EDGE_TYPES:
        row = [str(by_method.get((edge_type, m), 0)) for m in methods]
        lines.append(f"| {edge_type} | " + " | ".join(row) + f" | {by_type.get(edge_type, 0)} |")
    total_row = [str(sum(1 for e in edges if e.method == m)) for m in methods]
    lines.append("| **total** | " + " | ".join(total_row) + f" | **{len(edges)}** |")
    return "\n".join(lines)


def sample_edges(edges: list[Edge], edge_type: str, n: int, seed: int) -> list[Edge]:
    """A reproducible sample of `n` edges of one type (all of them when fewer exist)."""
    pool = sorted((e for e in edges if e.type == edge_type), key=lambda e: (e.src, e.dst))
    rng = random.Random(seed)
    return rng.sample(pool, min(n, len(pool)))


def qa_rows(sample: list[Edge], clauses: dict[str, Clause]) -> list[dict[str, str]]:
    rows = []
    for edge in sample:
        src, dst = clauses[edge.src], clauses[edge.dst]
        rows.append(
            {
                "src_id": edge.src,
                "dst_id": edge.dst,
                "type": edge.type,
                "method": edge.method,
                "src_heading": " ".join(src.heading.split())[:80],
                "dst_heading": " ".join(dst.heading.split())[:80],
                "evidence": edge.evidence,
                "correct": "",
            }
        )
    return rows


def write_qa_csv(rows: list[dict[str, str]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=QA_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def qa_path(processed_dir: Path, edge_type: str) -> Path:
    return processed_dir / f"edge_qa_{edge_type}.csv"


def precision_by_type(csv_paths: Iterable[Path]) -> dict[str, tuple[int, int]]:
    """(correct, labelled) per edge type. Blank `correct` cells are skipped; only y and n count."""
    totals: dict[str, list[int]] = {}
    for path in csv_paths:
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                mark = (row.get("correct") or "").strip().lower()
                if mark not in VALID_MARKS:
                    continue
                counts = totals.setdefault(row["type"], [0, 0])
                counts[1] += 1
                if mark == "y":
                    counts[0] += 1
    return {t: (c[0], c[1]) for t, c in totals.items()}


def precision_table(results: dict[str, tuple[int, int]]) -> str:
    lines = ["| type | correct | labelled | precision |", "|---|---|---|---|"]
    for edge_type in EDGE_TYPES:
        if edge_type not in results:
            lines.append(f"| {edge_type} | 0 | 0 | - |")
            continue
        correct, labelled = results[edge_type]
        lines.append(f"| {edge_type} | {correct} | {labelled} | {correct / labelled:.2f} |")
    return "\n".join(lines)


def describe_clause(clause_id: str, edges: list[Edge], clauses: dict[str, Clause]) -> str:
    """Out-edges and in-edges of one clause with headings and evidence."""

    def heading(cid: str) -> str:
        c = clauses.get(cid)
        return f"{c.section_path[:40]} :: {c.heading[:60]}" if c else cid

    outs = [e for e in edges if e.src == clause_id]
    ins = [e for e in edges if e.dst == clause_id]
    if clause_id not in clauses:
        return f"unknown clause_id {clause_id}"
    lines = [f"{clause_id}  ({heading(clause_id)})", "", f"Out-edges ({len(outs)}):"]
    lines += [f"  {e.type} [{e.method}] -> {heading(e.dst)}\n      {e.evidence}" for e in outs] or ["  none"]
    lines += ["", f"In-edges ({len(ins)}):"]
    lines += [f"  {heading(e.src)} -{e.type} [{e.method}]->\n      {e.evidence}" for e in ins] or ["  none"]
    return "\n".join(lines)
