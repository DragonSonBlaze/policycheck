"""S4 acceptance checks and data/processed/segmentation_report.md."""

from __future__ import annotations

import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from policycheck.ingest.clean import PageRecord
from policycheck.ingest.fetch import ManifestRow
from policycheck.ingest.segment import (
    MAX_TOKENS,
    SHORT_CLAUSE_CHARS,
    Clause,
    bge_token_counter,
    load_rules,
    segment_document,
)
from policycheck.ingest.tables import extract_wording_tables

REVIEW_SAMPLE_POLICIES = ("hdfc-optima-secure", "bajaj-health-guard")
REVIEW_SAMPLE_SIZE = 25
REVIEW_SAMPLE_SEED = 42
EXCL_CODES = tuple(f"Excl{n:02d}" for n in range(1, 19))
MIN_CLAUSES, MAX_CLAUSES = 80, 700
MIN_EXCL_FOUND = 15
MIN_DEFINITIONS = 25
MAX_SHORT_SHARE = 0.03
MAX_DUPLICATE_SHARE = 0.02
UNSPLIT_TYPES = ("table_row", "cis_row")


@dataclass
class DocResult:
    """Segmentation output for one document plus the data its report section needs."""

    policy_id: str
    doc_type: str
    clauses: list[Clause]
    tokens: list[int]


@dataclass
class Check:
    """One acceptance check outcome."""

    doc: str
    name: str
    passed: bool
    evidence: str


def _label(doc: DocResult) -> str:
    return f"{doc.policy_id} {doc.doc_type}"


def _excl_found(clauses: list[Clause]) -> set[str]:
    return {c.section_no for c in clauses} & set(EXCL_CODES)


def _checks_for(doc: DocResult) -> list[Check]:
    label = _label(doc)
    checks: list[Check] = []
    bad_pages = [c.clause_id for c in doc.clauses if c.page_start > c.page_end or not c.text.strip()]
    checks.append(
        Check(
            label,
            "page_start <= page_end and non-empty text (all clauses)",
            not bad_pages,
            f"{len(doc.clauses)} clauses checked; violations: {bad_pages[:5] or 'none'}",
        )
    )
    if doc.doc_type != "wording":
        return checks
    n = len(doc.clauses)
    non_table = sum(1 for c in doc.clauses if c.clause_type not in UNSPLIT_TYPES)
    checks.append(
        Check(
            label,
            f"{MIN_CLAUSES}-{MAX_CLAUSES} non-table clauses (table_row and cis_row excluded)",
            MIN_CLAUSES <= non_table <= MAX_CLAUSES,
            f"{non_table} non-table clauses ({n} total)",
        )
    )
    found = _excl_found(doc.clauses)
    missing = [code for code in EXCL_CODES if code not in found]
    checks.append(
        Check(
            label,
            f">= {MIN_EXCL_FOUND}/18 Excl codes",
            len(found) >= MIN_EXCL_FOUND,
            f"{len(found)}/18 found; missing: {', '.join(missing) or 'none'}",
        )
    )
    defs = sum(1 for c in doc.clauses if c.clause_type == "definition" and c.defines_term)
    checks.append(
        Check(label, f">= {MIN_DEFINITIONS} definitions with defines_term", defs >= MIN_DEFINITIONS, f"{defs} definitions")
    )
    short = sum(1 for c in doc.clauses if len(c.text) < SHORT_CLAUSE_CHARS)
    checks.append(
        Check(
            label,
            f"< {MAX_SHORT_SHARE:.0%} clauses under {SHORT_CLAUSE_CHARS} chars",
            short / n < MAX_SHORT_SHARE,
            f"{short}/{n} = {100 * short / n:.1f}%",
        )
    )
    over = [
        (c.clause_id, t)
        for c, t in zip(doc.clauses, doc.tokens, strict=True)
        if c.clause_type not in UNSPLIT_TYPES and t > MAX_TOKENS
    ]
    max_tok = max(
        (t for c, t in zip(doc.clauses, doc.tokens, strict=True) if c.clause_type not in UNSPLIT_TYPES),
        default=0,
    )
    checks.append(
        Check(
            label,
            f"no clause over {MAX_TOKENS} tokens (except cis_row/table_row)",
            not over,
            f"max {max_tok} tokens; over limit: {over[:3] or 'none'}",
        )
    )
    dups = sum(1 for c in doc.clauses if "#" in c.clause_id)
    checks.append(
        Check(
            label,
            f"duplicate IDs <= {MAX_DUPLICATE_SHARE:.0%}",
            dups / n <= MAX_DUPLICATE_SHARE,
            f"{dups}/{n} = {100 * dups / n:.1f}% carry a #N suffix",
        )
    )
    return checks


def evaluate(docs: list[DocResult]) -> list[Check]:
    """All acceptance checks for S4."""
    checks: list[Check] = []
    for doc in docs:
        checks.extend(_checks_for(doc))
    return checks


def _section_for_doc(doc: DocResult, count_label: str) -> list[str]:
    clauses = doc.clauses
    n = len(clauses)
    lines = [f"## {doc.policy_id} ({doc.doc_type})", ""]
    types = Counter(c.clause_type for c in clauses)
    lines.append(f"- Clauses: {n}. By clause_type: " + ", ".join(f"{k} {v}" for k, v in types.most_common()))
    tok = doc.tokens
    lines.append(
        f"- Length in {count_label} tokens: min {min(tok, default=0)}, "
        f"median {statistics.median(tok) if tok else 0}, max {max(tok, default=0)}"
    )
    found = _excl_found(clauses)
    missing = [code for code in EXCL_CODES if code not in found]
    lines.append(f"- Excl01..Excl18 found: {len(found)}/18. Missing: {', '.join(missing) or 'none'}")
    defs = [c.defines_term for c in clauses if c.clause_type == "definition" and c.defines_term]
    lines.append(f"- Definitions with defines_term: {len(defs)}. First 10: {', '.join(defs[:10]) or 'none'}")
    dups = [c.clause_id for c in clauses if "#" in c.clause_id]
    lines.append(f"- Duplicate IDs (#N suffix): {len(dups)}. First 5: {', '.join(dups[:5]) or 'none'}")
    ordered = sorted(zip(clauses, tok, strict=True), key=lambda pair: len(pair[0].text))
    lines.append("- 10 shortest clauses (id, first 80 chars):")
    for clause, _ in ordered[:10]:
        lines.append(f"  - `{clause.clause_id}`: {clause.text[:80]!r}")
    lines.append("- 10 longest clauses (id, first 80 chars):")
    for clause, _ in ordered[-10:][::-1]:
        lines.append(f"  - `{clause.clause_id}`: {clause.text[:80]!r}")
    lines.append("")
    return lines


def _review_sample(doc: DocResult) -> list[str]:
    rng = random.Random(REVIEW_SAMPLE_SEED)
    sample = rng.sample(doc.clauses, min(REVIEW_SAMPLE_SIZE, len(doc.clauses)))
    lines = [f"### REVIEW SAMPLE: {doc.policy_id} (25 random clauses, seed {REVIEW_SAMPLE_SEED})", ""]
    for n, clause in enumerate(sample, start=1):
        lines.append(f"#### {n}. `{clause.clause_id}`")
        lines.append(
            f"- path: `{clause.section_path}` | type: {clause.clause_type} | "
            f"pages: {clause.page_start}-{clause.page_end} | defines_term: {clause.defines_term or '-'}"
        )
        lines.append("")
        lines.append("```text")
        lines.append(clause.text)
        lines.append("```")
        lines.append("")
    return lines


def render_report(
    docs: list[DocResult], checks: list[Check], count_label: str, failed_note: str
) -> str:
    """Markdown report: per-document sections, the review samples and the acceptance checks."""
    out = [
        "# Segmentation Report (S4)",
        "",
        f"Token counts: {count_label}. Clause types and IDs follow agent/V1_PLAN.md S4.",
        "",
        "## Acceptance checks",
        "",
        "| document | check | result | evidence |",
        "|---|---|---|---|",
    ]
    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        out.append(f"| {check.doc} | {check.name} | {status} | {check.evidence} |")
    out.extend(["", failed_note, ""])
    out.append("## Per document")
    out.append("")
    for doc in docs:
        out.extend(_section_for_doc(doc, count_label))
    out.append("## Review samples")
    out.append("")
    by_id = {(d.policy_id, d.doc_type): d for d in docs}
    for policy_id in REVIEW_SAMPLE_POLICIES:
        doc = by_id.get((policy_id, "wording"))
        if doc is not None:
            out.extend(_review_sample(doc))
    return "\n".join(out) + "\n"



def segment_corpus(
    manifest_rows: list[ManifestRow],
    data_dir: Path,
    processed_dir: Path,
    rules_dir: Path,
) -> tuple[list[DocResult], str]:
    """Segment every available document in the manifest and write clauses.jsonl."""
    count, label = bge_token_counter()
    docs: list[DocResult] = []
    for row in manifest_rows:
        pages_path = processed_dir / f"{row.policy_id}__{row.doc_type}.pages.jsonl"
        if not pages_path.is_file():
            continue
        pages = [PageRecord.model_validate_json(line) for line in pages_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tables = extract_wording_tables(data_dir / row.file) if row.doc_type == "wording" else None
        clauses = segment_document(
            row.policy_id,
            row.doc_type,
            pages,
            load_rules(row.policy_id, rules_dir),
            tables,
            count,
        )
        tokens = [count(c.text) for c in clauses]
        docs.append(DocResult(row.policy_id, row.doc_type, clauses, tokens))
    write_clauses(docs, processed_dir / "clauses.jsonl")
    return docs, label


def write_clauses(docs: list[DocResult], out_path: Path) -> None:
    """One Clause per line, in document order."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for doc in docs:
            for clause in doc.clauses:
                fh.write(clause.model_dump_json() + "\n")
