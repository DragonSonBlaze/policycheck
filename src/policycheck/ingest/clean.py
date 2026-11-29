"""Text cleaning rules (C1-C8) and JSONL/report generation."""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

from policycheck.ingest.markers import SIMPLER_VERSION_TAG, is_clause_marker, is_sub_item

if TYPE_CHECKING:
    from policycheck.ingest.extract import ExtractedDocument, UINCheckResult

KEEP_HYPHEN_PREFIXES = frozenset(
    {
        "pre",
        "post",
        "co",
        "non",
        "sub",
        "day",
        "in",
        "re",
        "self",
        "multi",
        "inter",
        "intra",
        "semi",
        "well",
        "long",
        "short",
    }
)

_BULLET_CHARS = ("•", "", "▪", "➢", "●", "○", "◦", "■")

_PAGE_NUMBER_PATTERNS = (
    re.compile(r"^\s*\d+\s*\|\s*P\s*a\s*g\s*e\s*$", re.IGNORECASE),
    re.compile(r"^\s*Page\s+\d+(\s+of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*\d{1,3}\s*$"),
)

_TOC_LINE_RE = re.compile(r"\.{4,}\s*\d+\s*$")
_HYPHEN_END_RE = re.compile(r"([A-Za-z]+)-\s*$")
# C8: hyphenated prefixes that the PDF prints with a stray space ("Pre- Existing" -> "Pre-Existing").
_STRAY_SPACE_AFTER_PREFIX_RE = re.compile(
    r"\b(pre|post|co|non|self|sub|day|in|toll)- (?=[A-Za-z])", re.IGNORECASE
)
# Lines whose text-only edge window is used when a page has no block geometry.
TEXT_EDGE_WINDOW = 6
# Edge zones used for header/footer detection (fractions of page height); block geometry in extract.py.
HEADER_ZONE = 0.08
FOOTER_ZONE = 0.90


class PageRecord(BaseModel):
    """Cleaned page record written to data/processed/*.pages.jsonl."""

    policy_id: str
    doc_type: str
    page: int
    text_clean: str
    tables: list[list[str]] | None = None
    # Wording pages: text_clean without the text inside kept tables (what S4 segments). None = same as text_clean.
    text_prose: str | None = None


class DocumentCleanStats(BaseModel):
    """Per-document cleaning statistics for cleaning_report.md."""

    policy_id: str
    doc_type: str
    pages: int
    chars_before_raw: int
    chars_before_ws: int
    chars_after: int
    removed_hf_total: int
    top_removed_hf: list[tuple[str, int]]
    toc_pages_dropped: list[int]
    two_column_pages: list[int] = []
    uin_manifest: str
    uin_found: list[str]
    uin_matched: bool
    uin_warning: str | None = None
    sample_paragraphs: list[str]


def c1_normalize_unicode(text: str) -> str:
    """C1: NFKC normalize, fix quotes/dashes/bullets/NBSP, preserve ₹."""
    out = unicodedata.normalize("NFKC", text)
    out = out.replace(" ", " ").replace("​", "").replace("﻿", "")
    out = out.replace("‘", "'").replace("’", "'")
    out = out.replace("“", '"').replace("”", '"')
    out = out.replace("–", "-").replace("—", "-").replace("−", "-")
    for bullet in _BULLET_CHARS:
        out = out.replace(bullet, "- ")
    return out


def normalize_hf_line(line: str) -> str:
    """Normalize a line for repeated header/footer detection."""
    no_digits = re.sub(r"\d+", "", line.lower())
    return re.sub(r"\s+", " ", no_digits).strip()


def text_edge_lines(page_text: str, window: int = TEXT_EDGE_WINDOW) -> list[str]:
    """Fallback edge lines for a page without geometry: first and last `window` non-empty lines."""
    nonempty = [ln for ln in page_text.splitlines() if ln.strip()]
    return nonempty[:window] + nonempty[-window:]


def c2_boilerplate_lines(
    edge_lines: Sequence[Sequence[str]], threshold: float = 0.4
) -> set[str]:
    """Normalised header/footer lines that sit in a page's edge zone on >= `threshold` of all pages.

    `edge_lines[i]` lists the header/footer candidate lines of page i. Shared by C2 (line removal) and
    S5-prep table headings (so a repeated running header is never taken as a table heading).
    """
    num_pages = len(edge_lines)
    if num_pages < 2:
        return set()
    edge_page_counts: Counter[str] = Counter()
    for lines in edge_lines:
        norms = {normalize_hf_line(ln) for ln in lines}
        norms.discard("")
        for norm in norms:
            edge_page_counts[norm] += 1
    return {norm for norm, count in edge_page_counts.items() if count >= threshold * num_pages}


def c2_remove_repeated_headers_footers(
    pages_text: list[str],
    threshold: float = 0.4,
    edge_lines: Sequence[Sequence[str]] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """C2: Drop lines that sit in a page's header/footer zone on >= 40% of pages, on every page.

    `edge_lines[i]` lists the header/footer candidate lines of page i (from block geometry).
    When omitted, the first and last 3 non-empty lines of each page are used.
    """
    num_pages = len(pages_text)
    if num_pages < 2:
        return list(pages_text), {}
    if edge_lines is None:
        edge_lines = [text_edge_lines(page) for page in pages_text]

    boilerplate = c2_boilerplate_lines(edge_lines, threshold)
    if not boilerplate:
        return list(pages_text), {}

    removed_counts: Counter[str] = Counter()
    cleaned_pages: list[str] = []
    for page_text in pages_text:
        kept: list[str] = []
        for line in page_text.splitlines():
            norm = normalize_hf_line(line)
            if norm and norm in boilerplate:
                removed_counts[norm] += 1
            else:
                kept.append(line)
        cleaned_pages.append("\n".join(kept))

    return cleaned_pages, dict(removed_counts)


def c3_drop_page_numbers(text: str) -> str:
    """C3: Drop standalone page-number lines."""
    kept = [
        line
        for line in text.splitlines()
        if not any(pat.match(line) for pat in _PAGE_NUMBER_PATTERNS)
    ]
    return "\n".join(kept)


def c4_drop_toc(text: str) -> tuple[str, bool]:
    """C4: Drop TOC dot-leader lines; drop whole page if >= 5 such lines exist."""
    lines = text.splitlines()
    toc_indices = {i for i, line in enumerate(lines) if _TOC_LINE_RE.search(line.strip())}
    if len(toc_indices) >= 5:
        return "", True
    if not toc_indices:
        return text, False
    kept = [line for i, line in enumerate(lines) if i not in toc_indices]
    return "\n".join(kept), False


def _hyphen_join(left_word: str, next_stripped: str) -> str | None:
    """Return the separator to join a hyphenated line break, or None when the break is real."""
    if next_stripped[0].islower():
        return "-" if left_word.lower() in KEEP_HYPHEN_PREFIXES else ""
    if next_stripped[0].isupper() and (
        left_word.lower() in KEEP_HYPHEN_PREFIXES or left_word[0].isupper()
    ):
        # Capitalised continuation ("Pre-\nExisting", "Non-\nNetwork") is a compound term: keep the hyphen.
        return "-"
    return None


def c5_fix_hyphenation(text: str) -> str:
    """C5: Join line-end hyphenated words (lowercase continuation, or capitalised compound terms)."""
    lines = text.splitlines()
    if not lines:
        return text

    out: list[str] = []
    i = 0
    while i < len(lines):
        curr = lines[i]
        while i + 1 < len(lines):
            next_stripped = lines[i + 1].lstrip()
            match = _HYPHEN_END_RE.search(curr)
            if not match or not next_stripped:
                break
            left_word = match.group(1)
            sep = _hyphen_join(left_word, next_stripped)
            if sep is None:
                break
            prefix = curr[: match.start(1)]
            curr = f"{prefix}{left_word}{sep}{next_stripped}"
            i += 1
        out.append(curr)
        i += 1
    return "\n".join(out)


def _starts_structural_block(line_stripped: str) -> bool:
    """Check if a stripped line begins a marker, bullet, sub-item, or the Simpler version tag."""
    if line_stripped.startswith("- ") or line_stripped.startswith(SIMPLER_VERSION_TAG):
        return True
    return is_sub_item(line_stripped) or is_clause_marker(line_stripped)


def c6_unwrap_lines(text: str) -> str:
    """C6: Unwrap soft line breaks while preserving structural breaks and blank lines."""
    lines = text.splitlines()
    if not lines:
        return text

    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        if not out or out[-1] == "":
            out.append(stripped)
            continue

        prev = out[-1].rstrip()
        ends_sentence_or_colon = prev.endswith((":", ".")) and stripped[0].isupper()
        if _starts_structural_block(stripped) or ends_sentence_or_colon or prev == SIMPLER_VERSION_TAG:
            out.append(stripped)
        else:
            out[-1] = f"{prev} {stripped}"
    return "\n".join(out)


# C9: a margin section number printed at the end of the line above its heading ("... basis. 1.3." then
# "Pre-Hospitalization ..."). The number belongs to the next line, so it moves to the start of that line.
_TRAILING_MARGIN_NUMBER_RE = re.compile(r"\s(\d{1,2}(?:\.\d{1,2}){0,3})\.?$")
_NEXT_LINE_UPPER_RE = re.compile(r"[A-Z]")


def c9_move_margin_numbers(text: str) -> str:
    """C9: move a trailing section number to the start of the next line when that line starts uppercase."""
    lines = text.split("\n")
    for i in range(len(lines) - 1):
        m = _TRAILING_MARGIN_NUMBER_RE.search(lines[i])
        nxt = lines[i + 1].lstrip()
        if not m or not nxt or not _NEXT_LINE_UPPER_RE.match(nxt):
            continue
        number = m.group(1)
        lines[i] = lines[i][: m.start()].rstrip()
        lines[i + 1] = f"{number} {nxt}" if "." in number else f"{number}. {nxt}"
    return "\n".join(lines)


def c7_normalize_whitespace(text: str) -> str:
    """C7: Collapse horizontal whitespace, strip lines, collapse excess blank lines."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def c8_fix_stray_space_after_prefix(text: str) -> str:
    """C8: Remove the stray space PDFs print after hyphenated prefixes ("Pre- Existing" -> "Pre-Existing")."""
    return _STRAY_SPACE_AFTER_PREFIX_RE.sub(lambda m: f"{m.group(1)}-", text)


def _sample_paragraphs(pages: list[PageRecord], count: int = 3, seed: int = 42) -> list[str]:
    """Pick deterministic random cleaned paragraphs (>= 60 chars) for review."""
    candidates: list[str] = []
    for page in pages:
        for para in page.text_clean.split("\n\n"):
            p = para.strip()
            if len(p) >= 60:
                candidates.append(f"[p.{page.page}] {p}")
    if not candidates:
        candidates = [f"[p.{p.page}] {p.text_clean.strip()}" for p in pages if p.text_clean.strip()]
    rng = random.Random(seed)
    k = min(count, len(candidates))
    return rng.sample(candidates, k) if k > 0 else []


def _edge_lines_for_pages(extracted: ExtractedDocument, stage1: list[str]) -> list[list[str]]:
    """Header/footer candidate lines per page: block geometry where available, else the text window."""
    edges: list[list[str]] = []
    for page_obj, text in zip(extracted.pages, stage1, strict=True):
        geometry = page_obj.edge_lines()
        if geometry is None:
            edges.append(text_edge_lines(text))
        else:
            edges.append([c1_normalize_unicode(ln) for ln in geometry])
    return edges


def clean_document(extracted: ExtractedDocument) -> tuple[list[PageRecord], DocumentCleanStats]:
    """Apply cleaning rules C1-C8; also clean the prose variant (table text removed) for S4."""
    records, stats = _clean_pages(extracted)
    if any(p.text_prose_raw is not None for p in extracted.pages):
        prose_pages = [
            p.model_copy(
                update={
                    "text_raw": p.text_prose_raw if p.text_prose_raw is not None else p.text_raw,
                    "layout": p.layout_prose if p.text_prose_raw is not None else p.layout,
                    "two_column": p.two_column_prose if p.text_prose_raw is not None else p.two_column,
                }
            )
            for p in extracted.pages
        ]
        prose_records, _ = _clean_pages(extracted.model_copy(update={"pages": prose_pages}))
        for rec, prose in zip(records, prose_records, strict=True):
            rec.text_prose = prose.text_clean if prose.text_clean != rec.text_clean else None
    return records, stats


def _clean_pages(extracted: ExtractedDocument) -> tuple[list[PageRecord], DocumentCleanStats]:
    """Apply cleaning rules C1-C8 across all pages of an extracted document."""
    raw_texts = [p.text_raw for p in extracted.pages]
    chars_before_raw = sum(len(t) for t in raw_texts)
    chars_before_ws = sum(len(re.sub(r"\s+", " ", t).strip()) for t in raw_texts)

    stage1 = [c1_normalize_unicode(t) for t in raw_texts]
    stage2, hf_counts = c2_remove_repeated_headers_footers(
        stage1, edge_lines=_edge_lines_for_pages(extracted, stage1)
    )

    toc_pages_dropped: list[int] = []
    two_column_pages = [p.page for p in extracted.pages if p.two_column]
    records: list[PageRecord] = []
    for page_obj, text_after_c2 in zip(extracted.pages, stage2, strict=True):
        s3 = c3_drop_page_numbers(text_after_c2)
        s4, dropped_toc = c4_drop_toc(s3)
        if dropped_toc:
            toc_pages_dropped.append(page_obj.page)
        s5 = c5_fix_hyphenation(s4)
        s6 = c9_move_margin_numbers(c6_unwrap_lines(s5))
        s7 = c8_fix_stray_space_after_prefix(c7_normalize_whitespace(s6))
        records.append(
            PageRecord(
                policy_id=extracted.policy_id,
                doc_type=extracted.doc_type,
                page=page_obj.page,
                text_clean=s7,
                tables=page_obj.tables,
            )
        )

    chars_after = sum(len(r.text_clean) for r in records)
    top_hf = sorted(hf_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    uin: UINCheckResult = extracted.uin_check

    stats = DocumentCleanStats(
        policy_id=extracted.policy_id,
        doc_type=extracted.doc_type,
        pages=len(records),
        chars_before_raw=chars_before_raw,
        chars_before_ws=chars_before_ws,
        chars_after=chars_after,
        removed_hf_total=sum(hf_counts.values()),
        top_removed_hf=top_hf,
        toc_pages_dropped=toc_pages_dropped,
        two_column_pages=two_column_pages,
        uin_manifest=uin.manifest_uin,
        uin_found=uin.found_uins,
        uin_matched=uin.matched,
        uin_warning=uin.warning,
        sample_paragraphs=_sample_paragraphs(records, count=3, seed=42),
    )
    return records, stats


def write_pages_jsonl(records: list[PageRecord], out_path: Path) -> None:
    """Write cleaned PageRecord entries as JSONL (omitting null tables)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json(exclude_none=True) + "\n")


def render_cleaning_report(stats_list: list[DocumentCleanStats]) -> str:
    """Render markdown cleaning report across all processed documents."""
    lines = ["# Cleaning Report", ""]
    lines.append(
        "| policy_id | doc_type | pages | chars_before (raw) | chars_before (ws_norm) | "
        "chars_after | after/raw % | after/ws_norm % | hf_removed | two_column | toc_dropped | uin |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for s in stats_list:
        raw_pct = (100.0 * s.chars_after / s.chars_before_raw) if s.chars_before_raw else 0.0
        ws_pct = (100.0 * s.chars_after / s.chars_before_ws) if s.chars_before_ws else 0.0
        toc_str = ",".join(str(p) for p in s.toc_pages_dropped) if s.toc_pages_dropped else "none"
        two_str = ",".join(str(p) for p in s.two_column_pages) if s.two_column_pages else "none"
        uin_str = "OK" if s.uin_matched else f"WARN ({s.uin_warning})"
        lines.append(
            f"| {s.policy_id} | {s.doc_type} | {s.pages} | {s.chars_before_raw} | "
            f"{s.chars_before_ws} | {s.chars_after} | {raw_pct:.1f}% | {ws_pct:.1f}% | "
            f"{s.removed_hf_total} | {two_str} | {toc_str} | {uin_str} |"
        )

    for s in stats_list:
        lines.extend(["", f"## {s.policy_id} ({s.doc_type})", ""])
        lines.append(
            f"- **UIN check**: manifest=`{s.uin_manifest}`, found=`{s.uin_found}`, "
            f"status={'OK' if s.uin_matched else 'WARNING: ' + (s.uin_warning or '')}"
        )
        lines.append(f"- **TOC pages dropped**: {s.toc_pages_dropped or 'none'}")
        lines.append(f"- **Two-column pages handled (column-ordered)**: {s.two_column_pages or 'none'}")
        lines.append(f"- **Removed header/footer lines total**: {s.removed_hf_total}")
        if s.top_removed_hf:
            lines.append("- **Top removed header/footer patterns (up to 10)**:")
            for pattern, count in s.top_removed_hf:
                lines.append(f"  - ({count}x) `{pattern}`")
        lines.append("- **3 random cleaned paragraphs**:")
        for idx, para in enumerate(s.sample_paragraphs, start=1):
            lines.append(f"  {idx}. {para}")

    return "\n".join(lines) + "\n"
