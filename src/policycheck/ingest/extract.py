"""PDF text, table, and UIN extraction using PyMuPDF."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, Field

from policycheck.ingest.clean import FOOTER_ZONE, HEADER_ZONE, c1_normalize_unicode
from policycheck.ingest.markers import SIMPLER_VERSION_TAG
from policycheck.ingest.tables import center_inside, find_kept_tables

logger = logging.getLogger(__name__)

UIN_RE = re.compile(r"[A-Z]{3,5}HLIP\d{5}V\d{6}")

# Column zones (fractions of page width): a left block ends before LEFT_MAX_X, a right block starts at/after RIGHT_MIN_X.
LEFT_MAX_X = 0.70
LEFT_START_MAX_X = 0.50
RIGHT_MIN_X = 0.60
MIN_COLUMN_OVERLAP_PT = 5.0
MIN_COLUMN_WORDS = 12

_SIMPLER_HEADING_RE = re.compile(r"^\s*Simpler version\*?[ \t]*(?:\n|$)", re.IGNORECASE)


class TextBlock(BaseModel):
    """One PyMuPDF text block with its bounding box (in points)."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str


class PageLayout(BaseModel):
    """Per-page block geometry, kept in memory only (never written to JSONL)."""

    width: float
    height: float
    blocks: list[TextBlock]


class ExtractedPage(BaseModel):
    """Raw extracted content for a single PDF page."""

    policy_id: str
    doc_type: str
    page: int
    text_raw: str
    tables: list[list[str]] | None = None
    layout: PageLayout | None = Field(default=None, exclude=True)
    two_column: bool = False
    # Wording pages only: the same page with text blocks inside kept tables left out (prose for S4).
    text_prose_raw: str | None = None
    layout_prose: PageLayout | None = Field(default=None, exclude=True)
    two_column_prose: bool = False

    def edge_lines(self) -> list[str] | None:
        """Lines of blocks inside the header or footer zone, or None when the page has no geometry."""
        if self.layout is None:
            return None
        height = self.layout.height
        lines: list[str] = []
        for block in self.layout.blocks:
            if block.y0 < HEADER_ZONE * height or block.y1 > FOOTER_ZONE * height:
                lines.extend(ln for ln in block.text.splitlines() if ln.strip())
        return lines


class UINCheckResult(BaseModel):
    """Comparison of UINs detected in PDF text against manifest UIN."""

    manifest_uin: str
    found_uins: list[str]
    matched: bool
    warning: str | None = None


class ExtractedDocument(BaseModel):
    """Complete raw extraction output for one PDF."""

    policy_id: str
    doc_type: str
    pages: list[ExtractedPage]
    uin_check: UINCheckResult


def extract_uins(pages_text: list[str]) -> list[str]:
    """Extract unique UIN strings across pages after stripping whitespace."""
    found: list[str] = []
    seen: set[str] = set()
    for text in pages_text:
        compact = re.sub(r"\s+", "", text)
        for match in UIN_RE.findall(compact):
            if match not in seen:
                seen.add(match)
                found.append(match)
    return found


def check_uin(found_uins: list[str], manifest_uin: str) -> UINCheckResult:
    """Compare extracted UINs against the expected manifest UIN."""
    expected = manifest_uin.strip()
    if not expected:
        return UINCheckResult(
            manifest_uin=expected,
            found_uins=found_uins,
            matched=False,
            warning="Manifest UIN is empty",
        )
    if expected in found_uins:
        return UINCheckResult(
            manifest_uin=expected,
            found_uins=found_uins,
            matched=True,
        )
    warning = f"UIN mismatch: manifest={expected!r}, found={found_uins}"
    logger.warning(warning)
    return UINCheckResult(
        manifest_uin=expected,
        found_uins=found_uins,
        matched=False,
        warning=warning,
    )


def _clean_cell(cell: str | None) -> str:
    """Normalize a single extracted table cell string."""
    if not cell:
        return ""
    normalized = c1_normalize_unicode(cell)
    return re.sub(r"\s+", " ", normalized).strip()


def extract_table_rows(page: pymupdf.Page) -> list[list[str]]:
    """Extract cleaned non-empty table rows from a PDF page."""
    rows: list[list[str]] = []
    table_finder = page.find_tables()
    for table in table_finder.tables:
        for raw_row in table.extract():
            cleaned_row = [_clean_cell(cell) for cell in raw_row]
            if any(cleaned_row):
                rows.append(cleaned_row)
    return rows


def read_text_blocks(page: pymupdf.Page) -> list[TextBlock]:
    """Return the page's text blocks (image blocks dropped), in PyMuPDF order."""
    raw = page.get_text("blocks")
    if not isinstance(raw, list):
        return []
    blocks: list[TextBlock] = []
    for block in raw:
        if block[6] != 0 or not str(block[4]).strip():
            continue
        # Whitespace-only lines inside a block are spacing artifacts, not paragraph breaks.
        text = "\n".join(line for line in str(block[4]).splitlines() if line.strip())
        blocks.append(TextBlock(x0=block[0], y0=block[1], x1=block[2], y1=block[3], text=text))
    return blocks


def drop_table_blocks(blocks: list[TextBlock], boxes: list[tuple[float, float, float, float]]) -> list[TextBlock]:
    """Remove text blocks whose centre lies inside a kept wording table.

    Their content is emitted as table_row clauses (S4), so keeping the flattened copy in the prose would
    index it twice.
    """
    if not boxes:
        return blocks
    return [
        b for b in blocks if not any(center_inside(b.x0, b.y0, b.x1, b.y1, box) for box in boxes)
    ]


def _column_side(block: TextBlock, width: float) -> Literal["L", "R", "F"]:
    """Classify a block as left column, right column, or full-width."""
    if block.x0 < LEFT_START_MAX_X * width and block.x1 <= LEFT_MAX_X * width:
        return "L"
    if block.x0 >= RIGHT_MIN_X * width:
        return "R"
    return "F"


def is_two_column(blocks: list[TextBlock], width: float) -> bool:
    """True when >= 2 left and >= 2 right blocks sit side by side (vertical overlap > 5pt)."""
    # Only paragraph-length blocks count: short table cells sit side by side on table pages too.
    paragraphs = [b for b in blocks if len(b.text.split()) >= MIN_COLUMN_WORDS]
    left = [b for b in paragraphs if _column_side(b, width) == "L"]
    right = [b for b in paragraphs if _column_side(b, width) == "R"]
    if len(left) < 2 or len(right) < 2:
        return False
    return any(
        min(lb.y1, rb.y1) - max(lb.y0, rb.y0) > MIN_COLUMN_OVERLAP_PT for lb in left for rb in right
    )


def _is_simpler_block(block: TextBlock) -> bool:
    """True when a block opens with the 'Simpler version*' heading printed on ABHI pages."""
    return bool(_SIMPLER_HEADING_RE.match(block.text))


def _flush_column_run(left: list[TextBlock], right: list[TextBlock], out: list[str]) -> None:
    """Emit a run of column blocks: all left blocks top-to-bottom, then all right blocks.

    A right column that holds a 'Simpler version' heading is prefixed with a [Simpler version] line.
    """
    for block in sorted(left, key=lambda b: b.y0):
        out.append(block.text.strip())
    if not right:
        return
    right_sorted = sorted(right, key=lambda b: b.y0)
    if any(_is_simpler_block(b) for b in right_sorted):
        out.extend(["", SIMPLER_VERSION_TAG])
    for block in right_sorted:
        out.append(block.text.strip())
    if any(_is_simpler_block(b) for b in right_sorted):
        out.append("")


ROW_TOLERANCE_PT = 3.0


def reading_order(blocks: list[TextBlock]) -> list[TextBlock]:
    """Visual rows first, then left to right inside a row.

    Blocks whose top edges are within ROW_TOLERANCE_PT of the row's first block share a row, so a section
    number printed a fraction of a point lower than its heading stays on the heading's row.
    """
    rows: list[list[TextBlock]] = []
    for block in sorted(blocks, key=lambda b: (b.y0, b.x0)):
        if rows and block.y0 - rows[-1][0].y0 <= ROW_TOLERANCE_PT:
            rows[-1].append(block)
        else:
            rows.append([block])
    return [b for row in rows for b in sorted(row, key=lambda b: b.x0)]


def build_block_text(layout: PageLayout) -> str:
    """Reading-order text for a single-column page: whole blocks, top-to-bottom then left-to-right.

    Keeping block boundaries (instead of sort=True lines) means a footer printed as side-by-side
    blocks stays one block per cell, so header/footer detection can match its lines exactly.
    """
    ordered = reading_order(layout.blocks)
    return "\n".join(block.text.strip() for block in ordered)


def build_column_text(layout: PageLayout) -> str:
    """Reading-order text for a two-column page: column blocks read left then right."""
    ordered = reading_order(layout.blocks)
    out: list[str] = []
    left: list[TextBlock] = []
    right: list[TextBlock] = []
    for block in ordered:
        side = _column_side(block, layout.width)
        if side == "F":
            _flush_column_run(left, right, out)
            left, right = [], []
            out.append(block.text.strip())
        elif side == "L":
            left.append(block)
        else:
            right.append(block)
    _flush_column_run(left, right, out)
    return "\n".join(out)


def _page_text(blocks: list[TextBlock], page: pymupdf.Page) -> tuple[str, PageLayout | None, bool]:
    """Reading-order text for a page built from `blocks` (column-ordered when two-column)."""
    if not blocks:
        return page.get_text("text", sort=True), None, False
    layout = PageLayout(width=page.rect.width, height=page.rect.height, blocks=blocks)
    two_column = is_two_column(blocks, layout.width)
    text = build_column_text(layout) if two_column else build_block_text(layout)
    return text, layout, two_column


def extract_pdf(
    pdf_path: Path,
    policy_id: str,
    doc_type: str,
    manifest_uin: str = "",
) -> ExtractedDocument:
    """Extract per-page text (and tables for CIS) from a PDF using PyMuPDF."""
    pages: list[ExtractedPage] = []
    raw_texts: list[str] = []

    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            all_blocks = read_text_blocks(page)
            text_raw, layout, two_column = _page_text(all_blocks, page)
            prose_raw: str | None = None
            prose_layout: PageLayout | None = None
            prose_two_column = False
            if doc_type == "wording":
                boxes = [t.bbox for t in find_kept_tables(page, idx)]
                if boxes:
                    prose_blocks = drop_table_blocks(all_blocks, boxes)
                    if prose_blocks:
                        prose_raw, prose_layout, prose_two_column = _page_text(prose_blocks, page)
                    else:
                        prose_raw = ""
            raw_texts.append(text_raw)
            tables = extract_table_rows(page) if doc_type == "cis" else None
            pages.append(
                ExtractedPage(
                    policy_id=policy_id,
                    doc_type=doc_type,
                    page=idx,
                    text_raw=text_raw,
                    tables=tables,
                    layout=layout,
                    two_column=two_column,
                    text_prose_raw=prose_raw,
                    layout_prose=prose_layout,
                    two_column_prose=prose_two_column,
                )
            )

    found_uins = extract_uins(raw_texts)
    uin_check = check_uin(found_uins, manifest_uin)
    return ExtractedDocument(
        policy_id=policy_id,
        doc_type=doc_type,
        pages=pages,
        uin_check=uin_check,
    )
