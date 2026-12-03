"""Wording tables: detection, and the heading each table sits under.

Shared by extraction (text blocks inside a kept table are left out of the prose) and segmentation
(each kept table row becomes a table_row clause).
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
from pydantic import BaseModel

from policycheck.ingest.clean import (
    FOOTER_ZONE,
    HEADER_ZONE,
    c1_normalize_unicode,
    c2_boilerplate_lines,
    normalize_hf_line,
)
from policycheck.ingest.markers import is_clause_marker

TABLE_MAX_MEAN_CELL_CHARS = 200
TABLE_MIN_ROW_FILL = 0.5
HEADING_MAX_CHARS = 120
_HEADING_WORD_RE = re.compile(r"(Annexure|Section|SECTION|Part|List|Appendix|Schedule)\b", re.IGNORECASE)


class WordingTable(BaseModel):
    """A table kept from a wording page: its box, its cleaned rows, and the heading it sits under."""

    page: int
    bbox: tuple[float, float, float, float]
    rows: list[list[str]]
    heading: str = ""


def keep_table(rows: list[list[str]]) -> bool:
    """Layout noise (two-column prose read as a grid) has long cells and sparse rows; real tables do not."""
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return False
    filled = [sum(1 for c in r if c) for r in rows]
    if sum(1 for n in filled if n >= 2) / len(rows) < TABLE_MIN_ROW_FILL:
        return False
    cells = [c for r in rows for c in r if c]
    return sum(len(c) for c in cells) / max(1, len(cells)) <= TABLE_MAX_MEAN_CELL_CHARS


def find_kept_tables(page: pymupdf.Page, page_no: int) -> list[WordingTable]:
    """The kept tables on one page (headings not yet assigned)."""
    tables: list[WordingTable] = []
    for table in page.find_tables().tables:
        rows = [
            [re.sub(r"\s+", " ", c1_normalize_unicode(c or "")).strip() for c in raw]
            for raw in table.extract()
        ]
        if keep_table(rows):
            x0, y0, x1, y1 = table.bbox
            tables.append(WordingTable(page=page_no, bbox=(x0, y0, x1, y1), rows=rows))
    return tables


def center_inside(x0: float, y0: float, x1: float, y1: float, box: tuple[float, float, float, float]) -> bool:
    """True when the centre of a block lies inside a table box."""
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def heading_text(block_text: str) -> str | None:
    """The block's first line if it reads as a heading: a clause marker, an Annexure/Section title, or a
    short capitalised line that does not end a sentence. None for body text."""
    lines = [ln.strip() for ln in block_text.splitlines() if ln.strip()]
    if not lines:
        return None
    first = re.sub(r"\s+", " ", c1_normalize_unicode(lines[0])).strip().rstrip(":").strip()
    if not first or len(first) > HEADING_MAX_CHARS:
        return None
    if is_clause_marker(first) or _HEADING_WORD_RE.match(first):
        return first
    if first[0].isupper() and not first.endswith((".", ",", ";")):
        return first
    return None


# Text that marks an insurer's identity block, product UIN line or regulator line rather than a section
# heading ("Product Name: Activ One, Product UIN: ...", "... General Insurance Limited", "IRDAI Reg. No").
_NON_HEADING_TOKEN_RE = re.compile(r"\b(?:UIN|CIN|IRDAI?)\b")
_NON_HEADING_PHRASE_RE = re.compile(r"Insurance Company Limited|General Insurance Limited", re.IGNORECASE)


_CURRENCY_OR_NUMBER_RE = re.compile(r"^(?:(?:Rs|INR|\u20b9)\.?\s*\d|[\d.,%\s]+$)", re.IGNORECASE)
_SENTENCE_OPENER_RE = re.compile(r"^(?:We|You|For the|If|In case|The Company|This)\b")
HEADING_MAX_WORDS = 14
SENTENCE_HEADING_MAX_WORDS = 8
_PRINTED_LIST_RE = re.compile(r"^(?:Annexure|List|Section|Part|Appendix|Schedule)\b", re.IGNORECASE)


def is_table_heading_candidate(text: str, boilerplate: set[str]) -> bool:
    """False for a candidate heading that is running header/footer text, an identity/regulator line, a
    currency or bare-number line ("Rs. 3 Crore", "1,00,000"), a fragment with fewer than two words of
    three or more letters ("V"), or a body sentence (more than 14 words; a full stop and more than 8 words;
    or a sentence opener such as "We", "For the", "If"). Printed list and annexure titles are kept."""
    if normalize_hf_line(text) in boilerplate:
        return False
    if _NON_HEADING_TOKEN_RE.search(text) or _NON_HEADING_PHRASE_RE.search(text):
        return False
    if _CURRENCY_OR_NUMBER_RE.match(text.strip()):
        return False
    words = text.split()
    if len(words) > HEADING_MAX_WORDS:
        return False  # a body sentence, not a title
    if text.rstrip().endswith(".") and len(words) > SENTENCE_HEADING_MAX_WORDS:
        return False
    if _SENTENCE_OPENER_RE.match(text.strip()):
        return False
    if _PRINTED_LIST_RE.match(text.strip()):
        return True
    return len(re.findall(r"[A-Za-z]{3,}", text)) >= 2


def page_edge_lines(blocks: list[tuple[float, float, float, float, str]], height: float) -> list[str]:
    """Header/footer zone lines of one page, from its text blocks (same zones as extract.py)."""
    lines: list[str] = []
    for x0, y0, x1, y1, text in blocks:
        if y0 < HEADER_ZONE * height or y1 > FOOTER_ZONE * height:
            lines.extend(c1_normalize_unicode(ln) for ln in text.splitlines() if ln.strip())
    return lines


def pick_table_heading(
    bbox: tuple[float, float, float, float],
    headings: list[tuple[float, str]],
    previous_page_heading: str,
) -> str:
    """Nearest heading above the table on its page; else the page's first heading; else the previous page's last."""
    above = [text for bottom, text in headings if bottom <= bbox[1] + 1]
    if above:
        return above[-1]
    if headings:
        return headings[0][1]
    return previous_page_heading


def extract_wording_tables(pdf_path: Path) -> dict[int, list[WordingTable]]:
    """Kept tables per wording page, each with the heading it sits under.

    Heading candidates skip the document's running header/footer lines (C2 boilerplate) and identity or
    regulator lines (see is_table_heading_candidate), so a table is not labelled with the insurer name.
    """
    pages: list[tuple[int, list[WordingTable], list[tuple[float, str]]]] = []
    edge_lines: list[list[str]] = []
    with pymupdf.open(pdf_path) as doc:
        for idx, page in enumerate(doc, start=1):
            tables = find_kept_tables(page, idx)
            boxes = [t.bbox for t in tables]
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            edge_lines.append(page_edge_lines([(b[0], b[1], b[2], b[3], b[4]) for b in blocks], page.rect.height))
            candidates: list[tuple[float, str]] = []
            for block in blocks:
                if any(center_inside(block[0], block[1], block[2], block[3], b) for b in boxes):
                    continue
                heading = heading_text(block[4])
                if heading:
                    candidates.append((block[3], heading))
            pages.append((idx, tables, candidates))

    boilerplate = c2_boilerplate_lines(edge_lines)
    result: dict[int, list[WordingTable]] = {}
    previous = ""
    for idx, tables, candidates in pages:
        headings = sorted((bottom, text) for bottom, text in candidates if is_table_heading_candidate(text, boilerplate))
        for table in tables:
            table.heading = pick_table_heading(table.bbox, headings, previous)
        if tables:
            result[idx] = tables
        if headings:
            previous = headings[-1][1]
    return result


# R4: a list printed as a grid. Words that make a first row a real column header ("Plan | Sum Insured | Limit").
ATTRIBUTE_HEADER_WORDS = frozenset({
    "sum", "insured", "limit", "limits", "amount", "premium", "plan", "plans", "age", "days", "months", "years",
    "period", "copay", "co-pay", "sublimit", "sub-limit", "room", "rent", "type", "category", "zone", "city",
    "cover", "coverage", "rate", "rates", "benefit", "benefits", "deductible", "charges", "percentage",
    "variant", "option", "tier", "level", "ward", "entitlement", "eligibility", "no", "no.", "s.", "item", "description",
    "rs", "rs.",
})
LIST_GRID_MIN_PHRASE_SHARE = 0.7
LIST_GRID_MAX_PHRASE_WORDS = 8
LIST_GRID_NUMERIC_COLUMN_SHARE = 0.5


def is_numeric_cell(text: str) -> bool:
    """A cell that holds a number, amount or percentage (any digit counts)."""
    return re.search(r"\d", text) is not None


def is_list_grid(rows: list[list[str]]) -> bool:
    """R4: True when the grid is a list printed as a table, not a table with attributes.

    All of: at least 70% of the non-empty cells are phrases of at most 8 words and not numeric; no column is mostly
    numeric; and the first row does not read as a header of attribute names (see ATTRIBUTE_HEADER_WORDS).
    """
    cells = [c for r in rows for c in r if c]
    if len(cells) < 2:
        return False
    phrases = [c for c in cells if not is_numeric_cell(c) and len(c.split()) <= LIST_GRID_MAX_PHRASE_WORDS]
    if len(phrases) / len(cells) < LIST_GRID_MIN_PHRASE_SHARE:
        return False
    width = max(len(r) for r in rows)
    for j in range(width):
        column = [r[j] for r in rows if j < len(r) and r[j]]
        if len(column) >= 2 and sum(is_numeric_cell(c) for c in column) / len(column) >= LIST_GRID_NUMERIC_COLUMN_SHARE:
            return False
    if rows and rows[0]:
        words = {w.lower().strip(",:") for c in rows[0] if c for w in c.split()}
        if words & ATTRIBUTE_HEADER_WORDS:
            return False
    return True
