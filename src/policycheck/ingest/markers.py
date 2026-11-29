"""Clause-marker regexes shared by cleaning (C6) and clause segmentation (S4).

Units such as "36 months" or "24 consecutive hours" are quantities, not clause numbers,
so bare numbers are only markers when followed by "." or ")" and an uppercase word,
quote or parenthesis; dotted numbers ("4.2 Specific ...") need no punctuation.
"""

from __future__ import annotations

import re

UNIT_LOOKAHEAD = r"(?!(?i:days?|months?|years?|hours?|lakhs?|crores?|consecutive)\b|%)"

# M1 exclusion code, e.g. "Code- Excl01" or "Excl 07". Section number is "Excl01".."Excl18".
EXCLUSION_CODE_RE = re.compile(r"^(?:.*?)(?:Code[\s-]*)?(Excl\s?\d{2})\b")

# M2 lettered section: "B.1 - Standard Definitions" or "A. Preamble". A lone "A" needs "." or ")".
LETTERED_SECTION_RES = (
    re.compile(r"^([A-H](?:\.\d+){1,3})[\s.)\-–]+\S"),
    re.compile(r"^([A-H])[.)]\s+[A-Z]"),
)

# M2b labelled clause: "B1. In-patient Treatment", "B13. Ambulance" (a letter, 1-2 digits, dot, uppercase word).
# Used by segmentation only (not by cleaning), so it never changes how lines are unwrapped.
LABELLED_CLAUSE_RE = re.compile(r"^([A-H]\d{1,2})\.\s+[A-Z]")

# A section heading followed on the same printed line by a labelled clause: "Section 2 - Benefits B1. In-Patient ...".
# The label starts a new clause; the heading stays a container line.
SECTION_HEADING_THEN_LABEL_RE = re.compile(
    r"^(Section\s+\d+\s*-\s*\S.*?)\s+(?=[A-H]\d{1,2}\.\s+[A-Z])"
)


def split_section_label(line: str) -> list[str]:
    """Split "Section 2 - Benefits B1. In-Patient ..." into ["Section 2 - Benefits", "B1. In-Patient ..."]."""
    m = SECTION_HEADING_THEN_LABEL_RE.match(line)
    if not m:
        return [line]
    return [m.group(1), line[m.end() :]]


# M3 numbered item: "4.2 Specific Waiting Period" or "22. End Stage Liver Failure:".
NUMBERED_ITEM_RES = (
    re.compile(rf"^(\d{{1,2}}(?:\.\d{{1,2}}){{1,3}})\.?\s+{UNIT_LOOKAHEAD}[A-Z(]"),
    re.compile(rf"^(\d{{1,2}})[.)]\s+{UNIT_LOOKAHEAD}[A-Z(\"']"),
)

# Sub-items never start a new clause; they only mark a line as structural for C6 unwrapping.
ROMAN_ITEM_RE = re.compile(r"^\(?[ivxlc]+[.)](?:\s|$)")
LETTER_ITEM_RE = re.compile(r"^\(?[a-z][.)](?:\s|$)")

SIMPLER_VERSION_TAG = "[Simpler version]"


def is_clause_marker(line_stripped: str) -> bool:
    """True if a stripped line begins a clause (M1, M2 or M3)."""
    if EXCLUSION_CODE_RE.match(line_stripped):
        return True
    if any(pat.match(line_stripped) for pat in LETTERED_SECTION_RES):
        return True
    return any(pat.match(line_stripped) for pat in NUMBERED_ITEM_RES)


def is_sub_item(line_stripped: str) -> bool:
    """True for roman (i) and lettered (a) sub-items."""
    return bool(ROMAN_ITEM_RE.match(line_stripped) or LETTER_ITEM_RE.match(line_stripped))
