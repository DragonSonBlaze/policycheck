"""P2: quote verification. Each finding's quote is checked against the text of the clause it cites.

Normalisation: lower case, curly quotes and dashes mapped to ASCII, runs of whitespace collapsed. Score =
rapidfuzz partial_ratio (0-100) of the normalised quote against the normalised clause text. Bands:
>= 90 verified, 75 to < 90 partial, < 75 failed. A failed quote is not supporting (dropped from the answer's findings,
kept in the trace); a partial one is kept but shown as partial; metric quote_verified_rate counts verified only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel
from rapidfuzz import fuzz

from policycheck.answer.verdict import Finding

VERIFIED_MIN = 90.0
PARTIAL_MIN = 75.0
Status = Literal["verified", "partial", "failed"]
SUPPORTING: tuple[Status, ...] = ("verified", "partial")
_CHAR_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


class CheckedFinding(BaseModel):
    """A finding with its quote score and band. supporting is False for failed quotes."""

    finding: Finding
    score: float
    status: Status
    supporting: bool


def normalise(text: str) -> str:
    """Lower case, ASCII quotes and dashes, whitespace collapsed to single spaces."""
    return " ".join(text.translate(_CHAR_MAP).lower().split())


def status_for(score: float) -> Status:
    """The band of a score: verified at 90 and above, partial from 75, failed below 75."""
    if score >= VERIFIED_MIN:
        return "verified"
    if score >= PARTIAL_MIN:
        return "partial"
    return "failed"


def quote_score(quote: str, clause_text: str | None) -> float:
    """partial_ratio of the normalised quote in the normalised clause text. 0 for an empty quote or a missing clause."""
    quote_n = normalise(quote)
    if not quote_n or not clause_text:
        return 0.0
    return float(fuzz.partial_ratio(quote_n, normalise(clause_text)))


def verify_findings(findings: Sequence[Finding], texts: Mapping[str, str]) -> list[CheckedFinding]:
    """Check each finding against texts[clause_id]. Order is kept."""
    out: list[CheckedFinding] = []
    for finding in findings:
        score = quote_score(finding.quote, texts.get(finding.clause_id))
        status = status_for(score)
        out.append(CheckedFinding(finding=finding, score=round(score, 2), status=status, supporting=status in SUPPORTING))
    return out


def supporting_findings(checked: Sequence[CheckedFinding]) -> list[Finding]:
    """The findings that remain after quote verification (verified or partial), in order."""
    return [c.finding for c in checked if c.supporting]
