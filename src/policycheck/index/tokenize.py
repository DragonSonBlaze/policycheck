"""V2 sparse index: one tokenizer for documents AND queries (BM25 is only fair when both sides match).

Rules, in order:
- NFKC and lowercase.
- Section and code tokens stay whole: "b-1.1" and "b.1.1" both become "b.1.1"; "Excl 03" becomes "excl03".
- Hyphenated words are joined: "pre-existing" -> "preexisting". Pure number ranges ("1-2") are split, not joined.
- Thousands separators are stripped from Indian and western grouping: "5,00,000" -> "500000".
- Numbers keep their decimal part: "30", "1.5", "500000".
- Light plural stemming for words only: "ies" -> "y" (surgeries -> surgery); a trailing "s" is dropped when the
  word is longer than 3 letters and does not end in "ss", "us" or "is" (procedures -> procedure, days -> day).
- A small stopword list is removed. Negation and exception words (not, no, nor, except, unless) are KEPT.
"""

from __future__ import annotations

import re
import unicodedata

STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "of", "and", "to", "in", "a", "an", "or", "for", "by", "is", "are", "be", "been", "shall",
        "will", "any", "such", "as", "on", "with", "under", "this", "that", "which", "at", "from", "its",
        "it", "if", "than",
    }
)

# Grouped digits: "1,000", "5,00,000", "10,000,000". Two-digit or three-digit groups only, so "2,3" stays.
_THOUSANDS_RE = re.compile(r"\d{1,3}(?:,\d{2,3})+")
_SECTION_RE = re.compile(r"\b[a-h](?:[.-]\d+)+\b")
_HYPHEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")
_NUMBER_PART_RE = re.compile(r"\d+(?:\.\d+)?")
# One scanner so the tokens come out in reading order. Alternatives are tried left to right.
_TOKEN_RE = re.compile(
    r"\b[a-h](?:[.-]\d+)+\b|\bexcl\s?\d{2}\b|[a-z0-9]+(?:-[a-z0-9]+)+|[a-z0-9]+(?:\.\d+)?"
)


def _strip_thousands(text: str) -> str:
    return _THOUSANDS_RE.sub(lambda m: m.group(0).replace(",", ""), text)


def _is_number(token: str) -> bool:
    return bool(_NUMBER_PART_RE.fullmatch(token))


def _stem(word: str) -> str:
    """Light plural stemming for alphabetic words only."""
    if any(ch.isdigit() for ch in word) or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _hyphen_tokens(raw: str) -> list[str]:
    parts = raw.split("-")
    if all(_is_number(p) for p in parts):
        return parts  # a number range such as "1-2" is two numbers
    return ["".join(parts)]


def _word_tokens(raw: str) -> list[str]:
    if raw.startswith("excl"):
        return [raw.replace(" ", "")]
    if _SECTION_RE.fullmatch(raw):
        return [raw.replace("-", ".")]
    if _HYPHEN_RE.fullmatch(raw):
        return _hyphen_tokens(raw)
    return [raw]


def tokenize(text: str) -> list[str]:
    """Tokens of one text, used for both documents and queries."""
    normal = unicodedata.normalize("NFKC", text).lower()
    normal = _strip_thousands(normal)
    out: list[str] = []
    for match in _TOKEN_RE.finditer(normal):
        for token in _word_tokens(match.group(0)):
            if token in STOPWORDS:
                continue
            stemmed = _stem(token)
            if stemmed not in STOPWORDS:
                out.append(stemmed)
    return out
