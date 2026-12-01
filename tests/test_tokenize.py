"""V2 sparse tokenizer: one test per rule, plus a must-not-change case. Documents and queries use the same function."""

from __future__ import annotations

import pytest

from policycheck.index.tokenize import tokenize


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Excl 03 applies", ["excl03", "apply"]),  # excl code, space removed; "ies" -> "y"
        ("see b-1.1 and c.2.1", ["see", "b.1.1", "c.2.1"]),  # section codes stay whole, "-" becomes "."
        ("pre-existing disease", ["preexisting", "disease"]),  # hyphenated words are joined
        ("co-payment of day-care", ["copayment", "daycare"]),
        ("cover of 5,00,000 and 1,000", ["cover", "500000", "1000"]),  # thousands separators stripped
        ("a 30 day wait at 1.5 times", ["30", "day", "wait", "1.5", "time"]),  # numbers and decimals kept
        ("surgeries", ["surgery"]),  # "ies" -> "y"
        ("procedures", ["procedure"]),  # trailing "s" dropped
        ("claims", ["claim"]),
        ("1-2 years", ["1", "2", "year"]),  # number ranges are split, not joined
        ("the limit is in the policy", ["limit", "policy"]),  # stopwords removed
    ],
)
def test_each_rule(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


def test_nfkc_and_lowercase_are_applied() -> None:
    assert tokenize("ＫＮＥＥ Replacement") == ["knee", "replacement"]


def test_negation_and_exception_words_are_kept() -> None:
    assert tokenize("not cover, no cover, nor cover, except, unless") == [
        "not", "cover", "no", "cover", "nor", "cover", "except", "unless",
    ]


def test_words_that_must_not_change() -> None:
    """Words without a rule to apply come out unchanged (short words, -ss, -us, -is endings, codes, plain nouns)."""
    assert tokenize("illness") == ["illness"]
    assert tokenize("status gas bus has") == ["status", "gas", "bus", "has"]
    assert tokenize("waiting period") == ["waiting", "period"]
    assert tokenize("Excl03 C.2.1 500000 1.5") == ["excl03", "c.2.1", "500000", "1.5"]


def test_document_and_query_tokens_match() -> None:
    assert tokenize("Pre-Existing Diseases: Excl 01") == tokenize("pre-existing disease excl01")
