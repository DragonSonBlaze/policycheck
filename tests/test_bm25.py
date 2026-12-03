"""V2 BM25: a hand-computed 3-document example (arithmetic in the docstring of the test)."""

from __future__ import annotations

import math

import pytest

from policycheck.index.bm25 import BM25Index

DOCS = [
    ("d1", "knee replacement waiting period"),  # 4 tokens
    ("d2", "knee knee cover"),  # 3 tokens, "knee" twice
    ("d3", "room rent cap"),  # 3 tokens, no query term
]


def test_bm25_hand_computed_example() -> None:
    """N = 3, avgdl = (4 + 3 + 3) / 3 = 3.3333, k1 = 1.5, b = 0.75.

    Norm for a document: K = k1 * (1 - b + b * |d| / avgdl), term part = tf * (k1 + 1) / (tf + K).
    Query "knee": df = 2 (d1, d2), idf = ln((3 - 2 + 0.5) / (2 + 0.5) + 1) = ln(1.6) = 0.4700.
      d1: tf 1, |d| 4, K = 1.5 * (0.25 + 0.75 * 1.2) = 1.7250, part = 2.5 / 2.7250 = 0.9174, score = 0.4312.
      d2: tf 2, |d| 3, K = 1.5 * (0.25 + 0.75 * 0.9) = 1.3875, part = 5.0 / 3.3875 = 1.4760, score = 0.6937.
    Query "knee cover": "cover" df = 1 (d2), idf = ln(2.5 / 1.5 + 1) = ln(2.6667) = 0.9808.
      d2 gets + 0.9808 * (2.5 / (1 + 1.3875)) = 0.9808 * 1.0270 = 1.0270, so d2 = 0.6937 + 1.0270 = 1.7208.
    d3 shares no term, so it is not returned.
    """
    index = BM25Index(DOCS, k1=1.5, b=0.75)
    assert index.avgdl == pytest.approx(10 / 3)
    assert index.idf["knee"] == pytest.approx(math.log(1.6))
    assert index.idf["cover"] == pytest.approx(math.log(2.5 / 1.5 + 1))

    knee = dict(index.score(["knee"]))
    assert knee["d1"] == pytest.approx(0.4312, abs=1e-4)
    assert knee["d2"] == pytest.approx(0.6937, abs=1e-4)
    assert "d3" not in knee

    both = index.top("knee cover", 10)
    assert [doc for doc, _ in both] == ["d2", "d1"]
    assert both[0][1] == pytest.approx(1.7208, abs=1e-4)
    assert both[1][1] == pytest.approx(0.4312, abs=1e-4)


def test_repeated_query_terms_count_once_and_unknown_terms_are_ignored() -> None:
    index = BM25Index(DOCS)
    assert index.score(["knee", "knee", "zzz"]) == index.score(["knee"])
    assert index.score(["zzz"]) == []


def test_ties_are_broken_by_doc_id() -> None:
    index = BM25Index([("b", "cap rent"), ("a", "cap rent")])
    assert [doc for doc, _ in index.score(["cap"])] == ["a", "b"]


def test_matched_terms_lists_query_terms_present_in_the_document() -> None:
    index = BM25Index(DOCS)
    assert index.matched_terms(["knee", "cover", "rent"], "d2") == ["knee", "cover"]
    assert index.matched_terms(["knee", "cover"], "d3") == []


def test_empty_index_returns_nothing() -> None:
    index = BM25Index([])
    assert len(index) == 0
    assert index.score(["knee"]) == []
