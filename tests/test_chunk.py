"""Unit tests for S5 chunking: header on every part, token limit, sentence-boundary splits, chunk_id format."""

from __future__ import annotations

import pytest

from policycheck.ingest.chunk import build_chunks, chunk_header, split_body
from policycheck.ingest.segment import Clause

PRODUCT = "Test Product"


def _words(text: str) -> int:
    return len(text.split())


def _clause(text: str, section_no: str = "C.2", heading: str = "Room rent") -> Clause:
    return Clause(
        clause_id=f"pol-a:wording:{section_no}",
        policy_id="pol-a",
        doc_type="wording",
        section_no=section_no,
        section_path=f"C > {section_no}",
        heading=heading,
        text=text,
        page_start=3,
        page_end=4,
        clause_type="sublimit",
    )


def _sentences(n: int, words: int = 10) -> str:
    return " ".join(f"Sentence {i} " + " ".join(["word"] * (words - 2)) + "." for i in range(n))


def test_short_clause_is_one_chunk_with_header_and_id_suffix_zero() -> None:
    clause = _clause("Room rent is capped at 1% of the sum insured.")
    chunks = build_chunks([clause], {"pol-a": PRODUCT}, _words, max_tokens=400)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "pol-a:wording:C.2::0"
    assert chunks[0].text == f"{chunk_header(PRODUCT, clause)}\n{clause.text}"
    assert chunks[0].text.startswith(f"{PRODUCT} | C > C.2 | Room rent\n")


def test_long_clause_is_split_and_every_part_carries_the_header() -> None:
    clause = _clause(_sentences(12, words=10))
    chunks = build_chunks([clause], {"pol-a": PRODUCT}, _words, max_tokens=30)
    assert len(chunks) > 1
    header = chunk_header(PRODUCT, clause)
    assert [c.chunk_id for c in chunks] == [f"pol-a:wording:C.2::{i}" for i in range(len(chunks))]
    for chunk in chunks:
        assert chunk.text.startswith(header + "\n")
        assert chunk.page_start == 3 and chunk.page_end == 4


def test_split_respects_sentence_boundaries_and_loses_no_text() -> None:
    body = _sentences(8, words=10)
    parts = split_body(body, _words, max_tokens=25)
    assert len(parts) > 1
    for part in parts:
        assert _words(part) <= 25
        # every part starts at a sentence start and ends at a sentence end
        assert part.startswith("Sentence ")
        assert part.endswith(".")
    assert " ".join(parts).split() == body.split()


def test_no_chunk_body_exceeds_the_limit_with_a_real_token_counter() -> None:
    try:
        from policycheck.ingest.chunk import bge_token_counter

        count = bge_token_counter()
        count("warm up")
    except Exception as exc:  # tokenizer not cached in this environment
        pytest.skip(f"bge tokenizer unavailable: {type(exc).__name__}")
    body = " ".join(f"Clause sentence number {i} covers hospital room charges and related items." for i in range(200))
    clause = _clause(body)
    chunks = build_chunks([clause], {"pol-a": PRODUCT}, count, max_tokens=400)
    assert len(chunks) > 1
    header = chunk_header(PRODUCT, clause)
    for chunk in chunks:
        part = chunk.text.split("\n", 1)[1]
        assert count(part) <= 400
        assert count(chunk.text) <= 400 + count(header)


def test_oversize_sentence_without_boundaries_is_split_at_words() -> None:
    body = " ".join(["alpha"] * 100)
    parts = split_body(body, _words, max_tokens=30)
    assert len(parts) == 4
    assert all(_words(p) <= 30 for p in parts)
    assert " ".join(parts).split() == body.split()


def test_semicolon_is_a_split_point() -> None:
    body = "; ".join(["first condition applies for the whole period of cover"] * 6) + "."
    parts = split_body(body, _words, max_tokens=20)
    assert len(parts) > 1
    assert all(_words(p) <= 20 for p in parts)
