"""Unit tests for shared clause markers and the S3-FIX cleaning rules (C2 geometry, C5, C8, columns)."""

from __future__ import annotations

import pytest

from policycheck.ingest.clean import (
    c2_remove_repeated_headers_footers,
    c5_fix_hyphenation,
    c6_unwrap_lines,
    c8_fix_stray_space_after_prefix,
)
from policycheck.ingest.extract import PageLayout, TextBlock, build_column_text, is_two_column
from policycheck.ingest.markers import is_clause_marker, is_sub_item

REAL_MARKERS = [
    "22. End Stage Liver Failure:",
    "4.2 Specific Waiting Period",
    "B.1 - Standard Definitions",
    "A. Preamble",
    "Code- Excl01 Pre-existing Disease",
]

NON_MARKERS = [
    "36 months prior to",
    "30 days of discharge",
    "24 consecutive hours",
    "A hospital means",
    "5 Lakhs",
]


@pytest.mark.parametrize("line", REAL_MARKERS)
def test_real_markers_match(line: str) -> None:
    assert is_clause_marker(line)


@pytest.mark.parametrize("line", NON_MARKERS)
def test_non_markers_do_not_match(line: str) -> None:
    assert not is_clause_marker(line)


def test_roman_and_lettered_sub_items_are_not_clause_markers() -> None:
    assert is_sub_item("(i) Roman item")
    assert is_sub_item("a) Lettered item")
    assert not is_clause_marker("(i) Roman item")


def test_c5_joins_capitalised_compound_and_keeps_hyphen() -> None:
    assert c5_fix_hyphenation("any Pre-\nExisting Disease") == "any Pre-Existing Disease"
    assert c5_fix_hyphenation("a Non-\nNetwork Hospital") == "a Non-Network Hospital"


def test_c5_lowercase_continuation_join_unchanged() -> None:
    # Lowercase continuation after a non-prefix word still joins without a hyphen (existing rule).
    assert c5_fix_hyphenation("hospi-\ntalisation") == "hospitalisation"


def test_c8_removes_stray_space_after_prefix_and_keeps_case() -> None:
    assert c8_fix_stray_space_after_prefix("Pre- Existing and Self- inflicted") == "Pre-Existing and Self-inflicted"
    assert c8_fix_stray_space_after_prefix("pre- authorization") == "pre-authorization"


def test_c8_does_not_change_correct_hyphenation() -> None:
    text = "Pre-existing disease and co-payment and Non-Network Hospital"
    assert c8_fix_stray_space_after_prefix(text) == text


def test_c6_keeps_simpler_version_tag_on_its_own_line() -> None:
    text = "Policy text ends here.\n\n[Simpler version]\nSimpler version* If the insured does not claim"
    out = c6_unwrap_lines(text)
    assert "\n[Simpler version]\nSimpler version* If the insured does not claim" in out


def test_c2_geometry_removes_multi_line_footer_without_text_window() -> None:
    footer = ["ICICI Lombard General Insurance Company Limited", "IRDA Reg. No. 115 CIN: L67200MH", "Mumbai 400 025"]
    pages = [f"Body clause {i} text\n" + "\n".join(footer) for i in range(10)]
    edges = [footer for _ in pages]
    cleaned, counts = c2_remove_repeated_headers_footers(pages, edge_lines=edges)
    assert all("IRDA Reg. No." not in page for page in cleaned)
    assert sum(counts.values()) == 30


def test_c2_geometry_keeps_body_line_outside_edge_zone() -> None:
    pages = [f"Edge {i}\nNot Applicable\nBody {i}" for i in range(10)]
    edges = [[f"Edge {i}"] for i in range(10)]
    cleaned, _ = c2_remove_repeated_headers_footers(pages, edge_lines=edges)
    assert all("Not Applicable" in page for page in cleaned)


def _block(x0: float, y0: float, x1: float, y1: float, text: str) -> TextBlock:
    return TextBlock(x0=x0, y0=y0, x1=x1, y1=y1, text=text)


def _two_column_layout() -> PageLayout:
    words = " ".join(["policy"] * 14)
    blocks = [
        _block(40, 100, 300, 130, f"Left one {words}"),
        _block(40, 140, 300, 170, f"Left two {words}"),
        _block(400, 100, 560, 130, f"Simpler version*\nRight one {words}"),
        _block(400, 140, 560, 170, f"Right two {words}"),
    ]
    return PageLayout(width=600, height=800, blocks=blocks)


def test_two_column_detection_needs_paragraph_blocks() -> None:
    layout = _two_column_layout()
    assert is_two_column(layout.blocks, layout.width)
    short = [_block(40, 100, 300, 130, "Cell"), _block(40, 140, 300, 170, "Cell"), _block(400, 100, 560, 130, "Cell"), _block(400, 140, 560, 170, "Cell")]
    assert not is_two_column(short, 600)


def test_column_text_reads_left_column_then_tagged_right_column() -> None:
    out = build_column_text(_two_column_layout()).split("\n")
    left_one, left_two = out.index(next(x for x in out if x.startswith("Left one"))), out.index(next(x for x in out if x.startswith("Left two")))
    tag = out.index("[Simpler version]")
    right_one = out.index(next(x for x in out if x.startswith("Simpler version*")))
    assert left_one < left_two < tag < right_one
