"""Unit tests for PDF extraction and text cleaning rules C1-C7."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from policycheck.ingest import extract as extract_mod
from policycheck.ingest.clean import (
    c1_normalize_unicode,
    c2_remove_repeated_headers_footers,
    c3_drop_page_numbers,
    c4_drop_toc,
    c5_fix_hyphenation,
    c6_unwrap_lines,
    c7_normalize_whitespace,
    clean_document,
)
from policycheck.ingest.extract import ExtractedDocument, ExtractedPage, check_uin, extract_uins


def test_c1_unicode_changes_and_keeps_rupee() -> None:
    raw = "ﬁrst ﬂoor\u00a0“cover” ‘plan’ – ₹5,00,000 • item \uf0b7 next"
    cleaned = c1_normalize_unicode(raw)
    assert cleaned == 'first floor "cover" \'plan\' - ₹5,00,000 -  item -  next'
    assert "₹" in cleaned

    unchanged = "Standard ASCII text with ₹50000 and - hyphen."
    assert c1_normalize_unicode(unchanged) == unchanged


def test_c2_repeated_headers_footers() -> None:
    pages = [
        "1800 266 7780 • Email: cs@tata.com\nAlpha body\nBeta body\nGamma body\nDelta body\n1 | Page",
        "1800 266 7780 • Email: cs@tata.com\nEpsilon body\nZeta body\nEta body\nTheta body\n2 | Page",
        "Unique first line\nIota body\nKappa body\nLambda body\nMu body\n3 | Page",
        "Another unique line\nNu body\nXi body\nOmicron body\nPi body\n4 | Page",
    ]
    cleaned, counts = c2_remove_repeated_headers_footers(pages, threshold=0.4)
    assert counts["• email: cs@tata.com"] == 2
    assert counts["| page"] == 4
    assert cleaned[0] == "Alpha body\nBeta body\nGamma body\nDelta body"
    assert cleaned[2] == "Unique first line\nIota body\nKappa body\nLambda body\nMu body"

    # Single page or non-repeated lines must NOT change
    single = ["Header 1\nBody line\nFooter 1"]
    out_single, counts_single = c2_remove_repeated_headers_footers(single)
    assert out_single == single
    assert counts_single == {}


def test_c3_drop_page_numbers() -> None:
    text = "1 | P a g e\nClause 1 covers hospitalization.\nPage 2 of 10\n42\nAge 42 years."
    cleaned = c3_drop_page_numbers(text)
    assert cleaned == "Clause 1 covers hospitalization.\nAge 42 years."

    unchanged = "Sum insured is 500000\nPage count mentioned in policy is 30 days."
    assert c3_drop_page_numbers(unchanged) == unchanged


def test_c4_drop_toc() -> None:
    single_toc = "Intro\nSection A ........ 5\nBody continues"
    cleaned, dropped = c4_drop_toc(single_toc)
    assert dropped is False
    assert cleaned == "Intro\nBody continues"

    full_toc = "\n".join(f"Section {i} .......... {i}" for i in range(1, 7))
    cleaned_full, dropped_full = c4_drop_toc(full_toc)
    assert dropped_full is True
    assert cleaned_full == ""

    unchanged = "Waiting period... see clause 2.\nAmount is 5000"
    out_unchanged, dropped_unchanged = c4_drop_toc(unchanged)
    assert dropped_unchanged is False
    assert out_unchanged == unchanged


def test_c5_fix_hyphenation() -> None:
    assert c5_fix_hyphenation("pre-\nexisting condition") == "pre-existing condition"
    assert c5_fix_hyphenation("hospi-\ntalisation expenses") == "hospitalisation expenses"

    # Must NOT change: uppercase continuation or space before hyphen
    unchanged = "B.1 -\nStandard Definitions\nSection -\nnext"
    assert c5_fix_hyphenation(unchanged) == unchanged


def test_c6_unwrap_lines() -> None:
    wrapped = "This policy covers\ninpatient care.\n\n1. Definitions:\nPre-existing disease\nmeans any illness.\n- Bullet item\n(a) Sub item\n(i) Roman item"
    expected = (
        "This policy covers inpatient care.\n\n"
        "1. Definitions:\n"
        "Pre-existing disease means any illness.\n"
        "- Bullet item\n"
        "(a) Sub item\n"
        "(i) Roman item"
    )
    assert c6_unwrap_lines(wrapped) == expected

    # Must NOT change already-structured lines
    unchanged = "1. Heading:\nBody starts here.\n(a) First point\n(b) Second point"
    assert c6_unwrap_lines(unchanged) == unchanged


def test_c7_normalize_whitespace() -> None:
    messy = "  Hello   world\t\there  \n\n\n\nNext   line  \n"
    assert c7_normalize_whitespace(messy) == "Hello world here\n\nNext line"

    unchanged = "Clean paragraph one.\n\nClean paragraph two."
    assert c7_normalize_whitespace(unchanged) == unchanged


def test_uin_extraction_and_mismatch_warning() -> None:
    uins = extract_uins(["Product UIN: HDFH LIP 25041 V062425"])
    assert uins == ["HDFHLIP25041V062425"]
    ok_res = check_uin(uins, "HDFHLIP25041V062425")
    assert ok_res.matched is True
    assert ok_res.warning is None

    warn_res = check_uin(uins, "ADIHLIP24097V012324")
    assert warn_res.matched is False
    assert warn_res.warning is not None


def test_extract_pdf_cis_tables_and_clean_document(monkeypatch, tmp_path: Path) -> None:
    fake_table = MagicMock()
    fake_table.extract.return_value = [["1.", "ﬁrst\nrow", None]]
    fake_finder = MagicMock()
    fake_finder.tables = [fake_table]

    fake_page = MagicMock()
    fake_page.get_text.return_value = "UIN: BAJHLIP26073V082526\nﬁrst   line\nof text"
    fake_page.find_tables.return_value = fake_finder

    fake_doc = MagicMock()
    fake_doc.__enter__.return_value = [fake_page]
    fake_doc.__exit__.return_value = False
    monkeypatch.setattr(extract_mod.pymupdf, "open", lambda _p: fake_doc)

    extracted: ExtractedDocument = extract_mod.extract_pdf(
        tmp_path / "dummy.pdf",
        policy_id="bajaj",
        doc_type="cis",
        manifest_uin="BAJHLIP26073V082526",
    )
    assert extracted.uin_check.matched is True
    assert extracted.pages[0].tables == [["1.", "first row", ""]]

    records, stats = clean_document(extracted)
    assert isinstance(records[0], ExtractedPage) is False
    assert records[0].text_clean == "UIN: BAJHLIP26073V082526 first line of text"
    assert stats.pages == 1


def test_c9_moves_margin_number_from_line_end_to_next_heading() -> None:
    from policycheck.ingest.clean import c9_move_margin_numbers

    text = "This Cover is not available on reimbursement basis. 1.3.\nPre-Hospitalization expenses are covered."
    assert c9_move_margin_numbers(text) == (
        "This Cover is not available on reimbursement basis.\n1.3 Pre-Hospitalization expenses are covered."
    )
    heading = "Cover description. 2.\nHospitalization Expenses"
    assert c9_move_margin_numbers(heading) == "Cover description.\n2. Hospitalization Expenses"
    # Next line starts lowercase: no move.
    keep = "amount is 5 lakhs. 36.\nmonths of cover apply."
    assert c9_move_margin_numbers(keep) == keep
    # Idempotent.
    once = c9_move_margin_numbers(text)
    assert c9_move_margin_numbers(once) == once


def test_reading_order_groups_blocks_within_three_points_into_one_row() -> None:
    from policycheck.ingest.extract import TextBlock, reading_order

    heading = TextBlock(x0=60, y0=100.0, x1=200, y1=112, text="Hospitalization Expenses")
    number = TextBlock(x0=20, y0=100.6, x1=40, y1=112, text="1.1")
    below = TextBlock(x0=60, y0=130, x1=300, y1=150, text="Body text follows.")
    ordered = reading_order([below, heading, number])
    assert [b.text for b in ordered] == ["1.1", "Hospitalization Expenses", "Body text follows."]
    # Rows far apart keep their vertical order.
    far = TextBlock(x0=20, y0=40, x1=40, y1=50, text="Top")
    assert [b.text for b in reading_order([below, far])] == ["Top", "Body text follows."]
