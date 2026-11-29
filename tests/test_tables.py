"""Table heading filter (S5 Part 0): running headers and identity/regulator lines are never table headings."""

from __future__ import annotations

from policycheck.ingest.clean import c2_boilerplate_lines
from policycheck.ingest.tables import is_table_heading_candidate, page_edge_lines, pick_table_heading

HEADER = "Bajaj General Insurance Limited (Formerly known as Bajaj Allianz General Insurance Company Limited)"


def test_boilerplate_and_identity_lines_are_not_table_headings() -> None:
    boilerplate = c2_boilerplate_lines([[HEADER], [HEADER], [HEADER, "Page 2 of 9"]])
    assert is_table_heading_candidate(HEADER, boilerplate) is False
    # Same header text with page numbers removed still matches the boilerplate set.
    assert is_table_heading_candidate("Bajaj General Insurance Limited (Formerly known as Bajaj Allianz General Insurance Company Limited) 7", boilerplate) is False
    assert is_table_heading_candidate("Product Name: Activ One, Product UIN: ADIHLIP24097V012324", set()) is False
    assert is_table_heading_candidate("TATA AIG General Insurance Company Limited", set()) is False
    assert is_table_heading_candidate("ICICI Lombard General Insurance Company Limited", set()) is False
    assert is_table_heading_candidate("IRDAI Registration No. 116", set()) is False
    assert is_table_heading_candidate("CIN: U67200MH2000PLC000001", set()) is False


def test_real_headings_survive_the_filter() -> None:
    assert is_table_heading_candidate("Annexure II - List I Items for which coverage is not available", set())
    assert is_table_heading_candidate("Reimbursement Claims Procedure", set())
    # "Insurance" alone, or "Limited" alone, is not the identity phrase.
    assert is_table_heading_candidate("Insurance Ombudsman addresses", set())


def test_filtered_headings_let_the_nearest_real_heading_win() -> None:
    bbox = (0.0, 300.0, 200.0, 400.0)
    candidates = [(50.0, "Annexure II - List I"), (120.0, "Reimbursement Claims Procedure"), (200.0, HEADER)]
    boilerplate = c2_boilerplate_lines([[HEADER], [HEADER]])
    usable = sorted((b, t) for b, t in candidates if is_table_heading_candidate(t, boilerplate))
    assert pick_table_heading(bbox, usable, "Previous page") == "Reimbursement Claims Procedure"


def test_edge_lines_use_header_and_footer_zones_only() -> None:
    blocks = [
        (10.0, 5.0, 200.0, 20.0, HEADER),        # header zone (top 8% of 1000)
        (10.0, 400.0, 200.0, 420.0, "Body text"),  # body
        (10.0, 950.0, 200.0, 970.0, "Footer line"),  # footer zone (below 90%)
    ]
    assert page_edge_lines(blocks, 1000.0) == [
        "Bajaj General Insurance Limited (Formerly known as Bajaj Allianz General Insurance Company Limited)",
        "Footer line",
    ]


def test_currency_fragments_and_single_words_are_not_table_headings() -> None:
    assert is_table_heading_candidate("Rs. 3 Crore", set()) is False
    assert is_table_heading_candidate("V", set()) is False
    assert is_table_heading_candidate("1,00,000", set()) is False
    assert is_table_heading_candidate("Exclusions with waiting periods", set()) is True
    # Printed list titles stay even though "List I" has one word of three or more letters.
    assert is_table_heading_candidate("LIST I", set()) is True
    assert is_table_heading_candidate("1. Exclusions with waiting periods", set()) is True


def test_body_sentences_are_not_table_headings() -> None:
    assert is_table_heading_candidate(
        "We shall pay up to the coverage amount of the Insured Person as specified below in the table", set()
    ) is False
    assert is_table_heading_candidate("For the claim to be paid under this benefit the expenses are payable.", set()) is False
    assert is_table_heading_candidate("If the Insured Person is hospitalised for more than one day", set()) is False
    assert is_table_heading_candidate("Waiting period applies to all listed conditions. Read it.", set()) is False
    # Short titles and the printed list headings stay.
    assert is_table_heading_candidate("Contact details of Offices of Insurance Ombudsman", set()) is True
    assert is_table_heading_candidate("List III - Items that are to be subsumed into Procedure Charges", set()) is True
