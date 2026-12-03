"""Unit tests for S4 clause segmentation on small synthetic pages (no PDFs, no tokenizer)."""

from __future__ import annotations

from pathlib import Path

import pytest

from policycheck.ingest.clean import PageRecord
from policycheck.ingest.extract import TextBlock, drop_table_blocks
from policycheck.ingest.tables import WordingTable, heading_text, pick_table_heading
from policycheck.ingest.segment import (
    Clause,
    SegmentRules,
    bge_token_counter,
    is_ombudsman_address_page,
    load_rules,
    segment_document,
)

POLICY = "pol-x"


def _pages(*texts: str, start: int = 1) -> list[PageRecord]:
    return [
        PageRecord(policy_id=POLICY, doc_type="wording", page=start + i, text_clean=text)
        for i, text in enumerate(texts)
    ]


def _segment(*texts: str, rules: SegmentRules | None = None) -> list[Clause]:
    return segment_document(POLICY, "wording", _pages(*texts), rules or SegmentRules())


def _ids(clauses: list[Clause]) -> list[str]:
    return [c.section_no for c in clauses]


def _by_section(clauses: list[Clause], section_no: str) -> Clause:
    matches = [c for c in clauses if c.section_no == section_no]
    assert matches, f"no clause {section_no} in {_ids(clauses)}"
    return matches[0]


def test_lettered_numbered_and_exclusion_markers_split_clauses() -> None:
    text = (
        "A. Preamble\nWe agree to cover you.\n"
        "B.1 - Standard Definitions\n"
        "22. End Stage Liver Failure: means a condition that is final.\n"
        "4.2 Specific Waiting Period\nNo cover in the first 36 months.\n"
        "Code- Excl01 Pre-existing Disease\nExcluded for the first years."
    )
    clauses = _segment(text)
    # "B.1 - Standard Definitions" has no body of its own, so it is context for its children, not a clause.
    assert _ids(clauses) == ["A", "B.1.22", "B.1.4.2", "Excl01"]
    assert clauses[0].text.startswith("A. Preamble")
    assert "We agree to cover you." in clauses[0].text


def test_roman_and_lettered_sub_items_do_not_split() -> None:
    text = (
        "A. Preamble\n"
        "(i) first point of the list\n"
        "a) a sub point\n"
        "b. another sub point\n"
        "ii. second point\n"
        "We agree to cover."
    )
    clauses = _segment(text)
    assert _ids(clauses) == ["A"]
    assert "ii. second point" in clauses[0].text


def test_quantity_line_does_not_split() -> None:
    text = "C.1 Waiting Periods\n36 months prior to the date of proposal we do not pay.\n30 days of discharge apply."
    clauses = _segment(text)
    assert _ids(clauses) == ["C.1"]
    assert "30 days of discharge apply." in clauses[0].text


def test_numbered_definition_inside_lettered_section_gets_parent_prefix() -> None:
    text = "B.1 - Standard Definitions\n22. Hospital: means an institution for care.\n23. Illness: means a sickness."
    clauses = _segment(text)
    assert _ids(clauses) == ["B.1.22", "B.1.23"]


def test_repeated_section_number_gets_hash_suffix() -> None:
    text = "A. Preamble\nFirst copy.\nA. Preamble\nSecond copy."
    clauses = _segment(text)
    assert _ids(clauses) == ["A", "A"]
    assert clauses[0].clause_id.endswith(":wording:A")
    assert clauses[1].clause_id.endswith(":wording:A#2")


def test_restarted_numbering_gets_group_prefix_not_a_duplicate() -> None:
    text = "1. Alpha item\nSome text.\n2. Beta item\nMore text.\n1. Gamma item\nAgain text."
    clauses = _segment(text)
    ids = _ids(clauses)
    assert ids == ["1", "2", "g2.1"]
    assert not any("#" in cid for cid in ids)


def test_clause_joins_across_page_break() -> None:
    first = "C.2 Standard Exclusions\nWe will not pay for treatment taken in the sub"
    second = "limit of the policy for dental work.\nD.1 Next Section\nText."
    clauses = _segment(first, second)
    joined = _by_section(clauses, "C.2")
    assert (joined.page_start, joined.page_end) == (1, 2)
    assert "in the sub limit of the policy for dental work." in joined.text
    assert _by_section(clauses, "D.1").page_start == 2


def test_page_break_is_not_joined_when_next_page_starts_with_marker() -> None:
    first = "C.2 Standard Exclusions\nWe will not pay for treatment taken in the"
    second = "22. End Stage Liver Failure: means a condition."
    clauses = _segment(first, second)
    assert _ids(clauses) == ["C.2", "C.2.22"] or _ids(clauses) == ["C.2", "22"]
    assert (_by_section(clauses, "C.2").page_start, _by_section(clauses, "C.2").page_end) == (1, 1)


def test_clause_type_precedence_exclusion_beats_waiting_period() -> None:
    clauses = _segment("D.1 Standard Exclusions\nD.1.3 30-day Waiting Period (Code-Excl03)\nNo cover in 30 days.")
    excl = _by_section(clauses, "Excl03")
    assert excl.clause_type == "exclusion"


def test_clause_type_rules_in_precedence_order() -> None:
    text = (
        "A. Definitions\n"
        "1. Hospital: means an institution for care.\n"
        "B.1 Base Benefits\n"
        "We cover hospital room expenses.\n"
        "B.2 Benefits\n"
        "Co-payment of 10% applies to all claims.\n"
        "B.3 Benefits\n"
        "The limit of 1% of the sum insured applies to each room.\n"
        "H. Miscellaneous\n"
        "Something unrelated."
    )
    clauses = _segment(text)
    assert _by_section(clauses, "A.1").clause_type == "definition"
    assert _by_section(clauses, "B.1").clause_type == "benefit"
    assert _by_section(clauses, "B.2").clause_type == "copay"
    assert _by_section(clauses, "B.3").clause_type == "sublimit"
    assert _by_section(clauses, "H").clause_type == "other"


def test_defines_term_from_colon_and_inline_forms() -> None:
    text = (
        "A. Definitions\n"
        "1. Accident: means a sudden event.\n"
        "Hospitalization means admission to a hospital.\n"
        "We do not cover any expense which means nothing."
    )
    clauses = _segment(text)
    # A body line such as "Hospitalization means ..." continues the clause above it (no marker).
    assert _by_section(clauses, "A.1").defines_term == "Accident"
    assert "Hospitalization means admission" in _by_section(clauses, "A.1").text
    assert [c.defines_term for c in clauses if c.clause_type == "definition"] == ["Accident"]


def test_defines_term_drops_repeated_word() -> None:
    clauses = _segment("A. Definitions\n1. Accident An accident means sudden, unforeseen event.")
    assert _by_section(clauses, "A.1").defines_term == "Accident"


def test_simpler_version_is_its_own_other_clause() -> None:
    text = "A. Preamble\nPolicy text here.\n\n[Simpler version]\nPlain words for the same rule."
    clauses = _segment(text)
    simpler = [c for c in clauses if c.heading == "Simpler version"]
    assert len(simpler) == 1
    assert simpler[0].clause_type == "other"
    assert "Plain words" in simpler[0].text
    assert "Plain words" not in _by_section(clauses, "A").text


def test_wording_table_rows_become_table_row_clauses_with_context() -> None:
    table = WordingTable(
        page=2,
        bbox=(0, 0, 10, 10),
        rows=[["Body System", "Sum Insured"], ["Eye", "50,000"]],
        heading="Annexure II - List I",
    )
    pages = _pages("A. Operative Clause\nText.", "Continued on this page.")
    clauses = segment_document(POLICY, "wording", pages, SegmentRules(), {2: [table]})
    row = _by_section(clauses, "A.t1r1")
    assert row.clause_type == "table_row"
    assert "Under: Annexure II - List I" in row.text
    assert "Columns: Body System | Sum Insured" in row.text
    assert "Row: Eye | 50,000" in row.text
    assert row.section_path.endswith("Annexure II - List I")
    assert (row.page_start, row.page_end) == (2, 2)


def test_quoted_definitions_on_one_line_become_separate_clauses() -> None:
    text = (
        'Standard Definitions "Accident" or "Accidental" means a sudden event. '
        '"Room rent" means the amount charged by a hospital. '
        '"Insured" / "Insured Person" means the person named in the schedule.'
    )
    clauses = _segment(text, rules=load_rules("icici-elevate"))
    defs = [c for c in clauses if c.clause_type == "definition"]
    assert [c.defines_term for c in defs] == ["Accident", "Room rent", "Insured"]
    assert all(c.text.count("means") == 1 for c in defs)


def test_block_inside_table_box_is_dropped_from_prose() -> None:
    blocks = [
        TextBlock(x0=10, y0=10, x1=200, y1=30, text="Prose clause about cover."),
        TextBlock(x0=10, y0=100, x1=200, y1=150, text="60 days 60 days 1.5 Pre-Hospitalization"),
        TextBlock(x0=10, y0=400, x1=200, y1=420, text="Another prose line."),
    ]
    kept = drop_table_blocks(blocks, [(0.0, 90.0, 300.0, 200.0)])
    assert [b.text for b in kept] == ["Prose clause about cover.", "Another prose line."]


def test_table_heading_nearest_above_then_fallbacks() -> None:
    bbox = (0.0, 100.0, 200.0, 200.0)
    headings = [(50.0, "Annexure II - List I"), (90.0, "Reimbursement Claims Procedure")]
    assert pick_table_heading(bbox, headings, "Previous page") == "Reimbursement Claims Procedure"
    assert pick_table_heading(bbox, [(300.0, "Later heading")], "Previous page") == "Later heading"
    assert pick_table_heading(bbox, [], "Previous page") == "Previous page"


def test_heading_text_accepts_titles_and_rejects_body() -> None:
    assert heading_text("Annexure II - List I \u2013 Items for which coverage is not available") is not None
    assert heading_text("the policy covers hospital room charges.") is None


def test_cis_rows_are_numbered_and_typed() -> None:
    pages = [
        PageRecord(
            policy_id=POLICY,
            doc_type="cis",
            page=1,
            text_clean="",
            tables=[["Benefit", "Limit"], ["Room", "1% of sum insured"]],
        )
    ]
    clauses = segment_document(POLICY, "cis", pages, SegmentRules())
    assert _ids(clauses) == ["row1", "row2"]
    assert all(c.clause_type == "cis_row" for c in clauses)
    assert clauses[1].text == "Room | 1% of sum insured"


def test_skip_and_other_page_overrides() -> None:
    pages = _pages("Contents A.1.1 line", "A. Preamble\nText on page two.")
    rules = SegmentRules(skip_pages=[1], other_pages=[2])
    clauses = segment_document(POLICY, "wording", pages, rules)
    assert _ids(clauses) == ["A"]
    assert clauses[0].clause_type == "other"


def test_term_marker_override_gives_slug_id_and_heading() -> None:
    rules = SegmentRules.model_validate(
        {
            "extra_markers": [
                {
                    "pattern": r'^"(?P<term>[^"]{2,60})"(?=\s+means\b)',
                    "kind": "item",
                    "id_template": "{term}",
                    "slug_group": "term",
                    "heading_group": "term",
                }
            ]
        }
    )
    clauses = _segment('"Room rent" means the amount charged by a hospital.', rules=rules)
    clause = _by_section(clauses, "room-rent")
    assert clause.defines_term == "Room rent"
    assert clause.clause_type == "definition"


def test_ombudsman_address_detection() -> None:
    text = (
        "Office of the Insurance Ombudsman, Ahmedabad Tel.: 079 - 25501201 Email: a@x.in\n"
        "Office of the Insurance Ombudsman, Bhopal Tel.: 0755 - 2769201 Email: b@x.in"
    )
    assert is_ombudsman_address_page(text)
    assert not is_ombudsman_address_page("Section 6 - Dispute Resolution. Refer to the Insurance Ombudsman.")


def test_rules_load_from_yaml_and_missing_file_is_empty(tmp_path: Path) -> None:
    (tmp_path / "p1.yaml").write_text("skip_pages: [1]\nextra_markers: []\n", encoding="utf-8")
    assert load_rules("p1", tmp_path).skip_pages == [1]
    assert load_rules("absent", tmp_path) == SegmentRules()
    (tmp_path / "empty.yaml").write_text("# only a comment\n", encoding="utf-8")
    assert load_rules("empty", tmp_path) == SegmentRules()


def test_token_counter_returns_a_label_and_counts() -> None:
    count, label = bge_token_counter()
    assert label
    assert count("Hospital means any institution.") > 0


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_pages_yield_no_clauses(text: str) -> None:
    assert _segment(text) == []


def test_heading_is_cut_before_sentence_starter_after_two_words() -> None:
    from policycheck.ingest.segment import _heading_display

    assert _heading_display(" Aggregate Deductible The Insured Person shall bear the first amount.") == "Aggregate Deductible"
    assert _heading_display(" Base Coverage The Covers listed below are in-built.") == "Base Coverage"
    # A starter after fewer than two heading words is kept, and a colon still ends the heading.
    assert _heading_display(" The Insured means a person.") == "The Insured means a person."
    assert _heading_display(" Room Rent: The limit is 1%.") == "Room Rent"
    # Whole-word match only: "Inpatient" and "In-patient" are not starters.
    assert _heading_display(" Hospital Cover Inpatient Care") == "Hospital Cover Inpatient Care"
    assert _heading_display(" Hospital Cover In-patient Care") == "Hospital Cover In-patient Care"


def test_rules_keep_raw_heading_while_stored_heading_is_cut() -> None:
    from policycheck.ingest.segment import _heading_of

    raw = "Standard Definitions The terms defined below mean things."
    assert _heading_of(" " + raw) == raw


def test_clause_text_keeps_full_body_when_heading_is_cut() -> None:
    clauses = _segment("B.1 - Base Coverage\nBase Coverage The Covers listed below apply to all persons.")
    clause = _by_section(clauses, "B.1")
    assert clause.heading == "Base Coverage"
    assert "The Covers listed below apply to all persons." in clause.text


def test_defined_term_ending_in_expenses_is_not_cut() -> None:
    from policycheck.ingest.segment import _heading_display

    term = "Pre-hospitalization Medical Expenses means Medical Expenses incurred before admission."
    assert _heading_display(" " + term) == term
    assert _heading_display(" Base Coverage Expenses incurred by the Insured Person are covered.") == "Base Coverage"


def test_numeric_table_rows_keep_their_row_label_and_table_heading() -> None:
    table = WordingTable(
        page=2,
        bbox=(0, 0, 10, 10),
        rows=[["Plan", "Sum Insured"], ["", "5,00,000"], ["Gold", "10,00,000"]],
        heading="Domiciliary Hospitalisation Limits",
    )
    pages = _pages("A. Operative Clause\nText.", "Continued on this page.")
    clauses = segment_document(POLICY, "wording", pages, SegmentRules(), {2: [table]})
    blank = _by_section(clauses, "A.t1r1")
    assert "Row label: (blank) | Values: 5,00,000" in blank.text
    assert "Columns: Plan | Sum Insured" in blank.text
    assert blank.heading == "Domiciliary Hospitalisation Limits > (blank)"


def test_list_grid_gives_one_list_item_per_cell_under_its_governing_clause() -> None:
    table = WordingTable(
        page=2,
        bbox=(0, 0, 10, 10),
        rows=[["Adenoidectomy, tonsillectomy", "Tympanoplasty", "Hernia"], ["Hydrocele/Rectocele", "Joint replacement surgeries", ""]],
        heading="Surgical Procedures",
    )
    pages = _pages("A. Specified Waiting Period\nText of the period.", "Continued on this page.")
    clauses = segment_document(POLICY, "wording", pages, SegmentRules(), {2: [table]})
    items = [c for c in clauses if c.clause_type == "list_item"]
    assert [c.section_no for c in items] == [f"A.t1i{n}" for n in range(1, 6)]
    joint = next(c for c in items if c.heading == "Joint replacement surgeries")
    assert joint.text.startswith("Specified Waiting Period: ")
    assert joint.text.endswith("Joint replacement surgeries")
    assert not any(c.clause_type == "table_row" for c in clauses)
