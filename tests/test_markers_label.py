"""M2b labelled clause marker (segmentation only)."""

from __future__ import annotations

from policycheck.ingest.markers import LABELLED_CLAUSE_RE


def test_labelled_clause_marker_matches_letter_digits_dot_uppercase() -> None:
    assert LABELLED_CLAUSE_RE.match("B1. In-patient Treatment")
    assert LABELLED_CLAUSE_RE.match("B13. Ambulance")
    assert LABELLED_CLAUSE_RE.match("B2. Pre-Hospitalization expenses")


def test_labelled_clause_marker_ignores_units_grades_and_doses() -> None:
    assert LABELLED_CLAUSE_RE.match("B12 hours") is None
    assert LABELLED_CLAUSE_RE.match("A1 grade") is None
    assert LABELLED_CLAUSE_RE.match("C3.5 mg") is None


def test_section_heading_followed_by_label_on_same_line_is_split() -> None:
    from policycheck.ingest.markers import split_section_label

    line = "Section 2 - Benefits B1. In-Patient Treatment We will cover the expenses."
    assert split_section_label(line) == [
        "Section 2 - Benefits",
        "B1. In-Patient Treatment We will cover the expenses.",
    ]
    # A plain section heading or a heading with no label is left alone.
    assert split_section_label("Section 1 - General Definitions The terms defined") == [
        "Section 1 - General Definitions The terms defined"
    ]
