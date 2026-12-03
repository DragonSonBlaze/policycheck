"""P2 quote verification: normalisation, the 90 / 75 bands, failed quotes and missing clauses. Hand-built inputs."""

from __future__ import annotations

from policycheck.answer.verdict import Finding
from policycheck.answer.verify import (
    normalise,
    quote_score,
    status_for,
    supporting_findings,
    verify_findings,
)

CLAUSE = "Joint replacement surgeries are covered only after the specified waiting period of 24 months."


def finding(clause_id: str, quote: str) -> Finding:
    return Finding(facet_type="specific_waiting", clause_id=clause_id, effect="limits", quote=quote, explanation="x")


def test_normalise_lowers_case_collapses_space_and_maps_curly_quotes() -> None:
    assert normalise("  The\n  Policy’s   WAITING “period” ") == "the policy's waiting \"period\""


def test_a_verbatim_quote_scores_100_and_verifies_even_inside_a_longer_clause() -> None:
    assert quote_score("specified waiting period of 24 months", CLAUSE) == 100.0
    assert status_for(100.0) == "verified"


def test_status_bands_have_the_documented_boundaries() -> None:
    assert status_for(90.0) == "verified"
    assert status_for(89.99) == "partial"
    assert status_for(75.0) == "partial"
    assert status_for(74.99) == "failed"


def test_an_unrelated_quote_fails_and_an_empty_quote_or_missing_clause_scores_zero() -> None:
    assert status_for(quote_score("room rent is limited to one percent per day", CLAUSE)) == "failed"
    assert quote_score("   ", CLAUSE) == 0.0
    assert quote_score("Joint replacement", None) == 0.0


def test_verify_findings_keeps_order_and_marks_only_failed_quotes_as_not_supporting() -> None:
    texts = {"C1": CLAUSE, "C2": "Room rent is limited to one percent of the sum insured per day."}
    checked = verify_findings(
        [
            finding("C1", "specified waiting period of 24 months"),
            finding("C2", "pre-existing cover after two years of continuous renewal"),
            finding("MISSING", "anything"),
        ],
        texts,
    )
    assert [c.finding.clause_id for c in checked] == ["C1", "C2", "MISSING"]
    assert [c.status for c in checked] == ["verified", "failed", "failed"]
    assert [c.supporting for c in checked] == [True, False, False]
    assert [f.clause_id for f in supporting_findings(checked)] == ["C1"]
    assert checked[2].score == 0.0
