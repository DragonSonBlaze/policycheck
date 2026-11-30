"""S10 case schema and validator tests. The clause table is passed in as a set, so no DB is needed here."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from policycheck.config import load_settings
from policycheck.eval.cases import Case, CaseError, load_cases, validate_case, validate_cases

KNOWN = {"hdfc-optima-secure:wording:B.1", "hdfc-optima-secure:wording:B.2", "hdfc-optima-secure:wording:Excl01"}


def _labelled(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "case_id": "t-001",
        "policy_id": "hdfc-optima-secure",
        "split": "dev",
        "category": "copay",
        "scenario": "A scenario.",
        "gold_verdict": "covered",
        "gold_clause_ids": ["hdfc-optima-secure:wording:B.1"],
        "acceptable_clause_ids": [],
        "gold_payable_inr": None,
        "needs_xref": False,
        "source": "manual",
        "notes": "",
        "labelled_by": "manav",
        "draft": False,
    }
    base.update(overrides)
    return base


def test_valid_labelled_case_passes_validation() -> None:
    case = Case.model_validate(_labelled())
    validate_case(case, KNOWN)  # no raise


def test_validator_rejects_unknown_clause_id() -> None:
    case = Case.model_validate(_labelled(gold_clause_ids=["hdfc-optima-secure:wording:Z.9"]))
    with pytest.raises(CaseError, match="unknown clause_id"):
        validate_case(case, KNOWN)


def test_validator_rejects_unknown_acceptable_clause_id() -> None:
    case = Case.model_validate(_labelled(acceptable_clause_ids=["hdfc-optima-secure:wording:Z.9"]))
    with pytest.raises(CaseError, match="unknown clause_id"):
        validate_case(case, KNOWN)


def test_validator_rejects_clause_of_another_policy() -> None:
    case = Case.model_validate(_labelled(gold_clause_ids=["bajaj-health-guard:wording:B.1"]))
    with pytest.raises(CaseError, match="another policy"):
        validate_case(case, KNOWN | {"bajaj-health-guard:wording:B.1"})


def test_non_draft_case_labelled_by_someone_else_is_rejected() -> None:
    with pytest.raises(ValueError, match="labelled_by"):
        Case.model_validate(_labelled(labelled_by="someone-else"))


def test_non_draft_case_without_labeller_is_rejected() -> None:
    with pytest.raises(ValueError, match="labelled_by"):
        Case.model_validate(_labelled(labelled_by=None))


def test_draft_case_must_keep_gold_fields_empty() -> None:
    with pytest.raises(ValueError, match="keep every gold field empty"):
        Case.model_validate(_labelled(draft=True, labelled_by=None))  # gold_verdict still set


def test_draft_case_with_empty_gold_is_accepted() -> None:
    draft = _labelled(draft=True, labelled_by=None, gold_verdict=None, gold_clause_ids=[])
    case = Case.model_validate(draft)
    assert case.draft is True
    validate_case(case, KNOWN)


def test_source_must_be_manual_or_ombudsman_reference() -> None:
    assert Case.model_validate(_labelled(source="ombudsman:AWD/123/2025")).source == "ombudsman:AWD/123/2025"
    with pytest.raises(ValueError, match="source"):
        Case.model_validate(_labelled(source="blog post"))


def test_duplicate_case_ids_are_rejected() -> None:
    cases = [Case.model_validate(_labelled()), Case.model_validate(_labelled())]
    with pytest.raises(CaseError, match="duplicate case_id"):
        validate_cases(cases, KNOWN)


def test_load_cases_reports_line_number_of_a_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(_labelled()) + "\n\n" + json.dumps(_labelled(labelled_by="x")) + "\n", encoding="utf-8")
    with pytest.raises(CaseError, match=r"cases.jsonl:3"):
        load_cases(path)


def test_shipped_cases_file_has_at_most_three_drafts_with_empty_gold() -> None:
    path = load_settings().resolve_path(load_settings().paths.cases)
    cases = load_cases(path)
    assert len(cases) <= 3
    for case in cases:
        assert case.draft is True
        assert case.gold_verdict is None
        assert case.gold_clause_ids == []
        assert case.acceptable_clause_ids == []
        assert case.gold_payable_inr is None
        assert case.labelled_by is None


def test_dependency_fields_default_to_empty_and_no_exception() -> None:
    case = Case.model_validate(_labelled())
    assert case.gold_dependency_ids == []
    assert case.decided_by_exception is False
    assert case.failure_hint == ""


def test_dependency_ids_must_exist_and_belong_to_the_policy() -> None:
    known = KNOWN | {"hdfc-optima-secure:wording:A.26"}
    ok = Case.model_validate(_labelled(gold_dependency_ids=["hdfc-optima-secure:wording:A.26"]))
    validate_case(ok, known)  # no raise
    missing = Case.model_validate(_labelled(gold_dependency_ids=["hdfc-optima-secure:wording:Z.1"]))
    with pytest.raises(CaseError, match="unknown clause_id"):
        validate_case(missing, known)
    foreign = Case.model_validate(_labelled(gold_dependency_ids=["bajaj-health-guard:wording:B.1"]))
    with pytest.raises(CaseError, match="another policy"):
        validate_case(foreign, known | {"bajaj-health-guard:wording:B.1"})


def test_dependency_ids_may_not_repeat_primary_gold_clauses() -> None:
    with pytest.raises(ValueError, match="must not repeat gold_clause_ids"):
        Case.model_validate(
            _labelled(
                gold_clause_ids=["hdfc-optima-secure:wording:B.1"],
                gold_dependency_ids=["hdfc-optima-secure:wording:B.1"],
            )
        )


def test_dependency_ids_may_not_contain_duplicates() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        Case.model_validate(
            _labelled(gold_dependency_ids=["hdfc-optima-secure:wording:B.2", "hdfc-optima-secure:wording:B.2"])
        )


def test_draft_case_must_keep_dependency_fields_empty() -> None:
    with pytest.raises(ValueError, match="keep every gold field empty"):
        Case.model_validate(
            _labelled(draft=True, labelled_by=None, gold_verdict=None, gold_clause_ids=[],
                      gold_dependency_ids=["hdfc-optima-secure:wording:B.2"])
        )
    with pytest.raises(ValueError, match="keep every gold field empty"):
        Case.model_validate(
            _labelled(draft=True, labelled_by=None, gold_verdict=None, gold_clause_ids=[], decided_by_exception=True)
        )
