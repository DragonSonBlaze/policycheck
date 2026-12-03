"""S10: evaluation case schema and validator.

A case is one claim scenario with its gold labels. Gold fields are written by Manav (labelled_by "manav");
draft cases are format examples only and keep every gold field empty.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, get_args

import psycopg
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

GoldVerdict = Literal["covered", "not_covered", "partly_covered", "insufficient_information"]
Category = Literal[
    "initial_waiting",
    "specific_waiting",
    "pre_existing",
    "room_rent",
    "copay",
    "sublimit",
    "exclusion",
    "definition",
    "multi_facet",
    "unanswerable",
]
CATEGORIES: tuple[str, ...] = get_args(Category)
LABELLER = "manav"
SOURCE_RE = re.compile(r"^(manual|ombudsman:.+)$")


class CaseError(ValueError):
    """A case line failed validation. The message names the case and the rule it broke."""


class Case(BaseModel):
    """One evaluation case (one JSON line of data/cases/cases.jsonl)."""

    case_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    split: Literal["dev", "test"]
    category: Category
    scenario: str = Field(min_length=1)
    gold_verdict: GoldVerdict | None = None
    gold_clause_ids: list[str] = Field(default_factory=list)
    acceptable_clause_ids: list[str] = Field(default_factory=list)
    gold_dependency_ids: list[str] = Field(default_factory=list)
    decided_by_exception: bool = False
    failure_hint: str = ""
    gold_payable_inr: int | None = None
    needs_xref: bool = False
    source: str = "manual"
    notes: str = ""
    labelled_by: str | None = None
    draft: bool = False

    @field_validator("source")
    @classmethod
    def _source_format(cls, value: str) -> str:
        if not SOURCE_RE.match(value):
            raise ValueError('source must be "manual" or "ombudsman:<award ref>"')
        return value

    @model_validator(mode="after")
    def _dependencies_are_not_primary(self) -> Case:
        overlap = sorted(set(self.gold_dependency_ids) & set(self.gold_clause_ids))
        if overlap:
            raise ValueError(f"gold_dependency_ids must not repeat gold_clause_ids: {overlap}")
        if len(set(self.gold_dependency_ids)) != len(self.gold_dependency_ids):
            raise ValueError("gold_dependency_ids must not contain duplicates")
        return self

    @model_validator(mode="after")
    def _draft_or_labelled(self) -> Case:
        if self.draft:
            gold_filled = bool(
                self.gold_verdict
                or self.gold_clause_ids
                or self.acceptable_clause_ids
                or self.gold_dependency_ids
                or self.decided_by_exception
                or self.gold_payable_inr is not None
            )
            if gold_filled:
                raise ValueError("draft cases must keep every gold field empty")
            return self
        if self.labelled_by != LABELLER:
            raise ValueError(f'non-draft case must be labelled_by "{LABELLER}", got {self.labelled_by!r}')
        if self.gold_verdict is None:
            raise ValueError("non-draft case needs gold_verdict")
        return self

    def clause_ids(self) -> list[str]:
        """Every clause id the case names (gold, acceptable and dependencies), in order, without repeats."""
        return list(dict.fromkeys([*self.gold_clause_ids, *self.acceptable_clause_ids, *self.gold_dependency_ids]))


def load_cases(path: Path) -> list[Case]:
    """Parse a JSONL file into Case objects. Blank lines are skipped; a bad line raises CaseError."""
    cases: list[Case] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(Case.model_validate_json(line))
        except ValidationError as exc:
            raise CaseError(f"{path}:{number}: {exc.errors()[0]['msg']}") from exc
    return cases


def known_clause_ids(conn: psycopg.Connection, policy_id: str | None = None) -> set[str]:
    """Clause ids in the DB table (all policies, or one policy)."""
    if policy_id is None:
        rows = conn.execute("select clause_id from clause").fetchall()
    else:
        rows = conn.execute("select clause_id from clause where policy_id = %s", (policy_id,)).fetchall()
    return {str(r[0]) for r in rows}


def validate_case(case: Case, known_ids: set[str]) -> None:
    """Raise CaseError when a case names a clause that is not in the clause table (or of another policy)."""
    for clause_id in case.clause_ids():
        if clause_id not in known_ids:
            raise CaseError(f"{case.case_id}: unknown clause_id {clause_id!r}")
        if not clause_id.startswith(f"{case.policy_id}:"):
            raise CaseError(f"{case.case_id}: clause_id {clause_id!r} belongs to another policy")


def validate_cases(cases: Iterable[Case], known_ids: set[str]) -> list[Case]:
    """Validate every case against the clause table. Returns the list; raises on the first failure."""
    checked = list(cases)
    seen: set[str] = set()
    for case in checked:
        if case.case_id in seen:
            raise CaseError(f"duplicate case_id {case.case_id!r}")
        seen.add(case.case_id)
        validate_case(case, known_ids)
    return checked
