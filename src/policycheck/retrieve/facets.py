"""S8: LLM-1 turns a claim scenario into structured facts and policy-wording search queries (role "facets")."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from policycheck.llm.client import CallMeta, call_structured
from policycheck.llm.prompt_files import load_prompt

FacetType = Literal[
    "initial_waiting",
    "specific_waiting",
    "pre_existing",
    "room_rent",
    "copay",
    "sublimit",
    "exclusion",
    "definition",
    "day_care",
    "pre_post_hospitalisation",
    "other",
]

FACETS_MAX_TOKENS = 2000


class Facts(BaseModel):
    """Facts the user stated about the claim. Unstated facts are null (or an empty list)."""

    age: int | None
    sex: str | None
    procedure_or_diagnosis: str | None
    planned: bool | None
    months_since_policy_start: int | None
    pre_existing_conditions: list[str]
    ped_declared: bool | None
    room_type: str | None
    room_rent_per_day_inr: int | None
    sum_insured_inr: int | None
    hospital_city: str | None
    network_hospital: bool | None
    total_bill_inr: int | None
    other_facts: list[str]


class Facet(BaseModel):
    """One topic of the policy that could decide the claim, with a query written in policy-wording vocabulary."""

    facet_type: FacetType
    query: str


class FacetOutput(BaseModel):
    """LLM-1 output. The pipeline keeps at most config.retrieval.max_facets facets."""

    facts: Facts
    facets: list[Facet]


def extract_facets(scenario: str) -> tuple[FacetOutput, CallMeta]:
    """One structured call (role "facets") returning facts and facets for the scenario."""
    return call_structured(
        "facets",
        load_prompt("facets"),
        scenario,
        FacetOutput,
        max_tokens=FACETS_MAX_TOKENS,
    )
