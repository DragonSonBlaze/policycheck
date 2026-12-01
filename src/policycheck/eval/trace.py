"""S10: one trace record per evaluated case (one line of results/<run_id>/traces.jsonl).

Metrics read only these records, so a run can be re-scored or compared without calling anything again.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from policycheck.answer.verdict import Finding
from policycheck.llm.client import CallMeta
from policycheck.retrieve.expand import Expansion

Status = Literal["ok", "dry_run", "error"]


class RankEntry(BaseModel):
    """Where one gold clause landed. Ranks are 1-based; None means absent from that list.

    per_facet is the DENSE rank in each facet's list. sparse_per_facet (BM25 rank) and fused_per_facet (rank in the
    RRF-fused list that feeds the merge) are filled for setup b and for setup d on base b; they are empty otherwise.
    """

    clause_id: str
    per_facet: dict[str, int | None]
    merged_rank: int | None
    in_final_context: bool
    sparse_per_facet: dict[str, int | None] = Field(default_factory=dict)
    fused_per_facet: dict[str, int | None] = Field(default_factory=dict)


class LlmCall(BaseModel):
    """One LLM call made for a case: the role and CallMeta fields (cache hits report zero tokens)."""

    role: str
    meta: CallMeta


class GoldLabel(BaseModel):
    """The labels copied from the case, so a trace is readable without the cases file."""

    gold_verdict: str | None
    gold_clause_ids: list[str]
    acceptable_clause_ids: list[str]
    gold_payable_inr: int | None
    gold_dependency_ids: list[str] = Field(default_factory=list)
    decided_by_exception: bool = False


class CaseTrace(BaseModel):
    """Everything one case produced in one run."""

    run_id: str
    setup: str
    split: str
    case_id: str
    policy_id: str
    category: str
    scenario: str
    gold: GoldLabel
    status: Status
    error: str | None = None
    facts: dict | None = None
    facets: list[dict] | None = None
    per_facet: dict[str, list[str]] = Field(default_factory=dict)
    merged_clause_ids: list[str] = Field(default_factory=list)
    context_clause_ids: list[str] = Field(default_factory=list)
    rank_log: list[RankEntry] = Field(default_factory=list)
    system_verdict: str | None = None
    system_summary: str | None = None
    findings: list[Finding] = Field(default_factory=list)
    dropped_findings: list[Finding] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    llm_calls: list[LlmCall] = Field(default_factory=list)
    # E3 (setup d): expansions added to the context, their token count, and the clause_type of each gold dependency.
    expansions: list[Expansion] = Field(default_factory=list)
    expansion_tokens: int = 0
    dependency_clause_types: dict[str, str] = Field(default_factory=dict)

    def cited_clause_ids(self) -> list[str]:
        """Clause ids the answer cites (kept findings only), unique, in finding order."""
        return list(dict.fromkeys(f.clause_id for f in self.findings))
