"""S10: one trace record per evaluated case (one line of results/<run_id>/traces.jsonl).

Metrics read only these records, so a run can be re-scored or compared without calling anything again.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from policycheck.answer.abstain import GateResult
from policycheck.answer.confidence import Confidence
from policycheck.answer.costmath import CostResult
from policycheck.answer.verdict import Finding, ReasoningStep
from policycheck.answer.sufficiency import SufficiencyTrace
from policycheck.answer.verify import CheckedFinding
from policycheck.llm.client import CallMeta
from policycheck.llm.provenance import Provenance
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
    # Setup c (and d on base c): the rank in each facet's list after reranking, by reranker score.
    reranked_per_facet: dict[str, int | None] = Field(default_factory=dict)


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
    # P1: the RRF-fused candidate pool (union over facets, before reranking) and the reranker cache counts of the run.
    fused_pool_clause_ids: list[str] = Field(default_factory=list)
    rerank_scores: dict[str, float] = Field(default_factory=dict)
    rerank_cache_hits: int = 0
    rerank_cache_misses: int = 0
    # P2: the model's answer before the gates (model_verdict; system_verdict is the final one), the reasoning steps,
    # every quote with its band (checked_findings; findings holds the supporting ones), gate results, the cost math,
    # the confidence and what produced the run (prompt versions, model ids, config hash).
    model_verdict: str | None = None
    reasoning: list[ReasoningStep] = Field(default_factory=list)
    reasoning_enabled: bool | None = None
    checked_findings: list[CheckedFinding] = Field(default_factory=list)
    gates: list[GateResult] = Field(default_factory=list)
    cost: CostResult | None = None
    confidence: Confidence | None = None
    provenance: Provenance | None = None
    # P3 Phase-0 gap: the primary clauses (the top final_k of the merged list, or the baseline's own primary set), the
    # one-hop graph neighbours of those primaries, and the clause_type of every gold clause and gold dependency.
    # gap_ready is False on traces written before P3 (their gap is not computed).
    gap_ready: bool = False
    primary_clause_ids: list[str] = Field(default_factory=list)
    gap_neighbour_ids: list[str] = Field(default_factory=list)
    clause_types: dict[str, str] = Field(default_factory=dict)
    # P3 baselines. tm: the final_k chosen and the token target it had to reach (the setup d context's bge tokens).
    # lc: the context size in tokens. agent: every tool call (name, input, result size) and the clauses it fetched.
    context_tokens: int | None = None
    tm_k: int | None = None
    tm_target_tokens: int | None = None
    agent_tool_calls: list[dict] = Field(default_factory=list)
    agent_fetched_clause_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # S1-S3: the sufficiency check (pre-checks, rater round 0 and round 1, repairs, gate 4). None when it did not run.
    sufficiency: SufficiencyTrace | None = None

    def cited_clause_ids(self) -> list[str]:
        """Clause ids the answer cites (supporting findings only: verified or partial quotes), unique, in order."""
        return list(dict.fromkeys(f.clause_id for f in self.findings))

    def verified_clause_ids(self) -> list[str]:
        """Clause ids of findings whose quote verified (score >= 90). Traces written before P2 have no checked list,
        so their supporting findings stand in for it."""
        if not self.checked_findings:
            return self.cited_clause_ids()
        return list(dict.fromkeys(c.finding.clause_id for c in self.checked_findings if c.status == "verified"))

    def quote_counts(self) -> tuple[int, int]:
        """(verified quotes, checked quotes) for the trace. (0, 0) when nothing was checked."""
        checked = self.checked_findings
        return sum(1 for c in checked if c.status == "verified"), len(checked)
