"""P2: abstention gates, each recorded in the trace.

gate1_retrieval: the best primary clause's reranker score is below answer.tau. The verdict call is skipped and the
  verdict is insufficient_information (saves the LLM call). Evaluated only when reranker scores exist (setup c, or d on
  base c); otherwise it is recorded as not evaluated.
gate2_model: the verdict model itself returned insufficient_information.
gate3_citations: after quote verification no supporting finding remains (every quote failed, or there are no findings),
  so the verdict becomes insufficient_information. Evaluated only when the model answered.
gate4_sufficiency (S1): the sufficiency check found clause gaps (typed; see answer/sufficiency.py). In gate mode it
  fires before the verdict call; in signal mode it is recorded and never changes the verdict. Fact gaps never fire it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pydantic import BaseModel

GATE1 = "gate1_retrieval"
GATE2 = "gate2_model"
GATE3 = "gate3_citations"
GATE4 = "gate4_sufficiency"
ABSTAIN = "insufficient_information"


class GateResult(BaseModel):
    """One gate: whether it was evaluated, whether it fired, and the reason in words."""

    name: str
    evaluated: bool
    fired: bool
    reason: str


def retrieval_gate(primary_scores: Mapping[str, float] | None, tau: float) -> GateResult:
    """gate1: fires when every primary clause's reranker score is below tau (the best one is the test)."""
    if not primary_scores:
        return GateResult(
            name=GATE1, evaluated=False, fired=False,
            reason="no reranker score for the primary clauses (setup a, b or d on base a/b)",
        )
    best_id, best = max(primary_scores.items(), key=lambda item: item[1])
    fired = best < tau
    relation = "<" if fired else ">="
    return GateResult(
        name=GATE1,
        evaluated=True,
        fired=fired,
        reason=f"best primary reranker score {best:.3f} ({best_id}) {relation} tau {tau:.2f}",
    )


def model_gate(verdict: str) -> GateResult:
    """gate2: the model answered insufficient_information (evaluated whenever the verdict call ran)."""
    fired = verdict == ABSTAIN
    return GateResult(
        name=GATE2, evaluated=True, fired=fired,
        reason="model returned insufficient_information" if fired else "model gave a verdict",
    )


def citation_gate(model_verdict: str, supporting_count: int, findings_count: int) -> GateResult:
    """gate3: after quote verification no supporting finding is left, so the answer is not supported."""
    if model_verdict == ABSTAIN:
        return GateResult(name=GATE3, evaluated=False, fired=False, reason="not evaluated: the model abstained")
    fired = supporting_count == 0
    if fired:
        reason = f"no supporting finding after quote verification ({findings_count} proposed)"
    else:
        reason = f"{supporting_count} supporting finding(s) after quote verification"
    return GateResult(name=GATE3, evaluated=True, fired=fired, reason=reason)


def sufficiency_gate(mode: str, gap_descriptions: Sequence[str]) -> GateResult:
    """gate4: fired only in gate mode and only when clause gaps remain. The reason names each gap in the form
    "Insufficient: missing <type>: <what>" (the descriptions are built by the caller)."""
    evaluated = mode != "off"
    if not gap_descriptions:
        reason = "sufficient: no clause gap"
        return GateResult(name=GATE4, evaluated=evaluated, fired=False, reason=reason)
    reason = "Insufficient: " + "; ".join(gap_descriptions)
    if mode == "gate":
        return GateResult(name=GATE4, evaluated=True, fired=True, reason=reason)
    return GateResult(name=GATE4, evaluated=evaluated, fired=False, reason=f"signal only, verdict unchanged: {reason}")
