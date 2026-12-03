"""P2: confidence High / Medium / Low from transparent signals. Points rule (the one the code implements):

  max_rerank  (best primary reranker score; None without a reranker score gives 0):
      >= 0.60 -> +2     >= 0.30 -> +1     otherwise 0
  margin      (top-1 minus top-2 primary reranker score; None gives 0):
      >= 0.20 -> +1     otherwise 0
  facet_share (share of facet types with at least one supporting finding; None gives 0):
      == 1.0 -> +2      >= 0.50 -> +1     otherwise 0
  quote_rate  (verified findings / checked findings; None when there are no findings gives 0):
      == 1.0 -> +2      >= 0.80 -> +1     otherwise 0
  uncited_override: an OVERRIDES or EXCEPTION_OF expansion is in the context and no supporting finding cites it: -2

  Abstained (gate1, gate2 or gate3 fired): Low, whatever the points.
  High   needs points >= 6 AND max_rerank >= 0.60. With max_rerank >= 0.60 (2 points) the six points need every facet
         supported (2) and every quote verified (2), with the margin (1) or without it and at least 6 in total.
         Without a reranker score the maximum is 5, so High is not reachable in setups a and b.
  Medium needs points >= 3.
  Low    otherwise.

reason is the most limiting signal in a fixed priority order, so a reader sees why the level is not higher.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Level = Literal["High", "Medium", "Low"]
HIGH_POINTS = 6
MEDIUM_POINTS = 3


class ConfidenceSignals(BaseModel):
    """The inputs of the points rule (see the module docstring)."""

    max_rerank: float | None = None
    margin: float | None = None
    facet_share: float | None = None
    quote_rate: float | None = None
    uncited_override: bool = False
    abstained: bool = False


class Confidence(BaseModel):
    """The level, its points, the main reason and every limiting reason in priority order."""

    level: Level
    points: int
    reason: str
    reasons: list[str] = Field(default_factory=list)


def _points(s: ConfidenceSignals) -> tuple[int, list[str]]:
    points = 0
    reasons: list[str] = []
    if s.uncited_override:
        points -= 2
        reasons.append("an OVERRIDES/EXCEPTION_OF clause in context is not cited")
    if s.abstained:
        reasons.append("the system abstained")
    if s.quote_rate is None:
        reasons.append("no findings to verify")
    elif s.quote_rate == 1.0:
        points += 2
    else:
        points += 1 if s.quote_rate >= 0.8 else 0
        reasons.append(f"{s.quote_rate:.0%} of quotes verified")
    if s.facet_share is None:
        reasons.append("no facets (setup a0)")
    elif s.facet_share == 1.0:
        points += 2
    else:
        points += 1 if s.facet_share >= 0.5 else 0
        reasons.append(f"{s.facet_share:.0%} of facets have a supporting finding")
    if s.max_rerank is None:
        reasons.append("no reranker score (setup a or b)")
    elif s.max_rerank >= 0.6:
        points += 2
    else:
        points += 1 if s.max_rerank >= 0.3 else 0
        reasons.append(f"best reranker score {s.max_rerank:.2f} is below 0.60")
    if s.margin is not None and s.margin >= 0.2:
        points += 1
    else:
        reasons.append("top-1 and top-2 reranker scores are close" if s.margin is not None else "no reranker margin")
    return points, reasons


def confidence(signals: ConfidenceSignals) -> Confidence:
    """Level and reason for one answer (rules in the module docstring)."""
    points, reasons = _points(signals)
    if signals.abstained:
        level: Level = "Low"
    elif points >= HIGH_POINTS and signals.max_rerank is not None and signals.max_rerank >= 0.6:
        level = "High"
    elif points >= MEDIUM_POINTS:
        level = "Medium"
    else:
        level = "Low"
    reason = reasons[0] if reasons else "every signal is at its strongest"
    return Confidence(level=level, points=points, reason=reason, reasons=reasons)
