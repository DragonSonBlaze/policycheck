"""P2: deterministic cost math in Python. The model never does arithmetic (verdict.md); it only copies the limits.

Inputs: Facts (bill, sum insured, room rent per day, months since policy start), Params (limits as written) and the
clause texts (used only to check the wording: "proportionate", and that each limit's number appears in the text).

Rules, applied in this order. Each step is recorded with its formula. Rounding: every value is rounded to the nearest
rupee (half up) before the next step uses it.
1. Waiting period (params.applicable_waiting_months set): if facts.months_since_policy_start < that, payable = 0 with
   reason "within waiting period" and the other steps are not run. If the months are unknown, the result is missing.
2. Room-rent cap: allowed_per_day = min(cap_inr_per_day, cap_pct_of_si * sum_insured / 100), using whichever of the
   two is given. If room_rent_per_day > allowed_per_day:
     - with proportionate wording (a note or clause text says "proportionate"): ratio = allowed / actual, applied to
       the whole bill (pharmacy, consumables and implants are not separated, so this is an assumption, recorded).
       deduction = bill - round(bill * ratio).
     - without it, the excess treatment is not stated, so payable is missing (never guessed).
3. Co-pay: payable = payable * (1 - copay_pct / 100).
4. Sub-limit: payable = min(payable, sublimit_inr).
A limit that is null in params is not applicable (not missing). Missing inputs (no bill, no months for a waiting
period, a cap with no room rent per day, an unstated excess treatment) make payable None and are listed in `missing`.

Worked example (knee demo): sum insured 500,000; cap 1% of SI = 5,000 per day; room rent 7,000 per day; bill 200,000;
proportionate. ratio = 5000 / 7000 = 0.714286; payable = round(200000 * 0.714286) = 142,857; with a 20% co-pay,
round(142857 * 0.8) = 114,286.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from policycheck.answer.verdict import Params
from policycheck.retrieve.facets import Facts

PROPORTIONATE = "proportionate"
WAITING_REASON = "within waiting period"


class CostStep(BaseModel):
    """One calculation: its name, the formula with the numbers in it, and the resulting value."""

    name: str
    formula: str
    value: float | int | None


class CostResult(BaseModel):
    """payable_inr is None when any needed input is missing (see missing). deduction_inr is the room-rent deduction."""

    payable_inr: int | None
    deduction_inr: int | None = None
    steps: list[CostStep] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    reason: str | None = None


def round_rupee(value: float) -> int:
    """Nearest rupee, halves rounded up (179.5 -> 180). Kept explicit so the rule is the one in the docstring."""
    return int(value + 0.5) if value >= 0 else -int(-value + 0.5)


def allowed_room_rent_per_day(params: Params, sum_insured: int | None) -> tuple[float | None, str | None]:
    """min(cap_inr_per_day, cap_pct_of_si * SI / 100) over the caps that are given, and the formula text.
    (None, reason) when no cap is given or the percentage needs a sum insured that is not known."""
    candidates: list[float] = []
    parts: list[str] = []
    if params.room_rent_cap_inr_per_day is not None:
        candidates.append(float(params.room_rent_cap_inr_per_day))
        parts.append(f"{params.room_rent_cap_inr_per_day}")
    if params.room_rent_cap_pct_of_si is not None:
        if sum_insured is None:
            return None, "sum_insured_inr"
        pct_value = params.room_rent_cap_pct_of_si * sum_insured / 100
        candidates.append(pct_value)
        parts.append(f"{params.room_rent_cap_pct_of_si}% of {sum_insured}")
    if not candidates:
        return None, None
    return min(candidates), "min(" + ", ".join(parts) + ")"


def is_proportionate(params: Params, clause_texts: Sequence[str]) -> bool:
    """True when a note or a clause text says "proportionate" (case-insensitive)."""
    haystack = [*params.notes, *clause_texts]
    return any(PROPORTIONATE in text.lower() for text in haystack)


def _number_in_text(value: float, texts: Sequence[str]) -> bool:
    """Whether the number appears in a text as a whole number. Commas and spaces are ignored first, so 5,00,000 and
    500000 match. A loose check: a small number such as 1 can match an unrelated 1 in the text."""
    shown = f"{value:g}"
    digits = [re.sub(r"[,\s]", "", t) for t in texts]
    return any(re.search(rf"(?<![0-9.]){re.escape(shown)}(?![0-9])", d) for d in digits)


def sanity_assumptions(params: Params, clause_texts: Sequence[str]) -> list[str]:
    """Each numeric limit should appear in the clause text (or the notes). Those that do not are recorded."""
    checks = {
        "room_rent_cap_pct_of_si": params.room_rent_cap_pct_of_si,
        "room_rent_cap_inr_per_day": params.room_rent_cap_inr_per_day,
        "copay_pct": params.copay_pct,
        "applicable_waiting_months": params.applicable_waiting_months,
        "sublimit_inr": params.sublimit_inr,
    }
    texts = [*clause_texts, *params.notes]
    out: list[str] = []
    for name, value in checks.items():
        if value is not None and not _number_in_text(float(value), texts):
            out.append(f"{name}={value} is not found verbatim in the clause text (check the wording)")
    return out


def compute_cost(facts: Facts, params: Params, clause_texts: Sequence[str] = ()) -> CostResult:
    """The payable amount with every step, or None with the missing inputs listed. Pure and deterministic."""
    steps: list[CostStep] = []
    assumptions = sanity_assumptions(params, clause_texts)
    missing: list[str] = []

    if params.applicable_waiting_months is not None:
        months = facts.months_since_policy_start
        if months is None:
            return CostResult(payable_inr=None, steps=steps, assumptions=assumptions, missing=["months_since_policy_start"])
        steps.append(CostStep(
            name="waiting period",
            formula=f"months_since_policy_start {months} vs applicable {params.applicable_waiting_months}",
            value=months,
        ))
        if months < params.applicable_waiting_months:
            steps.append(CostStep(name="payable", formula="within waiting period, so 0", value=0))
            return CostResult(payable_inr=0, steps=steps, assumptions=assumptions, reason=WAITING_REASON)

    bill = facts.total_bill_inr
    if bill is None:
        return CostResult(payable_inr=None, steps=steps, assumptions=assumptions, missing=["total_bill_inr"])
    payable: float = float(bill)
    deduction = 0

    allowed, allowed_source = allowed_room_rent_per_day(params, facts.sum_insured_inr)
    if allowed_source == "sum_insured_inr":
        missing.append("sum_insured_inr (needed for the room-rent cap percentage)")
    elif allowed is not None:
        allowed_round = round_rupee(allowed)
        steps.append(CostStep(name="room-rent allowance", formula=f"{allowed_source} = {allowed_round} per day", value=allowed_round))
        actual = facts.room_rent_per_day_inr
        if actual is None:
            missing.append("room_rent_per_day_inr")
        elif actual > allowed:
            if is_proportionate(params, clause_texts):
                ratio = allowed / actual
                after = round_rupee(payable * ratio)
                steps.append(CostStep(
                    name="proportionate deduction",
                    formula=f"ratio = {allowed_round} / {actual} = {ratio:.6f}; {round_rupee(payable)} * ratio",
                    value=after,
                ))
                deduction = round_rupee(payable) - after
                payable = float(after)
                assumptions.append(
                    "proportionate ratio applied to the whole bill (pharmacy, consumables and implants not separated)"
                )
            else:
                missing.append("excess room-rent treatment (no proportionate wording found)")
        else:
            steps.append(CostStep(name="room rent within allowance", formula=f"{actual} <= {allowed_round}", value=0))

    if params.copay_pct is not None:
        payable = float(round_rupee(payable * (1 - params.copay_pct / 100)))
        steps.append(CostStep(
            name="co-pay",
            formula=f"payable * (1 - {params.copay_pct} / 100)",
            value=int(payable),
        ))

    if params.sublimit_inr is not None:
        capped = min(payable, float(params.sublimit_inr))
        steps.append(CostStep(name="sub-limit", formula=f"min(payable, {params.sublimit_inr})", value=int(capped)))
        payable = capped

    if missing:
        return CostResult(payable_inr=None, deduction_inr=None, steps=steps, assumptions=assumptions, missing=missing)
    final = round_rupee(payable)
    steps.append(CostStep(name="payable", formula="rounded to the nearest rupee", value=final))
    return CostResult(payable_inr=final, deduction_inr=deduction, steps=steps, assumptions=assumptions)
