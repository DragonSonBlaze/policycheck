"""P2 structured reasoning: the field comes first in the schema, the ablation schema has none, the prompt split and
the 60-word cap on each note."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from policycheck.answer.verdict import (
    REASONING_STEPS,
    ReasoningStep,
    VerdictOutput,
    VerdictOutputNoReasoning,
    verdict_prompt,
)


def test_reasoning_is_the_first_field_of_the_schema() -> None:
    fields = list(VerdictOutput.model_json_schema()["properties"])
    assert fields[0] == "reasoning"
    assert fields[1:] == ["verdict", "summary", "findings", "params", "missing_facts"]


def test_the_ablation_schema_has_no_reasoning_field() -> None:
    assert "reasoning" not in VerdictOutputNoReasoning.model_json_schema()["properties"]


def test_the_step_names_are_closed_and_in_the_documented_order() -> None:
    assert REASONING_STEPS == ("facts_check", "rule_per_facet", "exceptions_check", "limits_and_amounts", "conclusion")
    with pytest.raises(ValidationError):
        ReasoningStep(step="guess", clause_ids=[], note="x")


def test_a_note_longer_than_60_words_is_cut_to_60() -> None:
    note = " ".join(f"w{i}" for i in range(75))
    step = ReasoningStep(step="conclusion", clause_ids=["C1"], note=note)
    assert len(step.note.split()) == 60
    assert step.note.split()[0] == "w0"


def test_the_prompt_lists_the_five_steps_in_order_and_the_ablation_prompt_drops_them() -> None:
    with_steps = verdict_prompt(True)
    positions = [with_steps.index(name) for name in REASONING_STEPS]
    assert positions == sorted(positions)
    assert "OVERRIDES or EXCEPTION_OF" in with_steps
    without = verdict_prompt(False)
    assert "## Reasoning steps" not in without
    assert "exceptions_check" not in without
    assert "via attribute" in without  # the rest of the prompt stays
