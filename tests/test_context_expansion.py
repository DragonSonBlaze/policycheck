"""E3: prompt tagging of expansions, the dependency rule in the system prompt, and the post-check that accepts
expansion clauses as citations. The LLM call is replaced; no network."""

from __future__ import annotations

from policycheck.answer import verdict as verdict_mod
from policycheck.answer.context import ClauseRow
from policycheck.answer.verdict import (
    Finding,
    Params,
    VerdictOutput,
    build_verdict_user_prompt,
    clause_block,
    run_verdict,
)
from policycheck.llm.client import CallMeta
from policycheck.llm.prompt_files import load_prompt


def _row(cid: str, text: str = "Clause text.", **extra: object) -> ClauseRow:
    return ClauseRow(clause_id=cid, heading="H", text=text, page_start=1, page_end=1, clause_type="other", **extra)  # type: ignore[arg-type]


def test_expansion_block_carries_via_and_evidence_only_in_dependency_mode() -> None:
    row = _row("B23", via="OVERRIDES hdfc:C.g3.3", evidence='shall not apply "to" this Cover', has_inline_exception=True)
    tagged = clause_block(row, dependency_tags=True)
    assert tagged.startswith('<clause id="B23" via="OVERRIDES hdfc:C.g3.3" evidence="shall not apply &quot;to&quot; this Cover" inline_exception="true">')
    plain = clause_block(row, dependency_tags=False)
    assert plain == '<clause id="B23">\nClause text.\n</clause>'


def test_primary_block_without_expansion_has_no_via_but_can_flag_inline_exception() -> None:
    assert clause_block(_row("P", has_inline_exception=True), dependency_tags=True) == (
        '<clause id="P" inline_exception="true">\nClause text.\n</clause>'
    )


def test_user_prompt_lists_primary_clauses_before_expansions() -> None:
    primary = _row("P1")
    expansion = _row("E1", via="REFERS_TO P1", evidence="see P1")
    prompt = build_verdict_user_prompt("claim", None, [primary, expansion], dependency_tags=True)
    assert prompt.index('id="P1"') < prompt.index('id="E1"')
    assert 'via="REFERS_TO P1"' in prompt


def test_verdict_prompt_carries_the_dependency_rule() -> None:
    assert "via attribute" in load_prompt("verdict")
    assert "OVERRIDES or EXCEPTION_OF" in load_prompt("verdict")


def test_post_check_keeps_findings_that_cite_expansion_clauses(monkeypatch) -> None:  # noqa: ANN001
    output = VerdictOutput(
        verdict="not_covered",
        summary="excluded",
        findings=[
            Finding(facet_type="exclusion", clause_id="P1", effect="excludes", quote="q", explanation="e"),
            Finding(facet_type="exclusion", clause_id="E1", effect="covers", quote="q", explanation="e"),
            Finding(facet_type="exclusion", clause_id="NOT_IN_CONTEXT", effect="covers", quote="q", explanation="e"),
        ],
        params=Params(
            room_rent_cap_pct_of_si=None,
            room_rent_cap_inr_per_day=None,
            copay_pct=None,
            applicable_waiting_months=None,
            sublimit_inr=None,
            notes=[],
        ),
        missing_facts=[],
    )
    seen: dict[str, str] = {}

    def fake_call(role: str, system: str, user: str, schema: type, max_tokens: int = 0):  # noqa: ANN001
        seen["system"] = system
        seen["user"] = user
        return output, CallMeta(model="claude-opus-5-5")

    monkeypatch.setattr(verdict_mod, "call_structured", fake_call)
    run = run_verdict("claim", None, [_row("P1"), _row("E1", via="OVERRIDES P1")], dependency_tags=True)
    assert [f.clause_id for f in run.output.findings] == ["P1", "E1"]
    assert [f.clause_id for f in run.dropped_findings] == ["NOT_IN_CONTEXT"]
    assert run.context_clause_ids == ["P1", "E1"]
    assert "via attribute" in seen["system"]
    assert 'via="OVERRIDES P1"' in seen["user"]
