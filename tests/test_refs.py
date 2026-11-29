"""Unit tests for S5 reference extraction, resolution and the term index (synthetic clauses, no PDFs)."""

from __future__ import annotations

from policycheck.ingest.refs import build_term_index, normalize_term, run_refs
from policycheck.ingest.segment import Clause


def _clause(
    section_no: str,
    text: str,
    *,
    policy: str = "pol-a",
    doc_type: str = "wording",
    clause_type: str = "other",
    defines_term: str | None = None,
) -> Clause:
    return Clause(
        clause_id=f"{policy}:{doc_type}:{section_no}",
        policy_id=policy,
        doc_type=doc_type,  # type: ignore[arg-type]
        section_no=section_no,
        section_path=section_no,
        heading="",
        text=text,
        page_start=1,
        page_end=1,
        clause_type=clause_type,  # type: ignore[arg-type]
        defines_term=defines_term,
    )


def _refs_of(clauses: list[Clause], clause_id: str) -> list[tuple[str, str, str | None]]:
    out, _, _, _ = run_refs(clauses)
    clause = next(c for c in out if c.clause_id == clause_id)
    return [(r.type, r.raw, r.target) for r in clause.refs_raw]


def test_external_act_reference_is_not_a_clause_ref() -> None:
    target = _clause("45", "Deductions apply.")
    source = _clause(
        "B.1",
        "Any amount is excluded as provided in Section 45 of the Insurance Act, 1938.",
    )
    refs = _refs_of([target, source], source.clause_id)
    assert not any(t == "R1" for t, _, _ in refs)
    assert all(target_id is None for _, _, target_id in refs)


def test_external_filter_also_covers_income_tax_and_irdai_followers() -> None:
    target = _clause("45", "Deductions apply.")
    for follow in ("Section 45 under Income Tax rules", "Section 45 of IRDAI guidelines", "Section 45 Act, 1961"):
        source = _clause("B.1", f"As stated in {follow}.")
        assert not any(t == "R1" for t, _, _ in _refs_of([target, source], source.clause_id)), follow


def test_bare_dotted_number_resolves_through_lettered_prefix() -> None:
    target = _clause("C.2.9", "Room rent is capped at one percent of the sum insured.")
    source = _clause("B.1", "The limit in Section 2.9 applies to this benefit.")
    refs = _refs_of([target, source], source.clause_id)
    assert ("R1", "Section 2.9", "pol-a:wording:C.2.9") in refs


def test_exact_section_number_resolves_without_prefix() -> None:
    target = _clause("C.2.9", "Room rent cap.")
    source = _clause("B.1", "See Clause C.2.9 for the cap.")
    assert ("R1", "Clause C.2.9", "pol-a:wording:C.2.9") in _refs_of([target, source], source.clause_id)


def test_exclusion_code_resolves_to_excl_clause() -> None:
    excl = _clause("Excl03", "Cosmetic surgery is not covered.", clause_type="exclusion")
    source = _clause("B.2", "Costs under Code-Excl03 are not payable.")
    assert ("R2", "Code-Excl03", "pol-a:wording:Excl03") in _refs_of([excl, source], source.clause_id)


def test_exclusion_code_mentioned_in_its_own_clause_is_not_a_reference() -> None:
    excl = _clause("Excl03", "Cosmetic surgery (Code-Excl03) is not covered.", clause_type="exclusion")
    out, _, _, stats = run_refs([excl])
    assert out[0].refs_raw == []
    assert out[0].refs_out == []
    assert stats.dropped_self >= 1


def test_defined_term_matches_case_sensitively_on_whole_words() -> None:
    definition = _clause(
        "B.1.5",
        "Pre-Existing Disease means any condition diagnosed before the policy started.",
        clause_type="definition",
        defines_term="Pre-Existing Disease",
    )
    hit = _clause("C.3", "Pre-Existing Disease is excluded for 36 months.")
    lower = _clause("C.4", "pre-existing disease is excluded for 36 months.")
    plural = _clause("C.5", "Pre-Existing Diseases are excluded for 36 months.")
    refs_hit = _refs_of([definition, hit], hit.clause_id)
    assert ("R4", "Pre-Existing Disease", "pol-a:wording:B.1.5") in refs_hit
    assert not any(t == "R4" for t, _, _ in _refs_of([definition, lower], lower.clause_id))
    assert not any(t == "R4" for t, _, _ in _refs_of([definition, plural], plural.clause_id))


def test_stop_terms_are_never_matched() -> None:
    defs = [
        _clause(f"B.{i}", f"{term} means something.", clause_type="definition", defines_term=term)
        for i, term in enumerate(["Policy", "Company", "Insured"], start=1)
    ]
    source = _clause("C.1", "The Policy and the Company cover the Insured for treatment.")
    assert not any(t == "R4" for t, _, _ in _refs_of([*defs, source], source.clause_id))


def test_term_index_uses_normalised_terms_and_wording_definitions_only() -> None:
    clauses = [
        _clause("B.1.5", "Pre-Existing Disease means x.", clause_type="definition", defines_term="Pre-Existing  Disease"),
        _clause("row1", "Cover | 1%", doc_type="cis", clause_type="cis_row", defines_term=None),
    ]
    entries = build_term_index(clauses)
    assert [(e.term_norm, e.clause_id) for e in entries] == [("pre existing disease", "pol-a:wording:B.1.5")]
    assert normalize_term("Pre-Existing   Disease") == "pre existing disease"
    assert normalize_term("Pre-Existing Disease") == normalize_term("pre-existing  disease")


def test_references_never_cross_policies_or_point_to_self() -> None:
    a_target = _clause("2.9", "Policy A cap.", policy="pol-a")
    b_target = _clause("2.9", "Policy B cap.", policy="pol-b")
    source = _clause("2.1", "Section 2.9 applies here; Section 2.1 is this clause.", policy="pol-b")
    out, _, _, stats = run_refs([a_target, b_target, source])
    src = next(c for c in out if c.clause_id == "pol-b:wording:2.1")
    assert src.refs_out == ["pol-b:wording:2.9"]
    assert all(c.policy_id == "pol-b" for c in out if c.clause_id in src.refs_out)
    assert "pol-b:wording:2.1" not in src.refs_out
    assert stats.cross_policy == 0 and stats.self_refs_out == 0


def test_refs_out_is_sorted_and_unique() -> None:
    targets = [_clause("C.2", "Cover."), _clause("C.1", "Cover.")]
    source = _clause("E.5", "Section 2, Section 2 and Section 1 apply.")
    out, _, _, _ = run_refs([*targets, source])
    src = next(c for c in out if c.clause_id == "pol-a:wording:E.5")
    assert src.refs_out == sorted(set(src.refs_out)) == ["pol-a:wording:C.1", "pol-a:wording:C.2"]


def test_bare_number_with_two_lettered_candidates_is_ambiguous_not_guessed() -> None:
    targets = [_clause("B.1", "Cover."), _clause("C.1", "Cover.")]
    source = _clause("E.5", "Section 1 applies here.")
    out, _, unresolved, _ = run_refs([*targets, source])
    src = next(c for c in out if c.clause_id == "pol-a:wording:E.5")
    assert src.refs_out == []
    assert [(u.raw, u.reason.startswith("ambiguous")) for u in unresolved] == [("Section 1", True)]


def test_group_numbered_clause_answers_to_its_printed_number() -> None:
    target = _clause("A.g2.9", "Printed as item 9 of group 2.")
    source = _clause("B.1", "The waiting period in Section 2.9 applies.")
    assert ("R1", "Section 2.9", "pol-a:wording:A.g2.9") in _refs_of([target, source], source.clause_id)


def test_statute_words_within_80_after_or_30_before_mark_the_ref_external() -> None:
    target = _clause("56", "Deductions apply.")
    before = _clause("B.1", "As required by the Regulations, Section 56 applies to this benefit.")
    after = _clause("B.2", "Section 56 is applicable as per the Code of conduct for insurers in India.")
    neither = _clause("B.3", "Section 56 applies to this benefit.")
    assert not any(t == "R1" for t, _, _ in _refs_of([target, before], before.clause_id))
    assert not any(t == "R1" for t, _, _ in _refs_of([target, after], after.clause_id))
    assert ("R1", "Section 56", "pol-a:wording:56") in _refs_of([target, neither], neither.clause_id)


def test_statute_match_is_case_insensitive_and_catches_said_act() -> None:
    target = _clause("56", "Deductions apply.")
    source = _clause("B.1", "Schedule of Section 56(1) of the said act or complies with all minimum criteria.")
    assert not any(t == "R1" for t, _, _ in _refs_of([target, source], source.clause_id))


def test_text_label_alias_and_s_prefixed_sections_resolve() -> None:
    labelled = _clause("S2.4", "B13. In-patient treatment is covered.")
    s_one = _clause("S1", "General definitions.")
    source = _clause("S9", "Section B13 applies; see Section 1 for definitions.")
    refs = _refs_of([labelled, s_one, source], source.clause_id)
    assert ("R1", "Section B13", "pol-a:wording:S2.4") in refs
    assert any(raw == "Section 1" and target == "pol-a:wording:S1" for _, raw, target in refs)


def test_table_label_alias_is_used_only_when_no_prose_clause_has_the_key() -> None:
    table_row = _clause("S2.t2r1", "Under: Benefits\nRow: B10 | Health Checkup")
    table_row.clause_type = "table_row"
    table_row.heading = "B10"
    source = _clause("S9", "Section B10 is payable on claim.")
    refs = _refs_of([table_row, source], source.clause_id)
    assert ("R1", "Section B10", "pol-a:wording:S2.t2r1") in refs
    prose = _clause("B10", "Prose clause for B10.")
    refs2 = _refs_of([table_row, prose, source], source.clause_id)
    assert ("R1", "Section B10", "pol-a:wording:B10") in refs2
