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


def test_hyphenated_section_reads_as_dotted_key_and_stops_before_parenthesis() -> None:
    from policycheck.ingest.refs import R1_RE, normalize_key

    assert normalize_key("B-1.1") == "B.1.1"
    assert normalize_key("E-1") == "E.1"
    assert normalize_key("B1") == "B.1"
    m = R1_RE.search("Hospitalization covered under Section B-1.1(Hospitalization Expenses) applies.")
    assert m is not None and m.group(1) == "B-1.1"
    m2 = R1_RE.search("as set out in Section E-1. The rest")
    assert m2 is not None and m2.group(1) == "E-1"


def test_hyphenated_section_reference_resolves_to_the_dotted_clause() -> None:
    target = _clause("B.1.1", "Hospitalization expenses are covered up to the limit.").model_copy(
        update={"heading": "Hospitalization Expenses"}
    )
    source = _clause("B.2", "Cover is subject to the limit in Section B-1.1(Hospitalization Expenses).")
    out, _, _, _ = run_refs([target, source])
    resolved = next(c for c in out if c.clause_id == "pol-a:wording:B.2")
    assert resolved.refs_out == ["pol-a:wording:B.1.1"]


# Part 0 (E3): name anchor and exact-first. Fixtures mirror the two HDFC Optima Secure mis-resolutions.


def _headed(section_no: str, heading: str, text: str, *, clause_type: str = "other") -> Clause:
    return _clause(section_no, text, policy="hdfc-like", clause_type=clause_type).model_copy(update={"heading": heading})


def _resolved_target(clauses: list[Clause], source_id: str, ref_type: str = "R1") -> list[str | None]:
    out, _, _, _ = run_refs(clauses)
    src = next(c for c in out if c.clause_id == source_id)
    return [r.target for r in src.refs_raw if r.type == ref_type]


def test_name_anchor_beats_group_alias_for_parenthesised_name() -> None:
    """(a) 'Section B-1 (Base Coverage)' must reach B.1 'Base Coverage', not B.g2.1 'Travel Expenses' (longer text,
    alias key B.1)."""
    base = _headed("B.1", "Base Coverage", "1. Base Coverage The Covers listed below are in-built.")
    travel = _headed(
        "B.g2.1",
        "Travel Expenses",
        "1. Travel Expenses a. We will indemnify actual expenses incurred on air tickets for the Insured Person and "
        "any one accompanying person to attend to the Insured Person's medical treatment overseas in full.",
    )
    source = _headed(
        "B.2.3",
        "Protect Benefit",
        "2.3 Protect Benefit The Company shall indemnify the Insured Person for the Non-Medical Expenses incurred "
        "in relation to a claim admissible under Section B-1 (Base Coverage) during the Policy Year.",
        clause_type="benefit",
    )
    assert _resolved_target([base, travel, source], source.clause_id) == ["hdfc-like:wording:B.1"]


def test_name_anchor_finds_exclusion_by_heading_not_by_section_number() -> None:
    """(b) 'Section C.2 - Specific Exclusions' must reach C.g3.3 'Specific Exclusions', not C.2 'Standard Exclusions'."""
    standard = _headed("C.2", "Standard Exclusions", "2. Standard Exclusions a. Any loss caused by war.", clause_type="exclusion")
    specific = _headed(
        "C.g3.3",
        "Specific Exclusions",
        "3. Specific Exclusions: In addition to the foregoing general exclusions, the Company shall not be liable.",
        clause_type="exclusion",
    )
    source = _headed(
        "B.2.3",
        "Protect Benefit",
        "2.3 Protect Benefit Exclusion (k) of Section C.2 - Specific Exclusions shall not apply to this Cover.",
        clause_type="benefit",
    )
    assert _resolved_target([standard, specific, source], source.clause_id) == ["hdfc-like:wording:C.g3.3"]


def test_name_search_covers_all_clauses_when_no_key_candidate_matches() -> None:
    """Step 1 second half: 'Section 9 (Specific Exclusions)' has no clause 9, so the heading search finds C.g3.3."""
    specific = _headed("C.g3.3", "Specific Exclusions", "3. Specific Exclusions: the Company shall not be liable.", clause_type="exclusion")
    source = _headed("B.1", "Base", "1. Base. Cover is limited as stated in Section 9 (Specific Exclusions) below.")
    assert _resolved_target([specific, source], source.clause_id) == ["hdfc-like:wording:C.g3.3"]


def test_exact_printed_number_beats_group_alias_without_a_name() -> None:
    """Step 2: with no name, 'Section B.1' reaches the clause printed B.1, not the longer B.g2.1 that aliases to B.1."""
    base = _headed("B.1", "Base Coverage", "1. Base Coverage short.")
    travel = _headed("B.g2.1", "Travel Expenses", "1. Travel Expenses " + "long text " * 20)
    source = _headed("B.2.3", "Protect Benefit", "2.3 Protect Benefit applies under Section B.1 during the year.")
    assert _resolved_target([base, travel, source], source.clause_id) == ["hdfc-like:wording:B.1"]


def test_extract_name_reads_parenthesised_and_dashed_names_only() -> None:
    from policycheck.ingest.refs import extract_name

    assert extract_name("Section B-1 (Base Coverage) during", 11) == "Base Coverage"
    assert extract_name("Section C.2 - Specific Exclusions shall not apply", 11) == "Specific Exclusions shall not apply"
    assert extract_name("Exclusion (k) of Section C.2 (k) applies", 28) is None  # a sub-item, not a name
    assert extract_name("as per Section 4.2 and so on", 18) is None


# R3: a captured name must match a candidate heading or defined term (or be its acronym), else the ref is unresolved.


def test_acronym_in_parenthesised_name_matches_the_defined_term() -> None:
    portability = _clause("B.1.49", "Portability text.", clause_type="benefit").model_copy(update={"heading": "Portability"})
    ped = _clause("A.2", "Pre-Existing Disease means any condition.", clause_type="definition",
                  defines_term="Pre-Existing Disease").model_copy(update={"heading": "Pre-Existing Disease"})
    source = _clause("C.13.2", "Optional reduction applies to Section B.1.49 (PED) waiting periods.", clause_type="benefit")
    out, _, unresolved, stats = run_refs([portability, ped, source])
    src = next(c for c in out if c.clause_id == "pol-a:wording:C.13.2")
    assert [r.target for r in src.refs_raw if r.type == "R1"] == ["pol-a:wording:A.2"]
    assert stats.name_mismatch == 0


def test_mismatched_name_stays_unresolved_instead_of_the_key_candidate() -> None:
    portability = _clause("B.1.49", "Portability text.", clause_type="benefit").model_copy(update={"heading": "Portability"})
    source = _clause("C.13.2", "Optional reduction applies to Section B.1.49 (Hospitalisation) waiting periods.",
                     clause_type="benefit")
    out, _, unresolved, stats = run_refs([portability, source])
    src = next(c for c in out if c.clause_id == "pol-a:wording:C.13.2")
    assert [r.target for r in src.refs_raw if r.type == "R1"] == [None]
    assert [u.reason for u in unresolved if u.ref_type == "R1"] == ["name_mismatch"]
    assert stats.name_mismatch == 1
