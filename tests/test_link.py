"""E1 clause dependency graph: cue classes, direction, fan-out, structure and term passes, graph lookups (db)."""

from __future__ import annotations

import uuid

import numpy as np
import psycopg
import pytest

from policycheck.config import DEFAULT_DATABASE_URL
from policycheck.index.db import apply_schema, connect
from policycheck.index.graph import load_graph
from policycheck.index.load import CorpusRows, PolicyRow, load_corpus
from policycheck.ingest.link import (
    ClauseLookup,
    Edge,
    LinkStats,
    build_graph,
    classify_cue,
    has_note_edges,
    is_note_heading,
    limited_by_table_edges,
    split_sentences,
    summarised_by_edges,
)
from policycheck.ingest.segment import Clause, RawRef

POLICY = "pol"


def _clause(
    local_id: str,
    text: str,
    *,
    section_path: str | None = None,
    section_no: str | None = None,
    heading: str | None = None,
    clause_type: str = "benefit",
    doc_type: str = "wording",
    page: int = 1,
    refs: list[RawRef] | None = None,
) -> Clause:
    no = section_no or local_id
    return Clause(
        clause_id=f"{POLICY}:{doc_type}:{local_id}",
        policy_id=POLICY,
        doc_type=doc_type,  # type: ignore[arg-type]
        section_no=no,
        section_path=section_path or no,
        heading=heading or no,
        text=text,
        page_start=page,
        page_end=page,
        clause_type=clause_type,  # type: ignore[arg-type]
        refs_raw=refs or [],
        refs_out=[r.target for r in refs or [] if r.target],
    )


def _ref(raw: str, target_local: str, ref_type: str = "R1") -> RawRef:
    return RawRef(type=ref_type, raw=raw, target=f"{POLICY}:wording:{target_local}", target_type="clause")  # type: ignore[arg-type]


def _pair(edges: list[Edge], src: str, dst: str) -> list[Edge]:
    return [e for e in edges if e.src == f"{POLICY}:wording:{src}" and e.dst == f"{POLICY}:wording:{dst}"]


# --- cue classes ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("Exclusion (k) of Section C.2 shall not apply to this Cover.", "OVERRIDES"),
        ("Notwithstanding anything in Section 3, the cover is void.", "OVERRIDES"),
        ("The benefit is paid in lieu of Section 5.", "OVERRIDES"),
        ("The waiver shall be waived for day care.", "OVERRIDES"),
        ("Payable except as provided in Section 4.", "EXCEPTION_OF"),
        ("Not payable unless the claim is admitted under Section 4.", "EXCEPTION_OF"),
        ("Any cost other than those in Section 4 is excluded.", "EXCEPTION_OF"),
        ("Save as stated in clause 7, we pay.", "EXCEPTION_OF"),
        ("Subject to Section 9, we pay the bill.", "SUBJECT_TO"),
        ("We pay, provided that the policy is in force.", "SUBJECT_TO"),
        ("We pay, provided always the policy is in force.", "SUBJECT_TO"),
        ("Room rent is limited to one percent of the sum insured.", None),
    ],
)
def test_cue_classification_per_type(sentence: str, expected: str | None) -> None:
    assert classify_cue(sentence) == expected


def test_overrides_cue_wins_over_exception_and_subject_cues() -> None:
    assert classify_cue("Subject to Section 2, except as stated, shall not apply.") == "OVERRIDES"


def test_split_sentences_keeps_section_numbers_and_breaks_lines() -> None:
    text = "2.3 Protect Benefit The Company pays Section C.2 items.\nExclusion (k) of Section C.2 shall not apply.\ni. Expenses are excluded. ii. Other items are paid."
    sentences = split_sentences(text)
    assert len(sentences) == 3
    assert "Section C.2 items." in sentences[0]
    assert sentences[1].startswith("Exclusion (k) of Section C.2")
    assert sentences[2].startswith("i. Expenses are excluded.")


# --- rule pass: direction and type -----------------------------------------------------------------------


def test_cue_sentence_points_from_the_citing_clause_to_the_cited_one() -> None:
    cited = _clause("C.2", "2. Standard Exclusions a.", section_no="C.2")
    citing = _clause(
        "B.2.3",
        "Exclusion (k) of Section C.2 - Specific Exclusions shall not apply to this Cover.",
        section_no="B.2.3",
        refs=[_ref("Section C.2", "C.2")],
    )
    result = build_graph([citing, cited])
    edges = _pair(result.edges, "B.2.3", "C.2")
    assert [e.type for e in edges] == ["OVERRIDES"]
    assert edges[0].method == "rule"
    assert edges[0].confidence == 1.0
    assert edges[0].evidence.startswith("Exclusion (k) of Section C.2")
    assert _pair(result.edges, "C.2", "B.2.3") == []


def test_plain_reference_without_cue_is_refers_to() -> None:
    cited = _clause("4.2", "Hospital cash is paid per day.", section_no="4.2")
    citing = _clause("5.1", "The limit is as per Section 4.2 of the wording.", refs=[_ref("Section 4.2", "4.2")])
    result = build_graph([citing, cited])
    assert [e.type for e in _pair(result.edges, "5.1", "4.2")] == ["REFERS_TO"]


def test_cue_with_only_a_defined_term_is_unresolved_not_an_edge() -> None:
    definition = _clause("A.1", "Hospital means an institution.", section_no="A.1", clause_type="definition")
    benefit = _clause(
        "B.1",
        "Notwithstanding anything else, the Hospital limit is unchanged.",
        section_no="B.1",
        refs=[RawRef(type="R4", raw="Hospital", target=f"{POLICY}:wording:A.1", target_type="clause")],
    )
    result = build_graph([definition, benefit])
    assert [e for e in result.edges if e.type in ("OVERRIDES", "EXCEPTION_OF", "SUBJECT_TO")] == []
    assert [c.cue_type for c in result.cues] == ["OVERRIDES"]
    assert benefit.has_inline_exception is True
    assert _pair(result.edges, "B.1", "A.1")[0].type == "USES_DEFINITION"


def test_container_target_fans_out_to_each_child_capped_at_five() -> None:
    children = [_clause(f"E.{i}", f"Child {i} text.", section_no=f"E.{i}") for i in range(1, 8)]
    container = RawRef(
        type="R1",
        raw="Section E",
        target=None,
        target_type="container",
        children=[f"{POLICY}:wording:E.{i}" for i in range(1, 6)],
    )
    citing = _clause("F.1", "Subject to Section E, the cover applies.", section_no="F.1", refs=[container])
    result = build_graph([citing, *children])
    targets = {e.dst for e in result.edges if e.src == f"{POLICY}:wording:F.1" and e.type == "SUBJECT_TO"}
    assert len(targets) == 5


def test_self_reference_is_dropped_and_duplicates_collapse() -> None:
    target = _clause("D.1", "Limit applies.", section_no="D.1")
    selfish = _clause(
        "D.2",
        "Subject to Section D.2, the limit applies. Subject to Section D.1, it applies. Subject to Section D.1 again, it applies.",
        section_no="D.2",
        refs=[_ref("Section D.2", "D.2"), _ref("Section D.1", "D.1")],
    )
    result = build_graph([selfish, target])
    assert _pair(result.edges, "D.2", "D.2") == []
    assert len(_pair(result.edges, "D.2", "D.1")) == 1
    assert result.stats.self_dropped >= 1
    assert result.stats.duplicate_dropped >= 1
    keys = [(e.src, e.dst, e.type) for e in result.edges]
    assert len(keys) == len(set(keys))


# --- structure pass ---------------------------------------------------------------------------------------


def test_parent_body_is_context_and_note_siblings_are_notes() -> None:
    parent = _clause("B", "B. Benefits " + "x" * 90, section_no="B", section_path="B", heading="Benefits")
    note = _clause(
        "B.9",
        "Proportionate deduction applies when the room is above the limit.",
        section_no="B.9",
        section_path="B > Proportionate Deduction",
        heading="Proportionate Deduction",
    )
    other = _clause("B.8", "An ordinary sibling clause with plain text.", section_no="B.8", section_path="B > B.8")
    child = _clause("B.2.3", "Room rent text.", section_no="B.2.3", section_path="B > B.2.3", heading="Room Rent")
    lookup = ClauseLookup([parent, note, other, child])
    edges = has_note_edges(child, lookup)
    assert [(e.dst, e.type) for e in edges] == [
        (note.clause_id, "HAS_NOTE"),
        (parent.clause_id, "PARENT_CONTEXT"),
    ]
    assert all(e.method == "structure" for e in edges)


def test_note_heading_rules_and_condition_precedent_exclusion() -> None:
    assert is_note_heading("Note")
    assert is_note_heading("Notes: waiting period")
    assert is_note_heading("Special Conditions for PED")
    assert is_note_heading("Proportionate Deduction")
    assert is_note_heading("Conditions")
    assert is_note_heading("Condition:")
    assert not is_note_heading("Condition Precedent to Liability")
    assert not is_note_heading("Condition Precedent")
    assert not is_note_heading("Conditions for claim admission under the policy")
    assert not is_note_heading("Notification of claim")


def test_condition_precedent_sibling_is_not_a_note() -> None:
    cp = _clause("A.5", "Condition Precedent means the insured must notify us.", section_no="A.5",
                 section_path="A > Condition Precedent", heading="Condition Precedent")
    bare = _clause("A.6", "Conditions apply to the cover as follows.", section_no="A.6",
                   section_path="A > Conditions", heading="Conditions")
    child = _clause("A.1", "Claim text.", section_no="A.1", section_path="A > A.1")
    # The bare "Conditions" note follows A.1 in document order, so A.1 is the clause it qualifies.
    edges = has_note_edges(child, ClauseLookup([child, bare, cp]))
    assert [(e.dst, e.type) for e in edges] == [(bare.clause_id, "HAS_NOTE")]
    assert [(e.dst, e.type) for e in has_note_edges(cp, ClauseLookup([child, bare, cp]))] == []


def test_parent_with_note_heading_is_a_note_not_context() -> None:
    note_parent = _clause("B.1", "Note: room rent limit applies. " + "x" * 100, section_no="B.1",
                          section_path="B > B.1", heading="Note")
    child = _clause("B.1.1", "Child text.", section_no="B.1.1", section_path="B > B.1 > B.1.1", heading="Room Rent")
    edges = has_note_edges(child, ClauseLookup([note_parent, child]))
    assert [(e.dst, e.type) for e in edges] == [(note_parent.clause_id, "HAS_NOTE")]


def test_short_parent_text_does_not_create_has_note() -> None:
    parent = _clause("B", "Short.", section_no="B", section_path="B", heading="Benefits")
    child = _clause("B.2", "Child text.", section_no="B.2", section_path="B > B.2")
    assert has_note_edges(child, ClauseLookup([parent, child])) == []


def test_limited_by_table_matches_the_named_annexure_only() -> None:
    src = _clause(
        "C.5",
        "Sub-limit is as specified in the Annexure II of the Policy.",
        section_no="C.5",
        section_path="C > C.5",
        page=3,
    )
    annexure_two = _clause(
        "t2",
        "Under: Annexures Summary / Columns: Description / Row: Annexure II",
        section_no="t2",
        section_path="Annexures Summary",
        heading="Annexure II",
        clause_type="table_row",
        page=4,
    )
    annexure_three = _clause(
        "t3",
        "Under: Annexures Summary / Columns: Description / Row: Annexure III",
        section_no="t3",
        section_path="Annexures Summary",
        heading="Annexure III",
        clause_type="table_row",
        page=4,
    )
    lookup = ClauseLookup([src, annexure_two, annexure_three])
    stats = LinkStats()
    edges = limited_by_table_edges(src, lookup, stats)
    assert [e.dst for e in edges] == [annexure_two.clause_id]
    assert edges[0].type == "LIMITED_BY_TABLE"
    assert stats.limited_sentences == 1 and stats.limited_no_table == 0


def test_table_below_links_rows_on_same_or_next_page_under_same_parent() -> None:
    src = _clause("C.7", "Limits are in the table below.", section_no="C.7", section_path="C > C.7", page=5)
    near = _clause("C.t1r1", "Under: Limits / Columns: a | b", section_no="C.t1r1", section_path="C > Limits",
                   clause_type="table_row", page=6, heading="C1")
    far = _clause("C.t9r1", "Under: Other / Columns: a | b", section_no="C.t9r1", section_path="D > Other",
                  clause_type="table_row", page=6, heading="C9")
    stats = LinkStats()
    edges = limited_by_table_edges(src, ClauseLookup([src, near, far]), stats)
    assert [e.dst for e in edges] == [near.clause_id]


def test_schedule_reference_names_no_table_and_is_counted() -> None:
    src = _clause("C.8", "Cover is as specified in the Policy Schedule.", section_no="C.8", section_path="C > C.8")
    stats = LinkStats()
    assert limited_by_table_edges(src, ClauseLookup([src]), stats) == []
    assert stats.limited_sentences == 1 and stats.limited_no_table == 1


def test_cis_clause_summarised_by_the_wording_clause_it_cites() -> None:
    wording = _clause("E.g2.12", "Modern treatment is covered.", section_no="E.g2.12")
    cis = _clause(
        "cis-row-1",
        "Modern treatment: clause 12",
        section_no="row1",
        clause_type="cis_row",
        doc_type="cis",
        refs=[_ref("clause 12", "E.g2.12")],
    )
    result = build_graph([cis, wording])
    edges = [e for e in result.edges if e.src == cis.clause_id]
    assert [(e.dst, e.type) for e in edges] == [(wording.clause_id, "SUMMARISED_BY")]
    assert edges[0].method == "structure"
    assert summarised_by_edges(cis, LinkStats())[0].dst == wording.clause_id


# --- term pass and in-degree ------------------------------------------------------------------------------


def test_term_references_become_uses_definition_with_in_degree() -> None:
    definition = _clause("A.1", "Hospital means an institution.", section_no="A.1", clause_type="definition")
    first = _clause("B.1", "The Hospital pays the bill.", section_no="B.1",
                    refs=[RawRef(type="R4", raw="Hospital", target=f"{POLICY}:wording:A.1", target_type="clause")])
    second = _clause("B.2", "The Hospital limit applies.", section_no="B.2",
                     refs=[RawRef(type="R4", raw="Hospital", target=f"{POLICY}:wording:A.1", target_type="clause")])
    result = build_graph([definition, first, second])
    assert {e.src for e in result.edges if e.type == "USES_DEFINITION"} == {first.clause_id, second.clause_id}
    assert result.indegree == {definition.clause_id: 2}


def test_inline_exception_flag_is_set_only_for_clauses_with_a_cue_and_no_resolved_ref() -> None:
    plain = _clause("G.1", "Room rent is paid per day.", section_no="G.1")
    inline = _clause("G.2", "Day care time limit shall not apply in respect of Day Care Treatment.", section_no="G.2")
    result = build_graph([plain, inline])
    assert plain.has_inline_exception is False
    assert inline.has_inline_exception is True
    assert [c.clause_id for c in result.cues] == [inline.clause_id]


def test_table_rows_are_not_rule_sources() -> None:
    row = _clause(
        "t1",
        "Subject to Section C.2, the row applies.",
        section_no="t1",
        clause_type="table_row",
        refs=[_ref("Section C.2", "C.2")],
    )
    cited = _clause("C.2", "Standard exclusions text.", section_no="C.2")
    result = build_graph([row, cited])
    assert [e for e in result.edges if e.src == row.clause_id and e.type == "SUBJECT_TO"] == []
    assert result.cues == []


# --- Edge model -------------------------------------------------------------------------------------------


def test_edge_evidence_is_capped_at_300_characters() -> None:
    cited = _clause("C.2", "Standard exclusions.", section_no="C.2")
    long_sentence = "Subject to Section C.2, " + "very long words " * 40 + "apply."
    citing = _clause("B.1", long_sentence, section_no="B.1", refs=[_ref("Section C.2", "C.2")])
    result = build_graph([citing, cited])
    edge = _pair(result.edges, "B.1", "C.2")[0]
    assert len(edge.evidence) <= 300


# --- graph lookups on a tiny database (needs the docker-compose Postgres) ---------------------------------


@pytest.mark.db
def test_graph_out_and_in_edges_round_trip_through_clause_edge() -> None:
    try:
        conn = connect(DEFAULT_DATABASE_URL)
    except psycopg.OperationalError as exc:  # pragma: no cover - depends on the local container
        pytest.skip(f"Postgres not reachable: {exc}")

    schema = f"e1_test_{uuid.uuid4().hex[:8]}"
    cited = _clause("C.2", "Standard exclusions.", section_no="C.2")
    citing = _clause("B.2.3", "Exclusion (k) of Section C.2 shall not apply.", section_no="B.2.3",
                     refs=[_ref("Section C.2", "C.2")])
    other = _clause("D.1", "Plain text citing Section C.2 for context.", section_no="D.1",
                    refs=[_ref("Section C.2", "C.2")])
    result = build_graph([citing, cited, other])
    rows = CorpusRows(
        policies=[PolicyRow(POLICY, "Insurer", "Product", "UIN", "https://example.invalid", "abc")],
        clauses=[citing, cited, other],
        chunks=[],
        terms=[],
        unresolved=[],
        edges=result.edges,
    )
    try:
        conn.execute(f"create schema {schema}")
        conn.execute(f"set search_path to {schema}, public")
        apply_schema(conn)
        load_corpus(conn, rows, np.zeros((0, 768), dtype=np.float32))
        graph = load_graph(conn, POLICY)
        assert [e.dst for e in graph.out_edges(citing.clause_id, types=["OVERRIDES"])] == [cited.clause_id]
        assert [e.src for e in graph.in_edges(cited.clause_id)] == [citing.clause_id, other.clause_id]
        assert [e.src for e in graph.in_edges(cited.clause_id, types=["OVERRIDES"])] == [citing.clause_id]
        assert graph.indegree[cited.clause_id] == 1  # only the REFERS_TO from D.1 is a hub in-edge
        assert graph.out_edges(cited.clause_id) == []
    finally:
        conn.rollback()
        conn.execute(f"drop schema if exists {schema} cascade")
        conn.commit()
        conn.close()


def test_note_attaches_only_to_the_clause_it_qualifies_or_a_relevant_sibling() -> None:
    fraud = _clause("A.2", "Fraud: any claim made by fraud is void.", section_no="A.2",
                    section_path="A > A.2 Fraud", heading="Fraud")
    room = _clause("A.3", "Room rent is limited to the plan limit.", section_no="A.3",
                   section_path="A > A.3 Room Rent", heading="Room Rent")
    note = _clause(
        "A.4",
        "Note: 1.1 PROPORTIONATE PAYMENT CLAUSE: when the room rent exceeds the limit, a proportionate deduction applies.",
        section_no="A.4",
        section_path="A > Proportionate Deduction",
        heading="Proportionate Deduction",
    )
    lookup = ClauseLookup([fraud, room, note])
    assert [(e.dst, e.type) for e in has_note_edges(fraud, lookup)] == []
    room_edges = has_note_edges(room, lookup)
    assert [(e.dst, e.type) for e in room_edges] == [(note.clause_id, "HAS_NOTE")]


def test_note_names_a_sibling_section_number_so_it_attaches() -> None:
    far = _clause("A.7", "Unrelated wording about cover.", section_no="A.7", section_path="A > A.7 Other",
                  heading="Other")
    named = _clause("A.9", "Pre-existing text.", section_no="A.9", section_path="A > A.9 Pre", heading="Pre")
    note = _clause("A.8", "Note: this applies to A.9 only.", section_no="A.8", section_path="A > Note",
                   heading="Note")
    lookup = ClauseLookup([far, named, note])
    assert [e.dst for e in has_note_edges(named, lookup)] == [note.clause_id]
    assert [e.dst for e in has_note_edges(far, lookup)] == []  # not the clause before the note, no shared word
