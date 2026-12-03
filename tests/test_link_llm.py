"""E2 LLM exception pass: every model call is a fake. Candidate ranking, acceptance rules and the dry run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from policycheck.config import load_settings
from policycheck.ingest import link_llm as llm
from policycheck.ingest.link import Edge, UnresolvedCue
from policycheck.ingest.segment import Clause
from policycheck.llm.client import CallMeta, estimate_cost

POLICY = "pol"


def _c(local: str, heading: str, *, clause_type: str = "benefit", section: str | None = None, text: str = "Body text.") -> Clause:
    top = section or local.split(".")[0]
    return Clause(
        clause_id=f"{POLICY}:wording:{local}",
        policy_id=POLICY,
        doc_type="wording",
        section_no=local,
        section_path=f"{top} > {local}",
        heading=heading,
        text=text,
        page_start=1,
        page_end=1,
        clause_type=clause_type,  # type: ignore[arg-type]
    )


def _answer(target: str | None, edge_type: str = "EXCEPTION_OF", confidence: float = 0.9) -> llm.ExceptionLink:
    return llm.ExceptionLink(target_clause_id=target, edge_type=edge_type, confidence=confidence, reason="because")  # type: ignore[arg-type]


def _meta(model: str = "claude-haiku-5-5") -> CallMeta:
    return CallMeta(model=model, input_tokens=1000, output_tokens=50)


class FakeCall:
    """Stands in for call_structured: returns the scripted answer and records each prompt."""

    def __init__(self, answers: list[llm.ExceptionLink]) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, system: str, user: str, settings: Any = None) -> tuple[llm.ExceptionLink, CallMeta]:
        self.prompts.append(user)
        return self.answers.pop(0), _meta()


@pytest.fixture()
def corpus() -> tuple[Clause, Clause, Clause, Clause, UnresolvedCue]:
    source = _c("B.1", "Pre-existing disease cover", section="B", text="Pre-existing disease is covered except as stated.")
    excl = _c("Excl01", "Pre-existing Diseases", clause_type="exclusion", section="Excl01")
    cond = _c("B.2", "Waiting period for disease", section="B")
    unrelated = _c("C.9", "Zebra crossing", section="C")
    cue = UnresolvedCue(clause_id=source.clause_id, sentence="Pre-existing disease is covered except as stated.", cue_type="EXCEPTION_OF")
    return source, excl, cond, unrelated, cue


def test_candidate_builder_ranks_by_shared_nouns_then_same_section(corpus) -> None:
    source, excl, cond, unrelated, cue = corpus
    clauses = [source, excl, cond, unrelated]
    strong = _c("C.3", "Pre-existing disease", section="C")  # shares two nouns with the sentence, other section
    candidates = llm.candidate_clauses(cue.sentence, source, [*clauses, strong])
    ids = [c.clause_id for c in candidates]
    assert ids[0] == strong.clause_id  # most shared nouns first, whatever the section
    # One shared noun each: the same-section benefit ranks above the exclusion from another section.
    assert ids.index(cond.clause_id) < ids.index(excl.clause_id)
    assert source.clause_id not in ids
    assert unrelated.clause_id not in ids  # not an exclusion, not in the section, no shared noun


def test_candidate_pool_is_capped_at_twelve() -> None:
    source = _c("B.1", "Benefit words", section="B", text="words here.")
    many = [_c(f"Excl{i:02d}", f"Exclusion {i}", clause_type="exclusion", section=f"Excl{i:02d}") for i in range(1, 20)]
    candidates = llm.candidate_clauses("Words here.", source, [source, *many])
    assert len(candidates) == llm.MAX_CANDIDATES == 12


def test_target_outside_candidates_is_rejected(corpus) -> None:
    source, excl, cond, unrelated, cue = corpus
    fake = FakeCall([_answer(unrelated.clause_id)])
    result = llm.run_link_llm([cue], [source, excl, cond, unrelated], call=fake)
    assert result.edges == []
    assert result.stats.outside_candidates == 1 and result.stats.calls == 1


def test_low_confidence_answer_is_dropped(corpus) -> None:
    source, excl, cond, unrelated, cue = corpus
    fake = FakeCall([_answer(excl.clause_id, confidence=0.69)])
    result = llm.run_link_llm([cue], [source, excl, cond, unrelated], call=fake)
    assert result.edges == [] and result.stats.low_confidence == 1


def test_none_and_null_target_are_dropped(corpus) -> None:
    source, excl, cond, unrelated, cue = corpus
    fake = FakeCall([_answer(None, edge_type="NONE", confidence=0.95), _answer(excl.clause_id, edge_type="NONE")])
    result = llm.run_link_llm([cue, cue], [source, excl, cond, unrelated], call=fake)
    assert result.edges == []
    assert result.stats.none_answers == 2


def test_accepted_answer_becomes_an_llm_edge(corpus) -> None:
    source, excl, cond, unrelated, cue = corpus
    fake = FakeCall([_answer(excl.clause_id, edge_type="EXCEPTION_OF", confidence=0.85)])
    result = llm.run_link_llm([cue], [source, excl, cond, unrelated], call=fake)
    assert len(result.edges) == 1
    edge = result.edges[0]
    assert (edge.src, edge.dst, edge.type, edge.method) == (source.clause_id, excl.clause_id, "EXCEPTION_OF", "llm")
    assert edge.confidence == 0.85
    assert edge.evidence == cue.sentence
    assert "Pre-existing disease" in fake.prompts[0] and excl.clause_id in fake.prompts[0]


def test_source_clause_is_never_its_own_target(corpus) -> None:
    source, excl, cond, unrelated, cue = corpus
    accept = llm.accept_link(_answer(source.clause_id), cue, source, [excl, cond])
    assert accept is None


def test_reason_is_trimmed_to_forty_words() -> None:
    long = " ".join(f"w{i}" for i in range(60))
    assert len(llm._trim_reason(long).split()) == llm.REASON_MAX_WORDS


def test_dry_run_makes_no_call_and_estimates_with_facets_price(corpus, monkeypatch: pytest.MonkeyPatch) -> None:
    source, excl, cond, unrelated, cue = corpus

    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("dry run must not call the model")

    monkeypatch.setattr(llm, "call_structured", boom)
    settings = load_settings()
    report = llm.dry_run([cue, cue], [source, excl, cond, unrelated], settings=settings)
    assert report.sentences == 2
    assert report.candidates_max >= 1
    assert report.model == settings.models["facets"] == "claude-haiku-5-5"
    expected = estimate_cost(
        CallMeta(model=report.model, input_tokens=report.est_input_tokens, output_tokens=report.est_output_tokens),
        settings,
    )
    assert report.est_cost_usd == pytest.approx(expected)
    assert report.est_cost_usd > 0


def test_append_skips_edges_already_present(tmp_path: Path, corpus) -> None:
    source, excl, *_ = corpus
    path = tmp_path / "edges.jsonl"
    existing = Edge(src=source.clause_id, dst=excl.clause_id, type="EXCEPTION_OF", evidence="x", method="rule")
    path.write_text(existing.model_dump_json() + "\n", encoding="utf-8")
    duplicate = Edge(src=source.clause_id, dst=excl.clause_id, type="EXCEPTION_OF", evidence="y", method="llm")
    fresh = Edge(src=source.clause_id, dst=excl.clause_id, type="SUBJECT_TO", evidence="z", method="llm")
    assert llm.append_edges([duplicate, fresh], path) == 1
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
