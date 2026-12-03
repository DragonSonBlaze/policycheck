"""P3 token-matched baseline (setup tm): the token matcher with a fake counter, and the runner's tm path with the
database and retrieval replaced by fakes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from policycheck.baselines.tokenmatch import match_final_k
from policycheck.baselines.tokens import make_token_counter, tokens_of
from policycheck.config import load_settings
from policycheck.eval import runner as runner_mod
from policycheck.eval.cases import Case
from policycheck.retrieve.merge import RankedClause
from policycheck.retrieve.pipeline import RetrievalResult


def words(text: str) -> int:
    """Fake token counter: one token per word."""
    return len(text.split())


TEXTS = {"a": "one two", "b": "three", "c": "four five six", "d": "seven"}


def test_tokens_of_counts_each_clause_once() -> None:
    assert tokens_of(["a", "b", "a"], TEXTS, words) == 3
    assert tokens_of(["missing"], TEXTS, words) == 0


def test_match_stops_at_the_smallest_k_that_reaches_the_target() -> None:
    match = match_final_k(["a", "b", "c", "d"], TEXTS, words, target_tokens=5, start_k=1, cap_k=40)
    assert match.k == 3  # 2, then 3, then 6 >= 5
    assert match.tokens == 6
    assert match.reached is True


def test_match_never_lowers_final_k_below_the_start() -> None:
    match = match_final_k(["a", "b", "c", "d"], TEXTS, words, target_tokens=1, start_k=3, cap_k=40)
    assert match.k == 3
    assert match.reached is True


def test_match_is_capped_by_cap_and_by_the_list_length() -> None:
    capped = match_final_k(["a", "b", "c", "d"], TEXTS, words, target_tokens=100, start_k=1, cap_k=2)
    assert capped.k == 2
    assert capped.reached is False
    short = match_final_k(["a", "b"], TEXTS, words, target_tokens=100, start_k=1, cap_k=40)
    assert short.k == 2  # the list has only two clauses, so the effective cap is 2
    assert short.reached is False


def test_empty_list_gives_k_zero() -> None:
    match = match_final_k([], TEXTS, words, target_tokens=3, start_k=5, cap_k=40)
    assert (match.k, match.tokens, match.reached) == (0, 0, False)


def test_fake_tokenizer_counter_uses_the_encoder_tokenizer() -> None:
    class Tok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            assert add_special_tokens is False
            return list(range(len(text)))

    counter = make_token_counter(load_settings(), embed_model=SimpleNamespace(tokenizer=Tok()))
    assert counter("abcd") == 4


def test_runner_tm_path_matches_setup_d_tokens_from_the_match_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setup c ranks a, b, c, d; setup d's context for the case is [a, c]. Target = tokens(a) + tokens(c) = 2 + 3 = 5
    words. tm starts at final_k 1 and raises it: k=1 (2 words), k=2 (3 words), k=3 (6 words) reaches the target."""
    base = load_settings()
    settings = base.model_copy(update={"retrieval": base.retrieval.model_copy(update={"final_k": 1})})
    conn = object()
    rows = {cid: SimpleNamespace(text=text) for cid, text in TEXTS.items()}
    monkeypatch.setattr(runner_mod, "fetch_clauses", lambda _conn, ids: {i: rows[i] for i in ids if i in rows})
    monkeypatch.setattr(runner_mod, "make_token_counter", lambda _s, _m=None: words)
    result = RetrievalResult(
        setup="c",
        ranked=[_ranked(cid, i) for i, cid in enumerate(["a", "b", "c", "d"])],
        per_facet={},
        timings_ms={},
    )
    case = Case(
        case_id="x", policy_id="p", split="dev", category="copay", scenario="s",
        gold_verdict="covered", labelled_by="manav",
    )
    primary, fields = runner_mod._token_matched_primary(
        case, result, conn, settings, None, match_contexts={"x": ["a", "c"]}
    )
    assert primary == ["a", "b", "c"]
    assert fields["tm_k"] == 3
    assert fields["tm_target_tokens"] == 5
    assert fields["context_tokens"] == 6
    assert fields["warnings"] == []


def _ranked(clause_id: str, index: int) -> RankedClause:
    return RankedClause(clause_id=clause_id, rank=index + 1, score=1.0, facets=[])
