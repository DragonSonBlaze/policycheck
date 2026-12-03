"""P3 human agreement: Cohen's kappa against a hand-computed example, percent agreement, the seeded sample and the
CSV round trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from policycheck.eval.agreement import (
    FAITHFULNESS,
    SUFFICIENT,
    agreement_rows,
    agreement_table,
    cohens_kappa,
    percent_agreement,
    read_sample_csv,
    sample_items,
    write_sample_csv,
)
from policycheck.eval.judge import JudgeCase, JudgedClaim


def test_kappa_matches_the_hand_computed_example() -> None:
    # judge: a a b b a b ; human: a b b b a a. Agreement 4/6. Judge a 3, b 3; human a 3, b 3.
    # p_e = 0.5 * 0.5 + 0.5 * 0.5 = 0.5, so kappa = (2/3 - 1/2) / (1 - 1/2) = 1/3.
    pairs = [("a", "a"), ("a", "b"), ("b", "b"), ("b", "b"), ("a", "a"), ("b", "a")]
    assert percent_agreement(pairs) == pytest.approx(4 / 6)
    assert cohens_kappa(pairs) == pytest.approx(1 / 3)


def test_perfect_and_chance_level_agreement() -> None:
    assert cohens_kappa([("yes", "yes"), ("no", "no"), ("yes", "yes")]) == pytest.approx(1.0)
    # Two balanced raters who disagree on every item: p_o = 0, p_e = 0.5, kappa = -1.
    assert cohens_kappa([("a", "b"), ("b", "a")]) == pytest.approx(-1.0)


def test_kappa_is_undefined_when_both_raters_use_one_label() -> None:
    assert cohens_kappa([("supported", "supported")] * 4) is None
    assert cohens_kappa([]) is None
    assert percent_agreement([]) is None


def _case(case_id: str, claims: int, sufficient: str | None) -> JudgeCase:
    return JudgeCase(
        case_id=case_id, policy_id="p", scenario=f"s {case_id}", cited_clause_ids=["A"],
        context_clause_ids=["A", "B"],
        claims=[JudgedClaim(index=i, text=f"claim {i}", label="supported" if i % 2 == 0 else "not_supported",
                            reason="r") for i in range(claims)],
        faithfulness=None,
        sufficient=sufficient,
        sufficiency_reason="r",
    )


CASES = [_case(f"c{i}", claims=3, sufficient="yes" if i % 2 else "no") for i in range(6)]


def test_sample_is_seeded_and_split_between_the_judge_types() -> None:
    first = sample_items(CASES, 6, seed=1)
    again = sample_items(CASES, 6, seed=1)
    other = sample_items(CASES, 6, seed=2)
    assert [i["item_id"] for i in first] == [i["item_id"] for i in again]
    assert [i["item_id"] for i in first] != [i["item_id"] for i in other]
    types = [i["judge_type"] for i in first]
    assert types.count(FAITHFULNESS) == 3 and types.count(SUFFICIENT) == 3
    assert all(i["human"] == "" for i in first)


def test_sample_takes_all_items_when_a_type_is_short() -> None:
    only_one_suff = [_case("x", claims=2, sufficient="no")]
    items = sample_items(only_one_suff, 10, seed=1)
    assert sum(1 for i in items if i["judge_type"] == SUFFICIENT) == 1
    assert sum(1 for i in items if i["judge_type"] == FAITHFULNESS) == 2


def test_sample_rejects_a_non_positive_n() -> None:
    with pytest.raises(ValueError):
        sample_items(CASES, 0, seed=1)


def test_csv_round_trip_keeps_quotes_and_an_empty_human_column(tmp_path: Path) -> None:
    items = sample_items(CASES, 4, seed=1)
    items[0]["text"] = 'a claim, with "quotes"'
    path = tmp_path / "judge_sample.csv"
    write_sample_csv(path, items)
    rows = read_sample_csv(path)
    assert rows[0]["text"] == 'a claim, with "quotes"'
    assert all(row["human"] == "" for row in rows)
    assert agreement_rows(rows)[FAITHFULNESS]["n_labelled"] == 0


def test_agreement_counts_only_rows_with_a_human_label() -> None:
    rows = [
        {"judge_type": FAITHFULNESS, "judge_label": "supported", "human": "supported"},
        {"judge_type": FAITHFULNESS, "judge_label": "supported", "human": "not_supported"},
        {"judge_type": FAITHFULNESS, "judge_label": "not_supported", "human": "  "},
        {"judge_type": SUFFICIENT, "judge_label": "yes", "human": "yes"},
    ]
    stats = agreement_rows(rows)
    assert stats[FAITHFULNESS]["n_sampled"] == 3
    assert stats[FAITHFULNESS]["n_labelled"] == 2
    assert stats[FAITHFULNESS]["agreement"] == pytest.approx(0.5)
    assert stats[SUFFICIENT]["kappa"] is None  # one label only
    table = agreement_table(rows)
    assert "| faithfulness | 3 | 2 | 50.0% |" in table

