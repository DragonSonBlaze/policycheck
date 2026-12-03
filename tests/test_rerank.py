"""P1 reranker: sigmoid scores, ordering, batching, the on-disk score cache and lazy model loading. The
CrossEncoder is replaced by a fake; no model is downloaded or run."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from policycheck.config import load_settings
from policycheck.retrieve import rerank as rerank_mod
from policycheck.retrieve.rerank import MAX_CHARS, CacheStats, ScoreCache, rerank, rerank_key, sigmoid


class FakeCrossEncoder:
    """predict() returns the logit of each pair's text from a table (0.0 when absent) and records every call."""

    def __init__(self, logits: dict[str, float] | None = None) -> None:
        self.logits = logits or {}
        self.calls: list[dict] = []

    def predict(self, pairs, batch_size=32, activation_fn=None, show_progress_bar=None, **kwargs):  # noqa: ANN001
        pairs = list(pairs)
        self.calls.append({"n": len(pairs), "batch_size": batch_size, "activation_fn": activation_fn, "pairs": pairs})
        return np.array([self.logits.get(text, 0.0) for _query, text in pairs], dtype=np.float32)


@pytest.fixture
def settings():
    return load_settings()


def _no_model(settings):  # noqa: ANN001
    def refuse(_settings):  # noqa: ANN001
        raise AssertionError("the reranker model was loaded")

    return refuse


def test_sigmoid_maps_logits_into_the_unit_interval() -> None:
    assert sigmoid(0.0) == pytest.approx(0.5)
    assert sigmoid(2.0) == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert sigmoid(-800.0) == pytest.approx(0.0, abs=1e-12)
    assert sigmoid(800.0) == pytest.approx(1.0)


def test_rerank_returns_sigmoid_scores_sorted_best_first(tmp_path: Path, settings) -> None:  # noqa: ANN001
    model = FakeCrossEncoder({"alpha": 2.0, "beta": -1.0, "gamma": 0.0})
    out = rerank(
        "room rent", ["a", "b", "c"], ["alpha", "beta", "gamma"],
        settings=settings, model=model, cache=ScoreCache(tmp_path),
    )
    assert [cid for cid, _ in out] == ["a", "c", "b"]
    assert out[0][1] == pytest.approx(1 / (1 + math.exp(-2.0)))
    assert out[1][1] == pytest.approx(0.5)
    assert all(0.0 <= score <= 1.0 for _, score in out)


def test_rerank_ties_keep_input_order_and_empty_input_is_empty(tmp_path: Path, settings) -> None:  # noqa: ANN001
    model = FakeCrossEncoder()
    out = rerank("q", ["x", "y"], ["t1", "t2"], settings=settings, model=model, cache=ScoreCache(tmp_path))
    assert [cid for cid, _ in out] == ["x", "y"]
    assert rerank("q", [], [], settings=settings, model=model, cache=ScoreCache(tmp_path)) == []
    assert len(model.calls) == 1  # the empty call made no model call


def test_rerank_scores_in_batches_of_the_configured_size(tmp_path: Path, settings) -> None:  # noqa: ANN001
    model = FakeCrossEncoder()
    ids = [f"c{i}" for i in range(40)]
    rerank("q", ids, [f"text {i}" for i in range(40)], settings=settings, model=model, cache=ScoreCache(tmp_path))
    assert [call["n"] for call in model.calls] == [16, 16, 8]
    assert all(call["batch_size"] == settings.rerank.batch_size == 16 for call in model.calls)
    assert all(isinstance(call["activation_fn"], torch.nn.Identity) for call in model.calls)


def test_each_pair_text_is_cut_to_max_chars(tmp_path: Path, settings) -> None:  # noqa: ANN001
    model = FakeCrossEncoder()
    rerank("q", ["long"], ["x" * (MAX_CHARS + 500)], settings=settings, model=model, cache=ScoreCache(tmp_path))
    (_query, sent_text), = model.calls[0]["pairs"]
    assert len(sent_text) == MAX_CHARS == 2000


def test_a_cache_hit_makes_no_model_call_and_does_not_load_the_model(tmp_path: Path, settings, monkeypatch) -> None:  # noqa: ANN001
    cache = ScoreCache(tmp_path)
    first = FakeCrossEncoder({"alpha": 1.0})
    stats_cold = CacheStats()
    cold = rerank("q", ["a", "b"], ["alpha", "beta"], settings=settings, model=first, cache=cache, stats=stats_cold)

    monkeypatch.setattr(rerank_mod, "get_reranker", _no_model(settings))
    stats_warm = CacheStats()
    warm = rerank("q", ["a", "b"], ["alpha", "beta"], settings=settings, cache=cache, stats=stats_warm)

    assert warm == cold
    assert (stats_cold.hits, stats_cold.misses) == (0, 2)
    assert (stats_warm.hits, stats_warm.misses) == (2, 0)
    assert len(first.calls) == 1


def test_the_cache_key_changes_with_the_clause_text(tmp_path: Path, settings) -> None:  # noqa: ANN001
    cache = ScoreCache(tmp_path)
    model = FakeCrossEncoder()
    rerank("q", ["a"], ["version one"], settings=settings, model=model, cache=cache)
    stats = CacheStats()
    rerank("q", ["a"], ["version two"], settings=settings, model=model, cache=cache, stats=stats)
    assert (stats.hits, stats.misses) == (0, 1)
    assert len(model.calls) == 2


def test_rerank_key_depends_on_model_query_clause_and_text() -> None:
    base = rerank_key("m", 512, "q", "c", "t")
    assert base == rerank_key("m", 512, "q", "c", "t")
    assert base != rerank_key("other", 512, "q", "c", "t")
    assert base != rerank_key("m", 512, "q2", "c", "t")
    assert base != rerank_key("m", 512, "q", "c2", "t")
    assert base != rerank_key("m", 512, "q", "c", "t2")
    assert base != rerank_key("m", 256, "q", "c", "t")


def test_cache_entries_are_files_under_the_cache_root(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path)
    key = rerank_key("m", 512, "q", "c", "t")
    assert cache.get(key) is None
    cache.put(key, 0.25)
    assert cache.get(key) == pytest.approx(0.25)
    assert (tmp_path / key[:2] / f"{key}.json").is_file()


def test_unreadable_cache_entry_counts_as_a_miss(tmp_path: Path) -> None:
    cache = ScoreCache(tmp_path)
    key = rerank_key("m", 512, "q", "c", "t")
    path = tmp_path / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True)
    path.write_text("not json", encoding="utf-8")
    assert cache.get(key) is None


def test_default_cache_lives_under_dot_cache_rerank(settings) -> None:  # noqa: ANN001
    assert rerank_mod.default_cache(settings).root == settings.repo_root / ".cache" / "rerank"
