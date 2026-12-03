"""P1: cross-encoder reranker (BAAI/bge-reranker-base) with an on-disk score cache under .cache/rerank/.

rerank(query, clause_ids, texts) scores each (query, clause text) pair with the cross-encoder and returns
(clause_id, score) best first, where score = sigmoid(logit) in [0, 1]. The text of a clause is its header
line plus its text (sparse.doc_text); each text is cut to MAX_CHARS before it reaches the model, and the
CrossEncoder truncates the pair to rerank.max_length tokens.

Cache key = sha256(model, max_length, query, clause_id, sha256 of the clause text). A hit costs no model call.
The model is loaded lazily, only when at least one pair misses the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from policycheck.config import Settings, load_settings
from policycheck.index.embed import pick_device

log = logging.getLogger(__name__)

CACHE_SUBDIR = Path(".cache/rerank")
MAX_CHARS = 2000


@dataclass
class CacheStats:
    """Cache hits and misses counted over one or more rerank calls (a run)."""

    hits: int = 0
    misses: int = 0


def rerank_key(model: str, max_length: int, query: str, clause_id: str, text: str) -> str:
    """sha256 over the model, max_length, the query, the clause_id and the sha256 of the clause text."""
    text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    payload = "\x1f".join([model, str(max_length), query, clause_id, text_sha])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ScoreCache:
    """One JSON file per key: <root>/<first 2 chars>/<key>.json. Unreadable entries count as misses."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> float | None:
        try:
            data = json.loads(self._path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("key") != key:
            return None
        score = data.get("score")
        return float(score) if isinstance(score, (int, float)) else None

    def put(self, key: str, score: float) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"key": key, "score": score}), encoding="utf-8")
        os.replace(tmp, path)


def default_cache(settings: Settings) -> ScoreCache:
    """The score cache under <repo>/.cache/rerank."""
    return ScoreCache(settings.repo_root / CACHE_SUBDIR)


@lru_cache(maxsize=2)
def _load_model(model_name: str, max_length: int, device: str) -> CrossEncoder:
    return CrossEncoder(model_name, max_length=max_length, device=device)


def get_reranker(settings: Settings) -> CrossEncoder:
    """The configured cross-encoder on the chosen device (mps when available, else cpu). Loaded once per process."""
    return _load_model(settings.rerank.model, settings.rerank.max_length, pick_device())


def sigmoid(logit: float) -> float:
    """Logistic function, written so that large negative logits do not overflow."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


def _score_logits(model: Any, pairs: Sequence[tuple[str, str]], batch_size: int) -> list[float]:
    """Raw logits for the pairs, in batches of batch_size. Activation is the identity; sigmoid is applied after."""
    logits: list[float] = []
    for start in range(0, len(pairs), batch_size):
        chunk = list(pairs[start : start + batch_size])
        out = model.predict(chunk, batch_size=batch_size, activation_fn=torch.nn.Identity(), show_progress_bar=False)
        logits.extend(float(x) for x in out)
    return logits


def rerank(
    query: str,
    clause_ids: Sequence[str],
    texts: Sequence[str],
    *,
    settings: Settings | None = None,
    model: Any | None = None,
    cache: ScoreCache | None = None,
    stats: CacheStats | None = None,
) -> list[tuple[str, float]]:
    """Score (query, text) for each clause and return (clause_id, score) sorted by score, best first.

    texts[i] is the reranker input for clause_ids[i] (header line plus clause text). Ties keep the input order.
    """
    if len(clause_ids) != len(texts):
        raise ValueError("clause_ids and texts must have the same length")
    if not clause_ids:
        return []
    cfg = settings or load_settings()
    store = cache if cache is not None else default_cache(cfg)
    counts = stats if stats is not None else CacheStats()

    scores: dict[str, float] = {}
    misses: list[tuple[str, str, str]] = []  # (clause_id, text, key)
    for clause_id, text in zip(clause_ids, texts, strict=True):
        key = rerank_key(cfg.rerank.model, cfg.rerank.max_length, query, clause_id, text)
        cached = store.get(key)
        if cached is not None:
            counts.hits += 1
            scores[clause_id] = cached
        else:
            counts.misses += 1
            misses.append((clause_id, text, key))

    if misses:
        scorer = model if model is not None else get_reranker(cfg)
        pairs = [(query, text[:MAX_CHARS]) for _, text, _ in misses]
        logits = _score_logits(scorer, pairs, cfg.rerank.batch_size)
        for (clause_id, _text, key), logit in zip(misses, logits, strict=True):
            score = sigmoid(logit)
            scores[clause_id] = score
            store.put(key, score)

    log.info(
        "rerank: %d clause(s), cache hits %d, misses %d (model %s)",
        len(clause_ids),
        len(clause_ids) - len(misses),
        len(misses),
        cfg.rerank.model if misses else "not loaded",
    )
    ranked = [(cid, scores[cid]) for cid in clause_ids]
    return sorted(ranked, key=lambda item: -item[1])
