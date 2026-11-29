"""S7: embeddings with BAAI/bge-base-en-v1.5 (normalized, 768 dims).

Passages (chunk texts) are embedded WITHOUT the query prefix. Queries are embedded WITH
config.embedding.query_prefix. The model is loaded once per process.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from policycheck.config import Settings

BATCH_SIZE = 32


def pick_device() -> str:
    """Apple GPU (mps) when available, else cpu."""
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=2)
def _load_model(model_name: str, device: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device=device)


def get_model(settings: Settings) -> SentenceTransformer:
    """The configured embedding model on the chosen device."""
    return _load_model(settings.embedding.model, pick_device())


def embed_passages(texts: list[str], settings: Settings, model: Any | None = None) -> np.ndarray:
    """Embed passages without any prefix. Returns float32 array of shape (n, dim)."""
    if not texts:
        return np.zeros((0, settings.embedding.dim), dtype=np.float32)
    encoder = model if model is not None else get_model(settings)
    vectors = encoder.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str, settings: Settings, model: Any | None = None) -> np.ndarray:
    """Embed one search query WITH the configured query prefix. Returns a float32 vector of shape (dim,)."""
    encoder = model if model is not None else get_model(settings)
    prefixed = settings.embedding.query_prefix + text
    vectors = encoder.encode(
        [prefixed],
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)[0]
