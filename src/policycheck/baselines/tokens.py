"""Token counting for the baselines: the embedding model's own tokenizer (bge), as the rest of the project counts."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from policycheck.config import Settings
from policycheck.index.embed import get_model

WORDS_TO_TOKENS = 1.3  # fallback when the encoder exposes no tokenizer (tests with a fake encoder)


def make_token_counter(settings: Settings, embed_model: Any | None = None) -> Callable[[str], int]:
    """Token count of a text with the bge tokenizer (no special tokens). Falls back to a word estimate."""
    encoder = embed_model if embed_model is not None else get_model(settings)
    tokenizer = getattr(encoder, "tokenizer", None)

    def count(text: str) -> int:
        if tokenizer is None:
            return int(len(text.split()) * WORDS_TO_TOKENS)
        return len(tokenizer.encode(text, add_special_tokens=False))

    return count


def tokens_of(clause_ids: Iterable[str], texts: Mapping[str, str], count: Callable[[str], int]) -> int:
    """Sum of the token counts of the distinct clauses' texts (a clause missing from texts counts as empty)."""
    return sum(count(texts.get(cid, "")) for cid in dict.fromkeys(clause_ids))
