"""Token-matched baseline (setup tm). Setup c's merged list is walked from final_k upward until the context reaches the
token count that setup d used for the same case, capped at tm_cap_k. Pure: texts and the counter are passed in.

The merged list holds at most pool_k (30) clauses, so the effective cap is min(tm_cap_k, len(merged)). A case whose
target is not reached at that length records reached=False."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from pydantic import BaseModel

from policycheck.baselines.tokens import tokens_of


class TokenMatch(BaseModel):
    """The final_k chosen for one case, the tokens it reaches and the target it had to reach."""

    k: int
    tokens: int
    target: int
    reached: bool


def match_final_k(
    ranked_ids: Sequence[str],
    texts: Mapping[str, str],
    count: Callable[[str], int],
    target_tokens: int,
    start_k: int,
    cap_k: int,
) -> TokenMatch:
    """Smallest k >= start_k (and <= cap_k, and <= len(ranked_ids)) whose top-k context reaches target_tokens. When the
    start already reaches it, k stays at start_k (final_k is only ever raised)."""
    limit = min(cap_k, len(ranked_ids))
    k = min(start_k, limit)
    tokens = tokens_of(ranked_ids[:k], texts, count)
    while tokens < target_tokens and k < limit:
        k += 1
        tokens = tokens_of(ranked_ids[:k], texts, count)
    return TokenMatch(k=k, tokens=tokens, target=target_tokens, reached=tokens >= target_tokens)
