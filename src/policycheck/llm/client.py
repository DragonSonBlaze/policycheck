"""The single LLM gateway. All Claude calls go through call_structured()."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Literal, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from policycheck.config import Settings, load_settings
from policycheck.llm.cache import append_usage_log, cache_key, read_cache, write_cache

Role = Literal["facets", "verdict", "judge"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

RATE_LIMIT_WAIT_S = 5.0
USAGE_LOG_NAME = "llm_usage.jsonl"
CACHE_READ_PRICE_FRACTION = 0.10


class LLMRefusal(RuntimeError):
    """The model declined the request (stop_reason == "refusal")."""


class LLMTruncated(RuntimeError):
    """The output hit max_tokens before the structured result completed."""


class CallMeta(BaseModel):
    """Usage and timing for one call. Cache hits report zero tokens."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_ms: float = 0.0
    cached_locally: bool = False


def estimate_cost(meta: CallMeta, settings: Settings | None = None) -> float:
    """Estimate the dollar cost of one call from config.yaml's price table.

    Cache-read tokens are billed at CACHE_READ_PRICE_FRACTION (10%) of the input
    price, as Anthropic bills prompt-cache reads. Cache-write tokens are not
    tracked in CallMeta, so they are not included.
    """
    if meta.cached_locally:
        return 0.0
    cfg = settings or load_settings()
    price = cfg.prices_per_mtok.get(meta.model)
    if price is None:
        raise ValueError(f"no price configured for model {meta.model}")
    cost = (
        meta.input_tokens * price.input
        + meta.cache_read_tokens * price.input * CACHE_READ_PRICE_FRACTION
        + meta.output_tokens * price.output
    )
    return cost / 1_000_000


def call_structured(
    role: Role,
    system: str,
    user: str,
    schema: type[SchemaT],
    max_tokens: int = 4000,
) -> tuple[SchemaT, CallMeta]:
    """Run one structured Claude call for a role, using the disk cache.

    Raises LLMRefusal, LLMTruncated, or the underlying anthropic error.
    """
    settings = load_settings()
    model = settings.models[role]
    effort = settings.effort.get(role)
    cache_root = settings.resolve_path(settings.paths.llm_cache)
    usage_log = settings.resolve_path(settings.paths.results) / USAGE_LOG_NAME
    key = cache_key(model, effort, system, user, schema)

    if not settings.no_cache:
        started = time.perf_counter()
        hit = _load_hit(cache_root, key, schema, model, started)
        if hit is not None:
            parsed, meta = hit
            append_usage_log(usage_log, _usage_record(role, meta))
            return parsed, meta

    kwargs = _request_kwargs(model, effort, system, user, schema, max_tokens)
    started = time.perf_counter()
    response = _parse_with_retry(_new_client(), kwargs)
    usage = response.usage
    meta = CallMeta(
        model=model,
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
        latency_ms=(time.perf_counter() - started) * 1000,
        cached_locally=False,
    )
    append_usage_log(usage_log, _usage_record(role, meta))

    if response.stop_reason == "refusal":
        raise LLMRefusal(f"{role} call refused by {model}")
    if response.stop_reason == "max_tokens":
        raise LLMTruncated(f"{role} call hit max_tokens={max_tokens} on {model}")
    parsed = response.parsed_output
    if parsed is None:
        raise RuntimeError(f"{role} call returned no parsed output from {model}")

    write_cache(cache_root, key, parsed.model_dump(mode="json"), meta.model_dump(mode="json"))
    return parsed, meta


def _new_client() -> anthropic.Anthropic:
    """Build the SDK client; credentials come from the SDK's own resolution."""
    return anthropic.Anthropic()


def _request_kwargs(
    model: str,
    effort: str | None,
    system: str,
    user: str,
    schema: type[BaseModel],
    max_tokens: int,
) -> dict[str, Any]:
    """Build parse() kwargs. Sampling parameters are never sent."""
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": user}],
        "output_format": schema,
    }
    if effort is not None:
        kwargs["output_config"] = {"effort": effort}
    return kwargs


def _parse_with_retry(client: anthropic.Anthropic, kwargs: dict[str, Any]) -> Any:
    """Call messages.parse; retry once on rate limit (after 5s) or connection error."""
    try:
        return client.messages.parse(**kwargs)
    except anthropic.RateLimitError:
        time.sleep(RATE_LIMIT_WAIT_S)
    except anthropic.APIConnectionError:
        pass
    return client.messages.parse(**kwargs)


def _load_hit(
    cache_root: Any,
    key: str,
    schema: type[SchemaT],
    model: str,
    started: float,
) -> tuple[SchemaT, CallMeta] | None:
    """Return a cached result as (parsed, meta), or None on a miss or bad entry."""
    entry = read_cache(cache_root, key)
    if entry is None:
        return None
    try:
        parsed = schema.model_validate(entry["parsed_json"])
    except (KeyError, ValidationError):
        return None
    meta = CallMeta(
        model=model,
        latency_ms=(time.perf_counter() - started) * 1000,
        cached_locally=True,
    )
    return parsed, meta


def _usage_record(role: str, meta: CallMeta) -> dict[str, Any]:
    """One usage-log line for a call (cache hit or miss)."""
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "role": role,
        "model": meta.model,
        "input_tokens": meta.input_tokens,
        "output_tokens": meta.output_tokens,
        "cache_read_tokens": meta.cache_read_tokens,
        "latency_ms": round(meta.latency_ms, 1),
        "cached_locally": meta.cached_locally,
    }
