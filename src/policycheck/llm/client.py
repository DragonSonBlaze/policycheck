"""The single LLM gateway. All Claude calls go through call_structured()."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Literal, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from policycheck.config import Settings, load_settings
from policycheck.llm.cache import append_usage_log, cache_key, read_cache, request_key, write_cache

Role = Literal["facets", "verdict", "judge", "sufficiency"]
TURN_LOG_ROLE = "agent"  # usage-log role of the P3 agent loop turns (they use the verdict model)
# P3 repeats: roles whose cached responses are not read in the current block (see bypass_cache_roles). Writes still happen.
_BYPASS_ROLES: set[str] = set()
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


class ToolTurn(BaseModel):
    """One turn of a manual tool-use loop (P3 agent baseline). content holds plain dict blocks (text, tool_use), so
    the turn can be appended to the message list as it is, and replayed from the cache."""

    stop_reason: str | None
    content: list[dict[str, Any]]
    meta: CallMeta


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
    user: str | list[dict[str, Any]],
    schema: type[SchemaT],
    max_tokens: int = 4000,
) -> tuple[SchemaT, CallMeta]:
    """Run one structured Claude call for a role, using the disk cache.

    user is a string, or a list of content blocks (P3: the long-context baseline puts the whole policy in one block
    marked with cache_control, so repeated questions on the same policy hit the provider prompt cache).
    Raises LLMRefusal, LLMTruncated, or the underlying anthropic error.
    """
    settings = load_settings()
    model = settings.models[role]
    effort = settings.effort.get(role)
    cache_root = settings.resolve_path(settings.paths.llm_cache)
    usage_log = settings.resolve_path(settings.paths.results) / USAGE_LOG_NAME
    key = cache_key(model, effort, system, _key_text(user), schema)

    if not _bypasses_cache(settings, role):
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


def _key_text(user: str | list[dict[str, Any]]) -> str:
    """The text that identifies the user content in a cache key (block lists are serialised canonically)."""
    return user if isinstance(user, str) else json.dumps(user, sort_keys=True, ensure_ascii=False)


def _bypasses_cache(settings: Settings, role: str) -> bool:
    """True when cached responses must not be read for this role: every role under POLICYCHECK_NO_CACHE, or a role
    named by bypass_cache_roles (the repeats mode bypasses the verdict role, which covers the agent loop)."""
    return settings.no_cache or role in _BYPASS_ROLES


@contextmanager
def bypass_cache_roles(roles: Iterable[str]) -> Iterator[None]:
    """Within the block, calls for these roles do not read the disk cache (they still write it). Restores the previous
    set on exit. Used by `eval run --repeats`; the settings objects in the call chain are not changed."""
    previous = set(_BYPASS_ROLES)
    _BYPASS_ROLES.clear()
    _BYPASS_ROLES.update(roles)
    try:
        yield
    finally:
        _BYPASS_ROLES.clear()
        _BYPASS_ROLES.update(previous)


def create_turn(
    role: Role,
    system: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int = 4000,
) -> ToolTurn:
    """One messages.create turn with tools (P3 agent loop). role picks the model and the cache-bypass rule (the agent
    loop passes "verdict"); the usage log records it as TURN_LOG_ROLE. tool_choice is always "auto" (forced tool use
    returns a 400 on the current models), and no sampling parameter is sent. Cached on disk by the full request, so a
    repeated loop reads its turns back."""
    settings = load_settings()
    model = settings.models[role]
    cache_root = settings.resolve_path(settings.paths.llm_cache)
    usage_log = settings.resolve_path(settings.paths.results) / USAGE_LOG_NAME
    payload = {"model": model, "system": system, "messages": messages, "tools": tools, "max_tokens": max_tokens}
    key = request_key({**payload, "tool_choice": "auto"})

    if not _bypasses_cache(settings, role):
        started = time.perf_counter()
        entry = read_cache(cache_root, key)
        if entry is not None and isinstance(entry.get("parsed_json"), dict):
            meta = CallMeta(model=model, latency_ms=(time.perf_counter() - started) * 1000, cached_locally=True)
            append_usage_log(usage_log, _usage_record(TURN_LOG_ROLE, meta))
            parsed = entry["parsed_json"]
            return ToolTurn(stop_reason=parsed.get("stop_reason"), content=parsed.get("content", []), meta=meta)

    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": messages,
        "tools": tools,
        "tool_choice": {"type": "auto"},
    }
    started = time.perf_counter()
    response = _create_with_retry(_new_client(), kwargs)
    usage = response.usage
    meta = CallMeta(
        model=model,
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
        latency_ms=(time.perf_counter() - started) * 1000,
        cached_locally=False,
    )
    append_usage_log(usage_log, _usage_record(TURN_LOG_ROLE, meta))
    if response.stop_reason == "refusal":
        raise LLMRefusal(f"{role} turn refused by {model}")
    if response.stop_reason == "max_tokens":
        raise LLMTruncated(f"{role} turn hit max_tokens={max_tokens} on {model}")
    content = [_block_dict(block) for block in response.content]
    write_cache(
        cache_root,
        key,
        {"stop_reason": response.stop_reason, "content": content},
        meta.model_dump(mode="json"),
    )
    return ToolTurn(stop_reason=response.stop_reason, content=content, meta=meta)


def _block_dict(block: Any) -> dict[str, Any]:
    """A response content block reduced to the fields the API accepts when the turn is sent back (text, tool_use).
    Accepts SDK objects and plain dicts; other block types are kept as their model dump."""
    is_dict = isinstance(block, dict)

    def field(name: str) -> Any:
        return block.get(name) if is_dict else getattr(block, name, None)

    kind = field("type")
    if kind == "tool_use":
        return {"type": "tool_use", "id": field("id"), "name": field("name"), "input": dict(field("input") or {})}
    if kind == "text":
        return {"type": "text", "text": field("text") or ""}
    if is_dict:
        return dict(block)
    if hasattr(block, "model_dump"):
        return block.model_dump(mode="json", exclude_none=True)
    return {"type": kind or "text", "text": ""}


def _create_with_retry(client: anthropic.Anthropic, kwargs: dict[str, Any]) -> Any:
    """Call messages.create; retry once on rate limit (after 5s) or connection error."""
    try:
        return client.messages.create(**kwargs)
    except anthropic.RateLimitError:
        time.sleep(RATE_LIMIT_WAIT_S)
    except anthropic.APIConnectionError:
        pass
    return client.messages.create(**kwargs)


def _new_client() -> anthropic.Anthropic:
    """Build the SDK client; credentials come from the SDK's own resolution."""
    return anthropic.Anthropic()


def _request_kwargs(
    model: str,
    effort: str | None,
    system: str,
    user: str | list[dict[str, Any]],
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
