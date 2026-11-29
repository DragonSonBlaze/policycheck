"""Tests for the LLM gateway (anthropic client mocked, except one live test)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2 as httpx
import pytest
from pydantic import BaseModel

from policycheck.config import PathsConfig, Settings, load_settings
from policycheck.llm import client as llm_client
from policycheck.llm.cache import cache_key
from policycheck.llm.client import (
    CallMeta,
    LLMRefusal,
    LLMTruncated,
    call_structured,
    estimate_cost,
)


class Facet(BaseModel):
    name: str


class OtherFacet(BaseModel):
    name: str
    weight: int


def _response(
    parsed: BaseModel | None = None,
    stop_reason: str = "end_turn",
    cache_read: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            cache_read_input_tokens=cache_read,
        ),
    )


class FakeMessages:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        nxt = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    base = load_settings()
    return base.model_copy(
        update={
            "repo_root": tmp_path,
            "no_cache": False,
            "paths": PathsConfig(
                raw=tmp_path / "raw",
                processed=tmp_path / "processed",
                cases=tmp_path / "cases.jsonl",
                results=tmp_path / "results",
                llm_cache=tmp_path / "cache",
            ),
        }
    )


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, settings: Settings):
    """Install a fake SDK client and a tmp-dir settings object. Returns a setter."""
    monkeypatch.setattr(llm_client, "load_settings", lambda: settings)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _s: None)

    def install(responses: list[Any]) -> FakeMessages:
        messages = FakeMessages(responses)
        fake_client = SimpleNamespace(messages=messages)
        monkeypatch.setattr(llm_client, "_new_client", lambda: fake_client)
        return messages

    return install


def _usage_lines(settings: Settings) -> list[dict[str, Any]]:
    path = settings.resolve_path(settings.paths.results) / "llm_usage.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_cache_hit_makes_zero_api_calls(fake, settings: Settings) -> None:
    messages = fake([_response(Facet(name="cataract"))])

    first, first_meta = call_structured("facets", "sys", "user", Facet)
    second, second_meta = call_structured("facets", "sys", "user", Facet)

    assert len(messages.calls) == 1
    assert second == first == Facet(name="cataract")
    assert first_meta.cached_locally is False
    assert second_meta.cached_locally is True
    assert second_meta.input_tokens == 0


def test_cache_key_changes_with_model_effort_system_user_and_schema() -> None:
    base = cache_key("claude-haiku-5-5", "low", "sys", "user", Facet)
    assert base != cache_key("claude-opus-5-5", "low", "sys", "user", Facet)
    assert base != cache_key("claude-haiku-5-5", None, "sys", "user", Facet)
    assert base != cache_key("claude-haiku-5-5", "low", "sys2", "user", Facet)
    assert base != cache_key("claude-haiku-5-5", "low", "sys", "user2", Facet)
    assert base != cache_key("claude-haiku-5-5", "low", "sys", "user", OtherFacet)


def test_changed_user_prompt_is_a_cache_miss(fake) -> None:
    messages = fake([_response(Facet(name="a")), _response(Facet(name="b"))])

    call_structured("facets", "sys", "user one", Facet)
    result, meta = call_structured("facets", "sys", "user two", Facet)

    assert len(messages.calls) == 2
    assert result.name == "b"
    assert meta.cached_locally is False


def test_refusal_raises_and_is_not_cached(fake, settings: Settings) -> None:
    messages = fake([_response(None, stop_reason="refusal")])

    with pytest.raises(LLMRefusal):
        call_structured("facets", "sys", "user", Facet)
    # Nothing cached: a second identical call goes to the API again.
    messages.responses = [_response(Facet(name="ok"))]
    result, _ = call_structured("facets", "sys", "user", Facet)
    assert result.name == "ok"
    assert len(messages.calls) == 2


def test_max_tokens_raises_truncated(fake) -> None:
    fake([_response(None, stop_reason="max_tokens")])

    with pytest.raises(LLMTruncated):
        call_structured("facets", "sys", "user", Facet, max_tokens=10)


def test_usage_log_line_is_written_for_miss_and_hit(fake, settings: Settings) -> None:
    fake([_response(Facet(name="x"), cache_read=7)])

    call_structured("facets", "sys", "user", Facet)
    call_structured("facets", "sys", "user", Facet)

    lines = _usage_lines(settings)
    assert len(lines) == 2
    miss, hit = lines
    assert set(miss) == {
        "ts",
        "role",
        "model",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "latency_ms",
        "cached_locally",
    }
    assert miss["role"] == "facets"
    assert miss["model"] == "claude-haiku-5-5"
    assert miss["input_tokens"] == 120
    assert miss["output_tokens"] == 30
    assert miss["cache_read_tokens"] == 7
    assert miss["cached_locally"] is False
    assert hit["cached_locally"] is True


def test_none_cache_read_tokens_counts_as_zero(fake, settings: Settings) -> None:
    fake([_response(Facet(name="x"), cache_read=None)])

    _, meta = call_structured("facets", "sys", "user", Facet)

    assert meta.cache_read_tokens == 0
    assert _usage_lines(settings)[0]["cache_read_tokens"] == 0


def test_no_sampling_parameters_are_ever_passed(fake) -> None:
    messages = fake([_response(Facet(name="x"))])

    call_structured("facets", "sys", "user", Facet)
    call_structured("judge", "sys", "user", Facet)

    for call in messages.calls:
        assert "temperature" not in call
        assert "top_p" not in call
        assert "top_k" not in call


def test_output_config_only_when_effort_is_set(fake) -> None:
    messages = fake([_response(Facet(name="x"))])

    call_structured("facets", "sys", "user", Facet)  # facets has effort "low"
    call_structured("judge", "sys", "user", Facet)  # judge has no effort

    with_effort, without_effort = messages.calls
    assert with_effort["output_config"] == {"effort": "low"}
    assert "output_config" not in without_effort
    assert with_effort["model"] == "claude-haiku-5-5"
    assert without_effort["model"] == "claude-sonnet-5-5"
    assert with_effort["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert with_effort["output_format"] is Facet


def test_no_cache_env_bypasses_reads_but_still_writes(
    fake, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages = fake([_response(Facet(name="x"))])
    call_structured("facets", "sys", "user", Facet)

    monkeypatch.setattr(llm_client, "load_settings", lambda: settings.model_copy(update={"no_cache": True}))
    _, meta = call_structured("facets", "sys", "user", Facet)

    assert len(messages.calls) == 2
    assert meta.cached_locally is False
    key = cache_key("claude-haiku-5-5", "low", "sys", "user", Facet)
    entry_path = settings.resolve_path(settings.paths.llm_cache) / key[:2] / f"{key}.json"
    assert entry_path.is_file()


def test_no_cache_env_is_read_by_load_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLICYCHECK_NO_CACHE", "1")
    assert load_settings().no_cache is True
    monkeypatch.delenv("POLICYCHECK_NO_CACHE", raising=False)


def test_rate_limit_retries_once_after_wait(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    rate_limit = anthropic.RateLimitError(
        "slow down",
        response=httpx.Response(429, request=request),
        body=None,
    )
    messages = fake([rate_limit, _response(Facet(name="ok"))])
    sleeps: list[float] = []
    monkeypatch.setattr(llm_client.time, "sleep", sleeps.append)

    result, _ = call_structured("facets", "sys", "user", Facet)

    assert result.name == "ok"
    assert len(messages.calls) == 2
    assert sleeps == [llm_client.RATE_LIMIT_WAIT_S]


def test_connection_error_retries_once(fake) -> None:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    conn = anthropic.APIConnectionError(request=request)
    messages = fake([conn, _response(Facet(name="ok"))])

    result, _ = call_structured("facets", "sys", "user", Facet)

    assert result.name == "ok"
    assert len(messages.calls) == 2


def test_other_errors_propagate_without_retry(fake) -> None:
    messages = fake([ValueError("boom")])

    with pytest.raises(ValueError, match="boom"):
        call_structured("facets", "sys", "user", Facet)
    assert len(messages.calls) == 1


def test_estimate_cost_uses_price_table(settings: Settings) -> None:
    meta = CallMeta(
        model="claude-opus-5-5",
        input_tokens=1_000_000,
        output_tokens=500_000,
    )
    # 1M input at $4 + 0.5M output at $20 = $14
    assert estimate_cost(meta, settings) == pytest.approx(14.0)
    hit = meta.model_copy(update={"cached_locally": True})
    assert estimate_cost(hit, settings) == 0.0


def test_estimate_cost_bills_cache_reads_at_ten_percent_of_input(settings: Settings) -> None:
    # 1M cache-read tokens on opus ($4/M input) bill at 10% = $0.40, not $4.
    meta = CallMeta(
        model="claude-opus-5-5",
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=1_000_000,
    )
    assert estimate_cost(meta, settings) == pytest.approx(0.40)
    # Mixed: 1M fresh input ($4) + 1M cache reads ($0.40) + 0.5M output ($10) = $14.40
    mixed = CallMeta(
        model="claude-opus-5-5",
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_tokens=1_000_000,
    )
    assert estimate_cost(mixed, settings) == pytest.approx(14.40)


@pytest.mark.live
def test_live_facets_smoke() -> None:
    """Real API call with a 1-field schema. Run manually: uv run pytest -m live."""

    class Ping(BaseModel):
        answer: str

    result, meta = call_structured(
        "facets",
        "Reply with a JSON object for the field 'answer'.",
        "Say the word ready.",
        Ping,
        max_tokens=100,
    )
    assert isinstance(result, Ping)
    assert result.answer
    assert meta.model == "claude-haiku-5-5"
