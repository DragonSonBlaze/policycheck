"""Shared fakes for the P3 tests: a scripted Anthropic SDK client and a tmp-dir settings fixture helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from policycheck.config import PathsConfig, Settings, load_settings


class FakeCreate:
    """messages.create: returns the scripted responses in order (the last one repeats)."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


def sdk_response(content: list[Any], stop_reason: str = "end_turn", cache_read: int | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=cache_read),
    )


def sdk_text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def sdk_tool_use(block_id: str, name: str, tool_input: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def tmp_settings(tmp_path: Path) -> Settings:
    """The project's settings with every path under tmp_path (so usage logs and cache entries stay out of the repo)."""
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


class FakeParse:
    """messages.parse for call_structured: returns scripted parsed outputs and records the kwargs."""

    def __init__(self, outputs: list[Any]) -> None:
        self.outputs = list(outputs)
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]


def parsed_response(parsed: Any, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=None),
    )
