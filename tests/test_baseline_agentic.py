"""P3 agentic baseline: the manual tool loop (scripted turns and a fake SDK client behind llm.client.create_turn).

Checks: tool_use -> tool_result -> end_turn; all tool results in ONE user message; tool_choice auto; no sampling
parameter; the 8-call cap; usage logged; turns cached and bypassable."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from p3_fakes import FakeCreate, sdk_response, sdk_text, sdk_tool_use, tmp_settings
from policycheck.baselines import agentic
from policycheck.baselines.agentic import CAP_MESSAGE, GET_CLAUSE, SEARCH_CLAUSES, TOOLS, run_tool_loop
from policycheck.llm import client as llm_client
from policycheck.llm.client import ToolTurn, _block_dict, bypass_cache_roles, create_turn
from policycheck.llm.client import CallMeta

CLAUSES = {"p:wording:B": "Definition of a day care procedure.", "p:wording:C": "Exclusion text."}


def _lookup(clause_id: str) -> str | None:
    return CLAUSES.get(clause_id)


def _search(query: str) -> list[tuple[str, str]]:
    return [("p:wording:B", "Day care"), ("p:wording:C", "Exclusions")][:5]


def _turn(content: list[dict[str, Any]], stop: str) -> ToolTurn:
    return ToolTurn(stop_reason=stop, content=content, meta=CallMeta(model="m", input_tokens=1, output_tokens=1))


def _use(block_id: str, name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": block_id, "name": name, "input": tool_input}


class Script:
    """A turn function that returns the scripted turns in order and records each request's messages."""

    def __init__(self, turns: list[ToolTurn]) -> None:
        self.turns = list(turns)
        self.requests: list[list[dict[str, Any]]] = []
        self.tools_seen: list[Any] = []
        self.roles: list[str] = []

    def __call__(self, role: str, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ToolTurn:
        self.roles.append(role)
        self.requests.append([dict(m) for m in messages])
        self.tools_seen.append(tools)
        return self.turns.pop(0) if len(self.turns) > 1 else self.turns[0]


def test_tool_use_then_end_turn_sends_results_in_one_user_message() -> None:
    script = Script([
        _turn([_use("t1", GET_CLAUSE, {"clause_id": "p:wording:B"}), _use("t2", SEARCH_CLAUSES, {"query": "exclusion"})], "tool_use"),
        _turn([{"type": "text", "text": "done"}], "end_turn"),
    ])
    result = run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=8, turn=script)

    assert [c.name for c in result.calls] == [GET_CLAUSE, SEARCH_CLAUSES]
    assert result.fetched_ids == ["p:wording:B"]
    assert result.stop_reason == "end_turn"
    assert len(result.metas) == 2
    assert result.cap_reached is False
    second = script.requests[1]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"][0]["type"] == "tool_use"
    results = second[2]["content"]
    assert [r["type"] for r in results] == ["tool_result", "tool_result"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert "Definition of a day care procedure." in results[0]["content"]
    assert "p:wording:B | Day care" in results[1]["content"]


def test_the_model_is_called_with_the_verdict_role_and_the_tool_definitions() -> None:
    script = Script([_turn([{"type": "text", "text": "ok"}], "end_turn")])
    run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=8, turn=script)
    assert script.roles == ["verdict"]
    assert [t["name"] for t in script.tools_seen[0]] == [GET_CLAUSE, SEARCH_CLAUSES]


def test_unknown_clause_is_reported_as_not_found_and_not_fetched() -> None:
    script = Script([
        _turn([_use("t1", GET_CLAUSE, {"clause_id": "p:wording:NOPE"})], "tool_use"),
        _turn([{"type": "text", "text": "x"}], "end_turn"),
    ])
    result = run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=8, turn=script)
    assert result.fetched_ids == []
    assert result.calls[0].found is False
    assert "not found: p:wording:NOPE" in script.requests[1][2]["content"][0]["content"]


def test_cap_stops_the_loop_after_max_calls_and_makes_no_further_call() -> None:
    always = _turn([_use("t", GET_CLAUSE, {"clause_id": "p:wording:B"})], "tool_use")
    script = Script([always])
    result = run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=3, turn=script)
    assert len(result.calls) == 3
    assert result.cap_reached is True
    assert len(script.requests) == 3  # one request per turn: the 3rd turn's calls use up the cap, no 4th request


def test_calls_past_the_cap_inside_one_turn_get_the_cap_message() -> None:
    script = Script([
        _turn([_use("a", GET_CLAUSE, {"clause_id": "p:wording:B"}),
               _use("b", GET_CLAUSE, {"clause_id": "p:wording:C"}),
               _use("c", SEARCH_CLAUSES, {"query": "x"})], "tool_use"),
    ])
    result = run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=2, turn=script)
    assert len(result.calls) == 2
    assert result.cap_reached is True
    assert len(script.requests) == 1  # no second request
    assert result.fetched_ids == ["p:wording:B", "p:wording:C"]


def test_a_tool_use_stop_without_tool_blocks_ends_the_loop() -> None:
    script = Script([_turn([{"type": "text", "text": "hm"}], "tool_use")])
    result = run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=8, turn=script)
    assert result.calls == []
    assert len(script.requests) == 1


def test_block_dict_handles_sdk_objects_and_plain_dicts() -> None:
    assert _block_dict(sdk_tool_use("id1", "get_clause", {"clause_id": "x"})) == {
        "type": "tool_use", "id": "id1", "name": "get_clause", "input": {"clause_id": "x"}}
    assert _block_dict(sdk_text("hello")) == {"type": "text", "text": "hello"}
    assert _block_dict({"type": "text", "text": "plain"}) == {"type": "text", "text": "plain"}


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    settings = tmp_settings(tmp_path)
    monkeypatch.setattr(llm_client, "load_settings", lambda: settings)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _s: None)

    def install(responses: list[Any]) -> FakeCreate:
        fake = FakeCreate(responses)
        monkeypatch.setattr(llm_client, "_new_client", lambda: SimpleNamespace(messages=fake))
        return fake

    return install, settings


def test_create_turn_sends_auto_tool_choice_no_sampling_and_logs_usage(sdk) -> None:
    install, settings = sdk
    fake = install([sdk_response([sdk_text("hi")], stop_reason="end_turn")])
    turn = create_turn("verdict", "SYS", [{"role": "user", "content": "q"}], TOOLS)
    sent = fake.calls[0]
    assert sent["tool_choice"] == {"type": "auto"}
    assert sent["model"] == "claude-opus-5-5"
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "temperature" not in sent and "top_p" not in sent and "top_k" not in sent
    assert turn.stop_reason == "end_turn"
    assert turn.content == [{"type": "text", "text": "hi"}]
    usage = [json.loads(line) for line in (settings.resolve_path(settings.paths.results) / "llm_usage.jsonl").read_text().splitlines()]
    assert usage[-1]["role"] == "agent"
    assert usage[-1]["input_tokens"] == 100


def test_identical_turn_is_a_cache_hit_and_bypass_calls_the_sdk_again(sdk) -> None:
    install, _settings = sdk
    fake = install([sdk_response([sdk_text("one")]), sdk_response([sdk_text("two")])])
    messages = [{"role": "user", "content": "same"}]
    first = create_turn("verdict", "SYS", messages, TOOLS)
    second = create_turn("verdict", "SYS", messages, TOOLS)
    assert len(fake.calls) == 1
    assert second.meta.cached_locally is True
    assert second.content == first.content
    with bypass_cache_roles(["verdict"]):
        third = create_turn("verdict", "SYS", messages, TOOLS)
    assert len(fake.calls) == 2
    assert third.content == [{"type": "text", "text": "two"}]


def test_run_tool_loop_end_to_end_through_create_turn(sdk) -> None:
    install, _settings = sdk
    fake = install([
        sdk_response([sdk_tool_use("tu1", GET_CLAUSE, {"clause_id": "p:wording:B"})], stop_reason="tool_use"),
        sdk_response([sdk_text("enough")], stop_reason="end_turn"),
    ])
    result = run_tool_loop("claim", lookup=_lookup, search=_search, max_calls=8)
    assert result.fetched_ids == ["p:wording:B"]
    assert len(fake.calls) == 2
    second_messages = fake.calls[1]["messages"]
    assert second_messages[1] == {"role": "assistant", "content": [
        {"type": "tool_use", "id": "tu1", "name": GET_CLAUSE, "input": {"clause_id": "p:wording:B"}}]}
    assert second_messages[2]["role"] == "user"
    assert second_messages[2]["content"][0]["tool_use_id"] == "tu1"
    assert all(call["tool_choice"] == {"type": "auto"} for call in fake.calls)


def test_cap_message_text_is_stable() -> None:
    assert "limit" in CAP_MESSAGE.lower()
    assert agentic.SEARCH_TOP == 5
