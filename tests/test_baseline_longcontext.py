"""P3 long-context baseline (setup lc): document order, the cached policy block, the call that carries it, and the
runner path with the database and the verdict replaced by fakes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from policycheck.baselines.longcontext import document_order, policy_user_blocks
from policycheck.config import load_settings
from policycheck.eval import runner as runner_mod
from policycheck.eval.cases import Case
from policycheck.llm import client as llm_client
from policycheck.llm.cache import cache_key
from pydantic import BaseModel

from p3_fakes import FakeParse, parsed_response, tmp_settings


class Answer(BaseModel):
    verdict: str
    summary: str
    findings: list = []
    params: dict = {}
    missing_facts: list = []


def _row(cid: str, text: str):
    return SimpleNamespace(clause_id=cid, heading=cid, text=text, page_start=1, page_end=1, clause_type="benefit",
                           has_inline_exception=False, via=None, evidence=None)


def test_document_order_follows_the_processed_file(tmp_path: Path) -> None:
    processed = tmp_path / "clauses.jsonl"
    processed.write_text("\n".join(json.dumps({"clause_id": c}) for c in ["p:wording:A.10", "p:wording:A.2", "p:cis:x"]))
    order = document_order(["p:wording:A.2", "p:wording:A.10", "p:wording:Z", "p:wording:A.1"], processed)
    # listed ids in file order, then the unlisted one
    assert order == ["p:wording:A.10", "p:wording:A.2", "p:wording:A.1", "p:wording:Z"]


def test_document_order_without_a_file_is_sorted_and_deduplicated(tmp_path: Path) -> None:
    assert document_order(["b", "a", "b"], tmp_path / "missing.jsonl") == ["a", "b"]


def test_policy_block_is_marked_for_caching_and_holds_clauses_in_order() -> None:
    rows = [_row("p:wording:A", "alpha text"), _row("p:wording:B", "beta text")]
    blocks = policy_user_blocks("Knee surgery, planned.", rows)
    assert len(blocks) == 2
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in blocks[1]
    policy = blocks[0]["text"]
    assert policy.index('<clause id="p:wording:A">') < policy.index('<clause id="p:wording:B">')
    assert "alpha text" in policy and "Knee surgery, planned." not in policy
    assert "Knee surgery, planned." in blocks[1]["text"]


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A fake SDK client behind llm.client, with settings under tmp_path. Returns the FakeParse used."""
    settings = tmp_settings(tmp_path)
    monkeypatch.setattr(llm_client, "load_settings", lambda: settings)
    monkeypatch.setattr(llm_client.time, "sleep", lambda _s: None)

    def install(outputs: list) -> FakeParse:
        fake = FakeParse(outputs)
        monkeypatch.setattr(llm_client, "_new_client", lambda: SimpleNamespace(messages=fake))
        return fake

    return install


def test_policy_block_reaches_the_api_with_cache_control_and_is_cached(sdk) -> None:
    fake = sdk([parsed_response(Answer(verdict="insufficient_information", summary="s"))])
    user_blocks = policy_user_blocks("claim", [_row("p:wording:A", "alpha text")])
    llm_client.call_structured("verdict", "SYSTEM", user_blocks, Answer, max_tokens=100)
    llm_client.call_structured("verdict", "SYSTEM", user_blocks, Answer, max_tokens=100)
    assert len(fake.calls) == 1  # the identical second question is a local cache hit
    sent = fake.calls[0]
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    content = sent["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in content[1]
    assert "temperature" not in sent and "top_p" not in sent and "top_k" not in sent


def test_block_user_content_changes_the_cache_key() -> None:
    one = policy_user_blocks("claim", [_row("p:wording:A", "alpha")])
    two = policy_user_blocks("claim", [_row("p:wording:A", "alpha changed")])
    same = policy_user_blocks("claim", [_row("p:wording:A", "alpha")])
    key = lambda blocks: cache_key("m", None, "S", llm_client._key_text(blocks), Answer)  # noqa: E731
    assert key(one) != key(two)
    assert key(one) == key(same)


def test_runner_long_context_path_uses_every_wording_clause_and_warns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base = load_settings()
    settings = base.model_copy(update={"eval": base.eval.model_copy(update={"lc_warn_tokens": 4})})
    rows = [_row("p:wording:A", "one two three"), _row("p:wording:B", "four five")]
    captured: dict = {}
    monkeypatch.setattr(runner_mod, "policy_rows", lambda _c, _p, _f: rows)
    monkeypatch.setattr(runner_mod, "make_token_counter", lambda _s, _m=None: lambda text: len(text.split()))
    monkeypatch.setattr(runner_mod, "_gap_fields", lambda _c, _case, _ids: {"gap_ready": True, "primary_clause_ids": _ids,
                                                                              "gap_neighbour_ids": [], "clause_types": {}})

    def fake_answer(scenario, facts, rows_arg, primary_ids, scores, expansions, facet_types, settings_arg, **kwargs):
        captured.update(kwargs=kwargs, primary=primary_ids, expansions=expansions, facts=facts)
        return SimpleNamespace(verdict="covered", model_verdict="covered", summary="s", findings=[], checked=[],
                               reasoning=[], reasoning_enabled=True, gates=[], cost=None, confidence=None,
                               dropped_findings=[], meta=None)

    monkeypatch.setattr(runner_mod, "answer_claim", fake_answer)
    case = Case(case_id="lc-1", policy_id="p", split="dev", category="copay", scenario="claim",
                gold_verdict="covered", labelled_by="manav", gold_clause_ids=["p:wording:B"])
    base_fields = {"run_id": "r", "setup": "lc", "split": "dev", "case_id": "lc-1", "policy_id": "p",
                   "category": "copay", "scenario": "claim", "gold": runner_mod._base_trace(case, "r", "lc")["gold"],
                   "provenance": None}
    trace = runner_mod._run_long_context(case, base_fields, settings, object(), False, None)
    assert trace.status == "ok"
    assert trace.context_clause_ids == ["p:wording:A", "p:wording:B"]
    assert trace.merged_clause_ids == []
    assert trace.context_tokens == 5
    assert any("over 4" in w for w in trace.warnings)
    blocks = captured["kwargs"]["prebuilt_user"]
    assert blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert captured["primary"] == ["p:wording:A", "p:wording:B"]
