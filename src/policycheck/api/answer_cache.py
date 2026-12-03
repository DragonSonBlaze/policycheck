"""P4: exact answer cache for the API, keyed on the extracted facts.

A semantic cache is banned in this project. "cataract at 14 months" and "cataract at 26 months" embed alike but have
opposite verdicts, so the key is never the raw scenario text and never an embedding. The key is the sha256 of the
canonical JSON of the extracted facts together with the policy, the retrieval setup, the prompt versions, the config
hash and the clause-table version. Any change to one of those misses the cache. Only an identical key replays.

Entries are the full list of SSE events of one answer, stored as JSON under .cache/answers/<first 2 chars>/<key>.json.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from policycheck.retrieve.facets import Facts

KEY_VERSION = "answer-cache-v1"


class ClauseTableVersion(BaseModel):
    """Row count of the clause table and a hash of its largest clause_id (changes when clauses are re-ingested)."""

    count: int
    max_id_sha256: str


def clause_table_version(count: int, max_clause_id: str | None) -> ClauseTableVersion:
    """Version of the clause table from its count and its largest clause_id."""
    max_id = max_clause_id or ""
    return ClauseTableVersion(count=count, max_id_sha256=hashlib.sha256(max_id.encode("utf-8")).hexdigest())


def facts_payload(facts: Facts | None) -> Any:
    """The facts as plain JSON data (None for setup a0, which extracts no facts)."""
    return facts.model_dump(mode="json") if facts is not None else None


def answer_key(
    *,
    facts: Facts | None,
    policy_id: str,
    setup: str,
    prompt_versions: dict[str, str],
    config_hash: str,
    clause_table: ClauseTableVersion,
) -> str:
    """sha256 over the canonical JSON of every input that decides the answer. The scenario text is not an input."""
    payload = {
        "key_version": KEY_VERSION,
        "facts": facts_payload(facts),
        "policy_id": policy_id,
        "setup": setup,
        "prompt_versions": dict(sorted(prompt_versions.items())),
        "config_hash": config_hash,
        "clause_table": clause_table.model_dump(mode="json"),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AnswerCache:
    """File-backed exact cache of event lists. Unreadable or corrupt entries count as misses."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> list[dict[str, Any]] | None:
        """The stored events for a key, or None."""
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        events = data.get("events") if isinstance(data, dict) else None
        if not isinstance(events, list):
            return None
        return events

    def put(self, key: str, events: list[dict[str, Any]]) -> None:
        """Store the events for a key (written through a temp file, so a crash leaves no partial entry)."""
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"key": key, "events": events}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
