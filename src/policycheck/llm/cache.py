"""On-disk response cache and JSON usage log for LLM calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def cache_key(
    model: str,
    effort: str | None,
    system: str,
    user: str,
    schema: type[BaseModel],
) -> str:
    """Return the sha256 hex digest identifying one structured request."""
    payload = {
        "model": model,
        "effort": effort,
        "system": system,
        "user": user,
        "schema": schema.model_json_schema(),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def request_key(payload: dict[str, Any]) -> str:
    """sha256 hex digest of an arbitrary JSON-serialisable request (used for tool-use turns, which have no schema)."""
    canonical = json.dumps({"kind": "request", **payload}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cache_file(root: Path, key: str) -> Path:
    """Path of the cache entry for a key: <root>/<first 2 chars>/<key>.json."""
    return root / key[:2] / f"{key}.json"


def read_cache(root: Path, key: str) -> dict[str, Any] | None:
    """Return the stored entry for a key, or None when missing or unreadable."""
    path = cache_file(root, key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("request_hash") != key:
        return None
    return data


def write_cache(
    root: Path,
    key: str,
    parsed_json: dict[str, Any],
    meta: dict[str, Any],
) -> None:
    """Store a parsed response and its metadata under the request key."""
    path = cache_file(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"request_hash": key, "parsed_json": parsed_json, "meta": meta}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def append_usage_log(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line to the usage log, creating its folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
