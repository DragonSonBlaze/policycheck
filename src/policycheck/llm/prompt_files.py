"""Load system prompts stored as markdown files under llm/prompts/, and version them.

prompt_version(name) is the first 12 hex characters of sha256(file text). It changes when the file changes, so every
trace and summary records which wording produced it."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
VERSION_LENGTH = 12


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Return the text of llm/prompts/<name>.md, stripped of surrounding whitespace."""
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def prompt_version(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    """First 12 characters of sha256 over the prompt file's text. Read from disk on every call (not cached)."""
    text = (prompts_dir / f"{name}.md").read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:VERSION_LENGTH]
