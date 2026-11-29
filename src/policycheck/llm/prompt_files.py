"""Load system prompts stored as markdown files under llm/prompts/."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    """Return the text of llm/prompts/<name>.md, stripped of surrounding whitespace."""
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()
