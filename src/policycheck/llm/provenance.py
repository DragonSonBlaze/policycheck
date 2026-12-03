"""P2: what produced a run. Prompt versions, model ids and the config hash are written into every trace and into
summary.md, and `eval compare` warns when two runs differ in any of them."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, Field

from policycheck.config import Settings
from policycheck.llm.prompt_files import PROMPTS_DIR, prompt_version

# Prompts that the eval path loads (facets: LLM-1, verdict: LLM-2). link_exception is an ingest-time prompt.
EVAL_PROMPTS: tuple[str, ...] = ("facets", "verdict")


class Provenance(BaseModel):
    """Prompt versions (12-char sha256 of each prompt file), model ids per role and the sha256 of config.yaml."""

    prompt_versions: dict[str, str] = Field(default_factory=dict)
    model_ids: dict[str, str] = Field(default_factory=dict)
    config_hash: str = ""
    reasoning: bool | None = None

    def differences(self, other: "Provenance") -> list[str]:
        """Human-readable differences in prompt versions (the only difference that changes answers by itself)."""
        out: list[str] = []
        for name in sorted(set(self.prompt_versions) | set(other.prompt_versions)):
            a, b = self.prompt_versions.get(name), other.prompt_versions.get(name)
            if a != b:
                out.append(f"prompt {name}: {a or 'none'} vs {b or 'none'}")
        return out


def config_hash(path: Path) -> str:
    """sha256 of the config file's bytes (full hex digest)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_provenance(settings: Settings, prompts_dir: Path | None = None) -> Provenance:
    """The provenance of the current configuration and prompt files."""
    directory = prompts_dir or PROMPTS_DIR
    config_file = settings.repo_root / "config.yaml"
    return Provenance(
        prompt_versions={name: prompt_version(name, directory) for name in EVAL_PROMPTS},
        model_ids={"facets": settings.models.facets, "verdict": settings.models.verdict, "judge": settings.models.judge},
        config_hash=config_hash(config_file) if config_file.is_file() else "",
        reasoning=settings.answer.reasoning,
    )
