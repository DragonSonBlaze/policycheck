"""Configuration loading for PolicyCheck."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_DATABASE_URL = "postgresql://policycheck:policycheck@localhost:5434/policycheck"


class ModelsConfig(BaseModel):
    """LLM model IDs configured per role."""

    facets: str
    verdict: str
    judge: str

    def __getitem__(self, role: str) -> str:
        return getattr(self, role)


class EffortConfig(BaseModel):
    """Optional reasoning effort settings per LLM role."""

    facets: str | None = None
    verdict: str | None = None
    judge: str | None = None

    def get(self, role: str, default: str | None = None) -> str | None:
        return getattr(self, role, default)


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""

    model: str
    dim: int
    query_prefix: str


class RetrievalConfig(BaseModel):
    """Retrieval stage parameters."""

    pool_k: int
    final_k: int
    max_facets: int


class ChunkConfig(BaseModel):
    """Clause chunking parameters."""

    max_tokens: int


class PriceConfig(BaseModel):
    """Dollar price per million tokens for one model."""

    input: float
    output: float


class PathsConfig(BaseModel):
    """Workspace-relative or absolute paths."""

    raw: Path
    processed: Path
    cases: Path
    results: Path
    llm_cache: Path


class Settings(BaseModel):
    """Top-level application settings loaded from config.yaml and environment."""

    models: ModelsConfig
    effort: EffortConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    chunk: ChunkConfig
    paths: PathsConfig
    prices_per_mtok: dict[str, PriceConfig] = Field(default_factory=dict)
    database_url: str = DEFAULT_DATABASE_URL
    anthropic_api_key: str | None = Field(default=None, repr=False)
    no_cache: bool = False
    repo_root: Path = Field(default_factory=Path.cwd)

    def resolve_path(self, path: Path) -> Path:
        """Resolve a configured path relative to repo_root when not absolute."""
        return path if path.is_absolute() else self.repo_root / path


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing config.yaml or pyproject.toml."""
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "config.yaml").is_file():
            return candidate
    for candidate in (Path(__file__).resolve().parent, *Path(__file__).resolve().parents):
        if (candidate / "config.yaml").is_file():
            return candidate
    return origin


def load_settings(
    config_path: Path | None = None,
    env_path: Path | None = None,
) -> Settings:
    """Load config.yaml and .env variables into a validated Settings instance."""
    repo_root = config_path.resolve().parent if config_path else find_repo_root()
    cfg_file = config_path or (repo_root / "config.yaml")
    dotenv_file = env_path or (repo_root / ".env")

    if dotenv_file.is_file():
        load_dotenv(dotenv_file, override=False)

    with cfg_file.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}

    database_url = os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL
    api_key = os.environ.get("ANTHROPIC_API_KEY") or None
    no_cache_env = os.environ.get("POLICYCHECK_NO_CACHE", "").strip().lower()
    no_cache = no_cache_env in {"1", "true", "yes"}

    return Settings(
        **raw_cfg,
        database_url=database_url,
        anthropic_api_key=api_key,
        no_cache=no_cache,
        repo_root=repo_root,
    )
