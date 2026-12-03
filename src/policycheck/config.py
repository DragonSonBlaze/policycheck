"""Configuration loading for PolicyCheck."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

DEFAULT_DATABASE_URL = "postgresql://policycheck:policycheck@localhost:5434/policycheck"


class ModelsConfig(BaseModel):
    """LLM model IDs configured per role. sufficiency is the rater of the S1 sufficiency check (default Haiku)."""

    facets: str
    verdict: str
    judge: str
    sufficiency: str = "claude-haiku-5-5"

    def __getitem__(self, role: str) -> str:
        return getattr(self, role)


class EffortConfig(BaseModel):
    """Optional reasoning effort settings per LLM role."""

    facets: str | None = None
    verdict: str | None = None
    judge: str | None = None
    sufficiency: str | None = None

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


class RerankConfig(BaseModel):
    """P1 cross-encoder reranker (setup c): model, how many fused clauses per facet go in (pool_k), the pair length
    cut (max_length tokens) and the scoring batch size."""

    model: str = "BAAI/bge-reranker-base"
    pool_k: int = 30
    max_length: int = 512
    batch_size: int = 16


class PriceConfig(BaseModel):
    """Dollar price per million tokens for one model."""

    input: float
    output: float


EXPANSION_EDGE_TYPES = (
    "OVERRIDES",
    "EXCEPTION_OF",
    "SUBJECT_TO",
    "USES_DEFINITION",
    "HAS_NOTE",
    "PARENT_CONTEXT",
    "LIMITED_BY_TABLE",
    "REFERS_TO",
    "SUMMARISED_BY",
    "PART_OF",
)


class ExpansionConfig(BaseModel):
    """E3 dependency-closed expansion (setup d). Weights, budgets and ablation toggles.

    Ablations: use_in_edges false drops the in-edge lookup; types_enabled narrows the edge types considered.
    """

    max_clauses: int = 8
    max_tokens: int = 3000
    must_include_max: int = 3
    weak_types: list[str] = Field(default_factory=lambda: ["REFERS_TO", "LIMITED_BY_TABLE", "USES_DEFINITION"])
    weak_min_rel: float = 0.2
    # P2 (Part 0): in-edges of type PART_OF into a primary (its list items, e.g. "Joint replacement surgeries" into
    # the specified-disease waiting period). At most this many per primary, ranked by relevance.
    part_of_in_cap: int = 2
    second_hop_types: list[str] = Field(default_factory=lambda: ["OVERRIDES", "EXCEPTION_OF"])
    # Per-type caps inside the budget. 0 switches the type off. Types not listed (OVERRIDES, EXCEPTION_OF,
    # SUBJECT_TO) are uncapped within max_clauses and max_tokens.
    type_caps: dict[str, int] = Field(
        default_factory=lambda: {
            "USES_DEFINITION": 3,
            "PARENT_CONTEXT": 1,
            "HAS_NOTE": 2,
            "LIMITED_BY_TABLE": 3,
            "REFERS_TO": 3,
            "SUMMARISED_BY": 0,
            "PART_OF": 2,
        }
    )
    # The retrieval setup that expansion (setup d) starts from: "a" (dense only), "b" (dense + BM25, RRF) or
    # "c" (b + cross-encoder rerank; expansion rel is then the reranker score).
    base_setup: Literal["a", "b", "c"] = "c"
    use_in_edges: bool = True
    types_enabled: list[str] = Field(default_factory=lambda: list(EXPANSION_EDGE_TYPES))
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "OVERRIDES": 1.0,
            "EXCEPTION_OF": 1.0,
            "SUBJECT_TO": 0.9,
            "USES_DEFINITION": 0.8,
            "HAS_NOTE": 0.7,
            "REFERS_TO": 0.6,
            "LIMITED_BY_TABLE": 0.6,
            "PARENT_CONTEXT": 0.4,
            "SUMMARISED_BY": 0.2,
            "PART_OF": 0.9,
        }
    )

    @field_validator("types_enabled", "second_hop_types", "weak_types", "weights", "type_caps")
    @classmethod
    def _known_types(cls, value):  # type: ignore[no-untyped-def]
        names = value.keys() if isinstance(value, dict) else value
        unknown = sorted(set(names) - set(EXPANSION_EDGE_TYPES))
        if unknown:
            raise ValueError(f"unknown edge type(s) in expansion config: {unknown}")
        return value


class AnswerConfig(BaseModel):
    """P2 answer trust. reasoning: false drops the structured reasoning field (ablation). tau: gate1, the minimum
    reranker score of the best primary clause before the verdict call is skipped (setup c and d on base c only)."""

    reasoning: bool = True
    tau: float = 0.30


class SufficiencyConfig(BaseModel):
    """S1-S2 sufficiency check. mode: off (no check, nothing changes), signal (check and record only), gate (abstain
    before the verdict call when clause gaps remain). min_rerank: a facet is covered when a primary clause scores at
    least this on its own facet query. repair_*: the budget of one typed repair round (setup s). prechecks and rater
    switch the two checks on or off (ablations: prechecks only, rater only)."""

    mode: Literal["off", "signal", "gate"] = "off"
    min_rerank: float = 0.30
    repair_max_clauses: int = 4
    repair_max_tokens: int = 1500
    rater_role: Literal["sufficiency"] = "sufficiency"
    prechecks: bool = True
    rater: bool = True


class SparseConfig(BaseModel):
    """BM25 parameters (V2 sparse index): Okapi k1 and b."""

    k1: float = 1.5
    b: float = 0.75


class FusionConfig(BaseModel):
    """Reciprocal rank fusion of the dense and sparse lists (setup b)."""

    rrf_k: int = 60


class EvalConfig(BaseModel):
    """P3 evaluation settings: bootstrap CIs, repeats, baseline budgets and the Phase-0 go/no-go threshold."""

    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 1
    # Placeholder decision threshold: GO when at least this share of missed clauses is one hop from a primary clause.
    gap_go_threshold: float = 0.5
    repeats: int = 3
    tm_cap_k: int = 40
    lc_warn_tokens: int = 150000
    agent_max_tool_calls: int = 8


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
    expansion: ExpansionConfig = Field(default_factory=ExpansionConfig)
    answer: AnswerConfig = Field(default_factory=AnswerConfig)
    sparse: SparseConfig = Field(default_factory=SparseConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    rerank: RerankConfig = Field(default_factory=RerankConfig)
    suff: SufficiencyConfig = Field(default_factory=SufficiencyConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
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
