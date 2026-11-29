"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

from policycheck.config import DEFAULT_DATABASE_URL, load_settings


def test_load_settings_defaults(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("POLICYCHECK_NO_CACHE", raising=False)

    settings = load_settings()

    assert settings.models.facets == "claude-haiku-5-5"
    assert settings.models.verdict == "claude-opus-5-5"
    assert settings.models.judge == "claude-sonnet-5-5"
    assert settings.effort.facets == "low"
    assert settings.effort.verdict == "medium"
    assert settings.embedding.model == "BAAI/bge-base-en-v1.5"
    assert settings.embedding.dim == 768
    assert settings.retrieval.pool_k == 30
    assert settings.retrieval.final_k == 5
    assert settings.retrieval.max_facets == 6
    assert settings.chunk.max_tokens == 400
    assert settings.paths.raw == Path("data/raw")
    assert settings.paths.llm_cache == Path(".cache/llm")
    assert settings.database_url == DEFAULT_DATABASE_URL
    assert settings.no_cache is False


def test_load_settings_env_override_and_secret_not_in_repr(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DATABASE_URL=postgresql://u:p@localhost:5433/custom\n"
        "ANTHROPIC_API_KEY=sk-ant-test-secret-value\n"
        "POLICYCHECK_NO_CACHE=1\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("POLICYCHECK_NO_CACHE", raising=False)

    repo_root = Path(__file__).resolve().parents[1]
    settings = load_settings(config_path=repo_root / "config.yaml", env_path=env_file)

    assert settings.database_url == "postgresql://u:p@localhost:5433/custom"
    assert settings.anthropic_api_key == "sk-ant-test-secret-value"
    assert settings.no_cache is True
    assert "sk-ant-test-secret-value" not in repr(settings)
