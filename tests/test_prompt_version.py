"""P2 prompt versioning and provenance: stable for the same text, changes on edit, and the config hash."""

from __future__ import annotations

import hashlib
from pathlib import Path

from policycheck.config import load_settings
from policycheck.llm.prompt_files import PROMPTS_DIR, prompt_version
from policycheck.llm.provenance import Provenance, build_provenance, config_hash


def test_prompt_version_is_the_first_12_hex_chars_of_the_file_sha256(tmp_path: Path) -> None:
    (tmp_path / "demo.md").write_text("Be brief.\n", encoding="utf-8")
    expected = hashlib.sha256(b"Be brief.\n").hexdigest()[:12]
    assert prompt_version("demo", tmp_path) == expected
    assert len(expected) == 12


def test_prompt_version_is_stable_until_the_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "demo.md"
    path.write_text("Version one.", encoding="utf-8")
    first = prompt_version("demo", tmp_path)
    assert prompt_version("demo", tmp_path) == first
    path.write_text("Version two.", encoding="utf-8")
    assert prompt_version("demo", tmp_path) != first


def test_the_shipped_prompts_have_versions() -> None:
    for name in ("facets", "verdict"):
        assert len(prompt_version(name, PROMPTS_DIR)) == 12


def test_config_hash_is_the_sha256_of_config_yaml(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_bytes(b"models: {}\n")
    assert config_hash(cfg_file) == hashlib.sha256(b"models: {}\n").hexdigest()


def test_build_provenance_records_prompts_models_and_config_hash(tmp_path: Path) -> None:
    settings = load_settings().model_copy(update={"repo_root": tmp_path})
    (tmp_path / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "facets.md").write_text("facets", encoding="utf-8")
    (prompts / "verdict.md").write_text("verdict", encoding="utf-8")
    prov = build_provenance(settings, prompts_dir=prompts)
    assert set(prov.prompt_versions) == {"facets", "verdict"}
    assert prov.model_ids["verdict"] == settings.models.verdict
    assert prov.config_hash == hashlib.sha256(b"x: 1\n").hexdigest()
    assert prov.reasoning is True


def test_provenance_differences_name_only_the_changed_prompts() -> None:
    a = Provenance(prompt_versions={"facets": "aaa", "verdict": "bbb"})
    b = Provenance(prompt_versions={"facets": "aaa", "verdict": "ccc"})
    assert a.differences(b) == ["prompt verdict: bbb vs ccc"]
    assert a.differences(a) == []
