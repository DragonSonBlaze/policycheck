"""Tests for CLI commands."""

from __future__ import annotations

from typer.testing import CliRunner

from policycheck.cli import app

runner = CliRunner()


def test_cli_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("ingest", "index", "ask", "eval", "label-helper"):
        assert cmd in result.stdout


def test_ingest_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["ingest", "--help"])
    assert result.exit_code == 0
    assert "fetch" in result.stdout
    assert "clean" in result.stdout


def test_index_without_rebuild_flag_exits_with_usage_hint() -> None:
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 2
    assert "--rebuild" in result.output


def test_index_help_shows_rebuild_flag() -> None:
    result = runner.invoke(app, ["index", "--help"])
    assert result.exit_code == 0
    assert "--rebuild" in result.stdout


def test_ask_help_shows_policy_setup_and_retrieval_flag() -> None:
    result = runner.invoke(app, ["ask", "--help"])
    assert result.exit_code == 0
    for flag in ("--policy", "--setup", "--retrieval-only"):
        assert flag in result.stdout


def test_ask_rejects_unknown_setup() -> None:
    result = runner.invoke(app, ["ask", "x", "--policy", "p", "--setup", "b"])
    assert result.exit_code == 2


def test_eval_and_label_helper_are_no_longer_placeholders() -> None:
    result = runner.invoke(app, ["eval"])
    assert result.exit_code == 2
    assert "--setup and --split are required" in result.output
    result = runner.invoke(app, ["label-helper"])
    assert result.exit_code == 2
    assert "--policy" in result.output


def test_eval_help_lists_runner_flags_and_compare() -> None:
    result = runner.invoke(app, ["eval", "--help"])
    assert result.exit_code == 0
    for flag in ("--setup", "--split", "--limit", "--include-drafts", "--dry-run", "--retrieval-only", "compare"):
        assert flag in result.stdout


def test_eval_rejects_bad_setup() -> None:
    result = runner.invoke(app, ["eval", "--setup", "b", "--split", "dev"])
    assert result.exit_code == 2
