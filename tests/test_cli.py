"""Tests for CLI scaffold commands."""

from __future__ import annotations

from typer.testing import CliRunner

from policycheck.cli import app

runner = CliRunner()


def test_cli_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("ingest", "index", "ask", "eval", "label-helper"):
        assert cmd in result.stdout


def test_cli_placeholders_print_not_implemented() -> None:
    for cmd in ("ingest", "index", "ask", "eval", "label-helper"):
        result = runner.invoke(app, [cmd])
        assert result.exit_code == 0
        assert "not implemented" in result.stdout
