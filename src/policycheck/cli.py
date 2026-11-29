"""Command-line interface for PolicyCheck."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="policycheck",
    help="Check Indian health-insurance claims against policy wordings.",
    no_args_is_help=True,
)


@app.command()
def ingest() -> None:
    """Fetch, clean, segment, and chunk policy documents."""
    typer.echo("not implemented")


@app.command()
def index() -> None:
    """Embed chunks and load corpus tables into Postgres."""
    typer.echo("not implemented")


@app.command()
def ask() -> None:
    """Evaluate a single claim scenario against a policy."""
    typer.echo("not implemented")


@app.command()
def eval() -> None:
    """Run benchmark evaluation on a dataset split."""
    typer.echo("not implemented")


@app.command(name="label-helper")
def label_helper() -> None:
    """Search clauses to assist manual gold-label creation."""
    typer.echo("not implemented")
