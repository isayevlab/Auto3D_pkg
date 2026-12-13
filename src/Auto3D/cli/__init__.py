"""Command-line interface layer (L6) for Auto3D."""

from __future__ import annotations


def main() -> None:
    """Invoke the Auto3D Typer CLI application."""
    from Auto3D.cli.app import app

    app()
