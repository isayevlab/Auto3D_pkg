"""Interactive terminal UI launcher command (auto3d tui)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Annotated

import typer

from Auto3D.cli._runtime import run_cli_command
from Auto3D.cli.options import VerboseOption
from Auto3D.cli.output import restore_stdout
from Auto3D.foundation.exceptions import DependencyError, InputValidationError


def tui_command(
    path: Annotated[
        Path | None,
        typer.Argument(
            help=(
                "Optional .sdf, .smi/.smiles, YAML/JSON/TOML config, log file, "
                "or job directory to open directly in the TUI."
            ),
        ),
    ] = None,
    verbose: VerboseOption = False,
) -> None:
    """Launch the interactive Textual terminal UI for exploring Auto3D results and runs."""
    with run_cli_command("tui", verbose=verbose):
        if importlib.util.find_spec("textual") is None:
            raise DependencyError(
                "The interactive TUI requires 'textual', which is not installed.",
                package="textual",
                install_hint="Install: pip install 'Auto3D[tui]'",
            )
        if path is not None and not path.exists():
            raise InputValidationError(f"Path does not exist: {path}")

        from Auto3D.cli.tui.app import launch_tui

        with restore_stdout():
            launch_tui(path)
