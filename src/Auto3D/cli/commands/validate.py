"""Input file validation command (auto3d validate)."""

from __future__ import annotations

import contextlib
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table

from Auto3D.cli._runtime import run_cli_command
from Auto3D.cli.errors import EXIT_CONFIG
from Auto3D.cli.options import (
    InputFile,
    JsonOption,
    OptPotentialOption,
    QuietOption,
    VerboseOption,
    is_stdio_path,
)
from Auto3D.cli.output import console, emit_json, error_console

if TYPE_CHECKING:
    from Auto3D.io.results import ValidationResult


@contextlib.contextmanager
def _silence_rdkit_logs(*, enabled: bool) -> Iterator[None]:
    """Silence RDKit C++ error/warning stderr chatter during validation unless verbose."""
    if not enabled:
        yield
        return
    from rdkit import RDLogger

    disable_log = getattr(RDLogger, "DisableLog", None)
    enable_log = getattr(RDLogger, "EnableLog", None)
    if callable(disable_log):
        disable_log("rdApp.error")
        disable_log("rdApp.warning")
    try:
        yield
    finally:
        if callable(enable_log):
            enable_log("rdApp.error")
            enable_log("rdApp.warning")


def _validate_stdin_text(
    text: str,
    *,
    potential: str | None,
    require_3d: bool,
) -> ValidationResult:
    """Validate raw stdin text (.smi or .sdf) via the tolerant multi-record file validator."""
    from Auto3D.api.validation import validate_input

    is_sdf = "M  END" in text or "$$$$" in text
    suffix = ".sdf" if is_sdf else ".smi"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=suffix,
            encoding="utf-8",
            delete=False,
        ) as fh:
            fh.write(text)
            tmp_path = Path(fh.name)
        result = validate_input(
            tmp_path,
            potential=potential,
            require_3d=require_3d,
        )
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return replace(result, source="<stdin>")


def validate_command(
    input_file: InputFile,
    potential: OptPotentialOption = None,
    require_3d: Annotated[
        bool,
        typer.Option(
            "--require-3d",
            help="Require explicit hydrogens and 3D coordinates on every record.",
            rich_help_panel="Validation",
        ),
    ] = False,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
    quiet: QuietOption = False,
) -> None:
    """Validate a .smi or .sdf file (or '-' for stdin) without running optimization."""
    with run_cli_command(
        "validate",
        verbose=verbose,
        quiet=quiet,
        json_output=json_output,
    ) as ctx:
        from Auto3D.api.validation import validate_input

        is_stdin = is_stdio_path(input_file)
        stdin_text = sys.stdin.read() if is_stdin else None

        spinner = (
            contextlib.nullcontext()
            if (json_output or quiet)
            else error_console.status("[bold]Validating input...")
        )
        with spinner, _silence_rdkit_logs(enabled=not verbose):
            if is_stdin:
                assert stdin_text is not None
                result = _validate_stdin_text(
                    stdin_text,
                    potential=potential,
                    require_3d=require_3d,
                )
            else:
                result = validate_input(
                    input_file,
                    potential=potential,
                    require_3d=require_3d,
                )

        exit_code = 0 if result.valid else EXIT_CONFIG

        if json_output:
            emit_json(
                {
                    "command": "validate",
                    "success": result.valid,
                    "exit_code": exit_code,
                    **result.to_dict(),
                }
            )
            ctx.json_emitted = True
            if exit_code != 0:
                raise SystemExit(exit_code)
            return

        if result.valid:
            if not quiet:
                details = [
                    "[green]Input passed validation[/green]",
                    "",
                    f"Source: [cyan]{escape_markup(str(result.source))}[/cyan]",
                    f"Records: {result.n_records}",
                ]
                if potential:
                    details.append(f"Potential checks: {escape_markup(potential)}")
                if require_3d:
                    details.append("3D coordinates & explicit H: verified")
                console.print(
                    Panel(
                        "\n".join(details),
                        title="Validation Passed",
                        border_style="green",
                        padding=(0, 1),
                    )
                )
            return

        # Render ONE clean Validation Failed panel + issue table and exit 2 directly.
        if not quiet:
            limit = 50 if verbose else 15
            table = Table(show_header=True, header_style="bold red")
            table.add_column("Line", justify="right", style="dim")
            table.add_column("ID", style="cyan")
            table.add_column("Severity")
            table.add_column("Reason")
            for issue in result.issues[:limit]:
                sev_style = "red" if issue.severity == "error" else "yellow"
                table.add_row(
                    "-" if issue.line is None else str(issue.line),
                    escape_markup(issue.id or "-"),
                    f"[{sev_style}]{escape_markup(issue.severity)}[/{sev_style}]",
                    escape_markup(issue.reason),
                )

            console.print(
                Panel(
                    f"[red]{len(result.issues)} validation issue(s) found[/red]\n\n"
                    f"Source: [cyan]{escape_markup(str(result.source))}[/cyan]\n"
                    f"Records scanned: {result.n_records}",
                    title="Validation Failed",
                    border_style="red",
                    padding=(0, 1),
                )
            )
            console.print(table)
            if len(result.issues) > limit:
                hint = " (pass -v/--verbose to show more)" if not verbose else ""
                console.print(
                    f"\n[dim]... and {len(result.issues) - limit} more issue(s){hint}[/dim]"
                )

        raise SystemExit(EXIT_CONFIG)
