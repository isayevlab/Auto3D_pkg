"""Input file validation subcommand (``auto3d validate``)."""

from __future__ import annotations

import contextlib

from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table

from Auto3D.cli.errors import handle_error
from Auto3D.cli.options import InputFile, JsonOption, VerboseOption
from Auto3D.cli.output import console, emit_json, error_console
from Auto3D.foundation.exceptions import InputValidationError


def validate_command(
    input_file: InputFile,
    json_output: JsonOption = False,
    verbose: VerboseOption = False,
) -> None:
    """Validate a ``.smi`` or ``.sdf`` input file without running optimization."""
    document_emitted = False
    validated_invalid = False
    try:
        from Auto3D.domain.validation import validate_input

        spinner = (
            contextlib.nullcontext()
            if json_output
            else error_console.status("[bold]Validating input file...")
        )
        with spinner:
            result = validate_input(input_file)

        if json_output:
            emit_json({"success": result.valid, "command": "validate", **result.to_dict()})
            document_emitted = True
        elif result.valid:
            console.print(
                Panel(
                    f"[green]Valid {escape_markup(result.file_format.upper())} file[/green]\n\n"
                    f"Records: {result.n_records}\n"
                    "All entries parsed successfully.",
                    title="Validation Passed",
                    border_style="green",
                )
            )
        else:
            table = Table(show_header=True, header_style="bold red")
            table.add_column("Location")
            table.add_column("Content")
            table.add_column("Issue")
            for issue in result.issues[:10]:
                table.add_row(
                    escape_markup(issue.location),
                    escape_markup(issue.content),
                    escape_markup(issue.message),
                )

            console.print(
                Panel(
                    f"[red]{len(result.issues)} validation issue(s) found[/red]\n\n"
                    f"Records scanned: {result.n_records}",
                    title="Validation Failed",
                    border_style="red",
                )
            )
            console.print(table)
            if len(result.issues) > 10:
                console.print(f"\n[dim]... and {len(result.issues) - 10} more issue(s)[/dim]")

        if not result.valid:
            validated_invalid = True
            raise InputValidationError(
                f"{len(result.issues)} validation issue(s) found in {input_file}."
            )
    except Exception as exc:
        handle_error(
            exc,
            verbose=verbose,
            json_output=json_output and not document_emitted,
            suppress_hint=validated_invalid,
        )
