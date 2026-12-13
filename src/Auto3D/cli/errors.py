"""CLI exit codes, structured domain-exception hints, and error/interrupt handlers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Final, NoReturn

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.traceback import Traceback

from Auto3D.cli.output import emit_json, error_console, format_duration
from Auto3D.foundation.exceptions import (
    Auto3DError,
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    ModelError,
    ModelLoadError,
    NumericalError,
    OptimizationError,
    OutputExistsError,
)

EXIT_SUCCESS: Final[int] = 0
EXIT_ERROR: Final[int] = 1
EXIT_CONFIG: Final[int] = 2
EXIT_DEPENDENCY: Final[int] = 3
EXIT_GPU: Final[int] = 4
EXIT_MODEL: Final[int] = 5
EXIT_PARTIAL: Final[int] = 6
EXIT_OPTIMIZATION: Final[int] = 7
EXIT_INTERRUPTED: Final[int] = 130
EXIT_TERMINATED: Final[int] = 143

EXIT_CODES: Final[dict[type[Exception], int]] = {
    ConfigurationError: EXIT_CONFIG,
    InputValidationError: EXIT_CONFIG,
    FileFormatError: EXIT_CONFIG,
    DependencyError: EXIT_DEPENDENCY,
    GPUError: EXIT_GPU,
    ModelError: EXIT_MODEL,
    OptimizationError: EXIT_OPTIMIZATION,
}

_GPU_REASON_HINTS: Final[dict[str, str]] = {
    "gpu_unavailable": "Pass --device cpu to run on CPU, or check your CUDA installation.",
    "gpu_index_out_of_range": (
        "Pass a valid --device cuda:N index within range, or --device cpu to run on CPU."
    ),
}

_DEPENDENCY_HINTS: Final[dict[str, str]] = {
    "openeye": "Install: conda install -c openeye openeye-toolkits",
    "torchani": "Install: pip install Auto3D[ani]",
    "ase": "Install: pip install Auto3D[ase]",
    "aimnet": "Install: pip install aimnet",
}


def exit_code_for(error: Exception) -> int:
    """Return the differentiated CLI exit code for ``error``."""
    for exc_type, code in EXIT_CODES.items():
        if isinstance(error, exc_type):
            return code
    return EXIT_ERROR


def get_error_hint(error: Auto3DError) -> str | None:
    """Derive a CLI-actionable hint strictly from structured exception types and attributes."""
    if isinstance(error, OutputExistsError):
        return "Pass --force (-f) to overwrite, or -o for another output path."

    if isinstance(error, GPUError):
        if error.reason is not None and error.reason in _GPU_REASON_HINTS:
            return _GPU_REASON_HINTS[error.reason]
        return "Try --device cpu to run on CPU, or check your CUDA installation."

    if isinstance(error, DependencyError):
        if error.install_hint:
            return error.install_hint
        return _DEPENDENCY_HINTS.get(
            error.package,
            f"Install the missing dependency: {error.package}",
        )

    if isinstance(error, ModelLoadError):
        if error.cache_dir:
            return (
                f"Check network connectivity or pre-populate {error.cache_dir} "
                "(override with AIMNET_CACHE_DIR)."
            )
        if error.model_name:
            return f"Verify {error.model_name!r} with 'auto3d models info' or 'auto3d models test'."
        return "Run 'auto3d models list' to see available engines."

    if isinstance(error, NumericalError):
        return "Check input geometries for atomic clashes or try another --engine."

    if isinstance(error, OptimizationError):
        return "Try increasing --max-steps, relaxing --force-tol, or running 'auto3d validate'."

    if isinstance(error, FileFormatError):
        return "Supported formats: .smi, .sdf"

    if isinstance(error, InputValidationError):
        return "Run 'auto3d validate <file>' to check your input file."

    if isinstance(error, ConfigurationError):
        return "Run 'auto3d config init' to generate a valid config file."

    return None


def _traceback_console() -> Console:
    """Build a per-call stderr console wide enough to avoid mid-path wrapping under pipes."""
    interactive = sys.stderr is not None and sys.stderr.isatty()
    return Console(stderr=True, width=None if interactive else 200, highlight=True, emoji=False)


def handle_error(
    error: Exception,
    *,
    verbose: bool = False,
    json_output: bool = False,
    suppress_hint: bool = False,
) -> NoReturn:
    """Render an escaped error panel (and optional JSON document) then exit."""
    code = exit_code_for(error)
    hint = get_error_hint(error) if (isinstance(error, Auto3DError) and not suppress_hint) else None

    if json_output:
        emit_json(
            {
                "success": False,
                "error": str(error),
                "error_type": type(error).__name__,
                "hint": hint,
                "exit_code": code,
            }
        )

    if isinstance(error, Auto3DError):
        title = type(error).__name__.replace("Error", " Error")
        content = f"[red]{escape_markup(str(error))}[/red]"
        if hint:
            content += f"\n\n[dim]{escape_markup(hint)}[/dim]"
        error_console.print(
            Panel(content, title=f"[red]{escape_markup(title)}[/red]", border_style="red")
        )
    else:
        content = (
            f"[red]{escape_markup(type(error).__name__)}: {escape_markup(str(error))}[/red]"
            "\n\n[dim]Run with -v/--verbose for a full traceback.[/dim]"
        )
        error_console.print(Panel(content, title="[red]Unexpected Error[/red]", border_style="red"))

    if verbose:
        _traceback_console().print(
            Traceback.from_exception(type(error), error, error.__traceback__, width=200)
        )

    raise SystemExit(code)


def job_directory_hint(path: str | Path | None, job_name: str | None) -> str | None:
    """Return the job directory path (or timestamp pattern when ``job_name`` is unset)."""
    if not path:
        return None
    src = Path(path)
    stem = f"{src.stem}_{job_name}" if job_name else f"{src.stem}_<timestamp>"
    return str(src.parent / stem)


def handle_interrupt(
    *,
    stats: dict[str, int] | None = None,
    job_dir: str | Path | None = None,
    elapsed_seconds: float | None = None,
    json_output: bool = False,
) -> NoReturn:
    """Report interruption diagnostics (and structured JSON if requested) then exit 130."""
    job_dir_str = str(job_dir) if job_dir is not None else None

    if json_output:
        payload: dict[str, Any] = {
            "success": False,
            "interrupted": True,
            "exit_code": EXIT_INTERRUPTED,
        }
        if elapsed_seconds is not None:
            payload["elapsed_seconds"] = elapsed_seconds
        if stats is not None:
            payload["stats"] = stats
        if job_dir_str is not None:
            payload["job_dir"] = job_dir_str
        emit_json(payload)

    lines = ["[yellow]Interrupted by user (Ctrl-C).[/yellow]"]
    if elapsed_seconds is not None:
        lines.append(f"Ran for {format_duration(elapsed_seconds)} before interruption.")
    if stats:
        lines.append(
            "\nOptimizer batch in flight: "
            f"[green]{stats.get('converged', 0)}[/green] converged, "
            f"[yellow]{stats.get('active', 0)}[/yellow] active, "
            f"[red]{stats.get('dropped', 0)}[/red] dropped, "
            f"at step {stats.get('step', 0)}."
            "\n[dim]Counts describe the in-flight batch, not the full run.[/dim]"
        )
    if job_dir_str:
        lines.append(
            f"\nIntermediate artifacts, if any, are under:\n"
            f"  [cyan]{escape_markup(job_dir_str)}[/cyan]"
            "\n[dim]No combined output SDF is written for an interrupted run.[/dim]"
        )

    error_console.print(
        Panel("\n".join(lines), title="[yellow]Interrupted[/yellow]", border_style="yellow")
    )
    raise SystemExit(EXIT_INTERRUPTED)
