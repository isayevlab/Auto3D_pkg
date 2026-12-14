"""CLI exit codes, contextual domain-exception hints, and error/signal handlers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Final, NoReturn

from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.traceback import Traceback

from Auto3D.cli.output import (
    DEFAULT_NON_TTY_WIDTH,
    create_error_console,
    emit_json,
    error_console,
    format_duration,
)
from Auto3D.foundation.constants import EXIT_TERMINATED
from Auto3D.foundation.exceptions import (
    Auto3DError,
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    NumericalError,
    OptimizationError,
    OutputExistsError,
    PotentialError,
    PotentialLoadError,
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

EXIT_CODES: Final[dict[type[Exception], int]] = {
    ConfigurationError: EXIT_CONFIG,
    InputValidationError: EXIT_CONFIG,
    FileFormatError: EXIT_CONFIG,
    DependencyError: EXIT_DEPENDENCY,
    GPUError: EXIT_GPU,
    PotentialError: EXIT_MODEL,
    PotentialLoadError: EXIT_MODEL,
    NumericalError: EXIT_MODEL,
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
    "torchani": "Install: pip install 'Auto3D[ani]'",
    "ase": "Install: pip install 'Auto3D[ase]'",
    "aimnet": "Install: pip install aimnet",
    "textual": "Install: pip install 'Auto3D[tui]'",
}

_CAMEL_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)


def humanize_error_title(exc_type: type[BaseException]) -> str:
    """Split CamelCase exception class names cleanly (e.g. ``InputValidationError``)."""
    return _CAMEL_SPLIT_RE.sub(" ", exc_type.__name__)


def exit_code_for(error: Exception) -> int:
    """Return the differentiated CLI exit code for ``error``."""
    for exc_type, code in EXIT_CODES.items():
        if isinstance(error, exc_type):
            return code
    return EXIT_ERROR


def get_error_hint(error: Auto3DError, *, command: str | None = None) -> str | None:
    """Derive a CLI-actionable hint from structured exception types, attributes, and context."""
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
            error.package.lower(),
            f"Install the missing dependency: {error.package}",
        )

    if isinstance(error, PotentialLoadError):
        if error.cache_dir:
            fetch_cmd = (
                f"auto3d potentials fetch {error.potential_name}"
                if error.potential_name
                else "auto3d potentials fetch"
            )
            return (
                f"Check network connectivity, run '{fetch_cmd}', or pre-populate "
                f"{error.cache_dir} (override with AIMNET_CACHE_DIR)."
            )
        if error.potential_name:
            return (
                f"Verify {error.potential_name!r} with 'auto3d potentials info "
                f"{error.potential_name}' or 'auto3d potentials test {error.potential_name}'."
            )
        return "Run 'auto3d potentials list' to see available potentials."

    if isinstance(error, NumericalError):
        return "Check input geometries for atomic clashes or try another --potential."

    if isinstance(error, PotentialError):
        return "Run 'auto3d potentials list' to see available potentials and capabilities."

    if isinstance(error, OptimizationError):
        return "Try increasing --max-steps, relaxing --force-tol, or running 'auto3d validate'."

    if isinstance(error, FileFormatError):
        return "Supported formats: .smi, .sdf (use .sdf for energy, optimize, thermo, and inspect)."

    if isinstance(error, InputValidationError):
        return "Run 'auto3d validate <file>' to inspect input issues."

    if isinstance(error, ConfigurationError):
        msg_lower = str(error).lower()
        if command is not None and command.startswith("config"):
            return "Run 'auto3d config init' to generate a valid config file, or 'auto3d config schema' for the schema."
        if any(tok in msg_lower for tok in ("yaml", "toml", "json config", "config file")):
            return "Run 'auto3d config validate <file>' or 'auto3d config init' to check your configuration file."
        if "potential" in msg_lower:
            return "Run 'auto3d potentials list' to see available potentials."
        if "optimizer" in msg_lower:
            return "Run 'auto3d plugins --kind optimizers' to see available optimizers."
        if "thermo" in msg_lower:
            return "Run 'auto3d plugins --kind thermo' to see available thermochemistry models."
        if "isomer" in msg_lower:
            return "Run 'auto3d plugins --kind isomers' to see available isomer backends."
        if "tautomer" in msg_lower:
            return "Run 'auto3d plugins --kind tautomers' to see available tautomer backends."
        if command:
            return f"Run 'auto3d {command} --help' to check valid options."
        return "Run 'auto3d --help' or 'auto3d config schema' to check valid options."

    return None


def _print_traceback(error: Exception) -> None:
    tb_console = create_error_console(width=DEFAULT_NON_TTY_WIDTH)
    tb_console.print(
        Traceback.from_exception(
            type(error),
            error,
            error.__traceback__,
            width=DEFAULT_NON_TTY_WIDTH,
        )
    )


def handle_error(
    error: Exception,
    *,
    command: str | None = None,
    verbose: bool = False,
    json_output: bool = False,
    suppress_hint: bool = False,
) -> NoReturn:
    """Emit structured JSON or a Rich error panel and exit with a differentiated code."""
    code = exit_code_for(error)
    hint = (
        get_error_hint(error, command=command)
        if (isinstance(error, Auto3DError) and not suppress_hint)
        else None
    )

    if json_output:
        emit_json(
            {
                "command": command,
                "success": False,
                "exit_code": code,
                "error_type": type(error).__name__,
                "error": str(error),
                "hint": hint,
            }
        )

    if not json_output or verbose:
        if isinstance(error, Auto3DError):
            title = humanize_error_title(type(error))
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
            error_console.print(
                Panel(content, title="[red]Unexpected Error[/red]", border_style="red")
            )

    if verbose:
        _print_traceback(error)

    raise SystemExit(code)


def job_directory_hint(path: str | Path | None, job_name: str | None) -> str | None:
    """Return the resolved job directory path (or timestamp pattern when ``job_name`` is unset)."""
    if not path:
        return None
    src = Path(path).resolve()
    stem = f"{src.stem}_{job_name}" if job_name else f"{src.stem}_<timestamp>"
    return str(src.parent / stem)


def _format_signal_stats(stats: dict[str, Any]) -> str | None:
    if "step" in stats:
        return (
            "\nOptimizer batch in flight: "
            f"[green]{stats.get('converged', 0)}[/green] conv, "
            f"[yellow]{stats.get('active', 0)}[/yellow] active, "
            f"[red]{stats.get('dropped', 0)}[/red] dropped, "
            f"at step {stats.get('step', 0)}."
            "\n[dim]Counts describe the in-flight batch, not the full run.[/dim]"
        )
    if "completed" in stats and "total" in stats:
        return (
            f"\nStage progress in flight: {stats.get('completed', 0)}/{stats.get('total', 0)} "
            f"items ({stats.get('succeeded', 0)} succeeded, {stats.get('failed', 0)} failed)."
        )
    return None


def _handle_signal_exit(
    *,
    code: int,
    label: str,
    error_type: str,
    message: str,
    flag_key: str,
    command: str | None,
    stats: dict[str, Any] | None,
    job_dir: str | Path | None,
    elapsed_seconds: float | None,
    json_output: bool,
    verbose: bool,
) -> NoReturn:
    job_dir_str = str(job_dir) if job_dir is not None else None

    if json_output:
        payload: dict[str, Any] = {
            "command": command,
            "success": False,
            "exit_code": code,
            "error_type": error_type,
            "error": message,
            "hint": None,
            flag_key: True,
        }
        if elapsed_seconds is not None:
            payload["elapsed_seconds"] = round(elapsed_seconds, 3)
        if stats:
            payload["stats"] = stats
        if job_dir_str is not None:
            payload["job_dir"] = job_dir_str
        emit_json(payload)

    if not json_output or verbose:
        lines = [f"[yellow]{escape_markup(message)}[/yellow]"]
        if elapsed_seconds is not None:
            lines.append(f"Ran for {format_duration(elapsed_seconds)} before stopping.")
        if stats:
            formatted = _format_signal_stats(stats)
            if formatted:
                lines.append(formatted)
        if job_dir_str:
            lines.append(
                f"\nIntermediate artifacts, if any, are under:\n"
                f"  [cyan]{escape_markup(job_dir_str)}[/cyan]"
                "\n[dim]No combined output SDF is written for an interrupted run.[/dim]"
            )
        error_console.print(
            Panel(
                "\n".join(lines),
                title=f"[yellow]{escape_markup(label)}[/yellow]",
                border_style="yellow",
            )
        )

    raise SystemExit(code)


def handle_interrupt(
    *,
    command: str | None = None,
    stats: dict[str, Any] | None = None,
    job_dir: str | Path | None = None,
    elapsed_seconds: float | None = None,
    json_output: bool = False,
    verbose: bool = False,
) -> NoReturn:
    """Report SIGINT / Ctrl-C diagnostics (and structured JSON if requested) then exit 130."""
    _handle_signal_exit(
        code=EXIT_INTERRUPTED,
        label="Interrupted",
        error_type="KeyboardInterrupt",
        message="Interrupted by user (Ctrl-C).",
        flag_key="interrupted",
        command=command,
        stats=stats,
        job_dir=job_dir,
        elapsed_seconds=elapsed_seconds,
        json_output=json_output,
        verbose=verbose,
    )


def handle_termination(
    *,
    command: str | None = None,
    stats: dict[str, Any] | None = None,
    job_dir: str | Path | None = None,
    elapsed_seconds: float | None = None,
    json_output: bool = False,
    verbose: bool = False,
) -> NoReturn:
    """Report SIGTERM diagnostics (e.g. SLURM preemption) then exit 143."""
    _handle_signal_exit(
        code=EXIT_TERMINATED,
        label="Terminated",
        error_type="Terminated",
        message="Terminated by SIGTERM.",
        flag_key="terminated",
        command=command,
        stats=stats,
        job_dir=job_dir,
        elapsed_seconds=elapsed_seconds,
        json_output=json_output,
        verbose=verbose,
    )


__all__ = [
    "EXIT_CODES",
    "EXIT_CONFIG",
    "EXIT_DEPENDENCY",
    "EXIT_ERROR",
    "EXIT_GPU",
    "EXIT_INTERRUPTED",
    "EXIT_MODEL",
    "EXIT_OPTIMIZATION",
    "EXIT_PARTIAL",
    "EXIT_SUCCESS",
    "EXIT_TERMINATED",
    "exit_code_for",
    "get_error_hint",
    "handle_error",
    "handle_interrupt",
    "handle_termination",
    "humanize_error_title",
    "job_directory_hint",
]
