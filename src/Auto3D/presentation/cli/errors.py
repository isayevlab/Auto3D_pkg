"""Error handling for Auto3D CLI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.traceback import Traceback

from Auto3D.foundation.exceptions import (
    Auto3DError,
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    ModelError,
    OptimizationError,
)
from Auto3D.presentation.cli.console import emit_json, error_console


def _traceback_console() -> Console:
    """The stderr console the verbose traceback is rendered on.

    On a terminal rich sizes it to the terminal, so the panel is never
    hard-wrapped by the terminal itself. Under a pipe, a log file or test
    capture it is pinned to 200 columns: ``Console.print(..., width=200)``
    cannot do that, because rich clamps a per-call width to the console's own
    width (80 under capture), so long file paths wrapped mid-name and became
    unsearchable in logs. Built per call, not at import: ``sys.stderr`` is
    swapped after import by pytest and Typer's CliRunner.
    """
    interactive = sys.stderr is not None and sys.stderr.isatty()
    return Console(stderr=True, width=None if interactive else 200, highlight=True, emoji=False)


# Differentiated exit codes for scripting/CI. 1 = generic; the rest let callers
# branch on error class. (Click reserves 2 for usage errors, which aligns with
# our configuration/input errors below.) 6 is EXIT_PARTIAL_SUCCESS
# (cli/commands/run.py), not an exception at all, so it is not in this table.
EXIT_CODES: dict[type, int] = {
    ConfigurationError: 2,
    InputValidationError: 2,
    FileFormatError: 2,
    DependencyError: 3,
    GPUError: 4,
    ModelError: 5,  # includes ModelLoadError / NumericalError
    # Raised when no 3D structure converges for any molecule (see
    # WorkflowOrchestrator._run_pipeline). Left unmapped, this would fall
    # through to the generic code 1 -- indistinguishable from an internal
    # crash to a calling shell script, even though it is a recognized,
    # documented Auto3DError with its own hint-worthy cause.
    OptimizationError: 7,
}

# Ctrl-C. 128 + SIGINT(2) is the shell convention for "terminated by a signal",
# so `auto3d run ...; echo $?` after Ctrl-C answers what every other well-behaved
# program answers. Deliberately not folded into EXIT_CODES: that table maps
# *exception classes* through exit_code_for, and KeyboardInterrupt is a
# BaseException that bypasses `execute_run`'s `except Exception` and the
# legacy runner's equally, so without a dedicated exit path the user would
# see a bare prompt with no idea how far the run got or whether anything
# reached disk.
#
# The value is not novel for the Typer commands: typer/core.py already turns an
# escaping KeyboardInterrupt into click's Exit(130). Naming it here is what lets
# the deprecated `auto3d config.yaml` runner -- which is not a Typer command, and
# so dumped a raw traceback and exited 1 -- agree with them, and what lets both
# report something before they go.
EXIT_INTERRUPTED = 130


def exit_code_for(error: Exception) -> int:
    """Return the differentiated exit code for an exception (1 if unmapped)."""
    for exc_type, code in EXIT_CODES.items():
        if isinstance(error, exc_type):
            return code
    return 1


# Per-raise-site hints, keyed on (exception class, hint_key) rather than the
# class alone -- see get_error_hint. Each entry is the CLI-flag-bearing
# sentence that does not appear in the matching raise site's own message and
# `hint`, so the flag text lives in exactly one place instead of drifting across the
# CLI presentation layer and the engine/domain raise site.
#
# get_error_hint matches a key's class with isinstance, the same way
# exit_code_for above matches EXIT_CODES -- not exact-type equality -- so a
# keyed entry for a base class (none of GPUError/ConfigurationError has a
# subclass today, but ModelError does: ModelLoadError, NumericalError) still
# matches a raise site that uses the subclass.
_HINT_BY_KEY: dict[tuple[type, str], str] = {
    (GPUError, "gpu_unavailable"): "Pass --no-gpu to run on the CPU.",
    (GPUError, "gpu_index_out_of_range"): (
        "Pass a --gpu-idx within range, or --no-gpu to run on the CPU."
    ),
    (ConfigurationError, "output_exists"): (
        "Pass --force (-f) to overwrite, or -o for another output path."
    ),
    (ConfigurationError, "k_one_for_single_conformer"): (
        "Append --k=1 to keep one conformer per molecule."
    ),
    (ConfigurationError, "aimnet_rejected_input"): (
        "Choose another model with --engine; 'auto3d models list' shows what is available."
    ),
}


def get_error_hint(error: Auto3DError) -> str | None:
    """Get a helpful hint for an error.

    Three sources are tried in order; the first that has something to say
    wins:

    1. ``_HINT_BY_KEY``, matched on ``error.hint_key`` and ``isinstance(error,
       cls)`` (not an exact-type lookup), when ``hint_key`` is set and names
       an entry. Keys the hint on *why* a particular raise site fired, not
       only the exception class -- a bare ``GPUError`` hint cannot
       distinguish "no CUDA at all" from "index out of range", and the two
       want different flag advice (``--no-gpu`` vs. ``--gpu-idx``).
    2. The per-raise ``hint`` attribute, when set -- including when it is
       empty. The class hints below are broad guesses from the exception
       *type* alone, and a raise site that knows better must be able to say
       "nothing useful to add" as well as "say this instead". The
       end-of-run ``auto3d validate`` failure is the motivating case: it is
       an ``InputValidationError``, so it inherited "Run 'auto3d validate
       <file>' to check your input file", which is absurd advice to print
       right after that command already ran and showed exactly what is
       wrong.
    3. The per-class hint below, keyed on ``type(error)`` alone.

    Args:
        error: The error that occurred.

    Returns:
        Helpful hint string, or None.
    """
    hint_key = getattr(error, "hint_key", None)
    if hint_key is not None:
        keyed_hint = next(
            (
                v
                for (cls, key), v in _HINT_BY_KEY.items()
                if key == hint_key and isinstance(error, cls)
            ),
            None,
        )
        if keyed_hint is not None:
            return keyed_hint

    explicit_hint = getattr(error, "hint", None)
    if explicit_hint is not None:
        return explicit_hint or None

    if isinstance(error, ConfigurationError):
        return "Run 'auto3d config init' to generate a valid config file"

    if isinstance(error, FileFormatError):
        return "Supported formats: .smi, .sdf"

    if isinstance(error, InputValidationError):
        return "Run 'auto3d validate <file>' to check your input file"

    if isinstance(error, GPUError):
        return "Try --no-gpu to run on CPU, or check CUDA installation"

    if isinstance(error, DependencyError):
        dep = getattr(error, "dependency_name", "unknown")
        hints = {
            "openeye": "Install: conda install -c openeye openeye-toolkits",
            "torchani": "Install: pip install torchani",
            "ase": "Install: pip install ase",
            "aimnet": "Install: pip install aimnet",
        }
        return hints.get(dep, f"Install the missing dependency: {dep}")

    return None


def handle_error(error: Exception, verbose: int = 0, json_output: bool = False) -> None:
    """Handle an error with Rich formatting.

    Args:
        error: The error to handle.
        verbose: CLI verbosity level (the ``-v``/``--verbose`` count). At 0,
            a known ``Auto3DError`` still gets only its clean message + hint
            -- that panel *is* the intended, actionable presentation. Any
            value above 0 additionally prints a full traceback to stderr, so
            an internal failure (a bare ``KeyError('ID')`` from a missing SDF
            property, say) is debuggable without editing source.
        json_output: The command was invoked with ``--json``. The human panel
            below still goes to stderr -- diagnostics belong there and a
            terminal user must not lose them -- but stdout additionally gets a
            machine-readable failure document, so a caller that parses stdout
            gets a parseable answer on the failure path too instead of an
            empty stream. Emitted *before* ``SystemExit`` is raised, for the
            same reason ``execute_run`` emits its results document before
            ``_exit_if_incomplete``.
    """
    if json_output:
        emit_json(
            {
                "success": False,
                "error": str(error),
                "error_type": type(error).__name__,
                "hint": get_error_hint(error) if isinstance(error, Auto3DError) else None,
                "exit_code": exit_code_for(error),
            }
        )

    if isinstance(error, Auto3DError):
        error_type = type(error).__name__.replace("Error", " Error")
        hint = get_error_hint(error)

        content = f"[red]{escape_markup(str(error))}[/red]"
        if hint:
            content += f"\n\n[dim]{escape_markup(hint)}[/dim]"

        error_console.print(
            Panel(
                content,
                title=f"[red]{escape_markup(error_type)}[/red]",
                border_style="red",
            )
        )
    else:
        # Anything that isn't an Auto3DError is by definition unexpected --
        # an internal bug, not a recognized user-facing failure mode. Before
        # this fix the panel showed only `str(error)`, so a missing-property
        # KeyError rendered as a bare, unactionable 'ID'. Always name the
        # exception type and always point at --verbose, even at verbose=0:
        # the user has nothing to act on otherwise, and nothing worth
        # reporting in a bug (see get_error_hint's docstring for the
        # Auto3DError case, which already has a real hint).
        error_console.print(
            Panel(
                f"[red]{escape_markup(type(error).__name__)}: {escape_markup(str(error))}[/red]"
                "\n\n[dim]Run with -v/--verbose for a full traceback.[/dim]",
                title="[red]Unexpected Error[/red]",
                border_style="red",
            )
        )

    if verbose > 0:
        _traceback_console().print(
            Traceback.from_exception(type(error), error, error.__traceback__, width=200)
        )

    raise SystemExit(exit_code_for(error))


def job_directory_hint(path: str | Path | None, job_name: str | None) -> str | None:
    """Where this run's job directory is, as far as the CLI can know it.

    ``WorkflowOrchestrator`` builds the job directory as
    ``<input parent>/<input stem>_<job_name>`` and, when ``job_name`` is empty,
    invents a timestamp for it *inside its own private copy of the config*
    (``run()`` does ``replace(self.config)`` before ``_validate_input`` fills the
    name in). So the caller can name the directory exactly when it supplied
    ``--job-name``/``job_name:`` and can only name the pattern otherwise; this
    returns whichever of the two is true rather than guessing a timestamp or
    globbing for a directory that a *different* run may have left behind.

    Returns None when there is no input path to derive anything from.
    """
    if not path:
        return None
    input_path = Path(path)
    stem = f"{input_path.stem}_{job_name}" if job_name else f"{input_path.stem}_<timestamp>"
    return str(input_path.parent / stem)


def handle_interrupt(
    job_hint: str | None = None,
    batch: dict[str, int] | None = None,
    elapsed_seconds: float | None = None,
    json_output: bool = False,
) -> None:
    """Report what is known about a Ctrl-C'd run, then exit :data:`EXIT_INTERRUPTED`.

    ``KeyboardInterrupt``
    is a ``BaseException`` that bypasses ``execute_run``'s ``except Exception``
    and the legacy runner's equally, so without this panel the user would see a
    bare prompt with no idea
    how far the run got and no idea whether anything reached disk.

    Every field is optional and omitted when unknown, because the point of this
    panel is to state what is known and nothing else:

    Args:
        job_hint: Job directory (or the pattern it follows) from
            :func:`job_directory_hint`.
        batch: The most recent optimizer progress counts, if any arrived --
            ``{"converged", "active", "dropped", "step"}``. These describe the
            batch that was in the optimizer, not the whole run (see
            ``Auto3D.presentation.cli.progress.OptimizationDisplay``), and are labeled that
            way; claiming them as run totals would be the same defect this
            module's neighbors were just cleared of.
        elapsed_seconds: Wall-clock time before the signal arrived.
        json_output: When True, emit a structured JSON interruption document on
            ``document_stream()`` before printing the stderr panel and exiting.

    Raises:
        SystemExit: Always, with :data:`EXIT_INTERRUPTED`.
    """
    from Auto3D.presentation.cli.results import format_duration

    if json_output:
        payload: dict[str, Any] = {
            "success": False,
            "interrupted": True,
            "exit_code": EXIT_INTERRUPTED,
        }
        if elapsed_seconds is not None:
            payload["elapsed_seconds"] = elapsed_seconds
        if batch is not None:
            payload["batch"] = batch
        if job_hint is not None:
            payload["job_directory"] = job_hint
        emit_json(payload)

    lines = ["[yellow]Interrupted by the user (Ctrl-C).[/yellow]"]
    if elapsed_seconds is not None:
        lines.append(f"Ran for {format_duration(elapsed_seconds)} before the signal arrived.")
    if batch:
        lines.append(
            "\nOptimizer batch in flight: "
            f"[green]{batch.get('converged', 0)}[/green] converged, "
            f"[yellow]{batch.get('active', 0)}[/yellow] active, "
            f"[red]{batch.get('dropped', 0)}[/red] dropped, "
            f"at step {batch.get('step', 0)}."
            "\n[dim]Counts describe that batch, not the whole run.[/dim]"
        )
    if job_hint:
        lines.append(
            f"\nAnything already written is under the job directory:\n"
            f"  [cyan]{escape_markup(job_hint)}[/cyan]"
            "\n[dim]No output SDF is combined for an interrupted run.[/dim]"
        )

    error_console.print(
        Panel(
            "\n".join(lines),
            title="[yellow]Interrupted[/yellow]",
            border_style="yellow",
        )
    )
    raise SystemExit(EXIT_INTERRUPTED)
