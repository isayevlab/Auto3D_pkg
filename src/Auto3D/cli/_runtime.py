"""Shared CLI command execution runtime, signal handling, and workflow exit-code policy."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import typer

from Auto3D.cli.errors import (
    EXIT_OPTIMIZATION,
    EXIT_PARTIAL,
    EXIT_SUCCESS,
    EXIT_TERMINATED,
    handle_error,
    handle_interrupt,
    handle_termination,
)
from Auto3D.cli.output import suppress_foreign_stdout
from Auto3D.foundation.logging import configure_logging
from Auto3D.foundation.process import sigterm_raises


@contextlib.contextmanager
def offline_mode(enabled: bool) -> Iterator[None]:
    """Temporarily set ``AUTO3D_OFFLINE=1`` while ``--offline`` is active."""
    if not enabled:
        yield
        return
    previous = os.environ.get("AUTO3D_OFFLINE")
    os.environ["AUTO3D_OFFLINE"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AUTO3D_OFFLINE", None)
        else:
            os.environ["AUTO3D_OFFLINE"] = previous


def exit_code_for_workflow(
    n_succeeded: int,
    n_failed_or_skipped: int,
    *,
    total_failure_code: int = EXIT_OPTIMIZATION,
) -> int:
    """Map workflow success/failure counts to ``0``, ``EXIT_PARTIAL`` (6), or ``7``."""
    if n_failed_or_skipped <= 0:
        return EXIT_SUCCESS
    if n_succeeded > 0:
        return EXIT_PARTIAL
    return total_failure_code


@dataclass
class CommandContext:
    """Mutable per-command state for elapsed timing, live stats, and error/signal context."""

    command: str
    started: float = field(default_factory=time.monotonic)
    job_hint: str | None = None
    stats_provider: Callable[[], dict[str, Any] | None] | None = None
    suppress_error_hint: bool = False
    json_emitted: bool = False

    @property
    def elapsed_seconds(self) -> float:
        """Wall-clock seconds elapsed since the command began."""
        return time.monotonic() - self.started


@contextlib.contextmanager
def run_cli_command(
    command: str,
    *,
    verbose: bool = False,
    quiet: bool = False,
    json_output: bool = False,
    offline: bool = False,
) -> Iterator[CommandContext]:
    """Unified execution guard for Auto3D CLI commands.

    Configures logging, isolates foreign stdout, arms ``SIGTERM`` -> exit 143 via
    :func:`sigterm_raises`, and routes interrupts, terminations, and unhandled
    exceptions through the unified CLI error envelope.
    """
    ctx = CommandContext(command=command)
    configure_logging(verbose=verbose, quiet=quiet)

    with (
        sigterm_raises(),
        suppress_foreign_stdout(quiet=quiet, json_output=json_output),
        offline_mode(offline),
    ):
        try:
            yield ctx
        except KeyboardInterrupt:
            stats = ctx.stats_provider() if ctx.stats_provider is not None else None
            handle_interrupt(
                command=command,
                stats=stats,
                job_dir=ctx.job_hint,
                elapsed_seconds=ctx.elapsed_seconds,
                json_output=json_output and not ctx.json_emitted,
                verbose=verbose,
            )
        except SystemExit as exc:
            if exc.code == EXIT_TERMINATED:
                stats = ctx.stats_provider() if ctx.stats_provider is not None else None
                handle_termination(
                    command=command,
                    stats=stats,
                    job_dir=ctx.job_hint,
                    elapsed_seconds=ctx.elapsed_seconds,
                    json_output=json_output and not ctx.json_emitted,
                    verbose=verbose,
                )
            raise
        except typer.Exit:
            raise
        except Exception as exc:
            handle_error(
                exc,
                command=command,
                verbose=verbose,
                json_output=json_output and not ctx.json_emitted,
                suppress_hint=ctx.suppress_error_hint,
            )


__all__ = [
    "CommandContext",
    "exit_code_for_workflow",
    "offline_mode",
    "run_cli_command",
]
