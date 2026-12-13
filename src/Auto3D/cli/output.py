"""Stream containment, stdout reservation, JSON emission, and Rich display helpers."""

from __future__ import annotations

import contextlib
import io
import json
import sys
from collections.abc import Iterator
from typing import IO, TYPE_CHECKING, Any, TextIO

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from Auto3D.io.results import ConformerResult

_real_stdout: IO[str] | None = None


def document_stream() -> IO[str]:
    """Return the reserved stdout stream for Auto3D output (resolved per call)."""
    return _real_stdout if _real_stdout is not None else sys.stdout


@contextlib.contextmanager
def reserve_stdout() -> Iterator[None]:
    """Reserve stdout for Auto3D output by redirecting foreign ``sys.stdout`` writes to stderr.

    Re-entrant: nested activations yield without replacing the outermost real stdout.
    """
    global _real_stdout
    if _real_stdout is not None:
        yield
        return
    _real_stdout = sys.stdout
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        _real_stdout = None


@contextlib.contextmanager
def suppress_foreign_stdout(enabled: bool = True) -> Iterator[None]:
    """Capture third-party stdout writes under ``--quiet`` and flush them to stderr on failure."""
    if not enabled:
        yield
        return

    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            yield
    except BaseException:
        held = captured.getvalue()
        if held:
            sys.stderr.write(held)
            sys.stderr.flush()
        raise


class _DocumentStream(io.TextIOBase, TextIO):
    """Dynamic text stream delegating every write to :func:`document_stream`."""

    def write(self, s: str) -> int:
        return document_stream().write(s)

    def flush(self) -> None:
        stream = document_stream()
        if not getattr(stream, "closed", False):
            stream.flush()

    def isatty(self) -> bool:
        stream = document_stream()
        isatty_fn = getattr(stream, "isatty", None)
        return bool(isatty_fn()) if isatty_fn is not None else False

    def writable(self) -> bool:
        return True

    def close(self) -> None:
        """No-op: this wrapper does not own the underlying stdout stream."""


def emit_json(payload: Any) -> None:
    """Write ``payload`` as plain, uncolored JSON to :func:`document_stream`."""
    stream = document_stream()
    stream.write(json.dumps(payload, indent=2))
    stream.write("\n")
    stream.flush()


def create_console() -> Console:
    """Build the primary stdout Rich console bound to :class:`_DocumentStream`."""
    stream = _DocumentStream()
    force_terminal = False if not stream.isatty() else None
    return Console(
        file=stream,
        force_terminal=force_terminal,
        highlight=True,
        emoji=False,
    )


console = create_console()
error_console = Console(stderr=True, highlight=True, emoji=False)


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable string."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    parts: list[str] = []
    if hours > 0:
        parts.append(f"{hours}h")
    if minutes > 0:
        parts.append(f"{minutes}m")
    if secs > 0 or not parts:
        parts.append(f"{secs}s")
    return " ".join(parts)


def print_banner(input_path: str, engine: str, device_info: str, selection_info: str) -> None:
    """Print the run startup configuration panel with all dynamic fields Rich-escaped."""
    import Auto3D

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Input:", f"[cyan]{escape_markup(input_path)}[/cyan]")
    grid.add_row("Engine:", escape_markup(engine))
    grid.add_row("Device:", escape_markup(device_info))
    grid.add_row("Selection:", escape_markup(selection_info))

    console.print(
        Panel(
            grid,
            title=f"[bold]Auto3D v{escape_markup(str(Auto3D.__version__))}[/bold]",
            border_style="blue",
        )
    )


def print_success(message: str | Text) -> None:
    """Print a success line to stdout with dynamic strings Rich-escaped."""
    if isinstance(message, Text):
        console.print(Text.assemble(("✓ ", "green"), message))
    else:
        console.print(f"[green]✓[/green] {escape_markup(message)}")


def print_warning(message: str) -> None:
    """Print a warning line to stderr with Rich markup escaped."""
    error_console.print(f"[yellow]⚠[/yellow] {escape_markup(message)}")


def print_result_summary(result: ConformerResult, *, verbose: bool = False) -> None:
    """Render a conformer-generation summary panel and optional per-molecule failure table."""
    failed_count = len(result.failures)
    output_label = str(result.output_path) if result.output_path is not None else "N/A"

    stats = Table.grid(padding=(0, 2))
    stats.add_column(style="bold")
    stats.add_column()
    stats.add_row("Molecules:", f"[green]{result.n_molecules}[/green] succeeded")
    if failed_count > 0:
        stats.add_row("", f"[red]{failed_count}[/red] failed")
    stats.add_row("Conformers:", f"{result.n_conformers} generated")
    stats.add_row("Output:", f"[cyan]{escape_markup(output_label)}[/cyan]")
    stats.add_row("Time:", format_duration(result.elapsed_seconds))

    border_style = "green" if failed_count == 0 else "yellow"
    title_style = "bold green" if failed_count == 0 else "bold yellow"
    console.print(
        Panel(stats, title=f"[{title_style}]Results[/{title_style}]", border_style=border_style)
    )

    if not result.failures:
        return

    console.print(f"\n[yellow]Warning: {failed_count} molecule(s) failed[/yellow]")
    if verbose:
        table = Table(show_header=True, header_style="bold")
        table.add_column("Molecule")
        table.add_column("Reason")
        for failure in result.failures[:20]:
            table.add_row(escape_markup(failure.id), f"[dim]{escape_markup(failure.reason)}[/dim]")
        if failed_count > 20:
            table.add_row("...", f"[dim]+{failed_count - 20} more[/dim]")
        console.print(table)
    else:
        console.print("[dim]Run with -v/--verbose to see failed molecule details.[/dim]")
