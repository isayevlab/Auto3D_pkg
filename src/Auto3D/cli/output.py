"""Stream containment, stdout reservation, strict JSON emission, and dynamic Rich consoles."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
from collections.abc import Iterator
from typing import IO, Any, Final, TextIO

from rich.console import Console, ConsoleDimensions
from rich.markup import escape as escape_markup
from rich.text import Text

DEFAULT_NON_TTY_WIDTH: Final[int] = 200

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
def restore_stdout() -> Iterator[None]:
    """Temporarily restore real ``sys.stdout`` (used when launching an interactive TUI)."""
    if _real_stdout is None:
        yield
        return
    with contextlib.redirect_stdout(_real_stdout):
        yield


@contextlib.contextmanager
def suppress_foreign_stdout(
    enabled: bool | None = None,
    *,
    quiet: bool = False,
    json_output: bool = False,
) -> Iterator[None]:
    """Contain third-party ``sys.stdout`` writes cleanly across quiet and JSON runs.

    - Under ``quiet`` (or legacy ``enabled=True``): buffer foreign stdout and flush to
      stderr only if an exception escapes.
    - Under ``json_output`` without ``quiet``: ensure ``reserve_stdout()`` is active so
      foreign prints go to stderr rather than corrupting stdout JSON.
    """
    should_suppress = enabled if enabled is not None else quiet
    if should_suppress:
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
        return

    if json_output:
        with reserve_stdout():
            yield
        return

    yield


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


class DynamicConsole(Console):
    """Rich Console that resolves terminal mode, NO_COLOR/FORCE_COLOR, and non-TTY width live."""

    def __init__(
        self,
        *,
        stderr: bool = False,
        non_tty_width: int = DEFAULT_NON_TTY_WIDTH,
        width: int | None = None,
    ) -> None:
        self._non_tty_width = non_tty_width
        super().__init__(
            file=None if stderr else _DocumentStream(),
            stderr=stderr,
            force_terminal=None,
            width=width,
            highlight=True,
            emoji=False,
        )

    def _sync_color_env(self) -> None:
        no_color = self._environ.get("NO_COLOR", "") != ""
        self.no_color = no_color
        self._color_system = None if no_color else self._detect_color_system()

    @property
    def size(self) -> ConsoleDimensions:
        if self._width is None and not self.is_terminal:
            columns = self._environ.get("COLUMNS")
            if columns is None or not columns.isdigit():
                lines = self._environ.get("LINES")
                height = int(lines) if (lines is not None and lines.isdigit()) else 25
                return ConsoleDimensions(self._non_tty_width, height)
        return super().size

    @size.setter
    def size(self, new_size: tuple[int, int]) -> None:
        self._width, self._height = new_size

    def print(self, *objects: Any, **kwargs: Any) -> None:
        self._sync_color_env()
        super().print(*objects, **kwargs)


def create_console(*, width: int | None = None) -> Console:
    """Build a dynamic stdout Rich console bound to :class:`_DocumentStream`."""
    return DynamicConsole(stderr=False, width=width)


def create_error_console(*, width: int | None = None) -> Console:
    """Build a dynamic stderr Rich console."""
    return DynamicConsole(stderr=True, width=width)


console: Console = create_console()
error_console: Console = create_error_console()


def emit_json(payload: Any) -> None:
    """Write ``payload`` as strict RFC-8259 uncolored JSON to :func:`document_stream`."""
    rendered = json.dumps(payload, indent=2, allow_nan=False)
    stream = document_stream()
    stream.write(rendered)
    stream.write("\n")
    stream.flush()


def format_duration(seconds: float) -> str:
    """Format elapsed seconds into a compact human-readable duration."""
    try:
        val = float(seconds)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(val):
        return "--"
    clamped = max(0.0, val)
    if clamped < 10.0:
        return f"{clamped:.2f}s"
    if clamped < 60.0:
        return f"{clamped:.1f}s"
    total = int(clamped)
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


def is_color_disabled() -> bool:
    """Return True when ``NO_COLOR`` is set in the process environment."""
    return os.environ.get("NO_COLOR", "") != ""


def print_success(message: str | Text) -> None:
    """Print a success line to stdout (document stream) with dynamic text escaped."""
    if isinstance(message, Text):
        console.print(Text.assemble(("✓ ", "green"), message))
    else:
        console.print(f"[green]✓[/green] {escape_markup(message)}")


def print_info(message: str | Text) -> None:
    """Print an informational diagnostic line to stderr with dynamic text escaped."""
    if isinstance(message, Text):
        error_console.print(Text.assemble(("ℹ ", "cyan"), message))
    else:
        error_console.print(f"[cyan]ℹ[/cyan] {escape_markup(message)}")


def print_warning(message: str | Text) -> None:
    """Print a warning diagnostic line to stderr with dynamic text escaped."""
    if isinstance(message, Text):
        error_console.print(Text.assemble(("⚠ ", "yellow"), message))
    else:
        error_console.print(f"[yellow]⚠[/yellow] {escape_markup(message)}")


def print_error(message: str | Text) -> None:
    """Print an error diagnostic line to stderr with dynamic text escaped."""
    if isinstance(message, Text):
        error_console.print(Text.assemble(("✗ ", "red"), message))
    else:
        error_console.print(f"[red]✗[/red] {escape_markup(message)}")


__all__ = [
    "DEFAULT_NON_TTY_WIDTH",
    "DynamicConsole",
    "console",
    "create_console",
    "create_error_console",
    "document_stream",
    "emit_json",
    "error_console",
    "escape_markup",
    "format_duration",
    "is_color_disabled",
    "print_error",
    "print_info",
    "print_success",
    "print_warning",
    "reserve_stdout",
    "restore_stdout",
    "suppress_foreign_stdout",
]
