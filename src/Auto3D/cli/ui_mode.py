"""CLI UI mode resolution (live/plain/quiet/json) and log capture for Rich Live dashboards."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Callable, Iterator, Mapping
from enum import StrEnum
from typing import Final, Literal, TypeAlias

from Auto3D.foundation.events import AdvisoryEvent
from Auto3D.foundation.logging import LOGGER_ROOT

_PROGRESS_ON_VALUES: Final[frozenset[str]] = frozenset({"on", "1", "true", "yes"})
_PROGRESS_OFF_VALUES: Final[frozenset[str]] = frozenset({"off", "0", "false", "no"})
_CI_TRUTHY_VALUES: Final[frozenset[str]] = frozenset({"true", "1", "yes"})

ProgressMode: TypeAlias = Literal["auto", "on", "off"]


class UiMode(StrEnum):
    """Resolved output and progress display mode for a CLI invocation."""

    LIVE = "live"
    PLAIN = "plain"
    QUIET = "quiet"
    JSON = "json"


class ProgressOptionMode(StrEnum):
    """Typer-friendly choice enum for ``--progress [auto|on|off]``."""

    AUTO = "auto"
    ON = "on"
    OFF = "off"


def resolve_ui_mode(
    *,
    json_output: bool,
    quiet: bool,
    progress: ProgressMode | ProgressOptionMode = "auto",
    is_tty: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> UiMode:
    """Resolve the active :class:`UiMode` from flags, TTY state, and environment variables."""
    if json_output:
        return UiMode.JSON
    if quiet:
        return UiMode.QUIET

    mode_str = progress.value if isinstance(progress, ProgressOptionMode) else str(progress).lower()
    if mode_str == "off":
        return UiMode.PLAIN
    if mode_str == "on":
        return UiMode.LIVE

    environ = os.environ if env is None else env
    override = environ.get("AUTO3D_PROGRESS", "").strip().lower()
    if override in _PROGRESS_OFF_VALUES:
        return UiMode.PLAIN
    if override in _PROGRESS_ON_VALUES:
        return UiMode.LIVE

    if environ.get("TERM", "").strip().lower() == "dumb":
        return UiMode.PLAIN
    if environ.get("CI", "").strip().lower() in _CI_TRUTHY_VALUES:
        return UiMode.PLAIN

    if is_tty is None:
        stderr = sys.stderr
        isatty_fn = getattr(stderr, "isatty", None)
        tty = bool(isatty_fn()) if (stderr is not None and isatty_fn is not None) else False
    else:
        tty = bool(is_tty)

    return UiMode.LIVE if tty else UiMode.PLAIN


class DashboardLogHandler(logging.Handler):
    """Forwards parent ``Auto3D`` log records into a live dashboard as :class:`AdvisoryEvent`s."""

    def __init__(
        self,
        on_advisory: Callable[[AdvisoryEvent], None],
        *,
        verbose: bool = False,
    ) -> None:
        super().__init__(level=logging.INFO if verbose else logging.WARNING)
        self._on_advisory = on_advisory

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "_auto3d_advisory_emitted", False):
            return
        try:
            self._on_advisory(
                AdvisoryEvent(
                    level=record.levelname,
                    message=record.getMessage(),
                    source=record.name,
                )
            )
        except Exception:
            pass


@contextlib.contextmanager
def capture_logs_for_dashboard(
    on_advisory: Callable[[AdvisoryEvent], None],
    *,
    verbose: bool = False,
) -> Iterator[None]:
    """Swap parent ``Auto3D`` stderr ``StreamHandler``s for :class:`DashboardLogHandler`.

    Prevents parent-process log writes from tearing Rich ``Live`` frames while keeping
    all warning/error (and ``INFO`` under ``verbose``) diagnostics visible inside the
    dashboard's advisory buffer.
    """
    root = logging.getLogger(LOGGER_ROOT)
    removed: list[logging.Handler] = []
    for handler in list(root.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            stream = getattr(handler, "stream", None)
            if stream is sys.stderr or getattr(stream, "closed", False):
                root.removeHandler(handler)
                removed.append(handler)

    dashboard_handler = DashboardLogHandler(on_advisory, verbose=verbose)
    root.addHandler(dashboard_handler)
    try:
        yield
    finally:
        root.removeHandler(dashboard_handler)
        dashboard_handler.close()
        for handler in removed:
            root.addHandler(handler)


__all__ = [
    "DashboardLogHandler",
    "ProgressMode",
    "ProgressOptionMode",
    "UiMode",
    "capture_logs_for_dashboard",
    "resolve_ui_mode",
]
