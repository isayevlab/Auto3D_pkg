"""Unified Auto3D logging and progress-bar gating."""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Iterator
from typing import Final

LOGGER_ROOT: Final[str] = "Auto3D"


def get_logger(name: str) -> logging.Logger:
    """Return a logger rooted under the unified ``Auto3D`` hierarchy."""
    if name == LOGGER_ROOT or name.startswith(f"{LOGGER_ROOT}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_ROOT}.{name}")


def configure_logging(verbose: bool = False, quiet: bool = False) -> logging.Logger:
    """Configure the root ``Auto3D`` logger to emit diagnostics to stderr."""
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    root = logging.getLogger(LOGGER_ROOT)
    root.setLevel(level)

    if not root.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.NOTSET)
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)

    return root


def should_disable_progress_bars() -> bool:
    """Return True when progress bars should be suppressed (non-TTY or ``AUTO3D_PROGRESS=off``)."""
    if os.environ.get("AUTO3D_PROGRESS", "").strip().lower() == "off":
        return True
    stderr = sys.stderr
    isatty = getattr(stderr, "isatty", None)
    if stderr is None or isatty is None:
        return True
    return not bool(isatty())


@contextlib.contextmanager
def worker_progress_bars_off(enabled: bool = True) -> Iterator[None]:
    """Set ``AUTO3D_PROGRESS=off`` while the parent renders its own progress UI."""
    if not enabled:
        yield
        return
    previous = os.environ.get("AUTO3D_PROGRESS")
    os.environ["AUTO3D_PROGRESS"] = "off"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("AUTO3D_PROGRESS", None)
        else:
            os.environ["AUTO3D_PROGRESS"] = previous
