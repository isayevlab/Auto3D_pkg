"""Unified Auto3D logging and progress-bar gating."""

from __future__ import annotations

import logging
import os
import sys
from typing import Final

LOGGER_ROOT: Final[str] = "Auto3D"

_PROGRESS_ON_VALUES: Final[frozenset[str]] = frozenset({"on", "1", "true", "yes"})
_PROGRESS_OFF_VALUES: Final[frozenset[str]] = frozenset({"off", "0", "false", "no"})
_CI_TRUTHY_VALUES: Final[frozenset[str]] = frozenset({"true", "1", "yes"})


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

    has_stream = False
    for existing in list(root.handlers):
        if isinstance(existing, logging.StreamHandler) and not isinstance(
            existing, logging.FileHandler
        ):
            stream = getattr(existing, "stream", None)
            if stream is None or getattr(stream, "closed", False):
                root.removeHandler(existing)
                continue
            has_stream = True
            if stream is not sys.stderr:
                try:
                    existing.setStream(sys.stderr)
                except ValueError:
                    existing.stream = sys.stderr

    if not root.handlers and not has_stream:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.NOTSET)
        handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)

    return root


def should_disable_progress_bars() -> bool:
    """Return True when progress displays should be suppressed.

    Explicit ``AUTO3D_PROGRESS=on|1|true`` forces progress on; ``off|0|false``
    forces it off. Otherwise progress is disabled on ``TERM=dumb``, in CI
    environments (``CI=true|1``), or when stderr is not a TTY.
    """
    override = os.environ.get("AUTO3D_PROGRESS", "").strip().lower()
    if override in _PROGRESS_ON_VALUES:
        return False
    if override in _PROGRESS_OFF_VALUES:
        return True
    if os.environ.get("TERM", "").strip().lower() == "dumb":
        return True
    if os.environ.get("CI", "").strip().lower() in _CI_TRUTHY_VALUES:
        return True
    stderr = sys.stderr
    isatty = getattr(stderr, "isatty", None)
    if stderr is None or isatty is None:
        return True
    return not bool(isatty())
