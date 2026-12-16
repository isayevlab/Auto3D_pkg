"""Unified Auto3D logging configuration."""

from __future__ import annotations

import logging
import sys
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
