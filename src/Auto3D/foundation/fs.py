"""Crash-safe atomic file writes and output path guards."""

from __future__ import annotations

import os
import stat
import tempfile
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from Auto3D.foundation.exceptions import InputValidationError, OutputExistsError

_UMASK_LOCK = threading.Lock()


def _current_umask() -> int:
    """Return the process umask without mutating global state on Linux."""
    try:
        with open("/proc/self/status", "rb") as status_file:
            for line in status_file:
                if line.startswith(b"Umask:"):
                    return int(line.split(b":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    with _UMASK_LOCK:
        mask = os.umask(0)
        os.umask(mask)
    return mask


@contextmanager
def atomic_write_path(
    target: str | Path,
    *,
    suffix: str | None = None,
) -> Iterator[Path]:
    """Yield a sibling temp path, then atomically replace ``target`` on clean exit.

    Auto-creates missing parent directories, resolves the parent directory via
    ``os.path.realpath`` (never ``abspath`` first, avoiding ``EXDEV`` across
    symlinked mount points), preserves the target's permission bits (stripping
    special bits) or applies ``0o666 & ~umask`` for new files right before the
    atomic replace, and unlinks the staging file on any ``BaseException``.
    """
    target_str = os.fspath(target)
    parent = os.path.dirname(target_str) or "."
    Path(parent).mkdir(parents=True, exist_ok=True)
    directory = os.path.realpath(parent)
    fd, tmp_str = tempfile.mkstemp(suffix=suffix, dir=directory)
    os.close(fd)

    mode: int | None
    try:
        mode = stat.S_IMODE(os.stat(target_str).st_mode) & 0o777
    except FileNotFoundError:
        mode = (0o666 & ~_current_umask()) & 0o777
    except OSError:
        mode = None

    try:
        yield Path(tmp_str)
        if mode is not None:
            try:
                os.chmod(tmp_str, mode & 0o777)
            except OSError:
                pass
        os.replace(tmp_str, target_str)
    except BaseException:
        try:
            os.unlink(tmp_str)
        except OSError:
            pass
        raise


def is_same_path(a: str | Path, b: str | Path) -> bool:
    """Return True if ``a`` and ``b`` resolve to the same file or path.

    Combines ``os.path.realpath`` (works before output exists) with
    ``os.path.samefile`` (catches hardlinks and case-insensitive filesystems).
    """
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    if os.path.exists(a) and os.path.exists(b):
        try:
            return os.path.samefile(a, b)
        except OSError:
            return False
    return False


def check_output_not_input(input_path: str | Path, output_path: str | Path) -> None:
    """Refuse writing output onto the input file, even when ``overwrite=True``."""
    if is_same_path(input_path, output_path):
        raise InputValidationError(
            f"Output path {str(output_path)!r} resolves to the same file as input "
            f"{str(input_path)!r}; choose a different output path."
        )


def check_output_overwrite(output_path: str | Path, *, overwrite: bool = False) -> None:
    """Raise :class:`OutputExistsError` if ``output_path`` exists and ``overwrite`` is False."""
    if not overwrite and os.path.lexists(output_path):
        raise OutputExistsError(Path(output_path))


def derive_output_path(input_path: str | Path, label: str, suffix: str) -> Path:
    """Derive ``<dir>/<stem>_<label><suffix>`` next to ``input_path``."""
    src = Path(input_path)
    ext = suffix if not suffix or suffix.startswith(".") else f".{suffix}"
    stem = f"{src.stem}_{label}" if label else src.stem
    return src.parent / f"{stem}{ext}"
