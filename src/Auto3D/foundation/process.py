"""Stdlib-only process lifecycle primitives and queue protocol.

Imports only pure-stdlib :mod:`Auto3D.foundation.constants` so ``SyncManager``
server processes unpickling :func:`exit_when_parent_dies` never drag in heavier
package modules.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import threading
from collections.abc import Iterator
from multiprocessing.process import BaseProcess
from typing import Protocol, TypeVar

from Auto3D.foundation.constants import EXIT_TERMINATED

T = TypeVar("T")

_PR_SET_PDEATHSIG = 1

_logger = logging.getLogger("Auto3D.foundation.process")


class QueueLike(Protocol[T]):
    """Structural typing protocol satisfied by stdlib, multiprocessing, and Manager queues."""

    def put(self, item: T, /, block: bool = True, timeout: float | None = None) -> None: ...

    def put_nowait(self, item: T, /) -> None: ...

    def get(self, block: bool = True, timeout: float | None = None) -> T: ...

    def get_nowait(self) -> T: ...


def exit_when_parent_dies() -> None:
    """Ensure a child worker terminates if its parent process dies.

    Arms Linux ``prctl(PR_SET_PDEATHSIG, SIGTERM)`` via ``ctypes.CDLL(None)``
    (compatible with both glibc and musl) and starts a portable daemon watchdog
    blocking on ``multiprocessing.parent_process().join()`` -> ``os._exit(143)``.
    No-op when invoked in a process without a multiprocessing parent.
    """
    parent = multiprocessing.parent_process()
    if parent is None:
        return

    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None)
            prctl = libc.prctl
            prctl.argtypes = [
                ctypes.c_int,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
            ]
            prctl.restype = ctypes.c_int
            rc = int(prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0))
            if rc != 0:
                _logger.debug(
                    "prctl(PR_SET_PDEATHSIG) returned %d; relying on parent-sentinel watchdog.",
                    rc,
                )
        except Exception:
            _logger.debug(
                "prctl(PR_SET_PDEATHSIG) unavailable; relying on parent-sentinel watchdog.",
                exc_info=True,
            )

    def _watch() -> None:
        parent.join()
        os._exit(EXIT_TERMINATED)

    threading.Thread(target=_watch, name="auto3d-parent-watchdog", daemon=True).start()


def terminate_process(
    proc: BaseProcess,
    *,
    term_timeout: float = 5.0,
    kill_timeout: float = 5.0,
) -> None:
    """Send SIGTERM to ``proc``, escalating to SIGKILL if it stays alive."""
    if not proc.is_alive():
        return
    proc.terminate()
    proc.join(timeout=term_timeout)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=kill_timeout)


def _raise_on_sigterm(_signum: int, _frame: object) -> None:
    sys.exit(EXIT_TERMINATED)


@contextlib.contextmanager
def sigterm_raises() -> Iterator[None]:
    """Turn SIGTERM into ``SystemExit(143)`` so ``finally`` cleanup blocks run.

    Installs the handler only on the main thread and only when SIGTERM is at
    its default disposition (``SIG_DFL``), restoring the prior disposition on exit.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous = signal.getsignal(signal.SIGTERM)
    if previous != signal.SIG_DFL:
        yield
        return

    signal.signal(signal.SIGTERM, _raise_on_sigterm)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)
