"""Lightweight stdlib-only multiprocess logging runtime (zero torch/rdkit/numpy/pydantic/rich)."""

from __future__ import annotations

import logging
import multiprocessing as mp
import queue as stdlib_queue
import signal
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as dist_version
from logging.handlers import QueueHandler
from multiprocessing.context import SpawnContext
from multiprocessing.managers import SyncManager
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from Auto3D.foundation.events import AdvisoryEvent, RunEvent
from Auto3D.foundation.logging import LOGGER_ROOT, get_logger
from Auto3D.foundation.process import QueueLike, exit_when_parent_dies, terminate_process

if TYPE_CHECKING:
    from Auto3D.foundation.config import Auto3DConfig

logger = get_logger(__name__)

_FILE_ONLY_ATTR: Final[str] = "_auto3d_file_only"
_LOG_QUEUE_MAXSIZE: Final[int] = 999

__all__ = [
    "DropOnFullQueueHandler",
    "RunLogger",
    "attach_worker_log_handler",
    "logger_process",
]


def _manager_initializer() -> None:
    """Ignore Ctrl-C in ``SyncManager`` so ``RunLogger.close`` can flush, while exiting with parent."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    exit_when_parent_dies()


def _package_version() -> str:
    try:
        return dist_version("Auto3D")
    except PackageNotFoundError:
        return "unknown"


class _SkipFileOnlyFilter(logging.Filter):
    """Exclude parent-originated records already written to parent stderr."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not bool(getattr(record, _FILE_ONLY_ATTR, False))


class _AdvisoryEventHandler(logging.Handler):
    """Best-effort handler emitting ``>= WARNING`` records as :class:`AdvisoryEvent`s."""

    def __init__(self, event_queue: QueueLike[RunEvent]) -> None:
        super().__init__(level=logging.WARNING)
        self._event_queue = event_queue

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "_auto3d_advisory_emitted", False):
            return
        try:
            event = AdvisoryEvent(
                level=record.levelname,
                message=record.getMessage(),
                source=record.name,
            )
            self._event_queue.put_nowait(event)
        except (stdlib_queue.Full, OSError, EOFError, BrokenPipeError, ValueError, RuntimeError):
            pass
        except Exception:
            pass


class DropOnFullQueueHandler(QueueHandler):
    """QueueHandler that drops records quietly on a full/closed queue instead of spamming stderr."""

    def __init__(
        self,
        queue: QueueLike[logging.LogRecord | None],
        *,
        file_only: bool = False,
    ) -> None:
        super().__init__(cast(Any, queue))
        self._file_only = file_only

    def prepare(self, record: logging.LogRecord) -> logging.LogRecord:
        prepared = cast(logging.LogRecord, super().prepare(record))
        if self._file_only:
            setattr(prepared, _FILE_ONLY_ATTR, True)
        return prepared

    def enqueue(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except Exception:
            pass


def attach_worker_log_handler(
    log_queue: QueueLike[logging.LogRecord | None],
    *,
    level: int = logging.INFO,
) -> DropOnFullQueueHandler:
    """Idempotently attach a single ``Auto3D`` queue handler in a spawned worker process."""
    root = logging.getLogger(LOGGER_ROOT)
    for existing in root.handlers:
        if isinstance(existing, DropOnFullQueueHandler) and existing.queue is log_queue:
            root.setLevel(level)
            return existing
    handler = DropOnFullQueueHandler(log_queue, file_only=False)
    root.addHandler(handler)
    root.setLevel(level)
    return handler


def logger_process(
    log_queue: QueueLike[logging.LogRecord | None],
    log_path: str,
    log_level: int = logging.INFO,
    mirror_stderr: bool = True,
    event_queue: QueueLike[RunEvent] | None = None,
) -> None:
    """Child process writing log records to ``log_path`` and either stderr or ``event_queue``.

    When ``mirror_stderr=True`` (headless / plain / JSON / quiet runs), worker warnings
    and errors are mirrored to ``sys.stderr``. When ``mirror_stderr=False`` (live Rich
    dashboard / Textual TUI), raw stderr output is suppressed and records at
    ``>= logging.WARNING`` are forwarded onto ``event_queue`` as :class:`AdvisoryEvent`s.
    """
    exit_when_parent_dies()

    sink = logging.getLogger(f"{LOGGER_ROOT}._log_sink")
    sink.propagate = False
    sink.setLevel(log_level)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(log_level)
    sink.addHandler(file_handler)

    extra_handler: logging.Handler | None = None
    if mirror_stderr:
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setLevel(logging.WARNING)
        stderr_handler.addFilter(_SkipFileOnlyFilter())
        sink.addHandler(stderr_handler)
        extra_handler = stderr_handler
    elif event_queue is not None:
        advisory_handler = _AdvisoryEventHandler(event_queue)
        advisory_handler.addFilter(_SkipFileOnlyFilter())
        sink.addHandler(advisory_handler)
        extra_handler = advisory_handler

    try:
        while True:
            record = log_queue.get()
            if record is None:
                break
            sink.handle(record)
    except KeyboardInterrupt:
        raise SystemExit(130)
    finally:
        sink.removeHandler(file_handler)
        file_handler.close()
        if extra_handler is not None:
            sink.removeHandler(extra_handler)
            extra_handler.close()


class RunLogger:
    """Context manager owning ``logger_process`` and a single parent ``Auto3D`` queue handler."""

    def __init__(
        self,
        log_path: Path | str,
        *,
        log_level: int = logging.INFO,
        log_queue: QueueLike[logging.LogRecord | None] | None = None,
        mirror_stderr: bool = True,
        event_queue: QueueLike[RunEvent] | None = None,
        mp_context: SpawnContext | None = None,
        sentinel_timeout: float = 5.0,
        join_timeout: float = 10.0,
    ) -> None:
        self._log_path = Path(log_path)
        self._log_level = log_level
        self._external_queue = log_queue
        self._mirror_stderr = mirror_stderr
        self._event_queue = event_queue
        self._mp_context: SpawnContext = (
            mp.get_context("spawn") if mp_context is None else mp_context
        )
        self._sentinel_timeout = sentinel_timeout
        self._join_timeout = join_timeout

        self._owned_manager: SyncManager | None = None
        self._queue: QueueLike[logging.LogRecord | None] | None = None
        self._proc: BaseProcess | None = None
        self._handler: DropOnFullQueueHandler | None = None
        self._suppressed_stderr_handlers: list[logging.Handler] = []
        self._previous_level: int | None = None

    @property
    def queue(self) -> QueueLike[logging.LogRecord | None]:
        """Active logging queue shared with worker processes."""
        if self._queue is None:
            raise RuntimeError("RunLogger has not been started; enter it as a context manager.")
        return self._queue

    def __enter__(self) -> RunLogger:
        try:
            if self._external_queue is not None:
                self._queue = self._external_queue
            else:
                manager = SyncManager(ctx=self._mp_context)
                manager.start(initializer=_manager_initializer)
                self._owned_manager = manager
                self._queue = manager.Queue(_LOG_QUEUE_MAXSIZE)

            proc = self._mp_context.Process(
                target=logger_process,
                args=(self._queue, str(self._log_path), self._log_level),
                kwargs={
                    "mirror_stderr": self._mirror_stderr,
                    "event_queue": self._event_queue,
                },
                daemon=True,
            )
            proc.start()
            self._proc = proc

            root = logging.getLogger(LOGGER_ROOT)
            self._previous_level = root.level
            if not self._mirror_stderr:
                for handler in list(root.handlers):
                    if isinstance(handler, logging.StreamHandler) and not isinstance(
                        handler, logging.FileHandler
                    ):
                        stream = getattr(handler, "stream", None)
                        if stream is sys.stderr or getattr(stream, "closed", False):
                            root.removeHandler(handler)
                            self._suppressed_stderr_handlers.append(handler)
            self._handler = DropOnFullQueueHandler(self._queue, file_only=True)
            root.addHandler(self._handler)
            if root.level == logging.NOTSET or root.level > self._log_level:
                root.setLevel(self._log_level)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def log_banner(self, config: Auto3DConfig) -> None:
        """Emit startup banner and active configuration snapshot to the run log."""
        ver = _package_version()
        logger.info("Auto3D %s // Generating low-energy 3D conformers", ver)
        logger.info("=" * 80)
        for key, value in config.model_dump(mode="json").items():
            logger.info("%s: %s", key, value)
        logger.info("=" * 80)

    def close(self) -> None:
        """Detach parent handler, flush ``logger_process`` with a timed sentinel, and clean up."""
        root = logging.getLogger(LOGGER_ROOT)
        if self._handler is not None:
            root.removeHandler(self._handler)
            self._handler = None
        if self._suppressed_stderr_handlers:
            for handler in self._suppressed_stderr_handlers:
                root.addHandler(handler)
            self._suppressed_stderr_handlers.clear()
        if self._previous_level is not None:
            root.setLevel(self._previous_level)
            self._previous_level = None

        if self._queue is not None and self._proc is not None and self._proc.is_alive():
            try:
                self._queue.put(None, timeout=self._sentinel_timeout)
            except Exception:
                logger.warning("Failed to enqueue logger shutdown sentinel.")

        if self._proc is not None:
            self._proc.join(timeout=self._join_timeout)
            if self._proc.is_alive():
                terminate_process(self._proc)
            self._proc = None

        if self._owned_manager is not None:
            try:
                self._owned_manager.shutdown()
            except Exception:
                logger.warning("RunLogger SyncManager shutdown failed.")
            self._owned_manager = None

        self._queue = None
