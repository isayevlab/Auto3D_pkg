"""Standalone multiprocess worker supervisor (zero mixins, zero boolean handoff flags)."""

from __future__ import annotations

import contextlib
import queue as stdlib_queue
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, Any, Final

from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.process import QueueLike, terminate_process

if TYPE_CHECKING:
    from Auto3D.io.results import ProgressEvent

logger = get_logger(__name__)

DEFAULT_ABNORMAL_EXIT_TIMEOUT: Final[float] = 600.0
DEFAULT_POLL_INTERVAL: Final[float] = 0.2
DEFAULT_TERMINATE_TIMEOUT: Final[float] = 5.0


@dataclass(frozen=True, slots=True)
class SupervisionReport:
    """Exit codes and recovery flags recorded while supervising a producer/consumer pool."""

    producer_exitcode: int | None
    consumer_exitcodes: tuple[int | None, ...]
    timed_out: bool
    aborted_producer: bool


def _emit_progress(
    event: ProgressEvent,
    callback: Callable[[ProgressEvent], None] | None,
) -> None:
    if callback is None:
        return
    try:
        callback(event)
    except Exception:
        logger.debug("Progress callback failed for event %r", event, exc_info=True)


def _top_up_sentinels(chunk_queue: QueueLike[Any], count: int) -> None:
    with contextlib.suppress(OSError, EOFError, BrokenPipeError):
        for _ in range(count):
            chunk_queue.put(None)


class WorkerSupervisor:
    """Supervises one producer and N consumer workers over a shared chunk queue.

    Handles reverse abort (all consumers dead while producer runs), sentinel top-up
    on abnormal producer exit, bounded escalation for wedged consumers after a
    signal-killed producer, and continuous progress-queue draining.
    """

    def __init__(
        self,
        *,
        abnormal_exit_timeout: float = DEFAULT_ABNORMAL_EXIT_TIMEOUT,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        terminate_timeout: float = DEFAULT_TERMINATE_TIMEOUT,
    ) -> None:
        self.abnormal_exit_timeout = abnormal_exit_timeout
        self.poll_interval = poll_interval
        self.terminate_timeout = terminate_timeout

    def supervise(
        self,
        producer: BaseProcess,
        consumers: Sequence[BaseProcess],
        chunk_queue: QueueLike[Any],
        *,
        progress_queue: QueueLike[ProgressEvent] | None = None,
        on_progress: Callable[[ProgressEvent], None] | None = None,
    ) -> SupervisionReport:
        """Poll worker liveness, drain progress events, and join all processes safely."""
        consumer_list = list(consumers)
        sentinels_checked = False
        aborted_producer = False
        timed_out = False
        abnormal_deadline: float | None = None
        progress_open = progress_queue is not None

        while producer.is_alive() or any(c.is_alive() for c in consumer_list):
            if (
                consumer_list
                and not aborted_producer
                and producer.is_alive()
                and all(not c.is_alive() for c in consumer_list)
            ):
                logger.error(
                    "All optimization consumer workers exited while producer (pid=%s) is still "
                    "running; terminating producer.",
                    producer.pid,
                )
                terminate_process(
                    producer,
                    term_timeout=self.terminate_timeout,
                    kill_timeout=self.terminate_timeout,
                )
                aborted_producer = True
                if producer.is_alive():
                    break
                continue

            if not sentinels_checked and not producer.is_alive():
                producer.join(timeout=0)
                sentinels_checked = True
                if not aborted_producer and producer.exitcode not in (0, None):
                    _top_up_sentinels(chunk_queue, len(consumer_list))
                    # Negative exitcode means signal death (cleanup/finally skipped);
                    # bound consumer joins so wedged workers cannot hang the run.
                    if producer.exitcode is not None and producer.exitcode < 0:
                        abnormal_deadline = time.monotonic() + self.abnormal_exit_timeout

            if abnormal_deadline is not None and time.monotonic() >= abnormal_deadline:
                for consumer in consumer_list:
                    if consumer.is_alive():
                        logger.error(
                            "Optimization worker (pid=%s) did not exit within %.1fs of "
                            "signal-killed producer; terminating it.",
                            consumer.pid,
                            self.abnormal_exit_timeout,
                        )
                        terminate_process(
                            consumer,
                            term_timeout=self.terminate_timeout,
                            kill_timeout=self.terminate_timeout,
                        )
                        timed_out = True
                break

            wait_s = self.poll_interval
            if abnormal_deadline is not None:
                wait_s = max(0.0, min(wait_s, abnormal_deadline - time.monotonic()))

            if progress_open and progress_queue is not None:
                try:
                    event = progress_queue.get(timeout=wait_s)
                except stdlib_queue.Empty:
                    continue
                except (OSError, EOFError, BrokenPipeError):
                    progress_open = False
                    continue
                _emit_progress(event, on_progress)
            else:
                target = (
                    producer
                    if producer.is_alive()
                    else next(
                        (c for c in consumer_list if c.is_alive()),
                        None,
                    )
                )
                if target is not None:
                    target.join(timeout=wait_s)

        if not producer.is_alive():
            producer.join(timeout=0)
        for consumer in consumer_list:
            if not consumer.is_alive():
                consumer.join(timeout=0)

        if progress_open and progress_queue is not None:
            while True:
                try:
                    event = progress_queue.get_nowait()
                except (stdlib_queue.Empty, OSError, EOFError, BrokenPipeError):
                    break
                _emit_progress(event, on_progress)

        self._log_abnormal_exit(producer, "Producer")
        for idx, consumer in enumerate(consumer_list, start=1):
            self._log_abnormal_exit(consumer, f"Consumer #{idx}")

        return SupervisionReport(
            producer_exitcode=producer.exitcode,
            consumer_exitcodes=tuple(c.exitcode for c in consumer_list),
            timed_out=timed_out,
            aborted_producer=aborted_producer,
        )

    @staticmethod
    def _log_abnormal_exit(proc: BaseProcess, label: str) -> None:
        if proc.exitcode not in (0, None):
            logger.error(
                "%s process (pid=%s) exited with code %s; output may be incomplete.",
                label,
                proc.pid,
                proc.exitcode,
            )
