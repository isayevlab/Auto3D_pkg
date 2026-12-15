"""Thin ``spawn``-safe producer and consumer worker entry points."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from Auto3D.domain.filtering import ConformerFilter
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import StepperFactory
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.events import EventSink, RunEvent, WorkerStatusEvent
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    NumericalError,
    PotentialError,
    PotentialLoadError,
)
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.process import QueueLike, exit_when_parent_dies
from Auto3D.orchestration.logging_runtime import attach_worker_log_handler
from Auto3D.orchestration.stages import (
    emit_event,
    load_potential_stage,
    run_isomer_file_stage,
    run_optimize_rank_file_stage,
    run_tautomer_file_stage,
)
from Auto3D.orchestration.supervisor import WorkerErrorPayload, serialize_worker_error
from Auto3D.orchestration.workspace import ChunkPaths

logger = get_logger(__name__)

_FATAL_WORKER_ERRORS = (
    ConfigurationError,
    DependencyError,
    GPUError,
    FileFormatError,
    PotentialError,
    PotentialLoadError,
    NumericalError,
)

__all__ = [
    "ChunkWorkItem",
    "consumer_worker",
    "producer_worker",
]


@dataclass(frozen=True, slots=True)
class ChunkWorkItem:
    """Typed work payload queued from producer to optimization consumers."""

    chunk: ChunkPaths
    job_index: int


def _worker_stdout_to_stderr() -> None:
    """Redirect worker ``sys.stdout`` to ``sys.stderr`` so third-party banners never corrupt JSON."""
    sys.stdout = sys.stderr


def _default_consumer_count(config: Auto3DConfig) -> int:
    if isinstance(config.compute.device, tuple):
        return len(config.compute.device)
    return 1


def _make_queue_event_sink(event_queue: QueueLike[RunEvent] | None) -> EventSink | None:
    if event_queue is None:
        return None

    def _forward(event: RunEvent) -> None:
        try:
            event_queue.put_nowait(event)
        except Exception:
            pass

    return _forward


def _report_worker_error(
    error_queue: QueueLike[WorkerErrorPayload] | None,
    exc: BaseException,
) -> None:
    if error_queue is None:
        return
    try:
        error_queue.put_nowait(serialize_worker_error(exc))
    except Exception:
        pass


def producer_worker(
    chunks: Sequence[ChunkPaths],
    config: Auto3DConfig,
    chunk_queue: QueueLike[ChunkWorkItem | None],
    log_queue: QueueLike[logging.LogRecord | None],
    log_level: int = logging.INFO,
    *,
    n_consumers: int | None = None,
    event_queue: QueueLike[RunEvent] | None = None,
    error_queue: QueueLike[WorkerErrorPayload] | None = None,
) -> None:
    """Generate tautomers and 3D isomers per chunk and enqueue :class:`ChunkWorkItem`s."""
    saved_stdout = sys.stdout
    try:
        _worker_stdout_to_stderr()
        exit_when_parent_dies()
        attach_worker_log_handler(log_queue, level=log_level)

        on_event = _make_queue_event_sink(event_queue)
        worker_id = "producer"
        emit_event(
            on_event,
            WorkerStatusEvent(
                worker_id=worker_id,
                role="producer",
                device="cpu",
                state="starting",
                detail=f"{len(chunks)} chunk(s)",
            ),
        )

        sentinel_count = _default_consumer_count(config) if n_consumers is None else n_consumers
        error_reported = False
        try:
            for job_index, chunk in enumerate(chunks, start=1):
                emit_event(
                    on_event,
                    WorkerStatusEvent(
                        worker_id=worker_id,
                        role="producer",
                        device="cpu",
                        state="running",
                        job=job_index,
                        detail=f"chunk {job_index}/{len(chunks)}",
                    ),
                )
                try:
                    logger.info("Generating isomers for job%d...", job_index)
                    isomer_input = run_tautomer_file_stage(
                        chunk,
                        config,
                        job_index=job_index,
                        on_event=on_event,
                    )
                    run_isomer_file_stage(
                        isomer_input,
                        chunk,
                        config,
                        job_index=job_index,
                        on_event=on_event,
                    )
                except _FATAL_WORKER_ERRORS as exc:
                    emit_event(
                        on_event,
                        WorkerStatusEvent(
                            worker_id=worker_id,
                            role="producer",
                            device="cpu",
                            state="failed",
                            job=job_index,
                            detail=f"{type(exc).__name__}: {exc}",
                        ),
                    )
                    logger.exception(
                        "job%d failed during isomer generation with a configuration/environment "
                        "error; stopping producer.",
                        job_index,
                    )
                    _report_worker_error(error_queue, exc)
                    error_reported = True
                    raise
                except Exception:
                    logger.exception(
                        "job%d failed during isomer generation; skipping this chunk.",
                        job_index,
                    )
                    continue
                else:
                    chunk_queue.put(ChunkWorkItem(chunk=chunk, job_index=job_index))

            emit_event(
                on_event,
                WorkerStatusEvent(
                    worker_id=worker_id,
                    role="producer",
                    device="cpu",
                    state="done",
                ),
            )
        except KeyboardInterrupt:
            raise SystemExit(130)
        except Exception as exc:
            if not error_reported:
                emit_event(
                    on_event,
                    WorkerStatusEvent(
                        worker_id=worker_id,
                        role="producer",
                        device="cpu",
                        state="failed",
                        detail=f"{type(exc).__name__}: {exc}",
                    ),
                )
                logger.exception("Producer worker failed unexpectedly; stopping producer.")
                _report_worker_error(error_queue, exc)
            raise
        finally:
            with contextlib.suppress(OSError, EOFError, BrokenPipeError):
                for _ in range(sentinel_count):
                    chunk_queue.put(None)
    finally:
        sys.stdout = saved_stdout


def consumer_worker(
    device_str: str,
    config: Auto3DConfig,
    batch_atoms: int,
    chunk_queue: QueueLike[ChunkWorkItem | None],
    log_queue: QueueLike[logging.LogRecord | None],
    log_level: int = logging.INFO,
    event_queue: QueueLike[RunEvent] | None = None,
    *,
    worker_id: str | None = None,
    conformer_filter: ConformerFilter | None = None,
    stepper_factory: StepperFactory | None = None,
    error_queue: QueueLike[WorkerErrorPayload] | None = None,
    allow_unsafe_pickle: bool = False,
) -> None:
    """Build one ``Potential`` + persistent ``BatchedEvaluator`` and optimize/rank queued chunks."""
    saved_stdout = sys.stdout
    try:
        _worker_stdout_to_stderr()
        exit_when_parent_dies()
        attach_worker_log_handler(log_queue, level=log_level)

        effective_worker_id = worker_id or f"consumer-{device_str}"
        on_event = _make_queue_event_sink(event_queue)
        emit_event(
            on_event,
            WorkerStatusEvent(
                worker_id=effective_worker_id,
                role="consumer",
                device=device_str,
                state="loading",
                detail=config.potential,
            ),
        )

        error_reported = False
        resolved_device = device_str
        try:
            try:
                potential = load_potential_stage(
                    config,
                    device_str,
                    on_event=on_event,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
                evaluator = BatchedEvaluator(potential, batch_atoms=batch_atoms)
            except Exception as exc:
                emit_event(
                    on_event,
                    WorkerStatusEvent(
                        worker_id=effective_worker_id,
                        role="consumer",
                        device=device_str,
                        state="failed",
                        detail=f"{type(exc).__name__}: {exc}",
                    ),
                )
                logger.exception(
                    "Failed to initialize potential %r on %s; stopping consumer.",
                    config.potential,
                    device_str,
                )
                _report_worker_error(error_queue, exc)
                error_reported = True
                raise

            resolved_device = str(potential.device)
            opt_config = config.optimization.with_overrides(batch_atoms=batch_atoms)

            while True:
                emit_event(
                    on_event,
                    WorkerStatusEvent(
                        worker_id=effective_worker_id,
                        role="consumer",
                        device=resolved_device,
                        state="idle",
                        detail="waiting for chunk",
                    ),
                )
                item = chunk_queue.get()
                if item is None:
                    emit_event(
                        on_event,
                        WorkerStatusEvent(
                            worker_id=effective_worker_id,
                            role="consumer",
                            device=resolved_device,
                            state="done",
                        ),
                    )
                    break

                emit_event(
                    on_event,
                    WorkerStatusEvent(
                        worker_id=effective_worker_id,
                        role="consumer",
                        device=resolved_device,
                        state="running",
                        job=item.job_index,
                        detail=f"job{item.job_index}",
                    ),
                )
                try:
                    logger.info(
                        "Optimizing and ranking job%d on %s...",
                        item.job_index,
                        resolved_device,
                    )
                    # Pass on_progress=None so ProgressEvents are enqueued once via on_event
                    # and fanned out to both on_event and progress by WorkerSupervisor.
                    run_optimize_rank_file_stage(
                        item.chunk,
                        potential,
                        evaluator,
                        config,
                        job_index=item.job_index,
                        opt_config=opt_config,
                        conformer_filter=conformer_filter,
                        stepper_factory=stepper_factory,
                        on_progress=None,
                        on_event=on_event,
                    )
                except _FATAL_WORKER_ERRORS as exc:
                    emit_event(
                        on_event,
                        WorkerStatusEvent(
                            worker_id=effective_worker_id,
                            role="consumer",
                            device=resolved_device,
                            state="failed",
                            job=item.job_index,
                            detail=f"{type(exc).__name__}: {exc}",
                        ),
                    )
                    logger.exception(
                        "job%d failed during optimization/ranking with a configuration/environment "
                        "error; stopping consumer.",
                        item.job_index,
                    )
                    _report_worker_error(error_queue, exc)
                    error_reported = True
                    raise
                except Exception:
                    logger.exception(
                        "job%d failed during optimization/ranking; skipping this chunk.",
                        item.job_index,
                    )
                    continue
        except KeyboardInterrupt:
            raise SystemExit(130)
        except Exception as exc:
            if not error_reported:
                emit_event(
                    on_event,
                    WorkerStatusEvent(
                        worker_id=effective_worker_id,
                        role="consumer",
                        device=resolved_device,
                        state="failed",
                        detail=f"{type(exc).__name__}: {exc}",
                    ),
                )
                logger.exception(
                    "Consumer worker %s failed unexpectedly; stopping consumer.",
                    effective_worker_id,
                )
                _report_worker_error(error_queue, exc)
            raise
    finally:
        sys.stdout = saved_stdout
