"""Thin ``spawn``-safe producer and consumer worker entry points."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.potentials.registry import create_potential
from Auto3D.engines.torch_config import TorchConfig, configure_torch, resolve_single_device
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
)
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.process import QueueLike, exit_when_parent_dies
from Auto3D.io.results import ProgressEvent
from Auto3D.orchestration.logging_runtime import attach_worker_log_handler
from Auto3D.orchestration.stages import (
    run_isomer_file_stage,
    run_optimize_rank_file_stage,
    run_tautomer_file_stage,
)
from Auto3D.orchestration.workspace import ChunkPaths

logger = get_logger(__name__)

_FATAL_WORKER_ERRORS = (ConfigurationError, DependencyError, GPUError, FileFormatError)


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


def producer_worker(
    chunks: Sequence[ChunkPaths],
    config: Auto3DConfig,
    chunk_queue: QueueLike[ChunkWorkItem | None],
    log_queue: QueueLike[logging.LogRecord | None],
    log_level: int = logging.INFO,
    *,
    n_consumers: int | None = None,
) -> None:
    """Generate tautomers and 3D isomers per chunk and enqueue :class:`ChunkWorkItem`s."""
    saved_stdout = sys.stdout
    try:
        _worker_stdout_to_stderr()
        exit_when_parent_dies()
        attach_worker_log_handler(log_queue, level=log_level)

        sentinel_count = _default_consumer_count(config) if n_consumers is None else n_consumers
        try:
            for job_index, chunk in enumerate(chunks, start=1):
                try:
                    logger.info("Generating isomers for job%d...", job_index)
                    isomer_input = run_tautomer_file_stage(chunk, config)
                    run_isomer_file_stage(isomer_input, chunk, config)
                except _FATAL_WORKER_ERRORS:
                    logger.exception(
                        "job%d failed during isomer generation with a configuration/environment "
                        "error; stopping producer.",
                        job_index,
                    )
                    raise
                except Exception:
                    logger.exception(
                        "job%d failed during isomer generation; skipping this chunk.",
                        job_index,
                    )
                    continue
                else:
                    chunk_queue.put(ChunkWorkItem(chunk=chunk, job_index=job_index))
        except KeyboardInterrupt:
            raise SystemExit(130)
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
    progress_queue: QueueLike[ProgressEvent] | None = None,
) -> None:
    """Build one ``Potential`` + persistent ``BatchedEvaluator`` and optimize/rank queued chunks."""
    saved_stdout = sys.stdout
    try:
        _worker_stdout_to_stderr()
        exit_when_parent_dies()
        attach_worker_log_handler(log_queue, level=log_level)
        configure_torch(TorchConfig(allow_tf32=config.compute.allow_tf32))

        try:
            try:
                device = resolve_single_device(device_str)
                potential = create_potential(
                    config.engine,
                    device,
                    compile_model=config.compute.compile_model,
                )
                evaluator = BatchedEvaluator(potential, batch_atoms=batch_atoms)
            except Exception:
                logger.exception(
                    "Failed to initialize potential %r on %s; stopping consumer.",
                    config.engine,
                    device_str,
                )
                raise

            opt_config = config.optimization.with_overrides(batch_atoms=batch_atoms)
            on_progress: Callable[[ProgressEvent], None] | None = None
            if progress_queue is not None:

                def _forward(event: ProgressEvent) -> None:
                    try:
                        progress_queue.put(event)
                    except Exception:
                        pass

                on_progress = _forward

            while True:
                item = chunk_queue.get()
                if item is None:
                    break
                try:
                    logger.info("Optimizing and ranking job%d on %s...", item.job_index, device)
                    run_optimize_rank_file_stage(
                        item.chunk,
                        potential,
                        evaluator,
                        config,
                        job_index=item.job_index,
                        opt_config=opt_config,
                        on_progress=on_progress,
                    )
                except _FATAL_WORKER_ERRORS:
                    logger.exception(
                        "job%d failed during optimization/ranking with a configuration/environment "
                        "error; stopping consumer.",
                        item.job_index,
                    )
                    raise
                except Exception:
                    logger.exception(
                        "job%d failed during optimization/ranking; skipping this chunk.",
                        item.job_index,
                    )
                    continue
        except KeyboardInterrupt:
            raise SystemExit(130)
    finally:
        sys.stdout = saved_stdout
