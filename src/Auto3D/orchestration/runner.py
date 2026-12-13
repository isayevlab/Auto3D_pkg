"""Unified conformer generation pipeline and in-process / multiprocess executors."""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as mp
import time
from collections.abc import Callable, Iterator, Sequence
from multiprocessing.managers import SyncManager
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Literal

from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.isomers.registry import create_isomer_backend, create_tautomer_backend
from Auto3D.engines.potentials.policy import validate_molecules
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.potentials.registry import create_potential
from Auto3D.engines.torch_config import TorchConfig, configure_torch, resolve_single_device
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
)
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.foundation.logging import LOGGER_ROOT, get_logger, worker_progress_bars_off
from Auto3D.foundation.process import (
    QueueLike,
    exit_when_parent_dies,
    sigterm_raises,
    terminate_process,
)
from Auto3D.io.records import (
    MolRecord,
    detect_input_format,
    has_dummy_atoms,
    record_name,
    strip_taut_suffix,
)
from Auto3D.io.results import ConformerResult, ProgressEvent
from Auto3D.orchestration.finalizer import OutputFinalizer
from Auto3D.orchestration.logging_runtime import RunLogger
from Auto3D.orchestration.preflight import (
    validate_environment,
    validate_file_for_backend,
    validate_file_for_spec,
)
from Auto3D.orchestration.resources import CpuMemoryProbe, GpuProbe, plan_compute_budget
from Auto3D.orchestration.stages import (
    resolve_opt_config,
    run_in_memory_pipeline,
    run_isomer_file_stage,
    run_optimize_rank_file_stage,
    run_tautomer_file_stage,
)
from Auto3D.orchestration.supervisor import SupervisionReport, WorkerSupervisor
from Auto3D.orchestration.workers import ChunkWorkItem, consumer_worker, producer_worker
from Auto3D.orchestration.workspace import ChunkPlan, ChunkPlanner

logger = get_logger(__name__)

ExecutionMode = Literal["auto", "inprocess", "multiprocess"]
_FATAL_CHUNK_ERRORS = (ConfigurationError, DependencyError, GPUError, FileFormatError)
_LOG_QUEUE_MAXSIZE = 999


def _effective_log_level(config: Auto3DConfig) -> int:
    root_level = logging.getLogger(LOGGER_ROOT).level
    if config.keep_intermediates or (root_level != logging.NOTSET and root_level <= logging.DEBUG):
        return logging.DEBUG
    return logging.INFO


@contextlib.contextmanager
def _append_file_log(log_path: Path, level: int) -> Iterator[None]:
    """Attach a temporary append-mode ``FileHandler`` to ``Auto3D`` for in-process diagnostics."""
    root = logging.getLogger(LOGGER_ROOT)
    prev_level = root.level
    handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    handler.setLevel(level)
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
        root.setLevel(prev_level)


class InProcessExecutor:
    """Executes all planned chunks sequentially inside the current process."""

    def run(
        self,
        plan: ChunkPlan,
        config: Auto3DConfig,
        *,
        potential: Potential | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
    ) -> None:
        """Run tautomer, isomer, optimization, and ranking stages in-process across ``plan``."""
        log_level = _effective_log_level(config)
        opt_config = resolve_opt_config(config, plan.budget)
        batch_atoms = (
            opt_config.batch_atoms
            if opt_config.batch_atoms is not None
            else plan.budget.batch_atoms
        )

        with _append_file_log(plan.job_dir / "Auto3D.log", log_level):
            configure_torch(TorchConfig(allow_tf32=config.compute.allow_tf32))
            if potential is None:
                device = resolve_single_device(plan.budget.devices[0])
                active_potential = create_potential(
                    config.engine,
                    device,
                    compile_model=config.compute.compile_model,
                )
            else:
                active_potential = potential
            evaluator = BatchedEvaluator(active_potential, batch_atoms=batch_atoms)

            for job_index, chunk in enumerate(plan.chunks, start=1):
                try:
                    logger.info("Processing job%d in-process...", job_index)
                    isomer_input = run_tautomer_file_stage(chunk, config)
                    run_isomer_file_stage(isomer_input, chunk, config)
                    run_optimize_rank_file_stage(
                        chunk,
                        active_potential,
                        evaluator,
                        config,
                        job_index=job_index,
                        opt_config=opt_config,
                        on_progress=progress,
                    )
                except _FATAL_CHUNK_ERRORS:
                    raise
                except Exception:
                    logger.exception(
                        "job%d failed in-process; skipping this chunk and continuing.",
                        job_index,
                    )


class MultiprocessExecutor:
    """Executes planned chunks across ``spawn`` producer/consumer workers with one ``SyncManager``."""

    def __init__(self, supervisor: WorkerSupervisor | None = None) -> None:
        self.supervisor = WorkerSupervisor() if supervisor is None else supervisor

    def run(
        self,
        plan: ChunkPlan,
        config: Auto3DConfig,
        *,
        progress: Callable[[ProgressEvent], None] | None = None,
    ) -> SupervisionReport:
        """Spawn producer + per-device consumer workers, supervise them, and tear down cleanly."""
        mp_ctx = mp.get_context("spawn")
        log_level = _effective_log_level(config)
        opt_config = resolve_opt_config(config, plan.budget)
        batch_atoms = (
            opt_config.batch_atoms
            if opt_config.batch_atoms is not None
            else plan.budget.batch_atoms
        )

        with sigterm_raises():
            manager = SyncManager(ctx=mp_ctx)
            manager.start(initializer=exit_when_parent_dies)
            try:
                log_queue: QueueLike[logging.LogRecord | None] = manager.Queue(_LOG_QUEUE_MAXSIZE)
                chunk_queue: QueueLike[ChunkWorkItem | None] = manager.Queue()
                progress_queue: QueueLike[ProgressEvent] | None = (
                    manager.Queue() if progress is not None else None
                )

                with RunLogger(
                    plan.job_dir / "Auto3D.log",
                    log_level=log_level,
                    log_queue=log_queue,
                    mp_context=mp_ctx,
                ) as run_logger:
                    run_logger.log_banner(config)
                    started: list[BaseProcess] = []
                    try:
                        n_consumers = len(plan.budget.devices)
                        producer = mp_ctx.Process(
                            target=producer_worker,
                            args=(plan.chunks, config, chunk_queue, log_queue, log_level),
                            kwargs={"n_consumers": n_consumers},
                        )
                        consumers = [
                            mp_ctx.Process(
                                target=consumer_worker,
                                args=(
                                    device_str,
                                    config,
                                    batch_atoms,
                                    chunk_queue,
                                    log_queue,
                                    log_level,
                                    progress_queue,
                                ),
                            )
                            for device_str in plan.budget.devices
                        ]
                        with worker_progress_bars_off(enabled=progress is not None):
                            producer.start()
                            started.append(producer)
                            for consumer in consumers:
                                consumer.start()
                                started.append(consumer)

                            return self.supervisor.supervise(
                                producer,
                                consumers,
                                chunk_queue,
                                progress_queue=progress_queue,
                                on_progress=progress,
                            )
                    finally:
                        for proc in started:
                            terminate_process(proc)
            finally:
                try:
                    manager.shutdown()
                except Exception:
                    logger.debug("SyncManager shutdown raised during teardown.", exc_info=True)


class ConformerPipeline:
    """High-level conformer orchestrator composing planner, executor, supervisor, and finalizer."""

    def __init__(
        self,
        config: Auto3DConfig,
        *,
        planner: ChunkPlanner | None = None,
        supervisor: WorkerSupervisor | None = None,
        finalizer: OutputFinalizer | None = None,
    ) -> None:
        self.config = config
        self.planner = ChunkPlanner() if planner is None else planner
        self.supervisor = WorkerSupervisor() if supervisor is None else supervisor
        self.finalizer = OutputFinalizer() if finalizer is None else finalizer

    def _resolve_execution_mode(
        self,
        mode: ExecutionMode,
        *,
        has_injected_potential: bool,
    ) -> bool:
        """Return True for in-process execution, False for multiprocess."""
        if mode not in ("auto", "inprocess", "multiprocess"):
            raise ConfigurationError(
                f"Invalid execution mode {mode!r}; expected 'auto', 'inprocess', or 'multiprocess'."
            )
        effective: ExecutionMode = self.config.compute.execution if mode == "auto" else mode
        if has_injected_potential and effective == "multiprocess":
            raise ConfigurationError(
                "An injected potential instance cannot cross the spawn boundary; "
                "use mode='inprocess' or mode='auto'."
            )
        return effective == "inprocess" or (effective == "auto" and has_injected_potential)

    def run_file(
        self,
        input_path: str | Path,
        *,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        mode: ExecutionMode = "auto",
        potential: Potential | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
    ) -> ConformerResult:
        """Run the full file-based conformer pipeline and return a :class:`ConformerResult`."""
        started = time.monotonic()
        src = Path(input_path)
        out = Path(output_path) if output_path is not None else None

        use_inprocess = self._resolve_execution_mode(
            mode,
            has_injected_potential=potential is not None,
        )
        self.config.selection.require()

        if out is not None:
            check_output_not_input(src, out)
            check_output_overwrite(out, overwrite=overwrite)

        fmt = detect_input_format(src)
        if not src.exists():
            raise InputValidationError(f"Input file does not exist: {src}")
        if not src.is_file():
            raise InputValidationError(f"Input path is not a file: {src}")
        if self.config.tautomers.enumerate and fmt != "smi":
            raise ConfigurationError(
                f"Tautomer enumeration on files requires a '.smi' input file, got {src.suffix!r}."
            )

        if potential is None:
            resolved = validate_environment(self.config)
            validate_file_for_backend(src, self.config, resolved)
        else:
            create_isomer_backend(self.config.isomers.engine).preflight(self.config.isomers)
            if self.config.tautomers.enumerate:
                create_tautomer_backend(self.config.tautomers.engine).preflight(
                    self.config.tautomers
                )
            validate_file_for_spec(src, self.config, potential.spec)

        plan = self.planner.plan_file(
            src,
            self.config,
            output_path=out,
            gpu_probe=gpu_probe,
            cpu_probe=cpu_probe,
        )
        try:
            if use_inprocess:
                InProcessExecutor().run(
                    plan,
                    self.config,
                    potential=potential,
                    progress=progress,
                )
            else:
                MultiprocessExecutor(supervisor=self.supervisor).run(
                    plan,
                    self.config,
                    progress=progress,
                )

            elapsed = time.monotonic() - started
            with _append_file_log(plan.job_dir / "Auto3D.log", _effective_log_level(self.config)):
                return self.finalizer.finalize(
                    plan,
                    elapsed_seconds=elapsed,
                    strip_tautomers=self.config.tautomers.enumerate,
                    overwrite=overwrite,
                )
        finally:
            if plan.encoded_input_path.is_file():
                plan.encoded_input_path.unlink(missing_ok=True)

    def run_in_memory(
        self,
        records: Sequence[MolRecord],
        *,
        potential: Potential | None = None,
        parallel_embedding: bool = False,
        progress: Callable[[ProgressEvent], None] | None = None,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
    ) -> ConformerResult:
        """Run the true zero-disk in-memory conformer pipeline on RDKit :class:`MolRecord`s."""
        started = time.monotonic()
        self.config.selection.require()

        if potential is None:
            resolved = validate_environment(self.config)
            spec = resolved.spec
        else:
            create_isomer_backend(self.config.isomers.engine).preflight(self.config.isomers)
            if self.config.tautomers.enumerate:
                create_tautomer_backend(self.config.tautomers.engine).preflight(
                    self.config.tautomers
                )
            spec = potential.spec

        usable_mols = [rec.mol for rec in records if not has_dummy_atoms(rec.mol)]
        validate_molecules(usable_mols, spec)

        if not records:
            return ConformerResult(
                output_path=None,
                molecules=(),
                n_molecules=0,
                n_conformers=0,
                failures=(),
                elapsed_seconds=time.monotonic() - started,
                job_dir=None,
            )

        budget = plan_compute_budget(
            self.config.compute,
            gpu_probe=gpu_probe,
            cpu_probe=cpu_probe,
        )
        opt_config = resolve_opt_config(self.config, budget)
        batch_atoms = (
            opt_config.batch_atoms if opt_config.batch_atoms is not None else budget.batch_atoms
        )

        configure_torch(TorchConfig(allow_tf32=self.config.compute.allow_tf32))
        if potential is None:
            device = resolve_single_device(budget.devices[0])
            active_potential = create_potential(
                self.config.engine,
                device,
                compile_model=self.config.compute.compile_model,
            )
        else:
            active_potential = potential
        evaluator = BatchedEvaluator(active_potential, batch_atoms=batch_atoms)

        mols, failures = run_in_memory_pipeline(
            records,
            self.config,
            potential=active_potential,
            evaluator=evaluator,
            parallel_embedding=parallel_embedding,
            on_progress=progress,
        )
        strip_tautomers = self.config.tautomers.enumerate
        unique_ids = {
            strip_taut_suffix(record_name(m)) if strip_tautomers else record_name(m) for m in mols
        }
        return ConformerResult(
            output_path=None,
            molecules=tuple(mols),
            n_molecules=len(unique_ids),
            n_conformers=len(mols),
            failures=tuple(failures),
            elapsed_seconds=time.monotonic() - started,
            job_dir=None,
        )
