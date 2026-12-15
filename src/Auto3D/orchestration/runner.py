"""Unified conformer generation pipeline and in-process / multiprocess executors."""

from __future__ import annotations

import contextlib
import functools
import logging
import multiprocessing as mp
import pickle
import signal
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from multiprocessing.managers import SyncManager
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Literal

from Auto3D.domain.filtering import ConformerFilter
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import StepperFactory
from Auto3D.engines.potentials.policy import validate_molecules
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.torch_config import TorchConfig, apply_torch_config
from Auto3D.foundation.config import Auto3DConfig, SelectionConfig
from Auto3D.foundation.events import (
    AdvisoryEvent,
    EventSink,
    ProgressEvent,
    RunEvent,
    RunStartedEvent,
    StageEvent,
    StageId,
    StageStatus,
)
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    NumericalError,
    OptimizationError,
    PotentialError,
    PotentialLoadError,
)
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.foundation.logging import LOGGER_ROOT, get_logger
from Auto3D.foundation.process import (
    QueueLike,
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
from Auto3D.io.results import ConformerResult
from Auto3D.orchestration.finalizer import OutputFinalizer
from Auto3D.orchestration.logging_runtime import RunLogger, _manager_initializer
from Auto3D.orchestration.preflight import (
    emit_compatibility_advisories,
    validate_backends,
    validate_environment,
    validate_file_for_potential,
    validate_file_for_spec,
)
from Auto3D.orchestration.resources import CpuMemoryProbe, GpuProbe, plan_compute_budget
from Auto3D.orchestration.stages import (
    emit_event,
    load_potential_stage,
    resolve_opt_config,
    run_in_memory_pipeline,
    run_isomer_file_stage,
    run_optimize_rank_file_stage,
    run_tautomer_file_stage,
)
from Auto3D.orchestration.supervisor import (
    SupervisionReport,
    WorkerErrorPayload,
    WorkerSupervisor,
    drain_event_queue,
    reconstruct_worker_error,
)
from Auto3D.orchestration.workers import ChunkWorkItem, consumer_worker, producer_worker
from Auto3D.orchestration.workspace import ChunkPlan, ChunkPlanner

logger = get_logger(__name__)

ExecutionMode = Literal["auto", "inprocess", "multiprocess"]
_FATAL_CHUNK_ERRORS = (
    ConfigurationError,
    DependencyError,
    GPUError,
    FileFormatError,
    PotentialError,
    PotentialLoadError,
    NumericalError,
)
_LOG_QUEUE_MAXSIZE = 999

__all__ = [
    "ConformerPipeline",
    "ExecutionMode",
    "InProcessExecutor",
    "MultiprocessExecutor",
]


def _effective_log_level(config: Auto3DConfig) -> int:
    root_level = logging.getLogger(LOGGER_ROOT).level
    if config.keep_intermediates or (root_level != logging.NOTSET and root_level <= logging.DEBUG):
        return logging.DEBUG
    return logging.INFO


def _main_has_real_file() -> bool:
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    if not isinstance(main_file, str) or not main_file.strip():
        return False
    if main_file.startswith("<") and main_file.endswith(">"):
        return False
    try:
        return Path(main_file).is_file()
    except OSError:
        return False


def _defined_in_main(obj: object) -> bool:
    if getattr(obj, "__module__", None) == "__main__":
        return True
    obj_cls = obj if isinstance(obj, type) else type(obj)
    if getattr(obj_cls, "__module__", None) == "__main__":
        return True
    if isinstance(obj, functools.partial):
        return _defined_in_main(obj.func)
    return False


def _is_picklable(obj: object) -> bool:
    if _defined_in_main(obj) and not _main_has_real_file():
        return False
    try:
        pickle.dumps(obj)
    except Exception:
        return False
    return True


def _format_exitcode(code: int | None) -> str:
    if code is None:
        return "None"
    if code < 0:
        sig_num = -code
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            return f"{code} (signal {sig_num})"
        if sig_num == int(signal.SIGKILL):
            return f"{code} ({sig_name} / possible OOM)"
        return f"{code} ({sig_name})"
    return str(code)


def _check_supervision_report(report: SupervisionReport, job_dir: Path) -> None:
    """Re-raise fatal worker domain exceptions and reject timed-out or crashed worker pools."""
    log_path = job_dir / "Auto3D.log"

    first_unmapped: WorkerErrorPayload | None = None
    for payload in report.worker_errors:
        reconstructed = reconstruct_worker_error(payload)
        if reconstructed is not None:
            raise reconstructed
        if first_unmapped is None:
            first_unmapped = payload

    if report.timed_out:
        detail = (
            f"; reported {first_unmapped[0]}: {first_unmapped[1]}"
            if first_unmapped is not None
            else ""
        )
        raise OptimizationError(
            "Multiprocess worker supervision timed out waiting for worker shutdown after an "
            f"abnormal exit (producer exitcode={_format_exitcode(report.producer_exitcode)}, "
            f"consumer exitcodes=[{', '.join(_format_exitcode(c) for c in report.consumer_exitcodes)}]"
            f"{detail}). Partial outputs in {job_dir} were not finalized; see {log_path}."
        )

    bad_producer = report.producer_exitcode not in (0, None)
    bad_consumers = [
        (idx, code)
        for idx, code in enumerate(report.consumer_exitcodes, start=1)
        if code not in (0, None)
    ]
    if bad_producer or bad_consumers:
        parts: list[str] = []
        if report.aborted_producer:
            for idx, code in bad_consumers:
                parts.append(f"consumer #{idx} exited with code {_format_exitcode(code)}")
            if bad_producer:
                parts.append(
                    f"producer was aborted (exit code {_format_exitcode(report.producer_exitcode)})"
                )
        else:
            if bad_producer:
                parts.append(
                    f"producer exited with code {_format_exitcode(report.producer_exitcode)}"
                )
            for idx, code in bad_consumers:
                parts.append(f"consumer #{idx} exited with code {_format_exitcode(code)}")
        extra_msg = (
            f"; reported {first_unmapped[0]}: {first_unmapped[1]}"
            if first_unmapped is not None
            else ""
        )
        raise OptimizationError(
            f"Multiprocess worker(s) exited abnormally ({'; '.join(parts)}{extra_msg}). "
            f"Partial outputs in {job_dir} were not finalized; see {log_path}."
        )

    if first_unmapped is not None:
        raise OptimizationError(
            f"Multiprocess worker reported fatal {first_unmapped[0]}: {first_unmapped[1]}. "
            f"See {log_path} in {job_dir} for diagnostics."
        )


def _budget_config_for_potential(
    config: Auto3DConfig,
    potential: Potential | None,
) -> tuple[Auto3DConfig, str | None]:
    """Resolve config/device override so compute budgeting tracks ``potential.device``."""
    if potential is None:
        return config, None
    pot_device = str(potential.device).strip()
    try:
        return config.with_overrides(compute={"device": pot_device}), None
    except ConfigurationError:
        return config, pot_device


def _format_selection(selection: SelectionConfig) -> str:
    if selection.top_k is not None:
        return f"top_k={selection.top_k}"
    assert selection.window_kcal_mol is not None
    return f"window={selection.window_kcal_mol:g} kcal/mol"


def _planned_stages(config: Auto3DConfig, *, is_file: bool) -> tuple[StageId, ...]:
    stages: list[StageId] = [StageId.PREFLIGHT, StageId.PLAN]
    if config.tautomers.enabled:
        stages.append(StageId.TAUTOMERS)
    stages.extend([StageId.ISOMERS, StageId.MODEL_LOAD, StageId.OPTIMIZE, StageId.RANK])
    if is_file:
        stages.append(StageId.FINALIZE)
    return tuple(stages)


def _warn_multi_gpu_truncation(
    devices: tuple[str, ...],
    *,
    context: str,
    on_event: EventSink | None = None,
) -> None:
    if len(devices) <= 1:
        return
    message = (
        f"{context} execution uses a single device ({devices[0]}); "
        f"ignoring remaining requested device(s) {', '.join(devices[1:])}. "
        "Use execution='multiprocess' on file inputs for multi-GPU parallelism."
    )
    logger.warning("%s", message, extra={"_auto3d_advisory_emitted": True})
    emit_event(
        on_event,
        AdvisoryEvent(level="WARNING", message=message, source=__name__),
    )


class _InProcessAdvisoryHandler(logging.Handler):
    """Forwards ``>= WARNING`` in-process log records to ``on_event`` when ``mirror_stderr=False``."""

    def __init__(self, on_event: EventSink) -> None:
        super().__init__(level=logging.WARNING)
        self._on_event = on_event

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "_auto3d_advisory_emitted", False):
            return
        emit_event(
            self._on_event,
            AdvisoryEvent(
                level=record.levelname,
                message=record.getMessage(),
                source=record.name,
            ),
        )


@contextlib.contextmanager
def _inprocess_log_context(
    log_path: Path | None,
    level: int,
    *,
    mirror_stderr: bool = True,
    on_event: EventSink | None = None,
) -> Iterator[None]:
    """Manage append-mode file logging and live-UI stderr suppression for in-process stages."""
    root = logging.getLogger(LOGGER_ROOT)
    prev_level = root.level
    file_handler: logging.FileHandler | None = None
    advisory_handler: _InProcessAdvisoryHandler | None = None
    suppressed_stderr_handlers: list[logging.Handler] = []

    if log_path is not None:
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setLevel(level)
        root.addHandler(file_handler)

    if not mirror_stderr:
        for handler in list(root.handlers):
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                and getattr(handler, "stream", None) is sys.stderr
            ):
                root.removeHandler(handler)
                suppressed_stderr_handlers.append(handler)
        if on_event is not None:
            advisory_handler = _InProcessAdvisoryHandler(on_event)
            root.addHandler(advisory_handler)

    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)

    try:
        yield
    finally:
        if advisory_handler is not None:
            root.removeHandler(advisory_handler)
            advisory_handler.close()
        for handler in suppressed_stderr_handlers:
            root.addHandler(handler)
        if file_handler is not None:
            root.removeHandler(file_handler)
            file_handler.close()
        root.setLevel(prev_level)


class InProcessExecutor:
    """Executes all planned chunks sequentially inside the current process."""

    def run(
        self,
        plan: ChunkPlan,
        config: Auto3DConfig,
        *,
        potential: Potential | None = None,
        conformer_filter: ConformerFilter | None = None,
        stepper_factory: StepperFactory | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
        on_event: EventSink | None = None,
        mirror_stderr: bool = True,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        """Run tautomer, isomer, optimization, and ranking stages in-process across ``plan``."""
        log_level = _effective_log_level(config)
        opt_config = resolve_opt_config(config, plan.budget)
        batch_atoms = (
            opt_config.batch_atoms
            if opt_config.batch_atoms is not None
            else plan.budget.batch_atoms
        )

        with _inprocess_log_context(
            plan.job_dir / "Auto3D.log",
            log_level,
            mirror_stderr=mirror_stderr,
            on_event=on_event,
        ):
            if potential is None:
                _warn_multi_gpu_truncation(
                    plan.budget.devices,
                    context="In-process",
                    on_event=on_event,
                )
                active_potential = load_potential_stage(
                    config,
                    plan.budget.devices[0],
                    on_event=on_event,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
            else:
                apply_torch_config(TorchConfig.from_compute_config(config.compute))
                active_potential = potential
                emit_event(
                    on_event,
                    StageEvent(
                        stage=StageId.MODEL_LOAD,
                        status=StageStatus.SKIPPED,
                        device=str(active_potential.device),
                        detail="injected potential",
                    ),
                )
            evaluator = BatchedEvaluator(active_potential, batch_atoms=batch_atoms)

            for job_index, chunk in enumerate(plan.chunks, start=1):
                try:
                    logger.info("Processing job%d in-process...", job_index)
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
                    run_optimize_rank_file_stage(
                        chunk,
                        active_potential,
                        evaluator,
                        config,
                        job_index=job_index,
                        opt_config=opt_config,
                        conformer_filter=conformer_filter,
                        stepper_factory=stepper_factory,
                        on_progress=progress,
                        on_event=on_event,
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
        conformer_filter: ConformerFilter | None = None,
        stepper_factory: StepperFactory | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
        on_event: EventSink | None = None,
        mirror_stderr: bool = True,
        allow_unsafe_pickle: bool = False,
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
            manager.start(initializer=_manager_initializer)
            try:
                log_queue: QueueLike[logging.LogRecord | None] = manager.Queue(_LOG_QUEUE_MAXSIZE)
                chunk_queue: QueueLike[ChunkWorkItem | None] = manager.Queue()
                event_queue: QueueLike[RunEvent] | None = (
                    manager.Queue() if (on_event is not None or progress is not None) else None
                )
                error_queue: QueueLike[WorkerErrorPayload] = manager.Queue()

                with RunLogger(
                    plan.job_dir / "Auto3D.log",
                    log_level=log_level,
                    log_queue=log_queue,
                    mirror_stderr=mirror_stderr,
                    event_queue=event_queue,
                    mp_context=mp_ctx,
                ) as run_logger:
                    run_logger.log_banner(config)
                    started: list[BaseProcess] = []
                    try:
                        n_consumers = len(plan.budget.devices)
                        producer = mp_ctx.Process(
                            target=producer_worker,
                            args=(plan.chunks, config, chunk_queue, log_queue, log_level),
                            kwargs={
                                "n_consumers": n_consumers,
                                "event_queue": event_queue,
                                "error_queue": error_queue,
                            },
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
                                    event_queue,
                                ),
                                kwargs={
                                    "worker_id": f"consumer-{idx}-{device_str}",
                                    "conformer_filter": conformer_filter,
                                    "stepper_factory": stepper_factory,
                                    "error_queue": error_queue,
                                    "allow_unsafe_pickle": allow_unsafe_pickle,
                                },
                            )
                            for idx, device_str in enumerate(plan.budget.devices, start=1)
                        ]
                        producer.start()
                        started.append(producer)
                        for consumer in consumers:
                            consumer.start()
                            started.append(consumer)

                        report = self.supervisor.supervise(
                            producer,
                            consumers,
                            chunk_queue,
                            event_queue=event_queue,
                            error_queue=error_queue,
                            on_event=on_event,
                            progress=progress,
                        )
                    finally:
                        for proc in started:
                            terminate_process(proc)

                # Flush any trailing AdvisoryEvents emitted by logger_process during RunLogger.close().
                if event_queue is not None:
                    drain_event_queue(event_queue, on_event=on_event, progress=progress)

                return report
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
        execution: ExecutionMode,
        *,
        has_injected_potential: bool,
        conformer_filter: ConformerFilter | None = None,
        stepper_factory: StepperFactory | None = None,
    ) -> bool:
        """Return True for in-process execution, False for multiprocess."""
        if execution not in ("auto", "inprocess", "multiprocess"):
            raise ConfigurationError(
                f"Invalid execution mode {execution!r}; expected 'auto', 'inprocess', or "
                "'multiprocess'."
            )
        effective: ExecutionMode = (
            self.config.compute.execution if execution == "auto" else execution
        )

        unpicklable: list[str] = []
        if has_injected_potential:
            unpicklable.append("an injected potential instance")
        if conformer_filter is not None and not _is_picklable(conformer_filter):
            unpicklable.append("a non-picklable conformer_filter")
        if stepper_factory is not None and not _is_picklable(stepper_factory):
            unpicklable.append("a non-picklable stepper_factory")

        if unpicklable:
            if effective == "multiprocess":
                joined = ", ".join(unpicklable)
                raise ConfigurationError(
                    f"{joined[0].upper() + joined[1:]} cannot cross the spawn boundary; "
                    "use execution='inprocess' or execution='auto'."
                )
            return True

        if effective == "inprocess":
            return True

        if mp.current_process().daemon:
            if effective == "multiprocess":
                raise ConfigurationError(
                    "Cannot use execution='multiprocess' inside a daemonic process "
                    "(daemonic processes are not allowed to spawn children); "
                    "use execution='inprocess' or execution='auto'."
                )
            logger.info("Running inside a daemonic process; falling back to in-process execution.")
            return True

        return False

    def run_file(
        self,
        input_path: str | Path,
        *,
        output_path: str | Path | None = None,
        overwrite: bool = False,
        execution: ExecutionMode = "auto",
        potential: Potential | None = None,
        conformer_filter: ConformerFilter | None = None,
        stepper_factory: StepperFactory | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
        on_event: EventSink | None = None,
        mirror_stderr: bool = True,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
        allow_unsafe_pickle: bool = False,
    ) -> ConformerResult:
        """Run the full file-based conformer pipeline and return a :class:`ConformerResult`."""
        started = time.monotonic()
        src = Path(input_path)
        out = Path(output_path) if output_path is not None else None

        use_inprocess = self._resolve_execution_mode(
            execution,
            has_injected_potential=potential is not None,
            conformer_filter=conformer_filter,
            stepper_factory=stepper_factory,
        )

        if out is not None:
            check_output_not_input(src, out)
            check_output_overwrite(out, overwrite=overwrite)

        if not src.exists():
            raise InputValidationError(f"Input file does not exist: {src}")
        if not src.is_file():
            raise InputValidationError(f"Input path is not a file: {src}")
        fmt = detect_input_format(src)
        if self.config.tautomers.enabled and fmt != "smi":
            raise ConfigurationError(
                f"Tautomer enumeration on files requires a '.smi' input file, got {src.suffix!r}."
            )

        preflight_started = time.monotonic()
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PREFLIGHT,
                status=StageStatus.RUNNING,
                detail=src.name,
            ),
        )
        try:
            if potential is None:
                resolved = validate_environment(
                    self.config,
                    stepper_factory=stepper_factory,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
                validate_file_for_potential(src, self.config, resolved, on_event=on_event)
            else:
                validate_backends(self.config, stepper_factory=stepper_factory)
                validate_file_for_spec(src, self.config, potential.spec, on_event=on_event)
        except BaseException as exc:
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.PREFLIGHT,
                    status=StageStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=time.monotonic() - preflight_started,
                ),
            )
            raise
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PREFLIGHT,
                status=StageStatus.COMPLETED,
                detail=self.config.potential,
                elapsed_seconds=time.monotonic() - preflight_started,
            ),
        )

        plan_started = time.monotonic()
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PLAN,
                status=StageStatus.RUNNING,
                detail=src.name,
            ),
        )
        budget_cfg, device_override = _budget_config_for_potential(self.config, potential)
        try:
            if device_override is not None and isinstance(self.planner, ChunkPlanner):
                plan = self.planner.plan_file(
                    src,
                    budget_cfg,
                    output_path=out,
                    device_override=device_override,
                    gpu_probe=gpu_probe,
                    cpu_probe=cpu_probe,
                )
            else:
                plan = self.planner.plan_file(
                    src,
                    budget_cfg,
                    output_path=out,
                    gpu_probe=gpu_probe,
                    cpu_probe=cpu_probe,
                )
        except BaseException as exc:
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.PLAN,
                    status=StageStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=time.monotonic() - plan_started,
                ),
            )
            raise
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PLAN,
                status=StageStatus.COMPLETED,
                total=len(plan.chunks),
                detail=f"{len(plan.expected_ids)} input(s), {len(plan.chunks)} chunk(s)",
                elapsed_seconds=time.monotonic() - plan_started,
            ),
        )

        opt_config = resolve_opt_config(self.config, plan.budget)
        effective_batch_atoms = (
            opt_config.batch_atoms
            if opt_config.batch_atoms is not None
            else plan.budget.batch_atoms
        )
        run_devices = (str(potential.device),) if potential is not None else plan.budget.devices
        emit_event(
            on_event,
            RunStartedEvent(
                command="conformers",
                input_label=src.name,
                potential=self.config.potential,
                devices=run_devices,
                memory_gb=plan.budget.memory_gb,
                memory_source=plan.budget.memory_source,
                n_inputs=len(plan.expected_ids),
                n_chunks=len(plan.chunks),
                batch_atoms=effective_batch_atoms,
                selection=_format_selection(self.config.selection),
                stages=_planned_stages(self.config, is_file=True),
            ),
        )

        try:
            if use_inprocess:
                InProcessExecutor().run(
                    plan,
                    self.config,
                    potential=potential,
                    conformer_filter=conformer_filter,
                    stepper_factory=stepper_factory,
                    progress=progress,
                    on_event=on_event,
                    mirror_stderr=mirror_stderr,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
            else:
                report = MultiprocessExecutor(supervisor=self.supervisor).run(
                    plan,
                    self.config,
                    conformer_filter=conformer_filter,
                    stepper_factory=stepper_factory,
                    progress=progress,
                    on_event=on_event,
                    mirror_stderr=mirror_stderr,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
                _check_supervision_report(report, plan.job_dir)

            finalize_started = time.monotonic()
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.FINALIZE,
                    status=StageStatus.RUNNING,
                    detail=plan.output_path.name,
                ),
            )
            elapsed = time.monotonic() - started
            try:
                with _inprocess_log_context(
                    plan.job_dir / "Auto3D.log",
                    _effective_log_level(self.config),
                    mirror_stderr=mirror_stderr,
                    on_event=on_event,
                ):
                    result = self.finalizer.finalize(
                        plan,
                        elapsed_seconds=elapsed,
                        strip_tautomers=self.config.tautomers.enabled,
                        potential=self.config.potential,
                        overwrite=overwrite,
                    )
            except BaseException as exc:
                emit_event(
                    on_event,
                    StageEvent(
                        stage=StageId.FINALIZE,
                        status=StageStatus.FAILED,
                        detail=f"{type(exc).__name__}: {exc}",
                        elapsed_seconds=time.monotonic() - finalize_started,
                    ),
                )
                raise
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.FINALIZE,
                    status=StageStatus.COMPLETED,
                    completed=result.n_conformers,
                    total=len(plan.expected_ids),
                    detail=str(result.output_path) if result.output_path is not None else "",
                    elapsed_seconds=time.monotonic() - finalize_started,
                ),
            )
            return result
        finally:
            if plan.encoded_input_path.is_file():
                plan.encoded_input_path.unlink(missing_ok=True)

    def run_in_memory(
        self,
        records: Sequence[MolRecord],
        *,
        potential: Potential | None = None,
        conformer_filter: ConformerFilter | None = None,
        stepper_factory: StepperFactory | None = None,
        progress: Callable[[ProgressEvent], None] | None = None,
        on_event: EventSink | None = None,
        mirror_stderr: bool = True,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
        allow_unsafe_pickle: bool = False,
    ) -> ConformerResult:
        """Run the true zero-disk in-memory conformer pipeline on RDKit :class:`MolRecord`s."""
        started = time.monotonic()

        # Short-circuit empty inputs before environment preflight or model downloads.
        if not records:
            return ConformerResult(
                output_path=None,
                molecules=(),
                n_molecules=0,
                n_conformers=0,
                failures=(),
                elapsed_seconds=time.monotonic() - started,
                job_dir=None,
                potential=self.config.potential,
            )

        preflight_started = time.monotonic()
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PREFLIGHT,
                status=StageStatus.RUNNING,
                total=len(records),
            ),
        )
        try:
            if potential is None:
                resolved = validate_environment(
                    self.config,
                    stepper_factory=stepper_factory,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
                spec = resolved.spec
            else:
                validate_backends(self.config, stepper_factory=stepper_factory)
                spec = potential.spec

            usable_mols = [rec.mol for rec in records if not has_dummy_atoms(rec.mol)]
            validate_molecules(usable_mols, spec)
            emit_compatibility_advisories(usable_mols, spec, on_event=on_event)
        except BaseException as exc:
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.PREFLIGHT,
                    status=StageStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=time.monotonic() - preflight_started,
                ),
            )
            raise
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PREFLIGHT,
                status=StageStatus.COMPLETED,
                total=len(records),
                detail=self.config.potential,
                elapsed_seconds=time.monotonic() - preflight_started,
            ),
        )

        plan_started = time.monotonic()
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PLAN,
                status=StageStatus.RUNNING,
                total=len(records),
            ),
        )
        budget_cfg, device_override = _budget_config_for_potential(self.config, potential)
        try:
            budget = plan_compute_budget(
                budget_cfg,
                device_override=device_override,
                gpu_probe=gpu_probe,
                cpu_probe=cpu_probe,
            )
            opt_config = resolve_opt_config(self.config, budget)
            batch_atoms = (
                opt_config.batch_atoms if opt_config.batch_atoms is not None else budget.batch_atoms
            )
        except BaseException as exc:
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.PLAN,
                    status=StageStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=time.monotonic() - plan_started,
                ),
            )
            raise
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.PLAN,
                status=StageStatus.COMPLETED,
                total=len(records),
                detail=f"{len(records)} input(s), in-memory",
                elapsed_seconds=time.monotonic() - plan_started,
            ),
        )

        run_devices = (str(potential.device),) if potential is not None else budget.devices
        emit_event(
            on_event,
            RunStartedEvent(
                command="conformers",
                input_label=f"<in-memory: {len(records)} molecule(s)>",
                potential=self.config.potential,
                devices=run_devices,
                memory_gb=budget.memory_gb,
                memory_source=budget.memory_source,
                n_inputs=len(records),
                n_chunks=1,
                batch_atoms=batch_atoms,
                selection=_format_selection(self.config.selection),
                stages=_planned_stages(self.config, is_file=False),
            ),
        )

        with _inprocess_log_context(
            None,
            _effective_log_level(self.config),
            mirror_stderr=mirror_stderr,
            on_event=on_event,
        ):
            if potential is None:
                _warn_multi_gpu_truncation(
                    budget.devices,
                    context="In-memory",
                    on_event=on_event,
                )
                active_potential = load_potential_stage(
                    self.config,
                    budget.devices[0],
                    on_event=on_event,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
            else:
                apply_torch_config(TorchConfig.from_compute_config(self.config.compute))
                active_potential = potential
                emit_event(
                    on_event,
                    StageEvent(
                        stage=StageId.MODEL_LOAD,
                        status=StageStatus.SKIPPED,
                        device=str(active_potential.device),
                        detail="injected potential",
                    ),
                )
            evaluator = BatchedEvaluator(active_potential, batch_atoms=batch_atoms)

            mols, failures = run_in_memory_pipeline(
                records,
                self.config,
                potential=active_potential,
                evaluator=evaluator,
                conformer_filter=conformer_filter,
                stepper_factory=stepper_factory,
                on_progress=progress,
                on_event=on_event,
            )

        strip_tautomers = self.config.tautomers.enabled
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
            potential=self.config.potential,
        )
