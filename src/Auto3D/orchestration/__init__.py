"""Orchestration layer (L4): resource budgeting, workspaces, preflight, workers, and pipeline execution.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.orchestration`` or
pure-stdlib submodules (such as ``logging_runtime``) never eagerly loads
Pydantic, RDKit, PyTorch, NumPy, or Rich.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Finalizer
    "OutputFinalizer",
    # Logging runtime
    "DropOnFullQueueHandler",
    "RunLogger",
    "attach_worker_log_handler",
    "logger_process",
    # Preflight
    "emit_compatibility_advisories",
    "validate_backends",
    "validate_environment",
    "validate_file_for_potential",
    "validate_file_for_spec",
    "validate_mols_for_potential",
    # Resources
    "ComputeBudget",
    "CpuMemoryProbe",
    "GpuProbe",
    "NvidiaSmiGpuProbe",
    "SystemCpuMemoryProbe",
    "plan_compute_budget",
    "scaled_batch_atoms",
    # Runner
    "ConformerPipeline",
    "ExecutionMode",
    "InProcessExecutor",
    "MultiprocessExecutor",
    # Stages
    "emit_event",
    "load_potential_stage",
    "resolve_opt_config",
    "run_in_memory_pipeline",
    "run_isomer_file_stage",
    "run_optimize_rank_file_stage",
    "run_tautomer_file_stage",
    # Supervisor
    "SupervisionReport",
    "WorkerErrorPayload",
    "WorkerSupervisor",
    "drain_error_queue",
    "drain_event_queue",
    "reconstruct_worker_error",
    "serialize_worker_error",
    # Workers
    "ChunkWorkItem",
    "consumer_worker",
    "producer_worker",
    # Workspace
    "ChunkPaths",
    "ChunkPlan",
    "ChunkPlanner",
    "ChunkWorkspace",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "OutputFinalizer": ("Auto3D.orchestration.finalizer", "OutputFinalizer"),
    "DropOnFullQueueHandler": ("Auto3D.orchestration.logging_runtime", "DropOnFullQueueHandler"),
    "RunLogger": ("Auto3D.orchestration.logging_runtime", "RunLogger"),
    "attach_worker_log_handler": (
        "Auto3D.orchestration.logging_runtime",
        "attach_worker_log_handler",
    ),
    "logger_process": ("Auto3D.orchestration.logging_runtime", "logger_process"),
    "emit_compatibility_advisories": (
        "Auto3D.orchestration.preflight",
        "emit_compatibility_advisories",
    ),
    "validate_backends": ("Auto3D.orchestration.preflight", "validate_backends"),
    "validate_environment": ("Auto3D.orchestration.preflight", "validate_environment"),
    "validate_file_for_potential": (
        "Auto3D.orchestration.preflight",
        "validate_file_for_potential",
    ),
    "validate_file_for_spec": ("Auto3D.orchestration.preflight", "validate_file_for_spec"),
    "validate_mols_for_potential": (
        "Auto3D.orchestration.preflight",
        "validate_mols_for_potential",
    ),
    "ComputeBudget": ("Auto3D.orchestration.resources", "ComputeBudget"),
    "CpuMemoryProbe": ("Auto3D.orchestration.resources", "CpuMemoryProbe"),
    "GpuProbe": ("Auto3D.orchestration.resources", "GpuProbe"),
    "NvidiaSmiGpuProbe": ("Auto3D.orchestration.resources", "NvidiaSmiGpuProbe"),
    "SystemCpuMemoryProbe": ("Auto3D.orchestration.resources", "SystemCpuMemoryProbe"),
    "plan_compute_budget": ("Auto3D.orchestration.resources", "plan_compute_budget"),
    "scaled_batch_atoms": ("Auto3D.orchestration.resources", "scaled_batch_atoms"),
    "ConformerPipeline": ("Auto3D.orchestration.runner", "ConformerPipeline"),
    "ExecutionMode": ("Auto3D.orchestration.runner", "ExecutionMode"),
    "InProcessExecutor": ("Auto3D.orchestration.runner", "InProcessExecutor"),
    "MultiprocessExecutor": ("Auto3D.orchestration.runner", "MultiprocessExecutor"),
    "emit_event": ("Auto3D.orchestration.stages", "emit_event"),
    "load_potential_stage": ("Auto3D.orchestration.stages", "load_potential_stage"),
    "resolve_opt_config": ("Auto3D.orchestration.stages", "resolve_opt_config"),
    "run_in_memory_pipeline": ("Auto3D.orchestration.stages", "run_in_memory_pipeline"),
    "run_isomer_file_stage": ("Auto3D.orchestration.stages", "run_isomer_file_stage"),
    "run_optimize_rank_file_stage": (
        "Auto3D.orchestration.stages",
        "run_optimize_rank_file_stage",
    ),
    "run_tautomer_file_stage": ("Auto3D.orchestration.stages", "run_tautomer_file_stage"),
    "SupervisionReport": ("Auto3D.orchestration.supervisor", "SupervisionReport"),
    "WorkerErrorPayload": ("Auto3D.orchestration.supervisor", "WorkerErrorPayload"),
    "WorkerSupervisor": ("Auto3D.orchestration.supervisor", "WorkerSupervisor"),
    "drain_error_queue": ("Auto3D.orchestration.supervisor", "drain_error_queue"),
    "drain_event_queue": ("Auto3D.orchestration.supervisor", "drain_event_queue"),
    "reconstruct_worker_error": ("Auto3D.orchestration.supervisor", "reconstruct_worker_error"),
    "serialize_worker_error": ("Auto3D.orchestration.supervisor", "serialize_worker_error"),
    "ChunkWorkItem": ("Auto3D.orchestration.workers", "ChunkWorkItem"),
    "consumer_worker": ("Auto3D.orchestration.workers", "consumer_worker"),
    "producer_worker": ("Auto3D.orchestration.workers", "producer_worker"),
    "ChunkPaths": ("Auto3D.orchestration.workspace", "ChunkPaths"),
    "ChunkPlan": ("Auto3D.orchestration.workspace", "ChunkPlan"),
    "ChunkPlanner": ("Auto3D.orchestration.workspace", "ChunkPlanner"),
    "ChunkWorkspace": ("Auto3D.orchestration.workspace", "ChunkWorkspace"),
}

if TYPE_CHECKING:
    from Auto3D.orchestration.finalizer import OutputFinalizer as OutputFinalizer
    from Auto3D.orchestration.logging_runtime import (
        DropOnFullQueueHandler as DropOnFullQueueHandler,
    )
    from Auto3D.orchestration.logging_runtime import RunLogger as RunLogger
    from Auto3D.orchestration.logging_runtime import (
        attach_worker_log_handler as attach_worker_log_handler,
    )
    from Auto3D.orchestration.logging_runtime import logger_process as logger_process
    from Auto3D.orchestration.preflight import (
        emit_compatibility_advisories as emit_compatibility_advisories,
    )
    from Auto3D.orchestration.preflight import validate_backends as validate_backends
    from Auto3D.orchestration.preflight import validate_environment as validate_environment
    from Auto3D.orchestration.preflight import (
        validate_file_for_potential as validate_file_for_potential,
    )
    from Auto3D.orchestration.preflight import validate_file_for_spec as validate_file_for_spec
    from Auto3D.orchestration.preflight import (
        validate_mols_for_potential as validate_mols_for_potential,
    )
    from Auto3D.orchestration.resources import ComputeBudget as ComputeBudget
    from Auto3D.orchestration.resources import CpuMemoryProbe as CpuMemoryProbe
    from Auto3D.orchestration.resources import GpuProbe as GpuProbe
    from Auto3D.orchestration.resources import NvidiaSmiGpuProbe as NvidiaSmiGpuProbe
    from Auto3D.orchestration.resources import SystemCpuMemoryProbe as SystemCpuMemoryProbe
    from Auto3D.orchestration.resources import plan_compute_budget as plan_compute_budget
    from Auto3D.orchestration.resources import scaled_batch_atoms as scaled_batch_atoms
    from Auto3D.orchestration.runner import ConformerPipeline as ConformerPipeline
    from Auto3D.orchestration.runner import ExecutionMode as ExecutionMode
    from Auto3D.orchestration.runner import InProcessExecutor as InProcessExecutor
    from Auto3D.orchestration.runner import MultiprocessExecutor as MultiprocessExecutor
    from Auto3D.orchestration.stages import emit_event as emit_event
    from Auto3D.orchestration.stages import load_potential_stage as load_potential_stage
    from Auto3D.orchestration.stages import resolve_opt_config as resolve_opt_config
    from Auto3D.orchestration.stages import run_in_memory_pipeline as run_in_memory_pipeline
    from Auto3D.orchestration.stages import run_isomer_file_stage as run_isomer_file_stage
    from Auto3D.orchestration.stages import (
        run_optimize_rank_file_stage as run_optimize_rank_file_stage,
    )
    from Auto3D.orchestration.stages import run_tautomer_file_stage as run_tautomer_file_stage
    from Auto3D.orchestration.supervisor import SupervisionReport as SupervisionReport
    from Auto3D.orchestration.supervisor import WorkerErrorPayload as WorkerErrorPayload
    from Auto3D.orchestration.supervisor import WorkerSupervisor as WorkerSupervisor
    from Auto3D.orchestration.supervisor import drain_error_queue as drain_error_queue
    from Auto3D.orchestration.supervisor import drain_event_queue as drain_event_queue
    from Auto3D.orchestration.supervisor import (
        reconstruct_worker_error as reconstruct_worker_error,
    )
    from Auto3D.orchestration.supervisor import serialize_worker_error as serialize_worker_error
    from Auto3D.orchestration.workers import ChunkWorkItem as ChunkWorkItem
    from Auto3D.orchestration.workers import consumer_worker as consumer_worker
    from Auto3D.orchestration.workers import producer_worker as producer_worker
    from Auto3D.orchestration.workspace import ChunkPaths as ChunkPaths
    from Auto3D.orchestration.workspace import ChunkPlan as ChunkPlan
    from Auto3D.orchestration.workspace import ChunkPlanner as ChunkPlanner
    from Auto3D.orchestration.workspace import ChunkWorkspace as ChunkWorkspace
else:

    def __getattr__(name: str) -> Any:
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            return getattr(importlib.import_module(module_name), attr)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    import types

    submodules = {
        name
        for name, obj in globals().items()
        if not name.startswith("_") and isinstance(obj, types.ModuleType)
    }
    return sorted(set(__all__) | submodules)
