"""Public standalone batched geometry optimization API (single-pass I/O)."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from Auto3D.api._io import (
    _UNSET,
    Input3D,
    _Unset,
    emit_event,
    finalize_sdf_output,
    potential_label_preview,
    prepare_3d_input,
    prepare_potential_for_mols,
    resolve_out_path,
    validate_mapping_options,
)
from Auto3D.domain.properties import (
    converged_or_unfiltered,
    get_mol_id,
    get_opt_failed,
    is_oscillating,
    opt_succeeded_or_unfiltered,
)
from Auto3D.engines.batch_opt.driver import optimize_mols
from Auto3D.engines.batch_opt.steppers import StepperFactory, create_stepper
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.constants import DEFAULT_BATCH_ATOMS
from Auto3D.foundation.events import (
    EventSink,
    ProgressEvent,
    RunStartedEvent,
    StageEvent,
    StageId,
    StageStatus,
)
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.io.records import record_name
from Auto3D.io.results import FailedRecord, OptimizeResult

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

__all__ = ["optimize_geometry"]


def _build_opt_setup(
    config: OptimizationConfig | None,
    *,
    force_tol: float | None,
    max_steps: int | None,
    patience: int | None | _Unset,
    optimizer: str | StepperFactory | None,
    optimizer_options: Mapping[str, Any] | None,
    batch_atoms: int | None,
) -> tuple[OptimizationConfig, StepperFactory]:
    if config is not None and not isinstance(config, OptimizationConfig):
        raise ConfigurationError(
            f"config must be an OptimizationConfig instance or None, got {type(config).__name__}."
        )
    validated_opts = validate_mapping_options(optimizer_options, "optimizer_options")

    base = OptimizationConfig() if config is None else config
    overrides: dict[str, Any] = {}
    if force_tol is not None:
        overrides["force_tol"] = force_tol
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if not isinstance(patience, _Unset):
        overrides["patience"] = patience
    if batch_atoms is not None:
        overrides["batch_atoms"] = batch_atoms

    explicit_stepper: StepperFactory | None = None
    if optimizer is not None:
        if isinstance(optimizer, str):
            overrides["optimizer"] = optimizer
        elif callable(optimizer):
            if validated_opts:
                raise ConfigurationError(
                    "optimizer_options cannot be combined with a callable StepperFactory; "
                    "bind options directly inside your factory."
                )
            explicit_stepper = optimizer
        else:
            raise ConfigurationError(
                "optimizer must be a registered optimizer name string, StepperFactory callable, "
                f"or None, got {type(optimizer).__name__}."
            )

    if validated_opts is not None and explicit_stepper is None:
        overrides["options"] = validated_opts

    opt_cfg = base.with_overrides(**overrides) if overrides else base
    resolved_stepper = (
        explicit_stepper
        if explicit_stepper is not None
        else create_stepper(opt_cfg.optimizer, **opt_cfg.options)
    )
    return opt_cfg, resolved_stepper


def optimize_geometry(
    inputs: Input3D,
    *,
    potential: str | Potential = "aimnet2",
    device: str | torch.device = "auto",
    config: OptimizationConfig | None = None,
    force_tol: float | None = None,
    max_steps: int | None = None,
    patience: int | None | _Unset = _UNSET,
    optimizer: str | StepperFactory | None = None,
    optimizer_options: Mapping[str, Any] | None = None,
    batch_atoms: int | None = None,
    compile_model: bool = False,
    allow_tf32: bool = False,
    offline: bool = False,
    output: Path | str | None = None,
    overwrite: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
) -> OptimizeResult:
    """Optimize 3D molecular geometries in size-homogeneous batches with single-pass I/O.

    Pass ``patience=None`` to explicitly disable oscillation dropping; omitting
    ``patience`` preserves ``config.patience`` (default ``250``).
    """
    started = time.monotonic()

    opt_cfg, stepper_factory = _build_opt_setup(
        config,
        force_tol=force_tol,
        max_steps=max_steps,
        patience=patience,
        optimizer=optimizer,
        optimizer_options=optimizer_options,
        batch_atoms=batch_atoms,
    )

    prepared = prepare_3d_input(inputs, output=output, overwrite=overwrite)
    if not prepared.classified.kept:
        pot_label = potential_label_preview(potential)
        out_path = resolve_out_path(None, output, label="", tag="opt", overwrite=overwrite)
        finalize_sdf_output(out_path, ())
        return OptimizeResult(
            output_path=out_path,
            molecules=(),
            n_converged=0,
            n_failed=0,
            failures=prepared.skipped_failures,
            elapsed_seconds=time.monotonic() - started,
            potential=pot_label,
        )

    mols = [rec.mol for rec in prepared.classified.kept]
    effective_batch_atoms = (
        opt_cfg.batch_atoms if opt_cfg.batch_atoms is not None else DEFAULT_BATCH_ATOMS
    )

    def _emit_run_started(pot_label: str, device_str: str) -> None:
        emit_event(
            on_event,
            RunStartedEvent(
                command="optimize",
                input_label=prepared.input_label,
                potential=pot_label,
                devices=(device_str,),
                n_inputs=len(mols),
                batch_atoms=effective_batch_atoms,
                stages=(StageId.MODEL_LOAD, StageId.OPTIMIZE),
            ),
        )

    active_potential, label = prepare_potential_for_mols(
        potential,
        device,
        mols=mols,
        for_thermo=False,
        compile_model=compile_model,
        allow_tf32=allow_tf32,
        offline=offline,
        on_event=on_event,
        on_ready=_emit_run_started,
    )
    out_path = resolve_out_path(
        prepared.input_path,
        output,
        label=label,
        tag="opt",
        overwrite=overwrite,
    )

    device_str = str(active_potential.device)
    stage_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.OPTIMIZE,
            status=StageStatus.RUNNING,
            device=device_str,
            total=len(mols),
        ),
    )
    try:
        optimized = optimize_mols(
            mols,
            active_potential,
            opt_cfg,
            copy=(prepared.input_path is None),
            stepper_factory=stepper_factory,
            progress_cb=progress,
            on_event=on_event,
            device_label=device_str,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.OPTIMIZE,
                status=StageStatus.FAILED,
                device=device_str,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - stage_started,
            ),
        )
        raise

    n_converged = sum(
        1 for mol in optimized if converged_or_unfiltered(mol) and opt_succeeded_or_unfiltered(mol)
    )
    n_failed = len(optimized) - n_converged

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.OPTIMIZE,
            status=StageStatus.COMPLETED,
            device=device_str,
            completed=n_converged,
            total=len(mols),
            elapsed_seconds=time.monotonic() - stage_started,
        ),
    )

    runtime_failures: list[FailedRecord] = []
    for rec, mol in zip(prepared.classified.kept, optimized, strict=True):
        if converged_or_unfiltered(mol) and opt_succeeded_or_unfiltered(mol):
            continue
        reason = get_opt_failed(mol) or ("oscillating" if is_oscillating(mol) else "not_converged")
        runtime_failures.append(
            FailedRecord(
                id=get_mol_id(mol) or record_name(mol, fallback=rec.name),
                reason=reason,
                stage=StageId.OPTIMIZE.value,
                source_index=rec.index,
            )
        )

    finalize_sdf_output(out_path, optimized)

    return OptimizeResult(
        output_path=out_path,
        molecules=tuple(optimized),
        n_converged=n_converged,
        n_failed=n_failed,
        failures=(*prepared.skipped_failures, *runtime_failures),
        elapsed_seconds=time.monotonic() - started,
        potential=label,
    )
