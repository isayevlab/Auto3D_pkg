"""Public harmonic and quasi-harmonic (RRHO/qRRHO) thermochemistry API."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdkit import Chem

from Auto3D.api._io import (
    Input3D,
    emit_event,
    finalize_sdf_output,
    potential_label_preview,
    prepare_3d_input,
    prepare_potential_for_mols,
    resolve_out_path,
    validate_mapping_options,
)
from Auto3D.domain.properties import get_mol_id
from Auto3D.engines.thermo.relaxer import SingleMolRelaxer
from Auto3D.engines.thermo.rrho import ThermoModel, create_thermo_model
from Auto3D.engines.thermo.runner import (
    TRANSITION_STATE_FAILURE,
    MolThermoResult,
    compute_thermo_mols,
)
from Auto3D.foundation.config import ThermoConfig
from Auto3D.foundation.events import (
    EventSink,
    RunStartedEvent,
    StageEvent,
    StageId,
    StageStatus,
)
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.io.records import record_name
from Auto3D.io.results import FailedRecord, ThermoResult

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

__all__ = ["compute_thermo"]


def _build_thermo_setup(
    config: ThermoConfig | None,
    *,
    temperature_k: float | Callable[[Chem.Mol], float] | None,
    pressure_pa: float | None,
    model: str | ThermoModel | None,
    model_options: Mapping[str, Any] | None,
    low_freq_cutoff_cm: float | None,
    imag_cutoff_cm: float | None,
    force_tol: float | None,
    max_steps: int | None,
    relative_gibbs: bool | None,
    relaxer: SingleMolRelaxer | None,
) -> tuple[ThermoConfig, ThermoModel, float | Callable[[Chem.Mol], float] | None]:
    if config is not None and not isinstance(config, ThermoConfig):
        raise ConfigurationError(
            f"config must be a ThermoConfig instance or None, got {type(config).__name__}."
        )
    if relaxer is not None and not isinstance(relaxer, SingleMolRelaxer):
        raise ConfigurationError(
            f"relaxer must implement SingleMolRelaxer or be None, got {type(relaxer).__name__}."
        )
    validated_opts = validate_mapping_options(model_options, "model_options")

    base = ThermoConfig() if config is None else config
    overrides: dict[str, Any] = {}

    temp_arg: float | Callable[[Chem.Mol], float] | None = None
    if temperature_k is not None:
        if callable(temperature_k):
            temp_arg = temperature_k
        else:
            overrides["temperature_k"] = temperature_k

    if pressure_pa is not None:
        overrides["pressure_pa"] = pressure_pa
    if low_freq_cutoff_cm is not None:
        overrides["low_freq_cutoff_cm"] = low_freq_cutoff_cm
    if imag_cutoff_cm is not None:
        overrides["imag_cutoff_cm"] = imag_cutoff_cm
    if force_tol is not None:
        overrides["force_tol"] = force_tol
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if relative_gibbs is not None:
        overrides["relative_gibbs"] = relative_gibbs

    explicit_model: ThermoModel | None = None
    if model is not None:
        if isinstance(model, str):
            overrides["model"] = model
        elif isinstance(model, ThermoModel):
            if validated_opts:
                raise ConfigurationError(
                    "model_options cannot be combined with a ThermoModel instance; "
                    "configure the model instance directly."
                )
            if low_freq_cutoff_cm is not None:
                raise ConfigurationError(
                    "low_freq_cutoff_cm cannot be combined with a ThermoModel instance; "
                    "configure the cutoff directly on the model instance."
                )
            explicit_model = model
        else:
            raise ConfigurationError(
                "model must be a thermochemistry model name string, ThermoModel instance, or "
                f"None, got {type(model).__name__}."
            )

    if validated_opts is not None and explicit_model is None:
        overrides["model_options"] = validated_opts

    cfg = base.with_overrides(**overrides) if overrides else base
    if explicit_model is not None:
        active_model = explicit_model
    else:
        if "low_freq_cutoff_cm" in cfg.model_options:
            raise ConfigurationError(
                "Specify 'low_freq_cutoff_cm' directly rather than inside model_options."
            )
        active_model = create_thermo_model(
            cfg.model,
            low_freq_cutoff_cm=cfg.low_freq_cutoff_cm,
            **cfg.model_options,
        )
    return cfg, active_model, temp_arg


def _resolve_result_temperature(
    cfg: ThermoConfig,
    temp_arg: float | Callable[[Chem.Mol], float] | None,
    records: Sequence[MolThermoResult],
) -> float | None:
    """Resolve ``ThermoResult.temperature_k`` without fabricating stale defaults for callables."""
    if not callable(temp_arg):
        return cfg.temperature_k
    temps: list[float] = []
    for rec in records:
        if rec.failed_reason is not None or rec.terms is None:
            continue
        val = float(rec.terms.temperature_k)
        if not math.isfinite(val):
            return None
        temps.append(val)
    if not temps:
        return None
    first = temps[0]
    if all(math.isclose(t, first, rel_tol=1e-9, abs_tol=1e-9) for t in temps[1:]):
        return first
    return None


def compute_thermo(
    inputs: Input3D,
    *,
    potential: str | Potential = "aimnet2",
    device: str | torch.device = "auto",
    config: ThermoConfig | None = None,
    temperature_k: float | Callable[[Chem.Mol], float] | None = None,
    pressure_pa: float | None = None,
    model: str | ThermoModel | None = None,
    model_options: Mapping[str, Any] | None = None,
    low_freq_cutoff_cm: float | None = None,
    imag_cutoff_cm: float | None = None,
    force_tol: float | None = None,
    max_steps: int | None = None,
    relative_gibbs: bool | None = None,
    relaxer: SingleMolRelaxer | None = None,
    allow_tf32: bool = False,
    offline: bool = False,
    output: Path | str | None = None,
    overwrite: bool = False,
    on_event: EventSink | None = None,
) -> ThermoResult:
    """Relax structures to stationary points, compute Hessians, and evaluate thermochemistry.

    Defective inputs (unparseable, missing conformers, implicit hydrogens, or dummy atoms)
    are recorded exclusively in :attr:`ThermoResult.failures` (stage ``'preflight'``) and
    are never double-counted in ``molecules``, ``records``, or ``n_failed``. Preserves full
    :class:`MolThermoResult` diagnostics on :attr:`ThermoResult.records`.
    """
    started = time.monotonic()

    cfg, active_model, temp_arg = _build_thermo_setup(
        config,
        temperature_k=temperature_k,
        pressure_pa=pressure_pa,
        model=model,
        model_options=model_options,
        low_freq_cutoff_cm=low_freq_cutoff_cm,
        imag_cutoff_cm=imag_cutoff_cm,
        force_tol=force_tol,
        max_steps=max_steps,
        relative_gibbs=relative_gibbs,
        relaxer=relaxer,
    )

    prepared = prepare_3d_input(inputs, output=output, overwrite=overwrite)
    if not prepared.classified.kept:
        pot_label = potential_label_preview(potential)
        out_path = resolve_out_path(None, output, label="", tag="G", overwrite=overwrite)
        finalize_sdf_output(out_path, ())
        return ThermoResult(
            output_path=out_path,
            molecules=(),
            records=(),
            n_succeeded=0,
            n_failed=0,
            n_transition_states=0,
            failures=prepared.skipped_failures,
            elapsed_seconds=time.monotonic() - started,
            temperature_k=None if callable(temp_arg) else cfg.temperature_k,
            model=active_model.name,
            potential=pot_label,
        )

    kept_mols = [rec.mol for rec in prepared.classified.kept]

    def _emit_run_started(pot_label: str, device_str: str) -> None:
        emit_event(
            on_event,
            RunStartedEvent(
                command="thermo",
                input_label=prepared.input_label,
                potential=pot_label,
                devices=(device_str,),
                n_inputs=len(kept_mols),
                stages=(StageId.MODEL_LOAD, StageId.THERMO),
            ),
        )

    active_potential, label = prepare_potential_for_mols(
        potential,
        device,
        mols=kept_mols,
        for_thermo=True,
        allow_tf32=allow_tf32,
        offline=offline,
        on_event=on_event,
        on_ready=_emit_run_started,
    )
    out_path = resolve_out_path(
        prepared.input_path,
        output,
        label=label,
        tag="G",
        overwrite=overwrite,
    )

    device_str = str(active_potential.device)
    stage_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.THERMO,
            status=StageStatus.RUNNING,
            device=device_str,
            total=len(kept_mols),
        ),
    )
    try:
        thermo_records = compute_thermo_mols(
            kept_mols,
            active_potential,
            cfg,
            temperature=temp_arg,
            thermo_model=active_model,
            relaxer=relaxer,
            on_event=on_event,
            copy=(prepared.input_path is None),
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.THERMO,
                status=StageStatus.FAILED,
                device=device_str,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - stage_started,
            ),
        )
        raise

    n_succeeded = sum(1 for res in thermo_records if res.failed_reason is None)
    n_failed = sum(1 for res in thermo_records if res.failed_reason is not None)
    n_transition_states = sum(
        1
        for res in thermo_records
        if (res.spectrum is not None and res.spectrum.is_transition_state)
        or res.failed_reason == TRANSITION_STATE_FAILURE
    )

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.THERMO,
            status=StageStatus.COMPLETED,
            device=device_str,
            completed=len(thermo_records),
            total=len(kept_mols),
            elapsed_seconds=time.monotonic() - stage_started,
        ),
    )

    ordered_mols = tuple(res.mol for res in thermo_records)
    runtime_failures = tuple(
        FailedRecord(
            id=get_mol_id(res.mol) or record_name(res.mol, fallback=rec.name),
            reason=res.failed_reason,
            stage=StageId.THERMO.value,
            source_index=rec.index,
        )
        for rec, res in zip(prepared.classified.kept, thermo_records, strict=True)
        if res.failed_reason is not None
    )

    finalize_sdf_output(out_path, ordered_mols)

    result_temp = _resolve_result_temperature(cfg, temp_arg, thermo_records)

    return ThermoResult(
        output_path=out_path,
        molecules=ordered_mols,
        records=tuple(thermo_records),
        n_succeeded=n_succeeded,
        n_failed=n_failed,
        n_transition_states=n_transition_states,
        failures=(*prepared.skipped_failures, *runtime_failures),
        elapsed_seconds=time.monotonic() - started,
        temperature_k=result_temp,
        model=active_model.name,
        potential=label,
    )
