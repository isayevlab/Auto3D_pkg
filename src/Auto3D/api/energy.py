"""Public single-point energy API (energy-only forward pass, zero backward)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from Auto3D.api._io import (
    Input3D,
    emit_event,
    finalize_sdf_output,
    potential_label_preview,
    prepare_3d_input,
    prepare_potential_for_mols,
    resolve_out_path,
    validate_positive_int_opt,
)
from Auto3D.domain.properties import read_energy_hartree
from Auto3D.engines.batch_opt.driver import single_point_mols
from Auto3D.foundation.constants import DEFAULT_BATCH_ATOMS
from Auto3D.foundation.events import (
    EventSink,
    RunStartedEvent,
    StageEvent,
    StageId,
    StageStatus,
)
from Auto3D.foundation.properties import EnergyBasis
from Auto3D.io.results import EnergyResult

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

__all__ = ["compute_energy"]


def compute_energy(
    inputs: Input3D,
    *,
    potential: str | Potential = "aimnet2",
    device: str | torch.device = "auto",
    batch_atoms: int | None = None,
    compile_model: bool = False,
    allow_tf32: bool = False,
    offline: bool = False,
    output: Path | str | None = None,
    overwrite: bool = False,
    on_event: EventSink | None = None,
) -> EnergyResult:
    """Evaluate single-point electronic energies (Hartree) without computing forces.

    Accepts a :class:`pathlib.Path` to an ``.sdf`` file, a single 3D ``Chem.Mol``, or a sequence
    of 3D ``Chem.Mol`` objects. Stamps canonical ``e_hartree`` on each evaluated molecule
    and writes atomically when given a file input or an explicit ``output`` path.
    """
    started = time.monotonic()

    validated_batch_atoms = validate_positive_int_opt(batch_atoms, "batch_atoms")
    effective_batch_atoms = (
        DEFAULT_BATCH_ATOMS if validated_batch_atoms is None else validated_batch_atoms
    )

    prepared = prepare_3d_input(inputs, output=output, overwrite=overwrite)
    if not prepared.classified.kept:
        pot_label = potential_label_preview(potential)
        out_path = resolve_out_path(None, output, label="", tag="E", overwrite=overwrite)
        finalize_sdf_output(out_path, ())
        return EnergyResult(
            output_path=out_path,
            molecules=(),
            energies_hartree=(),
            failures=prepared.skipped_failures,
            elapsed_seconds=time.monotonic() - started,
            potential=pot_label,
        )

    mols = [rec.mol for rec in prepared.classified.kept]

    def _emit_run_started(pot_label: str, device_str: str) -> None:
        emit_event(
            on_event,
            RunStartedEvent(
                command="energy",
                input_label=prepared.input_label,
                potential=pot_label,
                devices=(device_str,),
                n_inputs=len(mols),
                batch_atoms=effective_batch_atoms,
                stages=(StageId.MODEL_LOAD, StageId.ENERGY),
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
        tag="E",
        overwrite=overwrite,
    )

    device_str = str(active_potential.device)
    stage_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.ENERGY,
            status=StageStatus.RUNNING,
            device=device_str,
            total=len(mols),
        ),
    )
    try:
        evaluated = single_point_mols(
            mols,
            active_potential,
            batch_atoms=effective_batch_atoms,
            copy=(prepared.input_path is None),
            on_event=on_event,
            device_label=device_str,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.ENERGY,
                status=StageStatus.FAILED,
                device=device_str,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - stage_started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.ENERGY,
            status=StageStatus.COMPLETED,
            device=device_str,
            completed=len(evaluated),
            total=len(mols),
            elapsed_seconds=time.monotonic() - stage_started,
        ),
    )

    energies_ha = tuple(read_energy_hartree(mol, basis=EnergyBasis.ELECTRONIC) for mol in evaluated)
    finalize_sdf_output(out_path, evaluated)

    return EnergyResult(
        output_path=out_path,
        molecules=tuple(evaluated),
        energies_hartree=energies_ha,
        failures=prepared.skipped_failures,
        elapsed_seconds=time.monotonic() - started,
        potential=label,
    )
