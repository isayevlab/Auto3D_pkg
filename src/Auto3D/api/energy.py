"""Public single-point energy API (energy-only forward pass, zero backward)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from Auto3D.api._io import (
    MolInput,
    classify_mol_input,
    is_file_input,
    log_skipped_records,
    prepare_potential_for_mols,
    require_usable_records,
    resolve_out_path,
)
from Auto3D.domain.properties import EnergyBasis, read_energy_hartree
from Auto3D.engines.batch_opt.driver import single_point_mols
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.constants import DEFAULT_BATCH_ATOMS
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.io.results import EnergyResult, FailedRecord
from Auto3D.io.sdf import write_sdf_atomic

if TYPE_CHECKING:
    import torch

__all__ = ["compute_energy"]


def compute_energy(
    inputs: MolInput,
    *,
    engine: str | Potential = "aimnet2",
    device: str | torch.device = "auto",
    allow_tf32: bool = False,
    batch_atoms: int | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
) -> EnergyResult:
    """Evaluate single-point electronic energies (Hartree) without computing forces.

    Reads ``.sdf`` inputs in a single pass, stamps ``E_hartree`` and ``E_tot`` on
    each evaluated molecule, and writes atomically when given a file input or an
    explicit ``output`` path.
    """
    started = time.monotonic()

    if batch_atoms is not None and (
        isinstance(batch_atoms, bool) or not isinstance(batch_atoms, int) or batch_atoms < 1
    ):
        raise ConfigurationError(f"batch_atoms must be an integer >= 1, got {batch_atoms!r}.")
    effective_batch_atoms = DEFAULT_BATCH_ATOMS if batch_atoms is None else batch_atoms

    if output is not None:
        if is_file_input(inputs):
            check_output_not_input(inputs, output)
        check_output_overwrite(output, overwrite=overwrite)

    input_path, classified = classify_mol_input(inputs)
    log_skipped_records(classified.skipped)
    require_usable_records(classified, input_path)
    skipped = tuple(FailedRecord(id=rec.name, reason=rec.reason) for rec in classified.skipped)

    if not classified.kept:
        out_path = resolve_out_path(None, output, label="", tag="E", overwrite=overwrite)
        if out_path is not None:
            write_sdf_atomic(out_path, ())
        return EnergyResult(
            output_path=out_path,
            molecules=(),
            energies_hartree=(),
            skipped=skipped,
            elapsed_seconds=time.monotonic() - started,
        )

    mols = [rec.mol for rec in classified.kept]
    potential, label = prepare_potential_for_mols(
        engine,
        device,
        allow_tf32=allow_tf32,
        mols=mols,
        for_thermo=False,
    )
    out_path = resolve_out_path(
        input_path,
        output,
        label=label,
        tag="E",
        overwrite=overwrite,
    )

    evaluated = single_point_mols(
        mols,
        potential,
        batch_atoms=effective_batch_atoms,
        copy=(input_path is None),
    )
    energies_ha = tuple(read_energy_hartree(mol, basis=EnergyBasis.ELECTRONIC) for mol in evaluated)

    if out_path is not None:
        write_sdf_atomic(out_path, evaluated)

    return EnergyResult(
        output_path=out_path,
        molecules=tuple(evaluated),
        energies_hartree=energies_ha,
        skipped=skipped,
        elapsed_seconds=time.monotonic() - started,
    )
