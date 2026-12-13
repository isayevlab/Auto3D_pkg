"""Public standalone batched geometry optimization API (single-pass I/O)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from Auto3D.api._io import (
    MolInput,
    classify_mol_input,
    is_file_input,
    log_skipped_records,
    prepare_potential_for_mols,
    require_usable_records,
    resolve_out_path,
)
from Auto3D.domain.properties import converged_or_unfiltered
from Auto3D.engines.batch_opt.driver import optimize_mols
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.io.results import FailedRecord, OptimizeResult
from Auto3D.io.sdf import write_sdf_atomic

if TYPE_CHECKING:
    import torch

__all__ = ["optimize_geometry"]


def _build_opt_config(
    optimization: OptimizationConfig | None,
    *,
    force_tol: float | None,
    max_steps: int | None,
    patience: int | None,
    batch_atoms: int | None,
) -> OptimizationConfig:
    if optimization is not None and not isinstance(optimization, OptimizationConfig):
        raise ConfigurationError(
            "optimization must be an OptimizationConfig instance or None, "
            f"got {type(optimization).__name__}."
        )
    base = OptimizationConfig() if optimization is None else optimization
    overrides: dict[str, Any] = {}
    if force_tol is not None:
        overrides["force_tol"] = force_tol
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if patience is not None:
        overrides["patience"] = patience
    if batch_atoms is not None:
        overrides["batch_atoms"] = batch_atoms
    return base.with_overrides(**overrides) if overrides else base


def optimize_geometry(
    inputs: MolInput,
    *,
    engine: str | Potential = "aimnet2",
    device: str | torch.device = "auto",
    optimization: OptimizationConfig | None = None,
    force_tol: float | None = None,
    max_steps: int | None = None,
    patience: int | None = None,
    batch_atoms: int | None = None,
    allow_tf32: bool = False,
    output: Path | str | None = None,
    overwrite: bool = False,
) -> OptimizeResult:
    """Optimize 3D molecular geometries in size-homogeneous batches with single-pass I/O."""
    started = time.monotonic()

    opt_cfg = _build_opt_config(
        optimization,
        force_tol=force_tol,
        max_steps=max_steps,
        patience=patience,
        batch_atoms=batch_atoms,
    )

    if output is not None:
        if is_file_input(inputs):
            check_output_not_input(inputs, output)
        check_output_overwrite(output, overwrite=overwrite)

    input_path, classified = classify_mol_input(inputs)
    log_skipped_records(classified.skipped)
    require_usable_records(classified, input_path)
    skipped = tuple(FailedRecord(id=rec.name, reason=rec.reason) for rec in classified.skipped)

    if not classified.kept:
        out_path = resolve_out_path(None, output, label="", tag="opt", overwrite=overwrite)
        if out_path is not None:
            write_sdf_atomic(out_path, ())
        return OptimizeResult(
            output_path=out_path,
            molecules=(),
            n_converged=0,
            n_failed=0,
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
        tag="opt",
        overwrite=overwrite,
    )

    optimized = optimize_mols(
        mols,
        potential,
        opt_cfg,
        copy=(input_path is None),
    )
    n_converged = sum(1 for mol in optimized if converged_or_unfiltered(mol))
    n_failed = len(optimized) - n_converged

    if out_path is not None:
        write_sdf_atomic(out_path, optimized)

    return OptimizeResult(
        output_path=out_path,
        molecules=tuple(optimized),
        n_converged=n_converged,
        n_failed=n_failed,
        skipped=skipped,
        elapsed_seconds=time.monotonic() - started,
    )
