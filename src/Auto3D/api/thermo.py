"""Public harmonic and quasi-harmonic (RRHO/qRRHO) thermochemistry API."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdkit import Chem

from Auto3D.api._io import (
    MolInput,
    classify_mol_input,
    is_file_input,
    prepare_potential_for_mols,
    require_usable_records,
    resolve_out_path,
)
from Auto3D.domain.energy import clear_relative_energies
from Auto3D.domain.properties import G_HARTREE_PROP, THERMO_FAILED_PROP
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.thermo.relaxer import SingleMolRelaxer
from Auto3D.engines.thermo.rrho import ThermoModel, create_thermo_model
from Auto3D.engines.thermo.runner import compute_thermo_mols
from Auto3D.foundation.config import ThermoConfig
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.foundation.logging import get_logger
from Auto3D.io.results import FailedRecord, ThermoResult
from Auto3D.io.sdf import write_sdf_atomic

if TYPE_CHECKING:
    import torch

logger = get_logger(__name__)

__all__ = ["compute_thermo"]


def _build_thermo_setup(
    thermo: ThermoConfig | None,
    *,
    temperature: float | Callable[[Chem.Mol], float] | None,
    thermo_model: str | ThermoModel | None,
    force_tol: float | None,
    max_steps: int | None,
    low_freq_cutoff_cm: float | None,
    relative_gibbs: bool | None,
) -> tuple[ThermoConfig, ThermoModel, float | Callable[[Chem.Mol], float] | None]:
    if thermo is not None and not isinstance(thermo, ThermoConfig):
        raise ConfigurationError(
            f"thermo must be a ThermoConfig instance or None, got {type(thermo).__name__}."
        )
    base = ThermoConfig() if thermo is None else thermo
    overrides: dict[str, Any] = {}

    temp_arg: float | Callable[[Chem.Mol], float] | None = None
    if temperature is not None:
        if callable(temperature):
            temp_arg = temperature
        else:
            if (
                isinstance(temperature, bool)
                or not isinstance(temperature, (int, float))
                or not (math.isfinite(temperature) and temperature > 0.0)
            ):
                raise ConfigurationError(
                    f"temperature must be finite and positive, got {temperature!r} K."
                )
            overrides["temperature"] = float(temperature)

    explicit_model: ThermoModel | None = None
    if thermo_model is not None:
        if isinstance(thermo_model, str):
            overrides["thermo_model"] = thermo_model
        elif hasattr(thermo_model, "evaluate") and callable(thermo_model.evaluate):
            explicit_model = thermo_model
        else:
            raise ConfigurationError(
                "thermo_model must be a model name string, ThermoModel instance, or None, "
                f"got {type(thermo_model).__name__}."
            )

    if force_tol is not None:
        overrides["force_tol"] = force_tol
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if low_freq_cutoff_cm is not None:
        overrides["low_freq_cutoff_cm"] = low_freq_cutoff_cm
    if relative_gibbs is not None:
        overrides["relative_gibbs"] = relative_gibbs

    cfg = base.with_overrides(**overrides) if overrides else base
    active_model = (
        explicit_model
        if explicit_model is not None
        else create_thermo_model(cfg.thermo_model, low_freq_cutoff_cm=cfg.low_freq_cutoff_cm)
    )
    return cfg, active_model, temp_arg


def _mark_skipped_mol(mol: Chem.Mol, reason: str, *, copy: bool) -> Chem.Mol:
    marked = Chem.Mol(mol) if copy else mol
    marked.SetProp(THERMO_FAILED_PROP, reason)
    if marked.HasProp(G_HARTREE_PROP):
        marked.ClearProp(G_HARTREE_PROP)
    clear_relative_energies((marked,))
    return marked


def compute_thermo(
    inputs: MolInput,
    *,
    engine: str | Potential = "aimnet2",
    device: str | torch.device = "auto",
    thermo: ThermoConfig | None = None,
    temperature: float | Callable[[Chem.Mol], float] | None = None,
    thermo_model: str | ThermoModel | None = None,
    force_tol: float | None = None,
    max_steps: int | None = None,
    low_freq_cutoff_cm: float | None = None,
    relative_gibbs: bool | None = None,
    relaxer: SingleMolRelaxer | None = None,
    allow_tf32: bool = False,
    output: Path | str | None = None,
    overwrite: bool = False,
) -> ThermoResult:
    """Relax structures to stationary points, compute Hessians, and evaluate thermochemistry.

    Reads ``.sdf`` inputs in a single pass, interleaves defective records marked with
    ``Thermo_failed`` alongside computed records in exact input order without re-reading
    disk, and writes atomically when given a file input or an explicit ``output`` path.
    """
    started = time.monotonic()

    cfg, active_model, temp_arg = _build_thermo_setup(
        thermo,
        temperature=temperature,
        thermo_model=thermo_model,
        force_tol=force_tol,
        max_steps=max_steps,
        low_freq_cutoff_cm=low_freq_cutoff_cm,
        relative_gibbs=relative_gibbs,
    )

    if output is not None:
        if is_file_input(inputs):
            check_output_not_input(inputs, output)
        check_output_overwrite(output, overwrite=overwrite)

    input_path, classified = classify_mol_input(inputs)
    parseable_skipped = []
    for rec in classified.skipped:
        if rec.mol is None:
            logger.warning("Skipping record %d (%r): %s.", rec.index, rec.name, rec.reason)
        else:
            logger.warning(
                "Record %d (%r): %s; marking %s=%s.",
                rec.index,
                rec.name,
                rec.reason,
                THERMO_FAILED_PROP,
                rec.reason,
            )
            parseable_skipped.append(rec)

    require_usable_records(classified, input_path, allow_parseable_skipped=True)
    skipped = tuple(FailedRecord(id=rec.name, reason=rec.reason) for rec in classified.skipped)

    if not classified.kept and not parseable_skipped:
        out_path = resolve_out_path(None, output, label="", tag="G", overwrite=overwrite)
        if out_path is not None:
            write_sdf_atomic(out_path, ())
        return ThermoResult(
            output_path=out_path,
            molecules=(),
            n_succeeded=0,
            n_failed=0,
            skipped=skipped,
            elapsed_seconds=time.monotonic() - started,
        )

    kept_mols = [rec.mol for rec in classified.kept]
    potential, label = prepare_potential_for_mols(
        engine,
        device,
        allow_tf32=allow_tf32,
        mols=kept_mols,
        for_thermo=True,
    )
    out_path = resolve_out_path(
        input_path,
        output,
        label=label,
        tag="G",
        overwrite=overwrite,
    )

    copy_mols = input_path is None
    thermo_results = compute_thermo_mols(
        kept_mols,
        potential,
        cfg,
        temperature=temp_arg,
        thermo_model=active_model,
        relaxer=relaxer,
        copy=copy_mols,
    )

    indexed: list[tuple[int, Chem.Mol]] = [
        (rec.index, res.mol) for rec, res in zip(classified.kept, thermo_results, strict=True)
    ]
    for skipped_rec in parseable_skipped:
        assert skipped_rec.mol is not None
        indexed.append(
            (
                skipped_rec.index,
                _mark_skipped_mol(skipped_rec.mol, skipped_rec.reason, copy=copy_mols),
            )
        )

    indexed.sort(key=lambda pair: pair[0])
    ordered_mols = [mol for _, mol in indexed]

    if out_path is not None:
        write_sdf_atomic(out_path, ordered_mols)

    n_succeeded = sum(1 for res in thermo_results if res.failed_reason is None)
    n_failed = sum(1 for res in thermo_results if res.failed_reason is not None) + len(
        parseable_skipped
    )

    return ThermoResult(
        output_path=out_path,
        molecules=tuple(ordered_mols),
        n_succeeded=n_succeeded,
        n_failed=n_failed,
        skipped=skipped,
        elapsed_seconds=time.monotonic() - started,
    )
