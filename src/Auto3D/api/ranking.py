"""Public conformer ranking and RMSD deduplication API (zero PyTorch)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from rdkit import Chem

from Auto3D.api._io import (
    Input3D,
    finalize_sdf_output,
    resolve_energy_basis_arg,
    resolve_out_path,
)
from Auto3D.domain.filtering import ConformerFilter
from Auto3D.domain.ranking import rank_conformers as _domain_rank_conformers
from Auto3D.foundation.config import SelectionConfig
from Auto3D.foundation.constants import DEFAULT_RMSD_TOL
from Auto3D.foundation.events import StageId
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    FileFormatError,
    InputValidationError,
)
from Auto3D.foundation.properties import EnergyBasis
from Auto3D.io.records import detect_input_format, record_name, species_id
from Auto3D.io.results import (
    ConformerResult,
    FailedRecord,
    OptimizeResult,
    ThermoResult,
)
from Auto3D.io.sdf import open_sdf

__all__ = ["rank_conformers"]


def _build_ranking_selection(
    top_k: int | None,
    window_kcal_mol: float | None,
    rmsd_tol: float,
) -> SelectionConfig:
    if top_k is not None and window_kcal_mol is not None:
        return SelectionConfig(top_k=top_k, window_kcal_mol=window_kcal_mol, rmsd_tol=rmsd_tol)
    if window_kcal_mol is not None:
        return SelectionConfig(window_kcal_mol=window_kcal_mol, rmsd_tol=rmsd_tol)
    return SelectionConfig(top_k=1 if top_k is None else top_k, rmsd_tol=rmsd_tol)


def _load_ranking_inputs(
    inputs: Input3D | ConformerResult | OptimizeResult | ThermoResult,
    *,
    output: Path | str | None,
    overwrite: bool,
) -> tuple[Path | None, list[Chem.Mol | None], tuple[FailedRecord, ...], str | None]:
    if isinstance(inputs, (ConformerResult, OptimizeResult, ThermoResult)):
        out_path = resolve_out_path(
            inputs.output_path,
            output,
            label="",
            tag="ranked",
            overwrite=overwrite,
        )
        mols: list[Chem.Mol | None] = [Chem.Mol(m) for m in inputs.to_mols()]
        return out_path, mols, inputs.failures, inputs.potential

    if isinstance(inputs, str):
        raise InputValidationError(
            f"rank_conformers requires a Path to an '.sdf' file, RDKit Chem.Mol object(s), "
            f"or a workflow result, not str ({inputs!r}). Pass Path({inputs!r}) for an SDF file."
        )

    if isinstance(inputs, Path):
        if not inputs.exists():
            raise InputValidationError(f"Input file does not exist: {inputs}")
        if not inputs.is_file():
            raise InputValidationError(f"Input path is not a file: {inputs}")
        if detect_input_format(inputs) != "sdf":
            raise FileFormatError(
                f"Expected an '.sdf' input file, got {inputs.suffix!r} for {inputs}."
            )
        out_path = resolve_out_path(
            inputs,
            output,
            label="",
            tag="ranked",
            overwrite=overwrite,
        )
        with open_sdf(inputs, remove_hs=False) as supplier:
            mols = list(supplier)
        return out_path, mols, (), None

    if isinstance(inputs, Chem.Mol):
        out_path = resolve_out_path(None, output, label="", tag="ranked", overwrite=overwrite)
        return out_path, [Chem.Mol(inputs)], (), None

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        out_path = resolve_out_path(None, output, label="", tag="ranked", overwrite=overwrite)
        copied: list[Chem.Mol | None] = []
        for idx, item in enumerate(inputs):
            if item is None:
                copied.append(None)
            elif isinstance(item, Chem.Mol):
                copied.append(Chem.Mol(item))
            elif isinstance(item, str):
                raise InputValidationError(
                    "rank_conformers does not accept SMILES strings; pass 3D Chem.Mol objects "
                    "or a Path to an '.sdf' file."
                )
            else:
                raise InputValidationError(
                    f"Expected RDKit Chem.Mol at index {idx}, got {type(item).__name__}."
                )
        return out_path, copied, (), None

    raise InputValidationError(
        f"Unsupported ranking input type {type(inputs).__name__}; expected Path ('.sdf'), "
        "Chem.Mol, Sequence[Chem.Mol], ConformerResult, OptimizeResult, or ThermoResult."
    )


def rank_conformers(
    inputs: Input3D | ConformerResult | OptimizeResult | ThermoResult,
    *,
    top_k: int | None = None,
    window_kcal_mol: float | None = None,
    basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
    rmsd_tol: float = DEFAULT_RMSD_TOL,
    conformer_filter: ConformerFilter | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
) -> ConformerResult:
    """Rank and deduplicate 3D conformers by electronic or Gibbs free energy.

    Defaults to ``top_k=1`` when neither ``top_k`` nor ``window_kcal_mol`` is provided.
    Accepts an ``.sdf`` :class:`Path`, RDKit ``Chem.Mol`` object(s), or an existing
    :class:`ConformerResult`, :class:`OptimizeResult`, or :class:`ThermoResult`.
    """
    started = time.monotonic()

    selection = _build_ranking_selection(top_k, window_kcal_mol, rmsd_tol)
    resolved_basis = resolve_energy_basis_arg(basis)
    if conformer_filter is not None and not isinstance(conformer_filter, ConformerFilter):
        raise ConfigurationError(
            "conformer_filter must implement ConformerFilter or be None, "
            f"got {type(conformer_filter).__name__}."
        )

    out_path, source_mols, upstream_failures, potential_label = _load_ranking_inputs(
        inputs,
        output=output,
        overwrite=overwrite,
    )

    input_ids: list[str] = []
    for mol in source_mols:
        if mol is not None:
            name = species_id(record_name(mol))
            if name:
                input_ids.append(name)

    ranking = _domain_rank_conformers(
        source_mols,
        selection,
        basis=resolved_basis,
        conformer_filter=conformer_filter,
        rmsd_tol=selection.rmsd_tol,
    )
    finalize_sdf_output(out_path, ranking.selected)

    surviving_named = {record_name(mol) for mol in ranking.selected if record_name(mol)}
    unique_groups = {record_name(mol) for mol in ranking.selected}
    seen_failed = {f.id for f in upstream_failures}
    extra_failures = tuple(
        FailedRecord(
            id=mol_id,
            reason="no_conformers_selected",
            stage=StageId.RANK.value,
        )
        for mol_id in dict.fromkeys(input_ids)
        if mol_id not in surviving_named and mol_id not in seen_failed
    )

    return ConformerResult(
        output_path=out_path,
        molecules=tuple(ranking.selected),
        n_molecules=len(unique_groups),
        n_conformers=len(ranking.selected),
        failures=(*upstream_failures, *extra_failures),
        elapsed_seconds=time.monotonic() - started,
        job_dir=None,
        potential=potential_label,
    )
