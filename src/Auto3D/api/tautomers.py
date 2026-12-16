"""Public tautomer enumeration, 3D generation, and energy-based selection API."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rdkit import Chem

from Auto3D.api._io import (
    ConformerInput,
    Input3D,
    emit_event,
    finalize_sdf_output,
    guard_output_path,
    normalize_conformer_input,
    resolve_energy_basis_arg,
    resolve_out_path,
    validate_mapping_options,
)
from Auto3D.domain.ranking import select_tautomers_mols, selector_from_config
from Auto3D.engines.isomers.registry import create_tautomer_backend
from Auto3D.foundation.config import Auto3DConfig, SelectionConfig, TautomerConfig
from Auto3D.foundation.events import (
    AdvisoryEvent,
    EventSink,
    ItemProgressEvent,
    ProgressEvent,
    StageEvent,
    StageId,
    StageStatus,
)
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    FileFormatError,
    InputValidationError,
)
from Auto3D.foundation.fs import is_same_path
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.properties import EnergyBasis
from Auto3D.io.records import (
    MolRecord,
    detect_input_format,
    has_dummy_atoms,
    record_name,
    strip_taut_suffix,
)
from Auto3D.io.results import (
    ConformerResult,
    FailedRecord,
    TautomerResult,
    ThermoResult,
)
from Auto3D.io.sdf import open_sdf

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

logger = get_logger(__name__)

__all__ = [
    "enumerate_tautomers",
    "generate_tautomers",
    "select_tautomers",
]


def _build_tautomer_selection(
    top_k: int | None,
    window_kcal_mol: float | None,
) -> SelectionConfig:
    if top_k is not None and window_kcal_mol is not None:
        return SelectionConfig(top_k=top_k, window_kcal_mol=window_kcal_mol)
    if window_kcal_mol is not None:
        return SelectionConfig(window_kcal_mol=window_kcal_mol)
    return SelectionConfig(top_k=1 if top_k is None else top_k)


def _load_tautomer_inputs(
    inputs: Input3D | ConformerResult | ThermoResult,
    *,
    output: Path | str | None,
    overwrite: bool,
) -> tuple[
    Path | None,
    list[Chem.Mol | None],
    tuple[FailedRecord, ...],
    Path | None,
    str | None,
]:
    if isinstance(inputs, (ConformerResult, ThermoResult)):
        out_path = resolve_out_path(
            inputs.output_path,
            output,
            label="",
            tag="top_tautomers",
            overwrite=overwrite,
        )
        mols: list[Chem.Mol | None] = [Chem.Mol(m) for m in inputs.to_mols()]
        job_dir = inputs.job_dir if isinstance(inputs, ConformerResult) else None
        return out_path, mols, inputs.failures, job_dir, inputs.potential

    if isinstance(inputs, str):
        raise InputValidationError(
            f"select_tautomers requires a Path to an '.sdf' file, RDKit Chem.Mol object(s), "
            f"ConformerResult, or ThermoResult, not str ({inputs!r}). "
            f"Pass Path({inputs!r}) for an SDF file."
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
            tag="top_tautomers",
            overwrite=overwrite,
        )
        with open_sdf(inputs, remove_hs=False) as supplier:
            mols = list(supplier)
        if not any(m is not None and not has_dummy_atoms(m) for m in mols):
            n_unparseable = sum(1 for m in mols if m is None)
            n_dummy = sum(1 for m in mols if m is not None and has_dummy_atoms(m))
            reasons: list[str] = []
            if n_unparseable:
                reasons.append(f"{n_unparseable} unparseable")
            if n_dummy:
                reasons.append(f"{n_dummy} dummy_atoms")
            detail = ", ".join(reasons) or "file contains no molecules"
            raise InputValidationError(f"No usable record in {inputs}: {detail}.")
        return out_path, mols, (), None, None

    if isinstance(inputs, Chem.Mol):
        out_path = resolve_out_path(
            None,
            output,
            label="",
            tag="top_tautomers",
            overwrite=overwrite,
        )
        return out_path, [Chem.Mol(inputs)], (), None, None

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        out_path = resolve_out_path(
            None,
            output,
            label="",
            tag="top_tautomers",
            overwrite=overwrite,
        )
        copied: list[Chem.Mol | None] = []
        for idx, item in enumerate(inputs):
            if item is None:
                copied.append(None)
            elif isinstance(item, Chem.Mol):
                copied.append(Chem.Mol(item))
            elif isinstance(item, str):
                raise InputValidationError(
                    "select_tautomers does not accept SMILES strings; pass 3D Chem.Mol objects "
                    "or a Path to an '.sdf' file."
                )
            else:
                raise InputValidationError(
                    f"Expected RDKit Chem.Mol at index {idx}, got {type(item).__name__}."
                )
        return out_path, copied, (), None, None

    raise InputValidationError(
        f"Unsupported tautomer selection input type {type(inputs).__name__}; expected Path "
        "('.sdf'), Chem.Mol, Sequence[Chem.Mol], ConformerResult, or ThermoResult."
    )


def enumerate_tautomers(
    inputs: ConformerInput,
    *,
    backend: str = "rdkit",
    options: Mapping[str, Any] | None = None,
    on_event: EventSink | None = None,
) -> list[MolRecord]:
    """Enumerate 2D tautomers for a file :class:`pathlib.Path` or in-memory molecular input.

    Returns ``@tautN``-named :class:`~Auto3D.plugins.MolRecord` entries in input order
    without 3D embedding or PyTorch imports.
    """
    validated_opts = validate_mapping_options(options, "options")
    taut_cfg = TautomerConfig(
        enabled=True,
        backend=backend,
        options=validated_opts if validated_opts is not None else {},
    )
    taut_backend = create_tautomer_backend(taut_cfg.backend)
    taut_backend.preflight(taut_cfg)

    _, records, skipped = normalize_conformer_input(
        inputs,
        keep=("no_conformer", "implicit_hydrogens"),
        check_duplicate_ids=True,
        stage=StageId.PREFLIGHT,
    )
    if skipped:
        preview = ", ".join(f"{f.id!r} ({f.reason})" for f in skipped[:5])
        if len(skipped) > 5:
            preview += f", ... ({len(skipped) - 5} more)"
        msg = f"Skipped {len(skipped)} record(s) during tautomer enumeration: {preview}."
        logger.warning("%s", msg)
        emit_event(on_event, AdvisoryEvent(level="WARNING", message=msg, source=__name__))

    total = len(records)
    started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.TAUTOMERS,
            status=StageStatus.RUNNING,
            total=total,
        ),
    )

    enumerated: list[MolRecord] = []
    succeeded = 0
    failed = 0
    try:
        for idx, rec in enumerate(records, start=1):
            tauts = taut_backend.enumerate(
                rec.mol,
                taut_cfg,
                name=rec.name,
                expand_cleared_stereo=False,
                on_event=None,
            )
            if not tauts:
                failed += 1
                emit_event(
                    on_event,
                    ItemProgressEvent(
                        stage=StageId.TAUTOMERS,
                        completed=idx,
                        total=total,
                        succeeded=succeeded,
                        failed=failed,
                        current_id=rec.name,
                        detail="no tautomers generated",
                    ),
                )
                continue

            succeeded += 1
            for taut_idx, taut_mol in enumerate(tauts, start=1):
                taut_name = f"{rec.name}@taut{taut_idx}"
                taut_mol.SetProp("_Name", taut_name)
                enumerated.append(MolRecord(mol=taut_mol, name=taut_name, index=len(enumerated)))

            emit_event(
                on_event,
                ItemProgressEvent(
                    stage=StageId.TAUTOMERS,
                    completed=idx,
                    total=total,
                    succeeded=succeeded,
                    failed=failed,
                    current_id=rec.name,
                    detail=f"{len(tauts)} tautomer(s)",
                ),
            )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.TAUTOMERS,
                status=StageStatus.FAILED,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.TAUTOMERS,
            status=StageStatus.COMPLETED,
            completed=len(enumerated),
            total=total,
            elapsed_seconds=time.monotonic() - started,
        ),
    )
    return enumerated


def select_tautomers(
    inputs: Input3D | ConformerResult | ThermoResult,
    *,
    top_k: int | None = None,
    window_kcal_mol: float | None = None,
    basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
    output: Path | str | None = None,
    overwrite: bool = False,
) -> TautomerResult:
    """Select the lowest-energy distinct tautomers per molecule under ``basis``.

    Defaults to ``top_k=1`` when neither ``top_k`` nor ``window_kcal_mol`` is provided.
    Supports both electronic (``e_hartree``) and Gibbs free-energy (``g_hartree``) bases.
    """
    started = time.monotonic()
    selection = _build_tautomer_selection(top_k, window_kcal_mol)
    selector = selector_from_config(selection)
    resolved_basis = resolve_energy_basis_arg(basis)

    out_path, source_mols, upstream_failures, job_dir, potential_label = _load_tautomer_inputs(
        inputs,
        output=output,
        overwrite=overwrite,
    )

    input_base_ids: list[str] = []
    for mol in source_mols:
        if mol is not None:
            base_id = strip_taut_suffix(record_name(mol))
            if base_id:
                input_base_ids.append(base_id)

    selected = select_tautomers_mols(source_mols, selector, basis=resolved_basis)
    finalize_sdf_output(out_path, selected)

    surviving_ids = {record_name(mol) for mol in selected if record_name(mol)}
    unique_groups = {record_name(mol) for mol in selected}
    seen_failed = {f.id for f in upstream_failures}
    extra_failures = tuple(
        FailedRecord(
            id=mol_id,
            reason="no_valid_tautomers",
            stage=StageId.RANK.value,
        )
        for mol_id in dict.fromkeys(input_base_ids)
        if mol_id not in surviving_ids and mol_id not in seen_failed
    )

    return TautomerResult(
        output_path=out_path,
        molecules=tuple(selected),
        n_molecules=len(unique_groups),
        n_tautomers=len(selected),
        failures=(*upstream_failures, *extra_failures),
        elapsed_seconds=time.monotonic() - started,
        job_dir=job_dir,
        potential=potential_label,
    )


def generate_tautomers(
    inputs: ConformerInput,
    *,
    config: Auto3DConfig | None = None,
    potential: str | Potential | None = None,
    top_k: int | None = None,
    window_kcal_mol: float | None = None,
    conformer_selection: SelectionConfig | None = None,
    device: str | torch.device | Sequence[str] | None = None,
    execution: Literal["auto", "inprocess", "multiprocess"] | None = None,
    output: Path | str | None = None,
    overwrite: bool = False,
    progress: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
    mirror_stderr: bool = True,
) -> TautomerResult:
    """Enumerate tautomers, generate 3D conformers, and select the most stable distinct tautomers."""
    started = time.monotonic()
    _build_tautomer_selection(top_k, window_kcal_mol)

    if config is not None and not isinstance(config, Auto3DConfig):
        raise ConfigurationError(
            f"config must be an Auto3DConfig instance or None, got {type(config).__name__}."
        )
    if conformer_selection is not None and not isinstance(conformer_selection, SelectionConfig):
        raise ConfigurationError(
            "conformer_selection must be a SelectionConfig instance or None, "
            f"got {type(conformer_selection).__name__}."
        )

    base_cfg = Auto3DConfig() if config is None else config
    overrides: dict[str, Any] = {"tautomers": {"enabled": True}}
    if conformer_selection is not None:
        overrides["selection"] = conformer_selection
    taut_cfg = base_cfg.with_overrides(**overrides)

    guard_output_path(inputs, output, overwrite=overwrite)

    # Prevent self-collision if `output` points at the default `<job_dir>/<stem>_out.sdf`.
    conf_output: Path | None = None
    if isinstance(inputs, Path) and output is not None and taut_cfg.job_name is not None:
        src_resolved = inputs.resolve()
        predicted_job_dir = src_resolved.parent / f"{src_resolved.stem}_{taut_cfg.job_name}"
        default_conf_out = predicted_job_dir / f"{src_resolved.stem}_out.sdf"
        if is_same_path(Path(output), default_conf_out):
            conf_output = predicted_job_dir / f"{src_resolved.stem}_tautomer_conformers.sdf"

    from Auto3D.api.conformers import generate_conformers

    conf_result = generate_conformers(
        inputs,
        config=taut_cfg,
        potential=potential,
        device=device,
        execution=execution,
        output=conf_output,
        overwrite=overwrite,
        progress=progress,
        on_event=on_event,
        mirror_stderr=mirror_stderr,
    )

    select_input = conf_result
    select_overwrite = overwrite
    if (
        output is not None
        and conf_result.output_path is not None
        and is_same_path(conf_result.output_path, Path(output))
    ):
        # Fallback if a timestamp/symlink still resolved `conf_result.output_path` to `output`.
        select_input = ConformerResult(
            output_path=None,
            molecules=tuple(conf_result.to_mols()),
            n_molecules=conf_result.n_molecules,
            n_conformers=conf_result.n_conformers,
            failures=conf_result.failures,
            elapsed_seconds=conf_result.elapsed_seconds,
            job_dir=conf_result.job_dir,
            potential=conf_result.potential,
        )
        select_overwrite = True

    taut_result = select_tautomers(
        select_input,
        top_k=top_k,
        window_kcal_mol=window_kcal_mol,
        basis=EnergyBasis.ELECTRONIC,
        output=output,
        overwrite=select_overwrite,
    )
    return TautomerResult(
        output_path=taut_result.output_path,
        molecules=taut_result.molecules,
        n_molecules=taut_result.n_molecules,
        n_tautomers=taut_result.n_tautomers,
        failures=taut_result.failures,
        elapsed_seconds=time.monotonic() - started,
        job_dir=conf_result.job_dir,
        potential=conf_result.potential,
    )
