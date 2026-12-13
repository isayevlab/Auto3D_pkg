"""Up-front environment, backend, device, and molecular capability validation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem

from Auto3D.domain.stereo import count_unspecified_stereo
from Auto3D.engines.isomers.registry import create_isomer_backend, create_tautomer_backend
from Auto3D.engines.potentials.policy import validate_molecules
from Auto3D.engines.potentials.registry import preflight_potential
from Auto3D.engines.potentials.spec import BackendSpec, ResolvedBackend
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import InputValidationError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import detect_input_format, has_dummy_atoms, record_name
from Auto3D.io.sdf import classify_sdf
from Auto3D.io.smi import iter_smi_records

logger = get_logger(__name__)

_MAX_REPORTED_IDS = 5


def _is_explicit_cuda_request(device: str | tuple[str, ...]) -> bool:
    return not (isinstance(device, str) and device in ("auto", "cpu"))


def _warn_dummy_atom_ids(ids: Sequence[str]) -> None:
    if not ids:
        return
    shown = list(ids[:_MAX_REPORTED_IDS])
    listed = ", ".join(shown)
    if len(ids) > len(shown):
        listed += f", ... ({len(ids) - len(shown)} more)"
    logger.warning("%d record(s) contain dummy atoms and will be skipped: %s", len(ids), listed)


def _warn_unspecified_stereo(records: Sequence[tuple[str, str, int]]) -> None:
    if not records:
        return
    if len(records) == 1:
        smiles, _mol_id, count = records[0]
        warnings.warn(
            f"{smiles} contains {count} unspecified stereo element(s), but isomers.enumerate=False; "
            "conformers may mix configurations. Enable isomers.enumerate=True to enumerate stereo.",
            UserWarning,
            stacklevel=3,
        )
        return
    shown = ", ".join(mol_id for _smi, mol_id, _count in records[:_MAX_REPORTED_IDS])
    if len(records) > _MAX_REPORTED_IDS:
        shown += f", ... ({len(records) - _MAX_REPORTED_IDS} more)"
    warnings.warn(
        f"{len(records)} record(s) contain unspecified stereo elements with isomers.enumerate=False "
        f"({shown}); conformers may mix configurations. Enable isomers.enumerate=True.",
        UserWarning,
        stacklevel=3,
    )


def validate_environment(config: Auto3DConfig, *, offline: bool = False) -> ResolvedBackend:
    """Validate potential, isomer, tautomer, and explicit CUDA prerequisites before workers start.

    Avoids initializing a CUDA context in the parent process. For ``compute.device`` values
    of ``"auto"`` or ``"cpu"``, PyTorch is not imported unless a custom local model path
    must be validated on CPU.
    """
    resolved = preflight_potential(config.engine, offline=offline)
    if resolved.is_custom_path:
        import torch

        from Auto3D.engines.potentials.backends.custom import load_custom_module

        load_custom_module(Path(resolved.canonical), torch.device("cpu"))

    create_isomer_backend(config.isomers.engine).preflight(config.isomers)
    if config.tautomers.enumerate:
        create_tautomer_backend(config.tautomers.engine).preflight(config.tautomers)

    if _is_explicit_cuda_request(config.compute.device):
        from Auto3D.engines.torch_config import resolve_devices

        resolve_devices(config.compute.device)

    return resolved


def validate_mols_for_backend(
    mols: Sequence[Chem.Mol],
    resolved: ResolvedBackend,
) -> None:
    """Validate ``mols`` against ``resolved.spec.capabilities``."""
    validate_molecules(mols, resolved.spec)


def validate_file_for_spec(
    input_path: Path,
    config: Auto3DConfig,
    spec: BackendSpec,
) -> None:
    """Inspect a ``.smi`` or ``.sdf`` input file for format advisories and backend compatibility."""
    fmt = detect_input_format(input_path)
    if fmt == "smi":
        valid_mols: list[Chem.Mol] = []
        dummy_ids: list[str] = []
        unspec_stereo: list[tuple[str, str, int]] = []

        for rec in iter_smi_records(input_path, on_malformed="raise"):
            mol = Chem.MolFromSmiles(rec.smiles)
            if mol is None:
                logger.warning("Skipping invalid SMILES on line %d: %r", rec.line_no, rec.smiles)
                continue
            if has_dummy_atoms(mol):
                dummy_ids.append(rec.name)
                continue
            mol.SetProp("_Name", rec.name)
            if not config.isomers.enumerate:
                n_unspec = count_unspecified_stereo(mol)
                if n_unspec > 0:
                    unspec_stereo.append((rec.smiles, rec.name, n_unspec))
            valid_mols.append(mol)

        _warn_dummy_atom_ids(dummy_ids)
        _warn_unspecified_stereo(unspec_stereo)
        validate_molecules(valid_mols, spec)
        return

    classified = classify_sdf(input_path, keep=("implicit_hydrogens", "no_conformer"))
    dummy_ids = []
    for skipped in classified.skipped:
        if skipped.reason == "unparseable":
            logger.warning("Skipping SDF record %d: failed to parse.", skipped.index)
        elif skipped.reason == "dummy_atoms":
            if skipped.mol is not None and not record_name(skipped.mol):
                raise InputValidationError(
                    f"Molecule at index {skipped.index} has a missing or blank name."
                )
            dummy_ids.append(skipped.name)

    for mol_rec in classified.kept:
        if not record_name(mol_rec.mol):
            raise InputValidationError(
                f"Molecule at index {mol_rec.index} has a missing or blank name."
            )

    _warn_dummy_atom_ids(dummy_ids)
    if config.isomers.enumerate:
        warnings.warn(
            "Enumerating stereocenters of an SDF file can alter input conformers; "
            "consider setting isomers.enumerate=False.",
            UserWarning,
            stacklevel=2,
        )
    validate_molecules([rec.mol for rec in classified.kept], spec)


def validate_file_for_backend(
    input_path: Path,
    config: Auto3DConfig,
    resolved: ResolvedBackend,
) -> None:
    """Validate an input ``.smi`` or ``.sdf`` file against ``resolved.spec``."""
    validate_file_for_spec(input_path, config, resolved.spec)
