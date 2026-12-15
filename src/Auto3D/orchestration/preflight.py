"""Up-front environment, potential, backend, optimizer, device, and molecule validation."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem

from Auto3D.domain.stereo import count_unspecified_stereo
from Auto3D.engines.batch_opt.steppers import StepperFactory, create_stepper
from Auto3D.engines.isomers.registry import create_isomer_backend, create_tautomer_backend
from Auto3D.engines.potentials.policy import check_molecule_compatibility, validate_molecules
from Auto3D.engines.potentials.registry import preflight_potential
from Auto3D.engines.potentials.spec import PotentialSpec, ResolvedPotential
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.events import AdvisoryEvent, EventSink
from Auto3D.foundation.exceptions import InputValidationError, PotentialLoadError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import detect_input_format, has_dummy_atoms, record_name
from Auto3D.io.sdf import classify_sdf
from Auto3D.io.smi import iter_smi_records

logger = get_logger(__name__)

_MAX_REPORTED_IDS = 5

__all__ = [
    "emit_compatibility_advisories",
    "validate_backends",
    "validate_environment",
    "validate_file_for_potential",
    "validate_file_for_spec",
    "validate_mols_for_potential",
]


def _emit_advisory(on_event: EventSink | None, message: str, *, level: str = "WARNING") -> None:
    if on_event is None:
        return
    try:
        on_event(AdvisoryEvent(level=level, message=message, source=__name__))
    except Exception:
        logger.debug("Preflight event sink raised; ignoring.", exc_info=True)


def _is_explicit_cuda_request(device: str | tuple[str, ...]) -> bool:
    return not (isinstance(device, str) and device in ("auto", "cpu"))


def _warn_dummy_atom_ids(ids: Sequence[str], *, on_event: EventSink | None = None) -> None:
    if not ids:
        return
    shown = list(ids[:_MAX_REPORTED_IDS])
    listed = ", ".join(shown)
    if len(ids) > len(shown):
        listed += f", ... ({len(ids) - len(shown)} more)"
    msg = f"{len(ids)} record(s) contain dummy atoms and will be skipped: {listed}"
    logger.warning("%s", msg)
    _emit_advisory(on_event, msg)


def _warn_unspecified_stereo(
    records: Sequence[tuple[str, str, int]],
    *,
    on_event: EventSink | None = None,
) -> None:
    if not records:
        return
    if len(records) == 1:
        smiles, _mol_id, count = records[0]
        msg = (
            f"{smiles} contains {count} unspecified stereo element(s), but "
            "isomers.enumerate_stereo=False; conformers may mix configurations. "
            "Enable isomers.enumerate_stereo=True to enumerate stereo."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        _emit_advisory(on_event, msg)
        return
    shown = ", ".join(mol_id for _smi, mol_id, _count in records[:_MAX_REPORTED_IDS])
    if len(records) > _MAX_REPORTED_IDS:
        shown += f", ... ({len(records) - _MAX_REPORTED_IDS} more)"
    msg = (
        f"{len(records)} record(s) contain unspecified stereo elements with "
        f"isomers.enumerate_stereo=False ({shown}); conformers may mix configurations. "
        "Enable isomers.enumerate_stereo=True."
    )
    warnings.warn(msg, UserWarning, stacklevel=3)
    _emit_advisory(on_event, msg)


def emit_compatibility_advisories(
    mols: Sequence[Chem.Mol],
    spec: PotentialSpec,
    *,
    on_event: EventSink | None = None,
) -> None:
    """Emit deduplicated warning-level compatibility advisories to ``on_event`` if provided."""
    if on_event is None or not mols:
        return
    seen_reasons: set[str] = set()
    for issue in check_molecule_compatibility(mols, spec):
        if issue.severity != "warning":
            continue
        if issue.reason in seen_reasons:
            continue
        seen_reasons.add(issue.reason)
        _emit_advisory(on_event, issue.reason)


def validate_backends(
    config: Auto3DConfig,
    *,
    stepper_factory: StepperFactory | None = None,
) -> None:
    """Validate isomer, tautomer, and optimizer backends/options without loading PyTorch."""
    create_isomer_backend(config.isomers.backend).preflight(config.isomers)
    if config.tautomers.enabled:
        create_tautomer_backend(config.tautomers.backend).preflight(config.tautomers)
    if stepper_factory is None:
        create_stepper(config.optimization.optimizer, **config.optimization.options)


def validate_environment(
    config: Auto3DConfig,
    *,
    offline: bool | None = None,
    stepper_factory: StepperFactory | None = None,
    allow_unsafe_pickle: bool = False,
) -> ResolvedPotential:
    """Validate potential, isomer, tautomer, optimizer, and explicit CUDA prerequisites.

    Avoids initializing a CUDA context in the parent process. For ``compute.device`` values
    of ``"auto"`` or ``"cpu"``, PyTorch is not imported unless a custom local model path
    must be validated on CPU.
    """
    effective_offline = config.compute.offline if offline is None else offline
    resolved = preflight_potential(config.potential, offline=effective_offline)
    if resolved.is_custom_path:
        model_path = Path(resolved.canonical)
        if not model_path.is_file():
            raise PotentialLoadError(
                f"Custom potential file {model_path} does not exist or is not a regular file.",
                potential_name=resolved.canonical,
            )
        import torch

        from Auto3D.engines.potentials.backends.custom import load_custom_module

        load_custom_module(
            model_path,
            torch.device("cpu"),
            allow_unsafe_pickle=allow_unsafe_pickle,
        )

    validate_backends(config, stepper_factory=stepper_factory)

    if _is_explicit_cuda_request(config.compute.device):
        from Auto3D.engines.torch_config import resolve_devices

        resolve_devices(config.compute.device)

    return resolved


def validate_mols_for_potential(
    mols: Sequence[Chem.Mol],
    resolved: ResolvedPotential,
    *,
    on_event: EventSink | None = None,
) -> None:
    """Validate ``mols`` against ``resolved.spec.capabilities``."""
    validate_molecules(mols, resolved.spec)
    emit_compatibility_advisories(mols, resolved.spec, on_event=on_event)


def validate_file_for_spec(
    input_path: Path,
    config: Auto3DConfig,
    spec: PotentialSpec,
    *,
    on_event: EventSink | None = None,
) -> None:
    """Inspect a ``.smi`` or ``.sdf`` input file for format advisories and potential compatibility."""
    fmt = detect_input_format(input_path)
    if fmt == "smi":
        valid_mols: list[Chem.Mol] = []
        dummy_ids: list[str] = []
        unspec_stereo: list[tuple[str, str, int]] = []

        for rec in iter_smi_records(input_path, on_malformed="raise"):
            mol = Chem.MolFromSmiles(rec.smiles)
            if mol is None:
                msg = f"Skipping invalid SMILES on line {rec.line_no}: {rec.smiles!r}"
                logger.warning("%s", msg)
                _emit_advisory(on_event, msg)
                continue
            if has_dummy_atoms(mol):
                dummy_ids.append(rec.name)
                continue
            mol.SetProp("_Name", rec.name)
            if not config.isomers.enumerate_stereo:
                n_unspec = count_unspecified_stereo(mol)
                if n_unspec > 0:
                    unspec_stereo.append((rec.smiles, rec.name, n_unspec))
            valid_mols.append(mol)

        _warn_dummy_atom_ids(dummy_ids, on_event=on_event)
        _warn_unspecified_stereo(unspec_stereo, on_event=on_event)
        validate_molecules(valid_mols, spec)
        emit_compatibility_advisories(valid_mols, spec, on_event=on_event)
        return

    classified = classify_sdf(input_path, keep=("implicit_hydrogens", "no_conformer"))
    dummy_ids = []
    for skipped in classified.skipped:
        if skipped.reason == "unparseable":
            msg = f"Skipping SDF record {skipped.index}: failed to parse."
            logger.warning("%s", msg)
            _emit_advisory(on_event, msg)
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

    _warn_dummy_atom_ids(dummy_ids, on_event=on_event)
    if config.isomers.enumerate_stereo:
        msg = (
            "Enumerating stereocenters of an SDF file can alter input conformers; "
            "consider setting isomers.enumerate_stereo=False."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        _emit_advisory(on_event, msg)
    kept_mols = [rec.mol for rec in classified.kept]
    validate_molecules(kept_mols, spec)
    emit_compatibility_advisories(kept_mols, spec, on_event=on_event)


def validate_file_for_potential(
    input_path: Path,
    config: Auto3DConfig,
    resolved: ResolvedPotential,
    *,
    on_event: EventSink | None = None,
) -> None:
    """Validate an input ``.smi`` or ``.sdf`` file against ``resolved.spec``."""
    validate_file_for_spec(input_path, config, resolved.spec, on_event=on_event)
