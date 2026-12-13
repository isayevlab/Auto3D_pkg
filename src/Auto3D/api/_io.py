"""Shared input normalization, output-path guards, and potential setup for L5 APIs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias, TypeGuard

from rdkit import Chem

from Auto3D.engines.potentials.policy import validate_molecules
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.potentials.registry import create_potential, preflight_potential
from Auto3D.engines.thermo.hessian import load_hessian_potential
from Auto3D.engines.torch_config import configure_torch, resolve_single_device
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    FileFormatError,
    InputValidationError,
)
from Auto3D.foundation.fs import (
    check_output_not_input,
    check_output_overwrite,
    derive_output_path,
)
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import (
    ClassifiedRecords,
    MolRecord,
    SkippedRecord,
    SkipReason,
    assign_inchikey_ids,
    classify_mols,
    detect_input_format,
)
from Auto3D.io.results import FailedRecord
from Auto3D.io.sdf import classify_sdf

if TYPE_CHECKING:
    import torch

logger = get_logger(__name__)

MolInput: TypeAlias = Path | str | Chem.Mol | Sequence[Chem.Mol] | Sequence[str] | Mapping[str, str]

__all__ = [
    "MolInput",
    "classify_mol_input",
    "is_file_input",
    "log_skipped_records",
    "normalize_mol_input",
    "prepare_potential_for_mols",
    "require_usable_records",
    "resolve_out_path",
]


def is_file_input(inputs: MolInput) -> TypeGuard[Path | str]:
    """Return True when ``inputs`` is a bare ``Path`` or ``str`` file path."""
    return isinstance(inputs, (str, Path))


def _classify_smiles_sequence(
    smiles: Sequence[str],
    *,
    keep: Collection[SkipReason],
) -> ClassifiedRecords:
    """Assign deterministic InChIKey IDs to ``smiles`` and classify preserving input indices."""
    pairs = assign_inchikey_ids(smiles)
    parsed: list[Chem.Mol | None] = []
    pair_idx = 0
    for idx, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise InputValidationError(
                f"Invalid SMILES at index {idx}: {smi!r} could not be parsed by RDKit."
            )
        if pair_idx < len(pairs) and pairs[pair_idx][0] == smi:
            mol.SetProp("_Name", pairs[pair_idx][1])
            pair_idx += 1
        else:
            mol.SetProp("_Name", f"record {idx}")
        parsed.append(mol)
    return classify_mols(parsed, keep=keep)


def _classify_smiles_mapping(
    mapping: Mapping[str, str],
    *,
    keep: Collection[SkipReason],
) -> ClassifiedRecords:
    """Parse a ``{mol_id: smiles}`` mapping using caller-supplied IDs and classify."""
    parsed: list[Chem.Mol | None] = []
    seen_ids: set[str] = set()
    for idx, (mol_id, smi) in enumerate(mapping.items()):
        if not isinstance(mol_id, str) or not isinstance(smi, str):
            raise InputValidationError(
                f"Mapping entries must be (str, str), got ({type(mol_id).__name__}, "
                f"{type(smi).__name__}) at index {idx}."
            )
        clean_id = mol_id.strip()
        if not clean_id:
            raise InputValidationError(f"Blank molecule ID at index {idx}.")
        if clean_id in seen_ids:
            raise InputValidationError(f"Duplicate molecule ID {clean_id!r} after stripping.")
        seen_ids.add(clean_id)
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise InputValidationError(
                f"Invalid SMILES for {clean_id!r}: {smi!r} could not be parsed by RDKit."
            )
        mol.SetProp("_Name", clean_id)
        parsed.append(mol)
    return classify_mols(parsed, keep=keep)


def classify_mol_input(
    inputs: MolInput,
    *,
    keep: Collection[SkipReason] = (),
) -> tuple[Path | None, ClassifiedRecords]:
    """Classify file-path (``.sdf``) or in-memory molecule inputs in a single pass."""
    if is_file_input(inputs):
        src = Path(inputs)
        if not src.exists():
            raise InputValidationError(f"Input file does not exist: {src}")
        if not src.is_file():
            raise InputValidationError(f"Input path is not a file: {src}")
        fmt = detect_input_format(src)
        if fmt != "sdf":
            raise FileFormatError(f"Expected an '.sdf' input file, got {src.suffix!r} for {src}.")
        return src, classify_sdf(src, keep=keep)

    if isinstance(inputs, Chem.Mol):
        return None, classify_mols((inputs,), keep=keep)

    if isinstance(inputs, Mapping):
        return None, _classify_smiles_mapping(inputs, keep=keep)

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        items = list(inputs)
        if not items:
            return None, ClassifiedRecords(kept=[], skipped=[], total=0)
        if all(isinstance(item, str) for item in items):
            smiles_seq = [item for item in items if isinstance(item, str)]
            return None, _classify_smiles_sequence(smiles_seq, keep=keep)
        if all(item is None or isinstance(item, Chem.Mol) for item in items):
            mols_seq: list[Chem.Mol | None] = [
                item for item in items if item is None or isinstance(item, Chem.Mol)
            ]
            return None, classify_mols(mols_seq, keep=keep)
        raise InputValidationError(
            "Sequence inputs must contain all SMILES strings or all RDKit Mol objects."
        )

    raise InputValidationError(
        f"Unsupported molecule input type {type(inputs).__name__}; expected a file path, "
        "RDKit Mol, sequence of Mol/SMILES, or mapping of {id: smiles}."
    )


def normalize_mol_input(
    inputs: MolInput,
    *,
    keep: Collection[SkipReason] = (),
) -> tuple[Path | None, list[MolRecord], list[FailedRecord]]:
    """Normalize ``inputs`` into ``(input_path, kept_records, skipped_failures)``."""
    input_path, classified = classify_mol_input(inputs, keep=keep)
    skipped = [FailedRecord(id=rec.name, reason=rec.reason) for rec in classified.skipped]
    return input_path, classified.kept, skipped


def log_skipped_records(skipped: Sequence[SkippedRecord]) -> None:
    """Emit one warning per record excluded by classification."""
    for rec in skipped:
        logger.warning("Skipping record %d (%r): %s.", rec.index, rec.name, rec.reason)


def require_usable_records(
    classified: ClassifiedRecords,
    input_path: Path | None,
    *,
    allow_parseable_skipped: bool = False,
) -> None:
    """Reject empty files or all-defective inputs with per-reason diagnostic counts."""
    if classified.kept:
        return
    if allow_parseable_skipped and any(rec.mol is not None for rec in classified.skipped):
        return
    if input_path is None and classified.total == 0:
        return
    counts = ", ".join(
        f"{count} {reason}"
        for reason, count in Counter(r.reason for r in classified.skipped).items()
    )
    if input_path is not None:
        detail = counts or "file contains no molecules"
        raise InputValidationError(f"No usable record in {input_path}: {detail}.")
    raise InputValidationError(f"No usable molecules in input: {counts}.")


def resolve_out_path(
    input_path: Path | None,
    output: Path | str | None,
    *,
    label: str,
    tag: str,
    overwrite: bool,
) -> Path | None:
    """Resolve and guard the output SDF path (returns ``None`` for pure in-memory calls)."""
    if output is not None:
        out = Path(output)
        if input_path is not None:
            check_output_not_input(input_path, out)
        check_output_overwrite(out, overwrite=overwrite)
        return out

    if input_path is None:
        return None

    clean_label = (Path(label).stem if ("/" in label or "\\" in label) else label).strip("_")
    if tag.lower().endswith(".sdf"):
        tag_body = tag[:-4].strip("_")
        ext = ".sdf"
    elif tag.startswith("."):
        tag_body = ""
        ext = tag
    else:
        tag_body = tag.strip("_")
        ext = ".sdf"
    combined = "_".join(part for part in (clean_label, tag_body) if part)
    out = derive_output_path(input_path, combined, ext)
    check_output_not_input(input_path, out)
    check_output_overwrite(out, overwrite=overwrite)
    return out


def prepare_potential_for_mols(
    engine: str | Potential,
    device: str | torch.device,
    *,
    allow_tf32: bool,
    mols: Sequence[Chem.Mol],
    for_thermo: bool = False,
) -> tuple[Potential, str]:
    """Configure PyTorch, validate molecules against backend capabilities, and load potential."""
    configure_torch(allow_tf32=allow_tf32)
    if isinstance(engine, str):
        resolved = preflight_potential(engine)
        validate_molecules(mols, resolved.spec)
        torch_device = resolve_single_device(device)
        if for_thermo:
            potential = load_hessian_potential(resolved.canonical, torch_device)
        else:
            potential = create_potential(resolved.canonical, torch_device)
        label = (
            Path(resolved.canonical).stem or "custom"
            if resolved.is_custom_path
            else resolved.canonical
        )
        return potential, label

    if not hasattr(engine, "spec"):
        raise ConfigurationError(
            f"engine must be a potential name/path string or Potential instance, "
            f"got {type(engine).__name__}."
        )
    validate_molecules(mols, engine.spec)
    return engine, engine.spec.name
