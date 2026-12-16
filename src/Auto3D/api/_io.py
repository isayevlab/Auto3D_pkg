"""Shared input normalization, output-path guards, and potential setup for L5 APIs."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias

from rdkit import Chem
from rdkit.Chem import inchi

from Auto3D.domain.properties import resolve_energy_basis
from Auto3D.engines.potentials.policy import check_molecule_compatibility, validate_molecules
from Auto3D.engines.potentials.registry import preflight_potential
from Auto3D.foundation.events import (
    AdvisoryEvent,
    EventSink,
    RunEvent,
    StageEvent,
    StageId,
    StageStatus,
)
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
from Auto3D.foundation.properties import EnergyBasis
from Auto3D.io.records import (
    ClassifiedRecords,
    MolRecord,
    SkippedRecord,
    SkipReason,
    classify_mols,
    detect_input_format,
    has_dummy_atoms,
    record_name,
    record_skip_reason,
)
from Auto3D.io.results import FailedRecord
from Auto3D.io.sdf import classify_sdf, write_sdf_atomic
from Auto3D.io.smi import iter_smi_records

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential
    from Auto3D.engines.potentials.spec import PotentialSpec

logger = get_logger(__name__)

ConformerInput: TypeAlias = (
    Path | str | Chem.Mol | Sequence[Chem.Mol] | Sequence[str] | Mapping[str, str]
)
Input3D: TypeAlias = Path | Chem.Mol | Sequence[Chem.Mol]


class _Unset:
    """Sentinel distinguishing an omitted optional parameter from explicit ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<UNSET>"


_UNSET: Final[_Unset] = _Unset()


@dataclass(frozen=True, slots=True)
class Prepared3DInput:
    """Validated and classified 3D molecular input shared by energy/optimize/thermo APIs."""

    input_path: Path | None
    classified: ClassifiedRecords
    skipped_failures: tuple[FailedRecord, ...]
    input_label: str


__all__ = [
    "ConformerInput",
    "Input3D",
    "Prepared3DInput",
    "_UNSET",
    "_Unset",
    "classify_3d_input",
    "classify_conformer_input",
    "emit_event",
    "finalize_sdf_output",
    "guard_output_path",
    "log_skipped_records",
    "normalize_conformer_input",
    "normalize_device_arg",
    "potential_label_preview",
    "prepare_3d_input",
    "prepare_potential_for_mols",
    "require_usable_records",
    "resolve_energy_basis_arg",
    "resolve_out_path",
    "skipped_to_failures",
    "validate_mapping_options",
    "validate_positive_int_opt",
]


def emit_event(on_event: EventSink | None, event: RunEvent) -> None:
    """Deliver ``event`` to ``on_event`` if provided, isolating any sink exceptions."""
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        logger.debug(
            "Event sink raised while handling %s; ignoring.",
            type(event).__name__,
            exc_info=True,
        )


def _looks_like_file_path(text: str) -> bool:
    """Return True if a failed SMILES string looks like a molecule file path or exists on disk."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.lower().endswith((".smi", ".sdf", ".smiles")):
        return True
    try:
        return Path(stripped).exists()
    except OSError:
        return False


def _next_unique_record_name(start_idx: int, used_names: set[str]) -> str:
    """Return a collision-free ``'record N'`` fallback name starting at ``start_idx``."""
    counter = start_idx
    candidate = f"record {counter}"
    while candidate in used_names:
        counter += 1
        candidate = f"record {counter}"
    used_names.add(candidate)
    return candidate


def _classify_mol_sequence(
    mols: Sequence[Chem.Mol | None],
    *,
    keep: Collection[SkipReason],
    check_duplicate_ids: bool,
) -> ClassifiedRecords:
    """Classify a ``Chem.Mol`` sequence with collision-free fallback names and uniqueness checks."""
    explicit_seen: dict[str, int] = {}
    used_names: set[str] = set()
    for idx, mol in enumerate(mols):
        if mol is None:
            continue
        name = record_name(mol)
        if not name:
            continue
        if check_duplicate_ids and name in explicit_seen:
            raise InputValidationError(
                f"Duplicate molecule name {name!r} at index {idx} "
                f"(first seen at index {explicit_seen[name]}). Names must be unique."
            )
        explicit_seen.setdefault(name, idx)
        used_names.add(name)

    kept: list[MolRecord] = []
    skipped: list[SkippedRecord] = []
    assigned_seen: dict[str, int] = {}
    for idx, mol in enumerate(mols):
        explicit = record_name(mol) if mol is not None else ""
        assigned_name = explicit if explicit else _next_unique_record_name(idx, used_names)
        if check_duplicate_ids:
            if assigned_name in assigned_seen:
                raise InputValidationError(
                    f"Duplicate molecule name {assigned_name!r} at index {idx} "
                    f"(first seen at index {assigned_seen[assigned_name]}). Names must be unique."
                )
            assigned_seen[assigned_name] = idx

        reason = record_skip_reason(mol, keep=keep)
        if reason is not None:
            skipped.append(SkippedRecord(index=idx, name=assigned_name, reason=reason, mol=mol))
        else:
            assert mol is not None
            kept.append(MolRecord(mol=mol, name=assigned_name, index=idx))

    return ClassifiedRecords(kept=kept, skipped=skipped, total=len(mols))


def _parse_single_smiles(
    smiles: str,
    *,
    keep: Collection[SkipReason],
) -> ClassifiedRecords:
    """Parse a bare SMILES string once, preserving an explicit ``'SMILES NAME'`` title if present."""
    stripped = smiles.strip()
    if not stripped:
        raise InputValidationError("SMILES string must not be empty.")
    mol = Chem.MolFromSmiles(stripped)
    if mol is None:
        if _looks_like_file_path(smiles):
            raise InputValidationError(
                f"String {smiles!r} looks like a file path; pass Path({smiles!r}) for files "
                "or a valid SMILES string."
            )
        raise InputValidationError(f"Invalid SMILES: {smiles!r} could not be parsed by RDKit.")

    explicit_name = record_name(mol)
    if explicit_name:
        mol.SetProp("_Name", explicit_name)
    elif has_dummy_atoms(mol):
        mol.SetProp("_Name", "mol_0")
    else:
        mol.SetProp("_Name", inchi.MolToInchiKey(mol) or "mol_0")
    return classify_mols((mol,), keep=keep)


def _parse_smiles_sequence(
    smiles: Sequence[str],
    *,
    keep: Collection[SkipReason],
    check_duplicate_ids: bool = True,
) -> ClassifiedRecords:
    """Parse SMILES, preserving explicit ``'SMILES NAME'`` titles and disambiguating InChIKeys."""
    raw_mols: list[tuple[int, str, Chem.Mol, str]] = []
    explicit_seen: dict[str, int] = {}
    used_ids: set[str] = set()

    for idx, smi in enumerate(smiles):
        stripped = smi.strip()
        if not stripped:
            raise InputValidationError(f"Empty SMILES string at index {idx}.")
        mol = Chem.MolFromSmiles(stripped)
        if mol is None:
            raise InputValidationError(
                f"Invalid SMILES at index {idx}: {smi!r} could not be parsed by RDKit."
            )
        explicit_name = record_name(mol)
        if explicit_name:
            if check_duplicate_ids and explicit_name in explicit_seen:
                raise InputValidationError(
                    f"Duplicate molecule name {explicit_name!r} at index {idx} "
                    f"(first seen at index {explicit_seen[explicit_name]}). Names must be unique."
                )
            explicit_seen.setdefault(explicit_name, idx)
            used_ids.add(explicit_name)
        raw_mols.append((idx, smi, mol, explicit_name))

    parsed: list[Chem.Mol | None] = []
    collision_counts: dict[str, int] = {}
    for idx, smi, mol, explicit_name in raw_mols:
        if explicit_name:
            mol.SetProp("_Name", explicit_name)
            parsed.append(mol)
            continue
        if has_dummy_atoms(mol):
            mol.SetProp("_Name", _next_unique_record_name(idx, used_ids))
            parsed.append(mol)
            continue

        base_id = inchi.MolToInchiKey(mol) or f"mol_{idx}"
        if base_id not in used_ids:
            mol_id = base_id
            collision_counts[base_id] = 0
        else:
            suffix_num = collision_counts.get(base_id, 0) + 1
            while f"{base_id}_{suffix_num}" in used_ids:
                suffix_num += 1
            collision_counts[base_id] = suffix_num
            mol_id = f"{base_id}_{suffix_num}"
            logger.info(
                "Input SMILES %r shares InChIKey %s with an earlier input; "
                "assigning disambiguated ID %s.",
                smi,
                base_id,
                mol_id,
            )
        used_ids.add(mol_id)
        mol.SetProp("_Name", mol_id)
        parsed.append(mol)

    return classify_mols(parsed, keep=keep)


def _parse_smiles_mapping(
    mapping: Mapping[str, str],
    *,
    keep: Collection[SkipReason],
) -> ClassifiedRecords:
    """Parse a ``{mol_id: smiles}`` mapping in a single pass with strict unique-ID checks."""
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

        stripped_smi = smi.strip()
        if not stripped_smi:
            raise InputValidationError(f"Empty SMILES for {clean_id!r}.")
        mol = Chem.MolFromSmiles(stripped_smi)
        if mol is None:
            raise InputValidationError(
                f"Invalid SMILES for {clean_id!r}: {smi!r} could not be parsed by RDKit."
            )
        mol.SetProp("_Name", clean_id)
        parsed.append(mol)
    return classify_mols(parsed, keep=keep)


def _classify_conformer_file(
    src: Path,
    *,
    keep: Collection[SkipReason],
    check_duplicate_ids: bool,
) -> ClassifiedRecords:
    """Read and classify a ``.smi`` or ``.sdf`` file with optional duplicate-ID checks."""
    if not src.exists():
        raise InputValidationError(f"Input file does not exist: {src}")
    if not src.is_file():
        raise InputValidationError(f"Input path is not a file: {src}")
    fmt = detect_input_format(src)

    if fmt == "sdf":
        classified = classify_sdf(src, keep=keep)
        if check_duplicate_ids:
            seen_names: dict[str, int] = {}
            for rec in classified.kept:
                raw_name = record_name(rec.mol)
                if not raw_name:
                    raise InputValidationError(
                        f"Molecule at index {rec.index} in {src} has a missing or blank name."
                    )
                if raw_name in seen_names:
                    raise InputValidationError(
                        f"Duplicate molecule name {raw_name!r} at index {rec.index} in {src} "
                        f"(first seen at index {seen_names[raw_name]}). Names must be unique."
                    )
                seen_names[raw_name] = rec.index
            for skip in classified.skipped:
                if skip.mol is None:
                    continue
                raw_name = record_name(skip.mol)
                if not raw_name:
                    raise InputValidationError(
                        f"Molecule at index {skip.index} in {src} has a missing or blank name."
                    )
                if raw_name in seen_names:
                    raise InputValidationError(
                        f"Duplicate molecule name {raw_name!r} at index {skip.index} in {src} "
                        f"(first seen at index {seen_names[raw_name]}). Names must be unique."
                    )
                seen_names[raw_name] = skip.index
        return classified

    parsed: list[Chem.Mol | None] = []
    seen_ids: dict[str, int] = {}
    for smi_rec in iter_smi_records(src, on_malformed="raise"):
        if check_duplicate_ids:
            if smi_rec.name in seen_ids:
                raise InputValidationError(
                    f"Duplicate molecule ID {smi_rec.name!r} on line {smi_rec.line_no} in {src} "
                    f"(first seen on line {seen_ids[smi_rec.name]}). IDs must be unique."
                )
            seen_ids[smi_rec.name] = smi_rec.line_no
        mol = Chem.MolFromSmiles(smi_rec.smiles)
        if mol is not None:
            mol.SetProp("_Name", smi_rec.name)
        parsed.append(mol)
    return classify_mols(parsed, keep=keep)


def classify_conformer_input(
    inputs: ConformerInput,
    *,
    keep: Collection[SkipReason] = ("no_conformer", "implicit_hydrogens"),
    check_duplicate_ids: bool = True,
) -> tuple[Path | None, ClassifiedRecords]:
    """Classify a :data:`ConformerInput` (``Path``, SMILES ``str``, ``Mol``, sequence, or mapping).

    ``Path`` is always read as a file on disk; bare ``str`` is always parsed as a single
    SMILES string (with an actionable hint if it resembles a file path).
    """
    if isinstance(inputs, Path):
        return inputs, _classify_conformer_file(
            inputs,
            keep=keep,
            check_duplicate_ids=check_duplicate_ids,
        )

    if isinstance(inputs, str):
        return None, _parse_single_smiles(inputs, keep=keep)

    if isinstance(inputs, Chem.Mol):
        return None, classify_mols((inputs,), keep=keep)

    if isinstance(inputs, Mapping):
        return None, _parse_smiles_mapping(inputs, keep=keep)

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        items = list(inputs)
        if not items:
            return None, ClassifiedRecords(kept=[], skipped=[], total=0)
        if all(isinstance(item, str) for item in items):
            smiles_seq = [item for item in items if isinstance(item, str)]
            return None, _parse_smiles_sequence(
                smiles_seq,
                keep=keep,
                check_duplicate_ids=check_duplicate_ids,
            )
        if all(item is None or isinstance(item, Chem.Mol) for item in items):
            mols_seq: list[Chem.Mol | None] = [
                item for item in items if item is None or isinstance(item, Chem.Mol)
            ]
            return None, _classify_mol_sequence(
                mols_seq,
                keep=keep,
                check_duplicate_ids=check_duplicate_ids,
            )
        raise InputValidationError(
            "Sequence inputs must contain all SMILES strings or all RDKit Chem.Mol objects."
        )

    raise InputValidationError(
        f"Unsupported input type {type(inputs).__name__}; expected Path, SMILES str, "
        "Chem.Mol, Sequence[Chem.Mol], Sequence[str], or Mapping[str, str]."
    )


def classify_3d_input(
    inputs: Input3D,
    *,
    keep: Collection[SkipReason] = (),
) -> tuple[Path | None, ClassifiedRecords]:
    """Classify a strict 3D input (``.sdf`` :class:`Path`, ``Chem.Mol``, or ``Sequence[Chem.Mol]``)."""
    if isinstance(inputs, str):
        raise InputValidationError(
            f"3D workflows require a Path to an '.sdf' file or RDKit Chem.Mol object(s), "
            f"not str ({inputs!r}). Pass Path({inputs!r}) for an SDF file."
        )

    if isinstance(inputs, Path):
        if not inputs.exists():
            raise InputValidationError(f"Input file does not exist: {inputs}")
        if not inputs.is_file():
            raise InputValidationError(f"Input path is not a file: {inputs}")
        fmt = detect_input_format(inputs)
        if fmt != "sdf":
            raise FileFormatError(
                f"Expected an '.sdf' input file, got {inputs.suffix!r} for {inputs}."
            )
        return inputs, classify_sdf(inputs, keep=keep)

    if isinstance(inputs, Chem.Mol):
        return None, classify_mols((inputs,), keep=keep)

    if isinstance(inputs, Mapping):
        raise InputValidationError(
            "3D workflows do not accept SMILES mappings; pass RDKit Chem.Mol object(s) "
            "with 3D coordinates or a Path to an '.sdf' file."
        )

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        items = list(inputs)
        if not items:
            return None, ClassifiedRecords(kept=[], skipped=[], total=0)
        if any(isinstance(item, str) for item in items):
            raise InputValidationError(
                "3D workflows do not accept SMILES strings; pass RDKit Chem.Mol object(s) "
                "with 3D coordinates or a Path to an '.sdf' file."
            )
        if all(item is None or isinstance(item, Chem.Mol) for item in items):
            mols_seq: list[Chem.Mol | None] = [
                item for item in items if item is None or isinstance(item, Chem.Mol)
            ]
            return None, classify_mols(mols_seq, keep=keep)
        raise InputValidationError(
            "Sequence inputs for 3D workflows must contain RDKit Chem.Mol objects."
        )

    raise InputValidationError(
        f"Unsupported 3D input type {type(inputs).__name__}; expected Path ('.sdf'), "
        "Chem.Mol, or Sequence[Chem.Mol]."
    )


def skipped_to_failures(
    skipped: Sequence[SkippedRecord],
    *,
    stage: str | StageId = StageId.PREFLIGHT,
) -> tuple[FailedRecord, ...]:
    """Convert classified :class:`SkippedRecord` items into canonical :class:`FailedRecord` instances."""
    stage_name = stage.value if isinstance(stage, StageId) else stage
    return tuple(
        FailedRecord(
            id=rec.name,
            reason=rec.reason,
            stage=stage_name,
            source_index=rec.index,
        )
        for rec in skipped
    )


def normalize_conformer_input(
    inputs: ConformerInput,
    *,
    keep: Collection[SkipReason] = ("no_conformer", "implicit_hydrogens"),
    check_duplicate_ids: bool = True,
    stage: str | StageId = StageId.PREFLIGHT,
) -> tuple[Path | None, list[MolRecord], tuple[FailedRecord, ...]]:
    """Normalize a :data:`ConformerInput` into ``(input_path, kept_records, skipped_failures)``."""
    input_path, classified = classify_conformer_input(
        inputs,
        keep=keep,
        check_duplicate_ids=check_duplicate_ids,
    )
    skipped = skipped_to_failures(classified.skipped, stage=stage)
    return input_path, classified.kept, skipped


def log_skipped_records(skipped: Sequence[SkippedRecord]) -> None:
    """Emit one warning per record excluded by classification."""
    for rec in skipped:
        logger.warning("Skipping record %d (%r): %s.", rec.index, rec.name, rec.reason)


def require_usable_records(
    classified: ClassifiedRecords,
    input_path: Path | None,
) -> None:
    """Reject empty files or all-defective inputs with per-reason diagnostic counts."""
    if classified.kept:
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


def guard_output_path(
    inputs: object,
    output: Path | str | None,
    *,
    overwrite: bool,
) -> None:
    """Fail fast if ``output`` collides with an input :class:`Path` or already exists."""
    if output is not None:
        if isinstance(inputs, Path):
            check_output_not_input(inputs, output)
        check_output_overwrite(output, overwrite=overwrite)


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


def finalize_sdf_output(out_path: Path | None, mols: Iterable[Chem.Mol]) -> Path | None:
    """Atomically write ``mols`` to ``out_path`` when ``out_path`` is not ``None``."""
    if out_path is not None:
        write_sdf_atomic(out_path, mols)
    return out_path


def prepare_3d_input(
    inputs: Input3D,
    *,
    output: Path | str | None,
    overwrite: bool,
    keep: Collection[SkipReason] = (),
    stage: str | StageId = StageId.PREFLIGHT,
) -> Prepared3DInput:
    """Guard ``output``, classify 3D input in one pass, log skips, and reject all-defective inputs."""
    guard_output_path(inputs, output, overwrite=overwrite)
    input_path, classified = classify_3d_input(inputs, keep=keep)
    log_skipped_records(classified.skipped)
    require_usable_records(classified, input_path)
    skipped_failures = skipped_to_failures(classified.skipped, stage=stage)
    input_label = (
        input_path.name
        if input_path is not None
        else f"<in-memory: {classified.total} molecule(s)>"
    )
    return Prepared3DInput(
        input_path=input_path,
        classified=classified,
        skipped_failures=skipped_failures,
        input_label=input_label,
    )


def validate_positive_int_opt(value: int | None, name: str) -> int | None:
    """Validate an optional strictly positive integer argument (rejecting ``bool``)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{name} must be an integer >= 1, got {value!r}.")
    return value


def validate_mapping_options(
    options: Mapping[str, object] | None,
    name: str,
) -> dict[str, object] | None:
    """Validate an optional string-keyed options mapping and return a shallow ``dict`` copy."""
    if options is None:
        return None
    if not isinstance(options, Mapping):
        raise ConfigurationError(f"{name} must be a mapping or None, got {type(options).__name__}.")
    bad_keys = [repr(k) for k in options if not isinstance(k, str)]
    if bad_keys:
        raise ConfigurationError(f"{name} keys must all be strings, got: {', '.join(bad_keys)}.")
    return dict(options)


def normalize_device_arg(
    device: str | torch.device | Sequence[str] | None,
) -> str | tuple[str, ...] | None:
    """Normalize ``str``, ``torch.device``, or ``Sequence[str]`` into config-ready values."""
    if device is None:
        return None
    if isinstance(device, str):
        return device
    if not isinstance(device, (bool, bytes, bytearray, Sequence, type)) and isinstance(
        getattr(device, "type", None), str
    ):
        return str(device)
    if isinstance(device, Sequence) and not isinstance(device, (bytes, bytearray)):
        return tuple(
            str(item)
            if (
                not isinstance(item, (bool, str, bytes, bytearray, type))
                and isinstance(getattr(item, "type", None), str)
            )
            else item
            for item in device
        )
    raise ConfigurationError(
        f"device must be a device string, torch.device, sequence of 'cuda:N', or None; "
        f"got {type(device).__name__}."
    )


def resolve_energy_basis_arg(basis: EnergyBasis | str) -> EnergyBasis:
    """Normalize an :class:`EnergyBasis` or string label, raising :class:`ConfigurationError`."""
    try:
        return resolve_energy_basis(basis)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc


def potential_label_preview(potential: str | Potential) -> str:
    """Return a clean display label for a potential name/path or pre-loaded :class:`Potential`."""
    if isinstance(potential, str):
        return potential
    from Auto3D.engines.potentials.protocol import Potential as PotentialProto

    if isinstance(potential, PotentialProto):
        return potential.spec.name
    raise ConfigurationError(
        f"potential must be a potential name/path string or Potential instance, "
        f"got {type(potential).__name__}."
    )


def _emit_compatibility_advisories(
    mols: Sequence[Chem.Mol],
    spec: PotentialSpec,
    *,
    on_event: EventSink | None,
) -> None:
    if on_event is None or not mols:
        return
    seen: set[str] = set()
    for issue in check_molecule_compatibility(mols, spec):
        if issue.severity != "warning" or issue.reason in seen:
            continue
        seen.add(issue.reason)
        emit_event(
            on_event,
            AdvisoryEvent(level="WARNING", message=issue.reason, source=__name__),
        )


def prepare_potential_for_mols(
    potential: str | Potential,
    device: str | torch.device,
    *,
    mols: Sequence[Chem.Mol],
    for_thermo: bool = False,
    compile_model: bool = False,
    allow_tf32: bool = False,
    offline: bool = False,
    deterministic: bool | None = None,
    random_seed: int | None = None,
    allow_unsafe_pickle: bool = False,
    on_event: EventSink | None = None,
    on_ready: Callable[[str, str], None] | None = None,
) -> tuple[Potential, str]:
    """Validate molecules against potential capabilities, configure PyTorch, and load potential.

    When ``potential`` is an already-loaded :class:`Potential` instance, global PyTorch
    TF32/determinism state is left untouched; a warning is emitted if ``for_thermo=True``
    and an autograd-Hessian potential is provided in float32 precision.
    """
    if isinstance(potential, str):
        resolved = preflight_potential(potential, offline=offline)
        validate_molecules(mols, resolved.spec)
        _emit_compatibility_advisories(mols, resolved.spec, on_event=on_event)

        from Auto3D.engines.potentials.registry import create_potential
        from Auto3D.engines.torch_config import (
            TorchConfig,
            apply_torch_config,
            resolve_single_device,
        )

        apply_torch_config(
            TorchConfig(
                allow_tf32=allow_tf32,
                cudnn_benchmark=False if deterministic else None,
                deterministic=deterministic,
                random_seed=random_seed,
            )
        )
        torch_device = resolve_single_device(device)
        label = (
            Path(resolved.canonical).stem or "custom"
            if resolved.is_custom_path
            else resolved.canonical
        )
        if on_ready is not None:
            on_ready(label, str(torch_device))

        load_started = time.monotonic()
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.MODEL_LOAD,
                status=StageStatus.RUNNING,
                device=str(torch_device),
                detail=label,
            ),
        )
        try:
            if for_thermo:
                if allow_unsafe_pickle:
                    caps = resolved.spec.capabilities
                    loaded = create_potential(
                        resolved.canonical,
                        torch_device,
                        offline=offline,
                        compile_model=False,
                        double=bool(caps.supports_fp64 and not caps.has_analytic_hessian),
                        allow_unsafe_pickle=True,
                    )
                else:
                    from Auto3D.engines.thermo.hessian import load_hessian_potential

                    loaded = load_hessian_potential(
                        resolved.canonical,
                        torch_device,
                        offline=offline,
                    )
            else:
                loaded = create_potential(
                    resolved.canonical,
                    torch_device,
                    offline=offline,
                    compile_model=compile_model,
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
        except BaseException as exc:
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.MODEL_LOAD,
                    status=StageStatus.FAILED,
                    device=str(torch_device),
                    detail=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=time.monotonic() - load_started,
                ),
            )
            raise

        emit_event(
            on_event,
            StageEvent(
                stage=StageId.MODEL_LOAD,
                status=StageStatus.COMPLETED,
                device=str(loaded.device),
                detail=label,
                elapsed_seconds=time.monotonic() - load_started,
            ),
        )
        return loaded, label

    from Auto3D.engines.potentials.protocol import Potential as PotentialProto

    if not isinstance(potential, PotentialProto):
        raise ConfigurationError(
            f"potential must be a potential name/path string or Potential instance, "
            f"got {type(potential).__name__}."
        )

    validate_molecules(mols, potential.spec)
    _emit_compatibility_advisories(mols, potential.spec, on_event=on_event)

    label = potential.spec.name
    device_str = str(potential.device)
    if on_ready is not None:
        on_ready(label, device_str)

    if for_thermo and not potential.spec.capabilities.has_analytic_hessian:
        import torch

        if potential.dtype == torch.float32:
            msg = (
                f"Pre-loaded potential {label!r} uses float32 weights without an analytic "
                "Hessian; autograd Hessians in float32 can lose accuracy on low-frequency "
                "vibrational modes. Load with dtype='float64' or pass the potential name string."
            )
            logger.warning("%s", msg)
            emit_event(
                on_event,
                AdvisoryEvent(level="WARNING", message=msg, source=__name__),
            )

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.MODEL_LOAD,
            status=StageStatus.SKIPPED,
            device=device_str,
            detail="injected potential",
        ),
    )
    return potential, label
