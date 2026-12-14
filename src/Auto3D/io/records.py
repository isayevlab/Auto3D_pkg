"""Molecule record classification and pipeline ID conventions."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias

from rdkit import Chem
from rdkit.Chem import inchi

from Auto3D.foundation.exceptions import FileFormatError, InputValidationError
from Auto3D.foundation.fs import (
    atomic_write_path,
    check_output_not_input,
    check_output_overwrite,
)
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.properties import PropertyKey

logger = get_logger(__name__)

SkipReason: TypeAlias = Literal[
    "unparseable",
    "no_conformer",
    "implicit_hydrogens",
    "dummy_atoms",
]

UNPARSEABLE_RECORD_ID: Final[str] = "<unparseable input record at index {index}>"

_TAUT_SUFFIX_RE = re.compile(r"@taut\d+(?:_\d+_\d+)?$")
_TAUT_TAG_RE = re.compile(r"@taut\d+(?=(?:_\d+_\d+)?$)")
_SPECIES_SUFFIX_RE = re.compile(r"_\d+_\d+$")


@dataclass(frozen=True, slots=True)
class MolRecord:
    """A valid RDKit molecule paired with its normalized record name and source index."""

    mol: Chem.Mol
    name: str
    index: int = 0


@dataclass(frozen=True, slots=True)
class SkippedRecord:
    """A source record excluded by classification, with its index, name, and reason."""

    index: int
    name: str
    reason: SkipReason
    mol: Chem.Mol | None = None


@dataclass(frozen=True, slots=True)
class ClassifiedRecords:
    """Partition of source records into kept and skipped lists in file order."""

    kept: list[MolRecord]
    skipped: list[SkippedRecord]
    total: int

    def __post_init__(self) -> None:
        if self.total != len(self.kept) + len(self.skipped):
            raise ValueError(
                f"ClassifiedRecords total ({self.total}) != "
                f"kept ({len(self.kept)}) + skipped ({len(self.skipped)})"
            )


def has_dummy_atoms(mol: Chem.Mol) -> bool:
    """Return True if any atom in ``mol`` has atomic number 0 (R-group placeholder)."""
    return any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())


def record_name(mol: Chem.Mol, fallback: str = "") -> str:
    """Return stripped ``_Name`` property of ``mol``, or ``fallback`` when absent/blank."""
    if mol.HasProp("_Name"):
        name = str(mol.GetProp("_Name")).strip()
        if name:
            return name
    return fallback


def record_skip_reason(
    mol: Chem.Mol | None,
    *,
    keep: Collection[SkipReason] = (),
) -> SkipReason | None:
    """Classify why ``mol`` cannot be processed, or ``None`` if acceptable.

    ``"unparseable"`` is never keepable. Conditions listed in ``keep`` are
    bypassed so remaining defects (such as dummy atoms on conformerless inputs)
    are still caught.
    """
    if mol is None:
        return "unparseable"
    if "no_conformer" not in keep and mol.GetNumConformers() == 0:
        return "no_conformer"
    if "implicit_hydrogens" not in keep and any(a.GetTotalNumHs() > 0 for a in mol.GetAtoms()):
        return "implicit_hydrogens"
    if "dummy_atoms" not in keep and has_dummy_atoms(mol):
        return "dummy_atoms"
    return None


def classify_mols(
    mols: Iterable[Chem.Mol | None],
    *,
    keep: Collection[SkipReason] = (),
) -> ClassifiedRecords:
    """Partition ``mols`` into kept and skipped records in input order."""
    kept: list[MolRecord] = []
    skipped: list[SkippedRecord] = []
    total = 0
    for idx, mol in enumerate(mols):
        total += 1
        reason = record_skip_reason(mol, keep=keep)
        if reason is not None:
            name = (
                record_name(mol, fallback=f"record {idx}") if mol is not None else f"record {idx}"
            )
            skipped.append(SkippedRecord(index=idx, name=name, reason=reason, mol=mol))
        else:
            assert mol is not None
            kept.append(
                MolRecord(mol=mol, name=record_name(mol, fallback=f"record {idx}"), index=idx)
            )
    return ClassifiedRecords(kept=kept, skipped=skipped, total=total)


def detect_input_format(path: str | Path) -> Literal["smi", "sdf"]:
    """Infer normalized input format (``'smi'`` or ``'sdf'``) from file extension."""
    ext = Path(path).suffix[1:].casefold()
    if ext == "smi":
        return "smi"
    if ext == "sdf":
        return "sdf"
    raise FileFormatError(
        f"Unsupported input format {Path(path).suffix!r} for {path}; expected '.smi' or '.sdf'."
    )


def strip_taut_suffix(name: str) -> str:
    """Strip trailing ``@tautN`` (and optional ``_<iso>_<conf>``) after stripping whitespace."""
    return _TAUT_SUFFIX_RE.sub("", name.strip())


def extract_taut_tag(name: str) -> str | None:
    """Extract the ``@tautN`` tag from ``id@tautN`` or ``id@tautN_<iso>_<conf>``."""
    match = _TAUT_TAG_RE.search(name.strip())
    return match.group(0) if match is not None else None


def species_id(name: str) -> str:
    """Recover species ID by removing only a trailing ``_<iso>_<conf>`` integer pair."""
    return _SPECIES_SUFFIX_RE.sub("", name.strip()).strip()


def encode_ids(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    overwrite: bool = False,
) -> tuple[Path, dict[str, int]]:
    """Replace user molecule IDs with dense sequential integers and return ``(path, mapping)``.

    Rejects malformed ``.smi`` lines, missing/blank SDF ``_Name`` values, and
    duplicate IDs with :class:`InputValidationError`. Writes atomically.
    """
    src = Path(input_path)
    fmt = detect_input_format(src)
    dst = Path(out_dir) / f"{src.stem}_encoded.{fmt}"
    check_output_not_input(src, dst)
    check_output_overwrite(dst, overwrite=overwrite)

    mapping: dict[str, int] = {}
    if fmt == "smi":
        encoded_lines: list[str] = []
        encoded_idx = 0
        with src.open(encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    raise InputValidationError(
                        f"Line {line_no} is missing a molecule ID (expected 'SMILES ID'): "
                        f"{stripped!r}"
                    )
                smiles, mol_id = parts[0], parts[1]
                if mol_id in mapping:
                    raise InputValidationError(
                        f"Duplicate molecule ID {mol_id!r} on line {line_no}. IDs must be unique."
                    )
                mapping[mol_id] = encoded_idx
                encoded_lines.append(f"{smiles} {encoded_idx}\n")
                encoded_idx += 1

        with atomic_write_path(dst, suffix=".smi") as tmp_path:
            tmp_path.write_text("".join(encoded_lines), encoding="utf-8")
        return dst, mapping

    encoded_idx = 0
    with (
        atomic_write_path(dst, suffix=".sdf") as tmp_path,
        Chem.SDMolSupplier(str(src), removeHs=False) as supplier,
        Chem.SDWriter(str(tmp_path)) as writer,
    ):
        for i, mol in enumerate(supplier):
            if mol is None:
                logger.warning("Skipping molecule at index %d: failed to parse", i)
                continue
            mol_id = record_name(mol)
            if not mol_id:
                raise InputValidationError(f"Molecule at index {i} has a missing or blank name.")
            if mol_id in mapping:
                raise InputValidationError(
                    f"Duplicate molecule name {mol_id!r} at index {i}. Names must be unique."
                )
            mapping[mol_id] = encoded_idx
            mol.SetProp("_Name", str(encoded_idx))
            writer.write(mol)
            encoded_idx += 1
    return dst, mapping


def decode_ids(
    input_path: str | Path,
    output_path: str | Path,
    mapping: Mapping[str, int],
    *,
    overwrite: bool = False,
) -> Path:
    """Restore original molecule ``_Name`` and ``id`` properties (preserving ``@tautN``)."""
    src = Path(input_path)
    dst = Path(output_path)
    check_output_not_input(src, dst)
    check_output_overwrite(dst, overwrite=overwrite)

    inverse: dict[int, str] = {idx: orig for orig, idx in mapping.items()}
    with (
        atomic_write_path(dst, suffix=".sdf") as tmp_path,
        Chem.SDMolSupplier(str(src), removeHs=False) as supplier,
        Chem.SDWriter(str(tmp_path)) as writer,
    ):
        for i, mol in enumerate(supplier):
            if mol is None:
                logger.warning("Skipping molecule at index %d: failed to parse", i)
                continue
            name = record_name(mol)
            base = strip_taut_suffix(name)
            try:
                encoded_key = int(base)
                original = inverse[encoded_key]
            except (ValueError, KeyError) as exc:
                raise InputValidationError(
                    f"Cannot decode molecule name {name!r} at index {i}: unknown encoded ID."
                ) from exc

            new_name = original + name[len(base) :] if base != name else original
            mol.SetProp("_Name", new_name)

            if mol.HasProp(PropertyKey.ID):
                raw_id = mol.GetProp(PropertyKey.ID).strip()
                parts = raw_id.split("_", 1)
                new_id = f"{new_name}_{parts[1]}" if len(parts) > 1 and parts[1] else new_name
            else:
                logger.warning(
                    "Molecule %r at index %d has no %r property; falling back to decoded name.",
                    new_name,
                    i,
                    PropertyKey.ID.value,
                )
                new_id = new_name
            mol.SetProp(PropertyKey.ID, new_id)
            writer.write(mol)
    return dst


def assign_inchikey_ids(smiles: Sequence[str]) -> list[tuple[str, str]]:
    """Assign unique InChIKey IDs to ``smiles``, disambiguating collisions with ``_1``, ``_2``.

    Raises :class:`InputValidationError` on invalid SMILES and skips dummy-atom
    placeholders with a warning before calling ``MolToInchiKey``.
    """
    records: list[tuple[str, str]] = []
    collision_counts: dict[str, int] = {}
    used_ids: set[str] = set()

    for idx, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise InputValidationError(
                f"Invalid SMILES at index {idx}: {smi!r} could not be parsed by RDKit."
            )
        if has_dummy_atoms(mol):
            logger.warning(
                "Skipping input SMILES %r at index %d: contains a dummy atom (atomic number 0).",
                smi,
                idx,
            )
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
        records.append((smi, mol_id))

    return records
