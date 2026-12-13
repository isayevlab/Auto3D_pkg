"""Streaming SMILES file reader, atomic writers, and ID hashing utilities."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from Auto3D.foundation.exceptions import InputValidationError
from Auto3D.foundation.fs import atomic_write_path
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import extract_taut_tag

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class SmiRecord:
    """One parsed record from a whitespace-delimited ``.smi`` file."""

    smiles: str
    name: str
    line_no: int


def iter_smi_records(
    path: str | Path,
    *,
    on_malformed: Literal["raise", "skip"] = "raise",
) -> Iterator[SmiRecord]:
    """Stream ``SmiRecord`` entries from ``path``, skipping blank lines and ``#`` comments."""
    if on_malformed not in ("raise", "skip"):
        raise ValueError(f"on_malformed must be 'raise' or 'skip', got {on_malformed!r}")

    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                if on_malformed == "raise":
                    raise InputValidationError(
                        f"Line {line_no} is missing a molecule ID (expected 'SMILES ID'): "
                        f"{stripped!r}"
                    )
                logger.warning(
                    "Skipping malformed SMILES line %d (expected 'SMILES ID'): %r",
                    line_no,
                    stripped,
                )
                continue
            yield SmiRecord(smiles=parts[0], name=parts[1], line_no=line_no)


def write_smi_records(path: str | Path, records: Iterable[tuple[str, str]]) -> Path:
    """Atomically write ``(smiles, name)`` pairs to ``path``."""
    target = Path(path)
    with (
        atomic_write_path(target, suffix=".smi") as tmp_path,
        tmp_path.open("w", encoding="utf-8") as fh,
    ):
        for smiles, name in records:
            fh.write(f"{smiles} {name}\n")
    return target


def combine_smi(inputs: Sequence[str | Path], output: str | Path) -> Path:
    """Atomically concatenate ``inputs`` into ``output`` with order-preserving deduplication."""
    target = Path(output)
    seen: set[str] = set()
    with (
        atomic_write_path(target, suffix=".smi") as tmp_path,
        tmp_path.open("w", encoding="utf-8") as out_fh,
    ):
        for src in inputs:
            with Path(src).open(encoding="utf-8") as in_fh:
                for line in in_fh:
                    stripped = line.strip()
                    if not stripped or stripped in seen:
                        continue
                    seen.add(stripped)
                    out_fh.write(f"{stripped}\n")
    return target


def hash_enumerated_smi_ids(in_path: str | Path, out_path: str | Path) -> Path:
    """Deduplicate enumerated isomer IDs (appending ``_0``), sort by ID, and write atomically."""
    hashed: dict[str, str] = {}
    for rec in iter_smi_records(in_path, on_malformed="skip"):
        mol_id = rec.name
        while mol_id in hashed:
            mol_id += "_0"
        hashed[mol_id] = rec.smiles

    sorted_records = ((smiles, mol_id) for mol_id, smiles in sorted(hashed.items()))
    return write_smi_records(out_path, sorted_records)


def hash_taut_smi(in_path: str | Path, out_path: str | Path) -> Path:
    """Assign unique ``@tautN`` suffixes per tautomer, sort by ID, and write atomically."""
    hashed: dict[str, str] = {}
    for rec in iter_smi_records(in_path, on_malformed="skip"):
        counter = 1
        taut_id = rec.name
        while extract_taut_tag(taut_id) is None or taut_id in hashed:
            taut_id = f"{rec.name}@taut{counter}"
            counter += 1
        hashed[taut_id] = rec.smiles

    sorted_records = ((smiles, mol_id) for mol_id, smiles in sorted(hashed.items()))
    return write_smi_records(out_path, sorted_records)
