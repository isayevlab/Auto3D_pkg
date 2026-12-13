"""Domain-level SMILES and SDF input file validation."""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem

from Auto3D.foundation.exceptions import InputValidationError
from Auto3D.io.records import detect_input_format, record_name
from Auto3D.io.results import ValidationIssue, ValidationResult
from Auto3D.io.sdf import open_sdf


def validate_smiles_file(path: Path) -> ValidationResult:
    """Validate a whitespace-delimited ``.smi`` file.

    Rejects lines missing a molecule ID, unparseable SMILES, duplicate molecule IDs,
    and empty / comment-only files (0 molecules).
    """
    issues: list[ValidationIssue] = []
    n_records = 0
    seen_ids: dict[str, int] = {}

    with path.open(encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            n_records += 1
            location = f"line {line_no}"
            parts = line.split()
            if len(parts) < 2:
                issues.append(
                    ValidationIssue(
                        location=location,
                        content=line[:50],
                        message="Missing molecule ID (expected 'SMILES ID')",
                    )
                )
                continue

            smiles, mol_id = parts[0], parts[1]
            is_dup = mol_id in seen_ids
            if not is_dup:
                seen_ids[mol_id] = line_no

            if Chem.MolFromSmiles(smiles) is None:
                issues.append(
                    ValidationIssue(
                        location=location,
                        content=smiles[:50],
                        message="Invalid SMILES",
                    )
                )
            if is_dup:
                issues.append(
                    ValidationIssue(
                        location=location,
                        content=mol_id[:50],
                        message=f"Duplicate molecule ID (first seen on line {seen_ids[mol_id]})",
                    )
                )

    if n_records == 0:
        issues.append(
            ValidationIssue(
                location="file",
                content=path.name,
                message="File contains no molecules",
            )
        )

    return ValidationResult(
        path=path,
        file_format="smi",
        valid=len(issues) == 0,
        n_records=n_records,
        issues=tuple(issues),
    )


def validate_sdf_file(path: Path) -> ValidationResult:
    """Validate an ``.sdf`` file.

    Rejects unparseable records, missing/blank ``_Name`` titles, duplicate ``_Name``
    titles, and empty (0-molecule) files.
    """
    issues: list[ValidationIssue] = []
    n_records = 0
    seen_ids: dict[str, int] = {}

    if path.stat().st_size == 0:
        return ValidationResult(
            path=path,
            file_format="sdf",
            valid=False,
            n_records=0,
            issues=(
                ValidationIssue(
                    location="file",
                    content=path.name,
                    message="File contains no molecules",
                ),
            ),
        )

    with open_sdf(path, remove_hs=False) as supplier:
        for idx, mol in enumerate(supplier, start=1):
            n_records += 1
            location = f"record {idx}"
            if mol is None:
                issues.append(
                    ValidationIssue(
                        location=location,
                        content=f"Molecule #{idx}",
                        message="Failed to parse",
                    )
                )
                continue

            mol_id = record_name(mol)
            if not mol_id:
                issues.append(
                    ValidationIssue(
                        location=location,
                        content=f"Molecule #{idx}",
                        message="Missing or blank molecule name (_Name)",
                    )
                )
                continue

            if mol_id in seen_ids:
                issues.append(
                    ValidationIssue(
                        location=location,
                        content=mol_id[:50],
                        message=(
                            f"Duplicate molecule name (first seen at record #{seen_ids[mol_id]})"
                        ),
                    )
                )
                continue

            seen_ids[mol_id] = idx

    if n_records == 0:
        issues.append(
            ValidationIssue(
                location="file",
                content=path.name,
                message="File contains no molecules",
            )
        )

    return ValidationResult(
        path=path,
        file_format="sdf",
        valid=len(issues) == 0,
        n_records=n_records,
        issues=tuple(issues),
    )


def validate_input(path: str | Path) -> ValidationResult:
    """Validate a ``.smi`` or ``.sdf`` input file by extension."""
    file_path = Path(path)
    if not file_path.exists():
        raise InputValidationError(f"Input file does not exist: {file_path}")
    if not file_path.is_file():
        raise InputValidationError(f"Input path is not a file: {file_path}")

    fmt = detect_input_format(file_path)
    if fmt == "smi":
        return validate_smiles_file(file_path)
    return validate_sdf_file(file_path)
