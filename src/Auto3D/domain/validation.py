"""Domain-level validation for SMILES/SDF files and in-memory molecular inputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeAlias

import numpy as np
from rdkit import Chem

from Auto3D.domain.multiplicity import is_open_shell
from Auto3D.foundation.exceptions import InputValidationError
from Auto3D.io.records import detect_input_format, has_dummy_atoms, record_name
from Auto3D.io.results import ValidationIssue, ValidationResult
from Auto3D.io.sdf import open_sdf

ValidationInput: TypeAlias = (
    Path | str | Chem.Mol | Sequence[Chem.Mol | None] | Sequence[str] | Mapping[str, str]
)


def _looks_like_mol_file_path(text: str) -> bool:
    """Return True when a bare string resembles a ``.smi`` or ``.sdf`` file path."""
    lower = text.casefold()
    return lower.endswith((".smi", ".sdf")) or Path(text).suffix.casefold() in (".smi", ".sdf")


def _has_errors(issues: Sequence[ValidationIssue]) -> bool:
    return any(issue.severity == "error" for issue in issues)


def _validate_mol(
    mol: Chem.Mol,
    *,
    line: int | None,
    mol_id: str | None,
    issues: list[ValidationIssue],
    require_3d: bool,
    supported_elements: frozenset[int] | None,
    supports_charge: bool,
    supports_open_shell: bool,
) -> None:
    """Run per-molecule chemical, 3D, and optional potential-capability checks."""
    if has_dummy_atoms(mol):
        issues.append(
            ValidationIssue(
                line=line,
                id=mol_id,
                reason="Molecule contains dummy atom(s) (atomic number 0)",
                severity="error",
            )
        )

    if require_3d:
        if mol.GetNumConformers() == 0:
            issues.append(
                ValidationIssue(
                    line=line,
                    id=mol_id,
                    reason="Missing 3D conformer coordinates (require_3d=True)",
                    severity="error",
                )
            )
        else:
            conf = mol.GetConformer()
            if not conf.Is3D():
                issues.append(
                    ValidationIssue(
                        line=line,
                        id=mol_id,
                        reason="Conformer coordinates are 2D rather than 3D (require_3d=True)",
                        severity="error",
                    )
                )
            positions = np.asarray(conf.GetPositions(), dtype=np.float64)
            if not np.all(np.isfinite(positions)):
                issues.append(
                    ValidationIssue(
                        line=line,
                        id=mol_id,
                        reason="Conformer contains non-finite coordinates (NaN or Inf)",
                        severity="error",
                    )
                )
        if any(atom.GetTotalNumHs() > 0 for atom in mol.GetAtoms()):
            issues.append(
                ValidationIssue(
                    line=line,
                    id=mol_id,
                    reason="Contains implicit hydrogens; add explicit hydrogens for 3D evaluation",
                    severity="error",
                )
            )

    if supported_elements is not None:
        present_z: set[int] = set()
        for atom in mol.GetAtoms():
            z = int(atom.GetAtomicNum())
            if z > 0:
                present_z.add(z)
            if atom.GetTotalNumHs() > 0:
                present_z.add(1)
        unsupported = sorted(present_z - supported_elements)
        if unsupported:
            pt = Chem.GetPeriodicTable()
            symbols = ", ".join(pt.GetElementSymbol(z) for z in unsupported)
            issues.append(
                ValidationIssue(
                    line=line,
                    id=mol_id,
                    reason=f"Unsupported element(s): {symbols}",
                    severity="error",
                )
            )

    if not supports_charge:
        charge = int(Chem.GetFormalCharge(mol))
        if charge != 0:
            issues.append(
                ValidationIssue(
                    line=line,
                    id=mol_id,
                    reason=f"Non-zero formal charge ({charge:+d}) is not supported",
                    severity="error",
                )
            )

    if not supports_open_shell and is_open_shell(mol):
        issues.append(
            ValidationIssue(
                line=line,
                id=mol_id,
                reason="Open-shell / radical species is not supported",
                severity="error",
            )
        )


def validate_smiles_file(
    path: Path,
    *,
    require_3d: bool = False,
    supported_elements: frozenset[int] | None = None,
    supports_charge: bool = True,
    supports_open_shell: bool = True,
) -> ValidationResult:
    """Validate a whitespace-delimited ``.smi`` file.

    Rejects lines missing a molecule ID, unparseable SMILES, duplicate molecule IDs,
    empty / comment-only files (0 molecules), and optional 3D / capability constraints.
    """
    file_path = Path(path)
    issues: list[ValidationIssue] = []
    n_records = 0
    seen_ids: dict[str, int] = {}

    with file_path.open(encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            n_records += 1
            parts = line.split()
            if len(parts) < 2:
                issues.append(
                    ValidationIssue(
                        line=line_no,
                        id=None,
                        reason=f"Missing molecule ID (expected 'SMILES ID'): {line[:50]!r}",
                        severity="error",
                    )
                )
                continue

            smiles, mol_id = parts[0], parts[1]
            is_dup = mol_id in seen_ids
            if not is_dup:
                seen_ids[mol_id] = line_no

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                issues.append(
                    ValidationIssue(
                        line=line_no,
                        id=mol_id,
                        reason=f"Invalid SMILES: {smiles[:50]!r}",
                        severity="error",
                    )
                )
            else:
                _validate_mol(
                    mol,
                    line=line_no,
                    mol_id=mol_id,
                    issues=issues,
                    require_3d=require_3d,
                    supported_elements=supported_elements,
                    supports_charge=supports_charge,
                    supports_open_shell=supports_open_shell,
                )

            if is_dup:
                issues.append(
                    ValidationIssue(
                        line=line_no,
                        id=mol_id,
                        reason=f"Duplicate molecule ID (first seen on line {seen_ids[mol_id]})",
                        severity="error",
                    )
                )

    if n_records == 0:
        issues.append(
            ValidationIssue(
                line=None,
                id=None,
                reason="File contains no molecules",
                severity="error",
            )
        )

    return ValidationResult(
        source=file_path,
        valid=not _has_errors(issues),
        n_records=n_records,
        issues=tuple(issues),
    )


def validate_sdf_file(
    path: Path,
    *,
    require_3d: bool = False,
    supported_elements: frozenset[int] | None = None,
    supports_charge: bool = True,
    supports_open_shell: bool = True,
    allow_duplicate_names: bool = False,
) -> ValidationResult:
    """Validate an ``.sdf`` file.

    Rejects unparseable records, missing/blank ``_Name`` titles, duplicate ``_Name``
    titles (unless ``allow_duplicate_names=True``), empty (0-molecule) files, and
    optional 3D / capability constraints.
    """
    file_path = Path(path)
    issues: list[ValidationIssue] = []
    n_records = 0
    seen_ids: dict[str, int] = {}

    if file_path.stat().st_size == 0:
        return ValidationResult(
            source=file_path,
            valid=False,
            n_records=0,
            issues=(
                ValidationIssue(
                    line=None,
                    id=None,
                    reason="File contains no molecules",
                    severity="error",
                ),
            ),
        )

    with open_sdf(file_path, remove_hs=False) as supplier:
        for idx, mol in enumerate(supplier, start=1):
            n_records += 1
            if mol is None:
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=None,
                        reason="Failed to parse SDF record",
                        severity="error",
                    )
                )
                continue

            mol_id = record_name(mol)
            if not mol_id:
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=None,
                        reason="Missing or blank molecule name (_Name)",
                        severity="error",
                    )
                )
            elif not allow_duplicate_names:
                if mol_id in seen_ids:
                    issues.append(
                        ValidationIssue(
                            line=idx,
                            id=mol_id,
                            reason=(
                                "Duplicate molecule name "
                                f"(first seen at record #{seen_ids[mol_id]})"
                            ),
                            severity="error",
                        )
                    )
                else:
                    seen_ids[mol_id] = idx

            _validate_mol(
                mol,
                line=idx,
                mol_id=mol_id or None,
                issues=issues,
                require_3d=require_3d,
                supported_elements=supported_elements,
                supports_charge=supports_charge,
                supports_open_shell=supports_open_shell,
            )

    if n_records == 0:
        issues.append(
            ValidationIssue(
                line=None,
                id=None,
                reason="File contains no molecules",
                severity="error",
            )
        )

    return ValidationResult(
        source=file_path,
        valid=not _has_errors(issues),
        n_records=n_records,
        issues=tuple(issues),
    )


def validate_input(
    inputs: ValidationInput,
    *,
    require_3d: bool = False,
    supported_elements: frozenset[int] | None = None,
    supports_charge: bool = True,
    supports_open_shell: bool = True,
    allow_duplicate_names: bool = False,
) -> ValidationResult:
    """Validate a file :class:`Path` (``.smi`` / ``.sdf``) or in-memory molecular input.

    ``Path`` is always validated as a file on disk, while a bare ``str`` is validated as
    a single SMILES string (emitting a helpful hint if it looks like a ``.smi`` / ``.sdf``
    filename). Also supports ``Chem.Mol``, ``Sequence[Chem.Mol]``, ``Sequence[str]``,
    and ``Mapping[str, str]`` (``{mol_id: smiles}``).
    """
    if isinstance(inputs, Path):
        if not inputs.exists():
            raise InputValidationError(f"Input file does not exist: {inputs}")
        if not inputs.is_file():
            raise InputValidationError(f"Input path is not a file: {inputs}")
        fmt = detect_input_format(inputs)
        if fmt == "smi":
            return validate_smiles_file(
                inputs,
                require_3d=require_3d,
                supported_elements=supported_elements,
                supports_charge=supports_charge,
                supports_open_shell=supports_open_shell,
            )
        return validate_sdf_file(
            inputs,
            require_3d=require_3d,
            supported_elements=supported_elements,
            supports_charge=supports_charge,
            supports_open_shell=supports_open_shell,
            allow_duplicate_names=allow_duplicate_names,
        )

    if isinstance(inputs, Chem.Mol):
        issues: list[ValidationIssue] = []
        mol_id = record_name(inputs) or None
        _validate_mol(
            inputs,
            line=1,
            mol_id=mol_id,
            issues=issues,
            require_3d=require_3d,
            supported_elements=supported_elements,
            supports_charge=supports_charge,
            supports_open_shell=supports_open_shell,
        )
        return ValidationResult(
            source=mol_id or "<Chem.Mol>",
            valid=not _has_errors(issues),
            n_records=1,
            issues=tuple(issues),
        )

    if isinstance(inputs, str):
        issues = []
        stripped = inputs.strip()
        if not stripped:
            issues.append(
                ValidationIssue(
                    line=1,
                    id=None,
                    reason="Empty SMILES string",
                    severity="error",
                )
            )
            return ValidationResult(
                source="<smiles>",
                valid=False,
                n_records=0,
                issues=tuple(issues),
            )
        mol = Chem.MolFromSmiles(stripped)
        if mol is None:
            if _looks_like_mol_file_path(stripped):
                reason = (
                    f"Invalid SMILES {stripped!r}; looks like a file path — "
                    f"pass Path({stripped!r}) to validate a file"
                )
            else:
                reason = f"Invalid SMILES: {stripped[:50]!r}"
            issues.append(
                ValidationIssue(
                    line=1,
                    id=None,
                    reason=reason,
                    severity="error",
                )
            )
        else:
            _validate_mol(
                mol,
                line=1,
                mol_id=None,
                issues=issues,
                require_3d=require_3d,
                supported_elements=supported_elements,
                supports_charge=supports_charge,
                supports_open_shell=supports_open_shell,
            )
        return ValidationResult(
            source="<smiles>",
            valid=not _has_errors(issues),
            n_records=1,
            issues=tuple(issues),
        )

    if isinstance(inputs, Mapping):
        issues = []
        n_records = len(inputs)
        if n_records == 0:
            issues.append(
                ValidationIssue(
                    line=None,
                    id=None,
                    reason="Input mapping contains no molecules",
                    severity="error",
                )
            )
            return ValidationResult(
                source="<mapping>",
                valid=False,
                n_records=0,
                issues=tuple(issues),
            )

        seen_ids: dict[str, int] = {}
        for idx, (raw_id, raw_smi) in enumerate(inputs.items(), start=1):
            if not isinstance(raw_id, str):
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=None,
                        reason=f"Molecule ID must be str, got {type(raw_id).__name__}",
                        severity="error",
                    )
                )
                continue
            clean_id = raw_id.strip()
            if not clean_id:
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=None,
                        reason="Missing or blank molecule ID",
                        severity="error",
                    )
                )
            elif clean_id in seen_ids:
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=clean_id,
                        reason=(
                            "Duplicate molecule ID after stripping "
                            f"(first seen at entry #{seen_ids[clean_id]})"
                        ),
                        severity="error",
                    )
                )
            else:
                seen_ids[clean_id] = idx

            if not isinstance(raw_smi, str) or not raw_smi.strip():
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=clean_id or None,
                        reason="Missing or non-string SMILES value",
                        severity="error",
                    )
                )
                continue

            smi = raw_smi.strip()
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=clean_id or None,
                        reason=f"Invalid SMILES: {smi[:50]!r}",
                        severity="error",
                    )
                )
                continue

            _validate_mol(
                mol,
                line=idx,
                mol_id=clean_id or None,
                issues=issues,
                require_3d=require_3d,
                supported_elements=supported_elements,
                supports_charge=supports_charge,
                supports_open_shell=supports_open_shell,
            )

        return ValidationResult(
            source="<mapping>",
            valid=not _has_errors(issues),
            n_records=n_records,
            issues=tuple(issues),
        )

    if isinstance(inputs, Sequence) and not isinstance(inputs, (bytes, bytearray)):
        issues = []
        n_records = len(inputs)
        if n_records == 0:
            issues.append(
                ValidationIssue(
                    line=None,
                    id=None,
                    reason="Input sequence contains no molecules",
                    severity="error",
                )
            )
            return ValidationResult(
                source="<sequence>",
                valid=False,
                n_records=0,
                issues=tuple(issues),
            )

        first_non_none = next((item for item in inputs if item is not None), None)
        expected_kind: type[Chem.Mol] | type[str] | None
        if isinstance(first_non_none, Chem.Mol):
            source_label = "<molecules>"
            expected_kind = Chem.Mol
        elif isinstance(first_non_none, str):
            source_label = "<smiles>"
            expected_kind = str
        else:
            source_label = "<sequence>"
            expected_kind = None

        seen_mol_ids: dict[str, int] = {}
        for idx, item in enumerate(inputs, start=1):
            if item is None:
                issues.append(
                    ValidationIssue(
                        line=idx,
                        id=None,
                        reason="Failed to parse (None molecule)",
                        severity="error",
                    )
                )
            elif isinstance(item, Chem.Mol):
                mol_id = record_name(item) or None
                if expected_kind is str:
                    issues.append(
                        ValidationIssue(
                            line=idx,
                            id=mol_id,
                            reason="Mixed input types in sequence: expected str, got Mol",
                            severity="error",
                        )
                    )
                    continue
                if mol_id is not None and not allow_duplicate_names:
                    if mol_id in seen_mol_ids:
                        issues.append(
                            ValidationIssue(
                                line=idx,
                                id=mol_id,
                                reason=(
                                    "Duplicate molecule name "
                                    f"(first seen at record #{seen_mol_ids[mol_id]})"
                                ),
                                severity="error",
                            )
                        )
                    else:
                        seen_mol_ids[mol_id] = idx
                _validate_mol(
                    item,
                    line=idx,
                    mol_id=mol_id,
                    issues=issues,
                    require_3d=require_3d,
                    supported_elements=supported_elements,
                    supports_charge=supports_charge,
                    supports_open_shell=supports_open_shell,
                )
            elif isinstance(item, str):
                if expected_kind is Chem.Mol:
                    issues.append(
                        ValidationIssue(
                            line=idx,
                            id=None,
                            reason="Mixed input types in sequence: expected Mol, got str",
                            severity="error",
                        )
                    )
                    continue
                stripped = item.strip()
                if not stripped:
                    issues.append(
                        ValidationIssue(
                            line=idx,
                            id=None,
                            reason="Empty SMILES string",
                            severity="error",
                        )
                    )
                    continue
                mol = Chem.MolFromSmiles(stripped)
                if mol is None:
                    issues.append(
                        ValidationIssue(
                            line=idx,
                            id=None,
                            reason=f"Invalid SMILES: {stripped[:50]!r}",
                            severity="error",
                        )
                    )
                else:
                    _validate_mol(
                        mol,
                        line=idx,
                        mol_id=None,
                        issues=issues,
                        require_3d=require_3d,
                        supported_elements=supported_elements,
                        supports_charge=supports_charge,
                        supports_open_shell=supports_open_shell,
                    )
            else:
                raise InputValidationError(
                    f"Unsupported element type {type(item).__name__} at index {idx - 1}; "
                    "expected RDKit Mol or SMILES str."
                )

        return ValidationResult(
            source=source_label,
            valid=not _has_errors(issues),
            n_records=n_records,
            issues=tuple(issues),
        )

    raise InputValidationError(
        f"Unsupported input type {type(inputs).__name__}; expected Path, SMILES str, "
        "Chem.Mol, Sequence[Chem.Mol], Sequence[str], or Mapping[str, str]."
    )


__all__ = [
    "ValidationInput",
    "validate_input",
    "validate_sdf_file",
    "validate_smiles_file",
]
