"""Typed immutable result dataclasses for Auto3D workflows and validators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdkit import Chem

from Auto3D.io.sdf import open_sdf


@dataclass(frozen=True, slots=True)
class FailedRecord:
    """An input molecule or record that failed or was skipped."""

    id: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"id": self.id, "reason": self.reason}


@dataclass(frozen=True, slots=True)
class ProgressEvent:
    """Per-step optimization progress snapshot emitted to callbacks."""

    job: int
    step: int
    total: int
    converged: int
    dropped: int
    active: int


@dataclass(frozen=True, slots=True)
class ConformerResult:
    """Output of conformer generation."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...] | None
    n_molecules: int
    n_conformers: int
    failures: tuple[FailedRecord, ...]
    elapsed_seconds: float
    job_dir: Path | None = None

    def to_mols(self) -> list[Chem.Mol]:
        """Return generated RDKit molecules, loading from ``output_path`` if not in memory."""
        if self.molecules is not None:
            return list(self.molecules)
        if self.output_path is not None and self.output_path.exists():
            with open_sdf(self.output_path, remove_hs=False) as supplier:
                return [mol for mol in supplier if mol is not None]
        return []

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": self.n_molecules,
            "n_conformers": self.n_conformers,
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": self.elapsed_seconds,
            "job_dir": str(self.job_dir) if self.job_dir is not None else None,
        }


@dataclass(frozen=True, slots=True)
class EnergyResult:
    """Output of single-point energy evaluation."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    energies_hartree: tuple[float, ...]
    skipped: tuple[FailedRecord, ...]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": len(self.molecules),
            "energies_hartree": list(self.energies_hartree),
            "skipped": [s.to_dict() for s in self.skipped],
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class OptimizeResult:
    """Output of standalone geometry optimization."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    n_converged: int
    n_failed: int
    skipped: tuple[FailedRecord, ...]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": len(self.molecules),
            "n_converged": self.n_converged,
            "n_failed": self.n_failed,
            "skipped": [s.to_dict() for s in self.skipped],
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class ThermoResult:
    """Output of harmonic / quasi-harmonic thermochemistry calculation."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    n_succeeded: int
    n_failed: int
    skipped: tuple[FailedRecord, ...]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": len(self.molecules),
            "n_succeeded": self.n_succeeded,
            "n_failed": self.n_failed,
            "skipped": [s.to_dict() for s in self.skipped],
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class TautomerResult:
    """Output of tautomer enumeration and selection."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    n_molecules: int
    n_tautomers: int
    failures: tuple[FailedRecord, ...]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": self.n_molecules,
            "n_tautomers": self.n_tautomers,
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One error discovered while validating an input file."""

    location: str
    content: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "location": self.location,
            "content": self.content,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Aggregate result of validating a ``.smi`` or ``.sdf`` input file."""

    path: Path
    file_format: str
    valid: bool
    n_records: int
    issues: tuple[ValidationIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "file_format": self.file_format,
            "valid": self.valid,
            "n_records": self.n_records,
            "issues": [issue.to_dict() for issue in self.issues],
        }
