"""Molecular geometry, atomic masses, inertia moments, and symmetry numbers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdmolops

from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.properties import PropertyKey
from Auto3D.io.records import record_name

logger = get_logger(__name__)

__all__ = [
    "CALLER_SUPPLIED_MASSES",
    "GeometryClass",
    "ISOTOPE_LABELED_MASSES",
    "LINEARITY_MAX_PERP_ANGSTROM",
    "LINEARITY_MOMENT_RATIO",
    "MAX_SYMMETRY_NUMBER",
    "MOST_ABUNDANT_MASSES",
    "MassConvention",
    "MolecularGeometry",
    "STANDARD_ATOMIC_WEIGHTS",
    "SymmetryWarningState",
    "classify_geometry",
    "classify_mass_convention",
    "geometry_from_mol",
    "inertia_tensor_and_moments",
    "masses_from_mol",
    "symmetry_number_from_mol",
]

GeometryClass: TypeAlias = Literal["monatomic", "linear", "nonlinear"]
MassConvention: TypeAlias = Literal[
    "most-abundant-isotope masses",
    "isotope-labeled masses",
    "standard atomic weights",
    "caller-supplied masses",
]

MOST_ABUNDANT_MASSES: Final[MassConvention] = "most-abundant-isotope masses"
ISOTOPE_LABELED_MASSES: Final[MassConvention] = "isotope-labeled masses"
STANDARD_ATOMIC_WEIGHTS: Final[MassConvention] = "standard atomic weights"
CALLER_SUPPLIED_MASSES: Final[MassConvention] = "caller-supplied masses"

# Linearity thresholds: dimensionless moment ratio + perpendicular deviation (Angstrom).
LINEARITY_MOMENT_RATIO: Final[float] = 1e-2
LINEARITY_MAX_PERP_ANGSTROM: Final[float] = 0.25

# Highest external rotational symmetry number of any real point group (I, Ih).
MAX_SYMMETRY_NUMBER: Final[int] = 60
_MASS_MATCH_ATOL: Final[float] = 1e-5


@dataclass(frozen=True, slots=True)
class MolecularGeometry:
    """Immutable nuclear geometry, masses, spin, and symmetry inputs for thermochemistry."""

    coords_angstrom: NDArray[np.float64]
    atomic_numbers: tuple[int, ...]
    masses_amu: NDArray[np.float64]
    charge: int
    multiplicity: int
    symmetry_number: int
    mass_convention: MassConvention

    def __post_init__(self) -> None:
        n_atoms = len(self.atomic_numbers)
        if n_atoms < 1:
            raise ValueError("MolecularGeometry requires at least one atom.")
        if self.coords_angstrom.ndim != 2 or self.coords_angstrom.shape != (n_atoms, 3):
            raise ValueError(
                f"coords_angstrom must have shape ({n_atoms}, 3), got {self.coords_angstrom.shape}."
            )
        if not np.all(np.isfinite(self.coords_angstrom)):
            raise ValueError("coords_angstrom must contain only finite values.")
        if self.masses_amu.ndim != 1 or self.masses_amu.shape != (n_atoms,):
            raise ValueError(
                f"masses_amu must have shape ({n_atoms},), got {self.masses_amu.shape}."
            )
        if not (np.all(np.isfinite(self.masses_amu)) and bool(np.all(self.masses_amu > 0.0))):
            raise ValueError("masses_amu must contain strictly positive finite values.")
        if isinstance(self.multiplicity, bool) or self.multiplicity < 1:
            raise ValueError(f"multiplicity must be an integer >= 1, got {self.multiplicity!r}.")
        if isinstance(self.symmetry_number, bool) or not (
            1 <= self.symmetry_number <= MAX_SYMMETRY_NUMBER
        ):
            raise ValueError(
                f"symmetry_number must be in 1..{MAX_SYMMETRY_NUMBER}, "
                f"got {self.symmetry_number!r}."
            )

    @property
    def n_atoms(self) -> int:
        """Number of atoms in the molecule."""
        return len(self.atomic_numbers)

    @property
    def total_mass_amu(self) -> float:
        """Total molecular mass in unified atomic mass units (amu)."""
        return float(np.sum(self.masses_amu))


@dataclass(slots=True)
class SymmetryWarningState:
    """Run-scoped tracker ensuring the default ``sigma=1`` warning fires at most once."""

    warned: bool = False


def masses_from_mol(mol: Chem.Mol) -> tuple[NDArray[np.float64], MassConvention]:
    """Return atomic masses (amu) and convention using most-abundant isotopes.

    Explicit isotope labels (``atom.GetIsotope() != 0``) use ``atom.GetMass()``
    and report ``"isotope-labeled masses"``; unlabeled atoms use
    ``GetMostCommonIsotopeMass`` (matching Gaussian and ORCA ``!Mass2016``).
    """
    periodic_table = Chem.GetPeriodicTable()
    masses: list[float] = []
    has_isotope_label = False
    for atom in mol.GetAtoms():
        if atom.GetIsotope() != 0:
            has_isotope_label = True
            masses.append(float(atom.GetMass()))
        else:
            masses.append(float(periodic_table.GetMostCommonIsotopeMass(atom.GetAtomicNum())))
    convention: MassConvention = (
        ISOTOPE_LABELED_MASSES if has_isotope_label else MOST_ABUNDANT_MASSES
    )
    return np.asarray(masses, dtype=np.float64), convention


def classify_mass_convention(
    mol: Chem.Mol,
    masses_amu: NDArray[np.float64],
) -> MassConvention:
    """Identify which mass convention ``masses_amu`` follows for ``mol``."""
    used = np.asarray(masses_amu, dtype=np.float64)
    atoms = list(mol.GetAtoms())
    if used.shape != (len(atoms),):
        return CALLER_SUPPLIED_MASSES
    periodic_table = Chem.GetPeriodicTable()
    most_abundant = np.asarray(
        [periodic_table.GetMostCommonIsotopeMass(atom.GetAtomicNum()) for atom in atoms],
        dtype=np.float64,
    )
    isotope_mask = np.asarray([atom.GetIsotope() != 0 for atom in atoms], dtype=bool)
    if bool(isotope_mask.any()):
        label_masses = np.asarray([atom.GetMass() for atom in atoms], dtype=np.float64)
        labeled = np.where(isotope_mask, label_masses, most_abundant)
        if np.allclose(used, labeled, rtol=0.0, atol=_MASS_MATCH_ATOL):
            return ISOTOPE_LABELED_MASSES
    if np.allclose(used, most_abundant, rtol=0.0, atol=_MASS_MATCH_ATOL):
        return MOST_ABUNDANT_MASSES
    standard_rdkit = np.asarray(
        [periodic_table.GetAtomicWeight(atom.GetAtomicNum()) for atom in atoms],
        dtype=np.float64,
    )
    if np.allclose(used, standard_rdkit, rtol=0.0, atol=_MASS_MATCH_ATOL):
        return STANDARD_ATOMIC_WEIGHTS
    return CALLER_SUPPLIED_MASSES


def symmetry_number_from_mol(
    mol: Chem.Mol,
    warning_state: SymmetryWarningState | None = None,
) -> int:
    """Read external rotational symmetry number ``sigma`` (1..60) from ``mol``.

    Defaults to ``1`` when absent (logging at most once per ``warning_state``)
    or when invalid/unparseable (logging per offending record).
    """
    mol_name = record_name(mol, fallback="molecule")
    prop = PropertyKey.SYMMETRY_NUMBER
    if mol.HasProp(prop):
        raw = mol.GetProp(prop)
        try:
            value = int(str(raw).strip())
        except (ValueError, TypeError):
            logger.warning(
                "Molecule %s has unparseable %r (%r); falling back to sigma=1.",
                mol_name,
                prop.value,
                raw,
            )
            return 1
        if value < 1 or value > MAX_SYMMETRY_NUMBER:
            logger.warning(
                "Molecule %s has invalid %r (%d); expected 1..%d. Falling back to sigma=1.",
                mol_name,
                prop.value,
                value,
                MAX_SYMMETRY_NUMBER,
            )
            return 1
        return value

    if mol.GetNumAtoms() == 1 and mol.GetAtomWithIdx(0).GetTotalNumHs() == 0:
        return 1

    if warning_state is None or not warning_state.warned:
        logger.warning(
            "No %r property on %s; using sigma=1 (Gibbs energy is biased low "
            "by RT*ln(sigma) when comparing species with different rotational symmetries).",
            prop.value,
            mol_name,
        )
        if warning_state is not None:
            warning_state.warned = True
    return 1


def _validate_coords_and_masses(
    coords: NDArray[np.float64],
    masses: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    pos = np.asarray(coords, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 1:
        raise ValueError(f"coords must have shape (N, 3) with N >= 1, got {pos.shape}.")
    if not np.all(np.isfinite(pos)):
        raise ValueError("coords must contain only finite values.")
    if m.ndim != 1 or m.shape != (pos.shape[0],):
        raise ValueError(f"masses must have shape ({pos.shape[0]},), got {m.shape}.")
    if not (np.all(np.isfinite(m)) and bool(np.all(m > 0.0))):
        raise ValueError("masses must contain strictly positive finite values.")
    return pos, m


def inertia_tensor_and_moments(
    coords: NDArray[np.float64],
    masses: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute COM-shifted principal moments of inertia and principal axes.

    Returns:
        Tuple ``(moments, axes)`` where ``moments`` has shape ``(3,)`` in
        ``amu * A^2`` sorted ascending (``I_0 <= I_1 <= I_2``) and ``axes`` has
        shape ``(3, 3)`` with row ``i`` (``axes[i]``) the unit eigenvector for
        ``moments[i]``.
    """
    pos, m = _validate_coords_and_masses(coords, masses)
    com = (m[:, np.newaxis] * pos).sum(axis=0) / float(m.sum())
    offsets = pos - com
    r_sq = np.sum(offsets * offsets, axis=1)
    inertia = float(np.dot(m, r_sq)) * np.eye(3, dtype=np.float64) - (offsets.T * m) @ offsets
    evals, evecs = np.linalg.eigh(inertia)
    moments = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    axes = np.asarray(evecs.T, dtype=np.float64)
    return moments, axes


def classify_geometry(
    coords: NDArray[np.float64],
    masses: NDArray[np.float64],
) -> GeometryClass:
    """Classify molecular geometry as ``'monatomic'``, ``'linear'``, or ``'nonlinear'``.

    Linearity requires both ``I_0 / I_2 < LINEARITY_MOMENT_RATIO`` and every
    atom sitting within ``LINEARITY_MAX_PERP_ANGSTROM`` of the smallest-moment
    principal axis through the center of mass.
    """
    pos, m = _validate_coords_and_masses(coords, masses)
    n_atoms = pos.shape[0]
    if n_atoms == 1:
        return "monatomic"
    if n_atoms == 2:
        return "linear"

    moments, axes = inertia_tensor_and_moments(pos, m)
    largest = float(moments[2])
    if largest <= 0.0:
        return "linear"

    ratio_ok = float(moments[0]) / largest < LINEARITY_MOMENT_RATIO
    axis = axes[0]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm > 0.0:
        axis = axis / axis_norm
    com = (m[:, np.newaxis] * pos).sum(axis=0) / float(m.sum())
    offsets = pos - com
    perpendicular = offsets - np.outer(offsets @ axis, axis)
    max_perp = float(np.max(np.linalg.norm(perpendicular, axis=1)))
    perp_ok = max_perp < LINEARITY_MAX_PERP_ANGSTROM
    return "linear" if (ratio_ok and perp_ok) else "nonlinear"


def geometry_from_mol(
    mol: Chem.Mol,
    *,
    multiplicity: int,
    warning_state: SymmetryWarningState | None = None,
    coords_angstrom: NDArray[np.float64] | None = None,
) -> MolecularGeometry:
    """Build a :class:`MolecularGeometry` from an RDKit ``Mol``."""
    if coords_angstrom is None:
        if mol.GetNumConformers() == 0:
            raise ValueError(f"Molecule {record_name(mol, fallback='molecule')} has no conformer.")
        coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    else:
        coords = np.asarray(coords_angstrom, dtype=np.float64)

    atomic_numbers = tuple(int(atom.GetAtomicNum()) for atom in mol.GetAtoms())
    masses, convention = masses_from_mol(mol)
    charge = int(rdmolops.GetFormalCharge(mol))
    sigma = symmetry_number_from_mol(mol, warning_state=warning_state)
    return MolecularGeometry(
        coords_angstrom=coords,
        atomic_numbers=atomic_numbers,
        masses_amu=masses,
        charge=charge,
        multiplicity=multiplicity,
        symmetry_number=sigma,
        mass_convention=convention,
    )
