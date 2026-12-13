"""Single source of truth for Auto3D molecular SD properties and energy-basis specs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from rdkit import Chem

from Auto3D.foundation.constants import HARTREE_TO_EV

E_TOT_PROP: Final[str] = "E_tot"
E_HARTREE_PROP: Final[str] = "E_hartree"
E_REL_PROP: Final[str] = "E_rel(kcal/mol)"
G_HARTREE_PROP: Final[str] = "G_hartree"
G_REL_PROP: Final[str] = "G_rel(kcal/mol)"
E_TAUTOMER_REL_PROP: Final[str] = "E_tautomer_relative(kcal/mol)"
CONVERGED_PROP: Final[str] = "Converged"
STEREO_CHANGED_PROP: Final[str] = "Stereo_changed"
THERMO_FAILED_PROP: Final[str] = "Thermo_failed"
OPT_FAILED_PROP: Final[str] = "Optimization_failed"
FMAX_PROP: Final[str] = "fmax"
T_K_PROP: Final[str] = "T_K"


class EnergyBasis(StrEnum):
    """Energy quantity used for conformer ranking, deduplication, and relative energies."""

    ELECTRONIC = E_TOT_PROP
    GIBBS = G_HARTREE_PROP


@dataclass(frozen=True, slots=True)
class EnergyBasisSpec:
    """Property names associated with an :class:`EnergyBasis`."""

    basis: EnergyBasis
    prop: str
    rel_prop: str


ENERGY_BASIS_SPECS: Final[dict[EnergyBasis, EnergyBasisSpec]] = {
    EnergyBasis.ELECTRONIC: EnergyBasisSpec(
        basis=EnergyBasis.ELECTRONIC,
        prop=E_TOT_PROP,
        rel_prop=E_REL_PROP,
    ),
    EnergyBasis.GIBBS: EnergyBasisSpec(
        basis=EnergyBasis.GIBBS,
        prop=G_HARTREE_PROP,
        rel_prop=G_REL_PROP,
    ),
}


def get_energy_basis_spec(basis: EnergyBasis) -> EnergyBasisSpec:
    """Return the :class:`EnergyBasisSpec` for ``basis``."""
    return ENERGY_BASIS_SPECS[basis]


def set_e_tot_from_ev(mol: Chem.Mol, energy_ev: float) -> None:
    """Write ``E_tot`` in Hartree from a model energy in eV."""
    mol.SetProp(E_TOT_PROP, str(float(energy_ev) / HARTREE_TO_EV))


def set_e_hartree_from_ev(mol: Chem.Mol, energy_ev: float) -> None:
    """Write ``E_hartree`` in Hartree from a model energy in eV."""
    mol.SetProp(E_HARTREE_PROP, str(float(energy_ev) / HARTREE_TO_EV))


def read_energy_hartree(mol: Chem.Mol, basis: EnergyBasis = EnergyBasis.ELECTRONIC) -> float:
    """Read a finite energy in Hartree for ``basis``.

    Raises:
        KeyError: The molecule does not carry the basis's property.
        ValueError: The property value is not a finite number.
    """
    prop = ENERGY_BASIS_SPECS[basis].prop
    if not mol.HasProp(prop):
        raise KeyError(prop)
    value = float(mol.GetProp(prop))
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {prop!r} value: {value!r}")
    return value


def try_energy_hartree(mol: Chem.Mol, basis: EnergyBasis = EnergyBasis.ELECTRONIC) -> float | None:
    """Return the energy in Hartree for ``basis``, or ``None`` if absent/invalid/non-finite."""
    try:
        return read_energy_hartree(mol, basis=basis)
    except (KeyError, ValueError):
        return None


def try_energy_ev(mol: Chem.Mol, basis: EnergyBasis = EnergyBasis.ELECTRONIC) -> float | None:
    """Return the energy in eV for ``basis``, or ``None`` if absent/invalid/non-finite."""
    ha = try_energy_hartree(mol, basis=basis)
    if ha is None:
        return None
    ev = ha * HARTREE_TO_EV
    return ev if math.isfinite(ev) else None


def set_converged(mol: Chem.Mol, converged: bool) -> None:
    """Stamp ``Converged`` on ``mol``."""
    mol.SetProp(CONVERGED_PROP, str(bool(converged)))


def has_convergence_flag(mol: Chem.Mol) -> bool:
    """Return True if ``mol`` carries a ``Converged`` property."""
    return bool(mol.HasProp(CONVERGED_PROP))


def converged_or_unfiltered(mol: Chem.Mol) -> bool:
    """Return False only when ``mol`` explicitly declares ``Converged`` != ``'true'``."""
    if not mol.HasProp(CONVERGED_PROP):
        return True
    return str(mol.GetProp(CONVERGED_PROP)).strip().lower() == "true"


def thermo_succeeded_or_unfiltered(mol: Chem.Mol) -> bool:
    """Return False only when ``mol`` carries a non-empty ``Thermo_failed`` reason."""
    if not mol.HasProp(THERMO_FAILED_PROP):
        return True
    return str(mol.GetProp(THERMO_FAILED_PROP)).strip() == ""
