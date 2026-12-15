"""Single-source canonical SDF property keys and energy enumerations (stdlib-only)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, TypeAlias


class PropertyKey(StrEnum):
    """Canonical SDF property keys written and read across Auto3D."""

    ID = "id"
    E_HARTREE = "e_hartree"
    E_REL_KCAL_MOL = "e_rel_kcal_mol"
    G_HARTREE = "g_hartree"
    G_REL_KCAL_MOL = "g_rel_kcal_mol"
    H_HARTREE = "h_hartree"
    S_HARTREE_PER_K = "s_hartree_per_k"
    ZPE_HARTREE = "zpe_hartree"
    TAUTOMER_REL_KCAL_MOL = "tautomer_rel_kcal_mol"
    FMAX_EV_A = "fmax_ev_a"
    CONVERGED = "converged"
    STEREO_CHANGED = "stereo_changed"
    OSCILLATING = "oscillating"
    OPT_FAILED = "opt_failed"
    MULTIPLICITY = "multiplicity"
    SYMMETRY_NUMBER = "symmetry_number"
    TEMPERATURE_K = "temperature_k"
    PRESSURE_PA = "pressure_pa"
    THERMO_MODEL = "thermo_model"
    THERMO_CONVENTION = "thermo_convention"
    THERMO_STANDARD_STATE = "thermo_standard_state"
    THERMO_LINEARITY = "thermo_linearity"
    THERMO_VIB_MODES = "thermo_vib_modes"
    N_IMAGINARY_MODES = "n_imaginary_modes"
    N_INVERTED_IMAGINARY_MODES = "n_inverted_imaginary_modes"
    MAX_IMAGINARY_CM = "max_imaginary_cm"
    N_RAISED_MODES = "n_raised_modes"
    IS_TRANSITION_STATE = "is_transition_state"
    THERMO_FAILED = "thermo_failed"


class EnergyBasis(StrEnum):
    """Energy quantity used for conformer ranking, deduplication, and relative energies."""

    ELECTRONIC = "electronic"
    GIBBS = "gibbs"


EnergyUnit: TypeAlias = Literal["hartree", "ev", "kcal/mol", "kj/mol"]

__all__ = [
    "EnergyBasis",
    "EnergyUnit",
    "PropertyKey",
]
