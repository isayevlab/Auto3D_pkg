"""Typed RDKit molecule property helpers and energy-basis specifications."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from rdkit import Chem

from Auto3D.foundation.constants import (
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_PER_MOL,
    HARTREE_TO_KJ_PER_MOL,
)
from Auto3D.foundation.properties import EnergyBasis, EnergyUnit, PropertyKey

_HARTREE_UNIT_SCALE: Final[dict[str, float]] = {
    "hartree": 1.0,
    "ev": HARTREE_TO_EV,
    "kcal/mol": HARTREE_TO_KCAL_PER_MOL,
    "kj/mol": HARTREE_TO_KJ_PER_MOL,
}


@dataclass(frozen=True, slots=True)
class EnergyBasisSpec:
    """Canonical SDF property keys associated with an :class:`EnergyBasis`."""

    basis: EnergyBasis
    prop: PropertyKey
    rel_prop: PropertyKey


ENERGY_BASIS_SPECS: Final[dict[EnergyBasis, EnergyBasisSpec]] = {
    EnergyBasis.ELECTRONIC: EnergyBasisSpec(
        basis=EnergyBasis.ELECTRONIC,
        prop=PropertyKey.E_HARTREE,
        rel_prop=PropertyKey.E_REL_KCAL_MOL,
    ),
    EnergyBasis.GIBBS: EnergyBasisSpec(
        basis=EnergyBasis.GIBBS,
        prop=PropertyKey.G_HARTREE,
        rel_prop=PropertyKey.G_REL_KCAL_MOL,
    ),
}


def resolve_energy_basis(basis: EnergyBasis | str) -> EnergyBasis:
    """Normalize an :class:`EnergyBasis` or string label (``'electronic'`` / ``'gibbs'``)."""
    if isinstance(basis, EnergyBasis):
        return basis
    if isinstance(basis, str):
        try:
            return EnergyBasis(basis.strip().lower())
        except ValueError:
            pass
    valid = ", ".join(b.value for b in EnergyBasis)
    raise ValueError(f"Unsupported energy basis {basis!r}; expected one of: {valid}.")


def get_energy_basis_spec(basis: EnergyBasis) -> EnergyBasisSpec:
    """Return the :class:`EnergyBasisSpec` for ``basis``."""
    return ENERGY_BASIS_SPECS[basis]


def convert_energy(value_ha: float, unit: EnergyUnit = "hartree") -> float:
    """Convert an energy value from Hartree to ``unit`` using CODATA 2018 factors."""
    if not isinstance(unit, str):
        raise ValueError(
            f"Unsupported energy unit {unit!r}; "
            "expected one of 'hartree', 'ev', 'kcal/mol', 'kj/mol'."
        )
    scale = _HARTREE_UNIT_SCALE.get(unit.strip().lower())
    if scale is None:
        raise ValueError(
            f"Unsupported energy unit {unit!r}; "
            "expected one of 'hartree', 'ev', 'kcal/mol', 'kj/mol'."
        )
    return float(value_ha) * scale


# ---------------------------------------------------------------------------
# Generic typed property readers & writers
# ---------------------------------------------------------------------------


def read_float_prop(mol: Chem.Mol, key: PropertyKey) -> float | None:
    """Return a finite float property for ``key``, or ``None`` if absent/invalid/non-finite."""
    if not mol.HasProp(key):
        return None
    try:
        value = float(mol.GetProp(key))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def read_int_prop(mol: Chem.Mol, key: PropertyKey) -> int | None:
    """Return an integer property for ``key``, or ``None`` if absent or unparseable."""
    if not mol.HasProp(key):
        return None
    try:
        return int(str(mol.GetProp(key)).strip())
    except (TypeError, ValueError):
        return None


def read_bool_prop(mol: Chem.Mol, key: PropertyKey) -> bool | None:
    """Return a boolean property for ``key``, or ``None`` if absent or unrecognized."""
    if not mol.HasProp(key):
        return None
    raw = str(mol.GetProp(key)).strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return None


def read_str_prop(mol: Chem.Mol, key: PropertyKey) -> str | None:
    """Return a stripped string property for ``key``, or ``None`` if absent."""
    if not mol.HasProp(key):
        return None
    return str(mol.GetProp(key)).strip()


def set_prop(mol: Chem.Mol, key: PropertyKey, value: object) -> None:
    """Set canonical property ``key`` on ``mol`` as a string."""
    mol.SetProp(key, str(value))


def clear_prop(mol: Chem.Mol, key: PropertyKey) -> None:
    """Clear canonical property ``key`` from ``mol`` if present."""
    if mol.HasProp(key):
        mol.ClearProp(key)


# ---------------------------------------------------------------------------
# Energy & thermochemistry value helpers
# ---------------------------------------------------------------------------


def read_energy_hartree(mol: Chem.Mol, basis: EnergyBasis = EnergyBasis.ELECTRONIC) -> float:
    """Read a finite energy in Hartree for ``basis``.

    Raises:
        KeyError: The molecule does not carry the basis's canonical property.
        ValueError: The property value is not a finite number.
    """
    prop = ENERGY_BASIS_SPECS[basis].prop
    if not mol.HasProp(prop):
        raise KeyError(prop.value)
    value = float(mol.GetProp(prop))
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {prop.value!r} value: {value!r}")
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


def get_energy(
    mol: Chem.Mol,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    *,
    unit: EnergyUnit = "hartree",
) -> float | None:
    """Return the finite energy for ``basis`` converted to ``unit``, or ``None`` if absent."""
    ha = try_energy_hartree(mol, basis=basis)
    if ha is None:
        return None
    converted = convert_energy(ha, unit)
    return converted if math.isfinite(converted) else None


def set_energy(
    mol: Chem.Mol,
    value_ha: float,
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
) -> None:
    """Write a Hartree energy value for ``basis`` onto ``mol``."""
    mol.SetProp(ENERGY_BASIS_SPECS[basis].prop, str(float(value_ha)))


def set_energy_from_ev(
    mol: Chem.Mol,
    energy_ev: float,
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
) -> None:
    """Convert ``energy_ev`` (eV) to Hartree and write the canonical energy property for ``basis``."""
    mol.SetProp(ENERGY_BASIS_SPECS[basis].prop, str(float(energy_ev) / HARTREE_TO_EV))


def get_relative_energy(
    mol: Chem.Mol,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
) -> float | None:
    """Return the relative energy (kcal/mol) for ``basis``, or ``None`` if absent/non-finite."""
    return read_float_prop(mol, ENERGY_BASIS_SPECS[basis].rel_prop)


def set_relative_energy(
    mol: Chem.Mol,
    value_kcal_mol: float,
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
) -> None:
    """Write the relative energy (kcal/mol) for ``basis`` onto ``mol``."""
    mol.SetProp(ENERGY_BASIS_SPECS[basis].rel_prop, str(float(value_kcal_mol)))


def get_gibbs(mol: Chem.Mol, *, unit: EnergyUnit = "hartree") -> float | None:
    """Return Gibbs free energy in ``unit``, or ``None`` if absent/non-finite."""
    return get_energy(mol, basis=EnergyBasis.GIBBS, unit=unit)


def set_gibbs(mol: Chem.Mol, value_ha: float) -> None:
    """Write Gibbs free energy in Hartree onto ``mol``."""
    set_energy(mol, value_ha, basis=EnergyBasis.GIBBS)


def get_enthalpy(mol: Chem.Mol, *, unit: EnergyUnit = "hartree") -> float | None:
    """Return enthalpy ``H(T)`` in ``unit``, or ``None`` if absent/non-finite."""
    ha = read_float_prop(mol, PropertyKey.H_HARTREE)
    if ha is None:
        return None
    converted = convert_energy(ha, unit)
    return converted if math.isfinite(converted) else None


def set_enthalpy(mol: Chem.Mol, value_ha: float) -> None:
    """Write enthalpy ``H(T)`` in Hartree onto ``mol``."""
    mol.SetProp(PropertyKey.H_HARTREE, str(float(value_ha)))


def get_entropy(mol: Chem.Mol) -> float | None:
    """Return entropy ``S(T, P)`` in Hartree/K, or ``None`` if absent/non-finite."""
    return read_float_prop(mol, PropertyKey.S_HARTREE_PER_K)


def set_entropy(mol: Chem.Mol, value_ha_per_k: float) -> None:
    """Write entropy ``S(T, P)`` in Hartree/K onto ``mol``."""
    mol.SetProp(PropertyKey.S_HARTREE_PER_K, str(float(value_ha_per_k)))


def get_zpe(mol: Chem.Mol, *, unit: EnergyUnit = "hartree") -> float | None:
    """Return zero-point vibrational energy in ``unit``, or ``None`` if absent/non-finite."""
    ha = read_float_prop(mol, PropertyKey.ZPE_HARTREE)
    if ha is None:
        return None
    converted = convert_energy(ha, unit)
    return converted if math.isfinite(converted) else None


def set_zpe(mol: Chem.Mol, value_ha: float) -> None:
    """Write zero-point vibrational energy in Hartree onto ``mol``."""
    mol.SetProp(PropertyKey.ZPE_HARTREE, str(float(value_ha)))


def get_tautomer_rel(mol: Chem.Mol) -> float | None:
    """Return relative tautomer energy in kcal/mol, or ``None`` if absent/non-finite."""
    return read_float_prop(mol, PropertyKey.TAUTOMER_REL_KCAL_MOL)


def set_tautomer_rel(mol: Chem.Mol, value_kcal_mol: float) -> None:
    """Write relative tautomer energy in kcal/mol onto ``mol``."""
    mol.SetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL, str(float(value_kcal_mol)))


# ---------------------------------------------------------------------------
# Optimization, stereochemistry, failure, and identifier helpers
# ---------------------------------------------------------------------------


def get_mol_id(mol: Chem.Mol) -> str | None:
    """Return the non-empty canonical ``id`` property, or ``None`` if absent/blank."""
    raw = read_str_prop(mol, PropertyKey.ID)
    return raw if raw else None


def set_mol_id(mol: Chem.Mol, mol_id: str) -> None:
    """Write the canonical ``id`` property onto ``mol``."""
    mol.SetProp(PropertyKey.ID, str(mol_id))


def get_fmax(mol: Chem.Mol) -> float | None:
    """Return the final maximum atomic force norm (eV/Angstrom), or ``None`` if absent."""
    return read_float_prop(mol, PropertyKey.FMAX_EV_A)


def set_fmax(mol: Chem.Mol, fmax_ev_a: float) -> None:
    """Write the maximum atomic force norm (eV/Angstrom) onto ``mol``."""
    mol.SetProp(PropertyKey.FMAX_EV_A, str(float(fmax_ev_a)))


def is_converged(mol: Chem.Mol) -> bool:
    """Return True iff ``mol`` carries ``converged`` set to a truthy value."""
    return read_bool_prop(mol, PropertyKey.CONVERGED) is True


def set_converged(mol: Chem.Mol, converged: bool) -> None:
    """Stamp canonical ``converged`` flag on ``mol``."""
    mol.SetProp(PropertyKey.CONVERGED, str(bool(converged)))


def has_convergence_flag(mol: Chem.Mol) -> bool:
    """Return True if ``mol`` carries a ``converged`` property."""
    return bool(mol.HasProp(PropertyKey.CONVERGED))


def converged_or_unfiltered(mol: Chem.Mol) -> bool:
    """Return False only when ``mol`` explicitly declares ``converged`` != truthy."""
    if not mol.HasProp(PropertyKey.CONVERGED):
        return True
    return read_bool_prop(mol, PropertyKey.CONVERGED) is True


def is_stereo_changed(mol: Chem.Mol) -> bool:
    """Return True iff ``mol`` carries ``stereo_changed`` set to a truthy value."""
    return read_bool_prop(mol, PropertyKey.STEREO_CHANGED) is True


def set_stereo_changed(mol: Chem.Mol, changed: bool) -> None:
    """Stamp canonical ``stereo_changed`` flag on ``mol``."""
    mol.SetProp(PropertyKey.STEREO_CHANGED, str(bool(changed)))


def is_oscillating(mol: Chem.Mol) -> bool:
    """Return True iff ``mol`` carries ``oscillating`` set to a truthy value."""
    return read_bool_prop(mol, PropertyKey.OSCILLATING) is True


def set_oscillating(mol: Chem.Mol, oscillating: bool) -> None:
    """Stamp canonical ``oscillating`` flag on ``mol``."""
    mol.SetProp(PropertyKey.OSCILLATING, str(bool(oscillating)))


def get_opt_failed(mol: Chem.Mol) -> str | None:
    """Return the non-empty optimization failure reason, or ``None`` if absent/blank."""
    raw = read_str_prop(mol, PropertyKey.OPT_FAILED)
    return raw if raw else None


def set_opt_failed(mol: Chem.Mol, reason: str) -> None:
    """Stamp canonical ``opt_failed`` reason on ``mol``."""
    mol.SetProp(PropertyKey.OPT_FAILED, str(reason))


def is_opt_failed(mol: Chem.Mol) -> bool:
    """Return True if ``mol`` carries a non-empty ``opt_failed`` reason."""
    return get_opt_failed(mol) is not None


def opt_succeeded_or_unfiltered(mol: Chem.Mol) -> bool:
    """Return False only when ``mol`` carries a non-empty ``opt_failed`` reason."""
    return not is_opt_failed(mol)


def get_thermo_failed(mol: Chem.Mol) -> str | None:
    """Return the non-empty thermochemistry failure reason, or ``None`` if absent/blank."""
    raw = read_str_prop(mol, PropertyKey.THERMO_FAILED)
    return raw if raw else None


def set_thermo_failed(mol: Chem.Mol, reason: str) -> None:
    """Stamp canonical ``thermo_failed`` reason on ``mol``."""
    mol.SetProp(PropertyKey.THERMO_FAILED, str(reason))


def is_thermo_failed(mol: Chem.Mol) -> bool:
    """Return True if ``mol`` carries a non-empty ``thermo_failed`` reason."""
    return get_thermo_failed(mol) is not None


def thermo_succeeded_or_unfiltered(mol: Chem.Mol) -> bool:
    """Return False only when ``mol`` carries a non-empty ``thermo_failed`` reason."""
    return not is_thermo_failed(mol)


# ---------------------------------------------------------------------------
# Electronic state & thermochemistry metadata helpers
# ---------------------------------------------------------------------------


def get_multiplicity_prop(mol: Chem.Mol) -> int | None:
    """Return the explicit integer ``multiplicity`` property, or ``None`` if absent/unparseable."""
    return read_int_prop(mol, PropertyKey.MULTIPLICITY)


def set_multiplicity_prop(mol: Chem.Mol, multiplicity: int) -> None:
    """Write the integer spin multiplicity ``2S + 1`` onto ``mol``."""
    mol.SetProp(PropertyKey.MULTIPLICITY, str(int(multiplicity)))


def get_symmetry_number(mol: Chem.Mol) -> int | None:
    """Return the rotational symmetry number ``sigma``, or ``None`` if absent/unparseable."""
    return read_int_prop(mol, PropertyKey.SYMMETRY_NUMBER)


def set_symmetry_number(mol: Chem.Mol, symmetry_number: int) -> None:
    """Write the rotational symmetry number onto ``mol``."""
    mol.SetProp(PropertyKey.SYMMETRY_NUMBER, str(int(symmetry_number)))


def get_temperature_k(mol: Chem.Mol) -> float | None:
    """Return the thermochemistry temperature in Kelvin, or ``None`` if absent/non-finite."""
    return read_float_prop(mol, PropertyKey.TEMPERATURE_K)


def set_temperature_k(mol: Chem.Mol, temperature_k: float) -> None:
    """Write the thermochemistry temperature in Kelvin onto ``mol``."""
    mol.SetProp(PropertyKey.TEMPERATURE_K, str(float(temperature_k)))


def get_pressure_pa(mol: Chem.Mol) -> float | None:
    """Return the thermochemistry pressure in Pascal, or ``None`` if absent/non-finite."""
    return read_float_prop(mol, PropertyKey.PRESSURE_PA)


def set_pressure_pa(mol: Chem.Mol, pressure_pa: float) -> None:
    """Write the thermochemistry pressure in Pascal onto ``mol``."""
    mol.SetProp(PropertyKey.PRESSURE_PA, str(float(pressure_pa)))


def get_thermo_model(mol: Chem.Mol) -> str | None:
    """Return the non-empty thermochemistry model label, or ``None``."""
    raw = read_str_prop(mol, PropertyKey.THERMO_MODEL)
    return raw if raw else None


def set_thermo_model(mol: Chem.Mol, model: str) -> None:
    """Write the thermochemistry model label onto ``mol``."""
    mol.SetProp(PropertyKey.THERMO_MODEL, str(model))


def get_thermo_convention(mol: Chem.Mol) -> str | None:
    """Return the non-empty thermochemistry convention label, or ``None``."""
    raw = read_str_prop(mol, PropertyKey.THERMO_CONVENTION)
    return raw if raw else None


def set_thermo_convention(mol: Chem.Mol, convention: str) -> None:
    """Write the thermochemistry convention label onto ``mol``."""
    mol.SetProp(PropertyKey.THERMO_CONVENTION, str(convention))


def get_thermo_standard_state(mol: Chem.Mol) -> str | None:
    """Return the non-empty thermochemistry standard-state label, or ``None``."""
    raw = read_str_prop(mol, PropertyKey.THERMO_STANDARD_STATE)
    return raw if raw else None


def set_thermo_standard_state(mol: Chem.Mol, standard_state: str) -> None:
    """Write the thermochemistry standard-state label onto ``mol``."""
    mol.SetProp(PropertyKey.THERMO_STANDARD_STATE, str(standard_state))


def get_thermo_linearity(mol: Chem.Mol) -> str | None:
    """Return the molecular rotor linearity classification, or ``None``."""
    raw = read_str_prop(mol, PropertyKey.THERMO_LINEARITY)
    return raw if raw else None


def set_thermo_linearity(mol: Chem.Mol, linearity: str) -> None:
    """Write the molecular rotor linearity classification onto ``mol``."""
    mol.SetProp(PropertyKey.THERMO_LINEARITY, str(linearity))


def get_thermo_vib_modes(mol: Chem.Mol) -> int | None:
    """Return the number of projected vibrational modes, or ``None``."""
    return read_int_prop(mol, PropertyKey.THERMO_VIB_MODES)


def set_thermo_vib_modes(mol: Chem.Mol, n_modes: int) -> None:
    """Write the number of projected vibrational modes onto ``mol``."""
    mol.SetProp(PropertyKey.THERMO_VIB_MODES, str(int(n_modes)))


def get_n_imaginary_modes(mol: Chem.Mol) -> int | None:
    """Return the number of imaginary vibrational modes, or ``None``."""
    return read_int_prop(mol, PropertyKey.N_IMAGINARY_MODES)


def set_n_imaginary_modes(mol: Chem.Mol, count: int) -> None:
    """Write the number of imaginary vibrational modes onto ``mol``."""
    mol.SetProp(PropertyKey.N_IMAGINARY_MODES, str(int(count)))


def get_n_inverted_imaginary_modes(mol: Chem.Mol) -> int | None:
    """Return the number of small imaginary modes inverted to real frequencies, or ``None``."""
    return read_int_prop(mol, PropertyKey.N_INVERTED_IMAGINARY_MODES)


def set_n_inverted_imaginary_modes(mol: Chem.Mol, count: int) -> None:
    """Write the number of inverted small imaginary modes onto ``mol``."""
    mol.SetProp(PropertyKey.N_INVERTED_IMAGINARY_MODES, str(int(count)))


def get_max_imaginary_cm(mol: Chem.Mol) -> float | None:
    """Return the largest imaginary frequency magnitude (cm^-1), or ``None``."""
    return read_float_prop(mol, PropertyKey.MAX_IMAGINARY_CM)


def set_max_imaginary_cm(mol: Chem.Mol, value_cm: float) -> None:
    """Write the largest imaginary frequency magnitude (cm^-1) onto ``mol``."""
    mol.SetProp(PropertyKey.MAX_IMAGINARY_CM, str(float(value_cm)))


def get_n_raised_modes(mol: Chem.Mol) -> int | None:
    """Return the number of low-frequency modes raised to the cutoff, or ``None``."""
    return read_int_prop(mol, PropertyKey.N_RAISED_MODES)


def set_n_raised_modes(mol: Chem.Mol, count: int) -> None:
    """Write the number of raised low-frequency modes onto ``mol``."""
    mol.SetProp(PropertyKey.N_RAISED_MODES, str(int(count)))


def is_transition_state(mol: Chem.Mol) -> bool:
    """Return True iff ``mol`` carries ``is_transition_state`` set to a truthy value."""
    return read_bool_prop(mol, PropertyKey.IS_TRANSITION_STATE) is True


def set_is_transition_state(mol: Chem.Mol, is_ts: bool) -> None:
    """Stamp canonical ``is_transition_state`` flag on ``mol``."""
    mol.SetProp(PropertyKey.IS_TRANSITION_STATE, str(bool(is_ts)))


__all__ = [
    "ENERGY_BASIS_SPECS",
    "EnergyBasis",
    "EnergyBasisSpec",
    "EnergyUnit",
    "PropertyKey",
    "clear_prop",
    "converged_or_unfiltered",
    "convert_energy",
    "get_energy",
    "get_energy_basis_spec",
    "get_enthalpy",
    "get_entropy",
    "get_fmax",
    "get_gibbs",
    "get_max_imaginary_cm",
    "get_mol_id",
    "get_multiplicity_prop",
    "get_n_imaginary_modes",
    "get_n_inverted_imaginary_modes",
    "get_n_raised_modes",
    "get_opt_failed",
    "get_pressure_pa",
    "get_relative_energy",
    "get_symmetry_number",
    "get_tautomer_rel",
    "get_temperature_k",
    "get_thermo_convention",
    "get_thermo_failed",
    "get_thermo_linearity",
    "get_thermo_model",
    "get_thermo_standard_state",
    "get_thermo_vib_modes",
    "get_zpe",
    "has_convergence_flag",
    "is_converged",
    "is_opt_failed",
    "is_oscillating",
    "is_stereo_changed",
    "is_thermo_failed",
    "is_transition_state",
    "opt_succeeded_or_unfiltered",
    "read_bool_prop",
    "read_energy_hartree",
    "read_float_prop",
    "read_int_prop",
    "read_str_prop",
    "resolve_energy_basis",
    "set_converged",
    "set_energy",
    "set_energy_from_ev",
    "set_enthalpy",
    "set_entropy",
    "set_fmax",
    "set_gibbs",
    "set_is_transition_state",
    "set_max_imaginary_cm",
    "set_mol_id",
    "set_multiplicity_prop",
    "set_n_imaginary_modes",
    "set_n_inverted_imaginary_modes",
    "set_n_raised_modes",
    "set_opt_failed",
    "set_oscillating",
    "set_pressure_pa",
    "set_prop",
    "set_relative_energy",
    "set_stereo_changed",
    "set_symmetry_number",
    "set_tautomer_rel",
    "set_temperature_k",
    "set_thermo_convention",
    "set_thermo_failed",
    "set_thermo_linearity",
    "set_thermo_model",
    "set_thermo_standard_state",
    "set_thermo_vib_modes",
    "set_zpe",
    "thermo_succeeded_or_unfiltered",
    "try_energy_ev",
    "try_energy_hartree",
]
