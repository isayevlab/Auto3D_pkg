"""Single-molecule and batch thermochemistry runner (relax -> validate -> Hessian -> stat mech)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from rdkit import Chem

from Auto3D.domain.energy import annotate_relative_energies, clear_relative_energies
from Auto3D.domain.geometry import check_connectivity
from Auto3D.domain.multiplicity import resolve_multiplicity
from Auto3D.domain.properties import (
    G_HARTREE_PROP,
    STEREO_CHANGED_PROP,
    T_K_PROP,
    THERMO_FAILED_PROP,
    EnergyBasis,
    set_converged,
    set_e_hartree_from_ev,
    set_e_tot_from_ev,
)
from Auto3D.domain.stereo import apply_optimized_coords
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.thermo.hessian import compute_hessian
from Auto3D.engines.thermo.properties import (
    MolecularGeometry,
    SymmetryWarningState,
    geometry_from_mol,
)
from Auto3D.engines.thermo.relaxer import NativeBFGSRelaxer, SingleMolRelaxer
from Auto3D.engines.thermo.rrho import ThermoModel, ThermoTerms, create_thermo_model
from Auto3D.engines.thermo.vibrations import (
    Projection,
    VibrationSpectrum,
    analyze_spectrum,
    project_hessian,
)
from Auto3D.foundation.config import ThermoConfig
from Auto3D.foundation.constants import STANDARD_PRESSURE_PA, STANDARD_STATE_LABEL
from Auto3D.foundation.exceptions import Auto3DError, ConfigurationError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name, record_skip_reason

logger = get_logger(__name__)

TRANSITION_STATE_FAILURE: Final[str] = "transition_state"

__all__ = [
    "MolThermoResult",
    "TRANSITION_STATE_FAILURE",
    "compute_mol_thermo",
    "compute_thermo_mols",
]


@dataclass(frozen=True, slots=True)
class MolThermoResult:
    """Thermochemistry result and diagnostics for one molecule."""

    mol: Chem.Mol
    terms: ThermoTerms | None
    spectrum: VibrationSpectrum | None
    projection: Projection | None
    converged: bool
    failed_reason: str | None


def _validate_temperature(value: object, context: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (math.isfinite(value) and value > 0.0)
    ):
        raise ConfigurationError(
            f"temperature must be finite and positive, got {value!r} K for {context}."
        )
    return float(value)


def _standard_state_label(pressure_pa: float) -> str:
    if math.isclose(pressure_pa, STANDARD_PRESSURE_PA, rel_tol=1e-9, abs_tol=0.0):
        return STANDARD_STATE_LABEL
    return f"{pressure_pa:g} Pa"


def _clear_stale_thermo(mol: Chem.Mol) -> None:
    if mol.HasProp(G_HARTREE_PROP):
        mol.ClearProp(G_HARTREE_PROP)
    clear_relative_energies((mol,))


def _warn_spectrum(spectrum: VibrationSpectrum, name: str, imag_cutoff_cm: float) -> None:
    if spectrum.n_inverted > 0:
        logger.warning(
            "%s: %d imaginary mode(s) (largest %.1f cm-1); %d below %.1f cm-1 inverted to |nu| "
            "to preserve all %d vibrational modes.",
            name,
            spectrum.n_imaginary,
            spectrum.max_imag_cm,
            spectrum.n_inverted,
            imag_cutoff_cm,
            len(spectrum.real_wavenumbers_cm),
        )
    elif spectrum.n_imaginary > 0:
        logger.warning(
            "%s: %d imaginary mode(s) (largest %.1f cm-1) at or above %.1f cm-1 removed.",
            name,
            spectrum.n_imaginary,
            spectrum.max_imag_cm,
            imag_cutoff_cm,
        )
    if spectrum.is_transition_state:
        logger.warning(
            "%s: saddle point detected (largest imaginary mode %.1f cm-1 >= %.1f cm-1); "
            "thermochemistry reported with %s=%r.",
            name,
            spectrum.max_imag_cm,
            imag_cutoff_cm,
            THERMO_FAILED_PROP,
            TRANSITION_STATE_FAILURE,
        )


def _stamp_thermo_properties(
    mol: Chem.Mol,
    *,
    geometry: MolecularGeometry,
    projection: Projection,
    spectrum: VibrationSpectrum,
    terms: ThermoTerms,
    pressure_pa: float,
) -> None:
    standard_state = _standard_state_label(pressure_pa)
    set_e_tot_from_ev(mol, terms.electronic_energy_ev)
    set_e_hartree_from_ev(mol, terms.electronic_energy_ev)
    mol.SetProp("ZPE_hartree", str(terms.zpe_hartree))
    mol.SetProp("H_hartree", str(terms.enthalpy_hartree))
    mol.SetProp("S_hartree_per_K", str(terms.entropy_hartree_per_k))
    mol.SetProp(G_HARTREE_PROP, str(terms.gibbs_hartree))
    mol.SetProp(T_K_PROP, str(terms.temperature_k))
    mol.SetProp("Symmetry_number", str(geometry.symmetry_number))
    mol.SetProp("Thermo_standard_state", standard_state)
    mol.SetProp(
        "Thermo_convention",
        f"{terms.convention}; {standard_state}; {geometry.mass_convention}",
    )
    mol.SetProp("Thermo_linearity", projection.linearity_verdict)
    mol.SetProp("Thermo_vib_modes", str(len(spectrum.real_wavenumbers_cm)))
    mol.SetProp("N_imaginary_modes", str(spectrum.n_imaginary))
    mol.SetProp("N_inverted_imaginary_modes", str(spectrum.n_inverted))
    mol.SetProp("Max_imaginary_mode_cm-1", f"{spectrum.max_imag_cm:.1f}")
    mol.SetProp("N_raised_modes", str(terms.n_raised_modes))
    mol.SetProp("Is_transition_state", str(spectrum.is_transition_state))
    mol.SetProp(
        THERMO_FAILED_PROP,
        TRANSITION_STATE_FAILURE if spectrum.is_transition_state else "",
    )
    set_converged(mol, True)
    clear_relative_energies((mol,))


def compute_mol_thermo(
    mol: Chem.Mol,
    potential: Potential,
    config: ThermoConfig,
    *,
    temperature: float | None = None,
    thermo_model: ThermoModel | None = None,
    relaxer: SingleMolRelaxer | None = None,
    warning_state: SymmetryWarningState | None = None,
    copy: bool = True,
) -> MolThermoResult:
    """Relax one molecule to a stationary point, validate geometry, and evaluate thermochemistry.

    Stamps canonical SD properties onto the returned molecule and preserves the
    pristine input conformer whenever relaxation fails to converge or post-relaxation
    stereochemistry/connectivity validation fails.
    """
    target = Chem.Mol(mol) if copy else mol
    name = record_name(target, fallback="molecule")

    temp = _validate_temperature(config.temperature if temperature is None else temperature, name)
    model = (
        thermo_model
        if thermo_model is not None
        else create_thermo_model(
            config.thermo_model,
            low_freq_cutoff_cm=config.low_freq_cutoff_cm,
        )
    )
    active_relaxer: SingleMolRelaxer = NativeBFGSRelaxer() if relaxer is None else relaxer

    multiplicity = resolve_multiplicity(target)
    initial_geometry = geometry_from_mol(
        target,
        multiplicity=multiplicity,
        warning_state=warning_state,
    )

    relaxed = active_relaxer.relax(
        initial_geometry.coords_angstrom,
        initial_geometry.atomic_numbers,
        initial_geometry.charge,
        initial_geometry.multiplicity,
        potential,
        force_tol=config.force_tol,
        max_steps=config.max_steps,
    )
    if not relaxed.converged:
        logger.warning(
            "%s did not reach fmax=%.1e within %d steps (final fmax=%.2e); "
            "skipping thermochemistry.",
            name,
            config.force_tol,
            config.max_steps,
            relaxed.fmax,
        )
        set_converged(target, False)
        target.SetProp(THERMO_FAILED_PROP, "not_converged")
        _clear_stale_thermo(target)
        return MolThermoResult(
            mol=target,
            terms=None,
            spectrum=None,
            projection=None,
            converged=False,
            failed_reason="not_converged",
        )

    relaxed_xyz = [(float(row[0]), float(row[1]), float(row[2])) for row in relaxed.coords]
    candidate = Chem.Mol(target)
    if not apply_optimized_coords(candidate, relaxed_xyz):
        logger.warning(
            "%s: post-relaxation geometry failed stereochemistry check; skipping thermochemistry.",
            name,
        )
        set_converged(target, True)
        target.SetProp(STEREO_CHANGED_PROP, "True")
        target.SetProp(THERMO_FAILED_PROP, "stereo_changed")
        _clear_stale_thermo(target)
        return MolThermoResult(
            mol=target,
            terms=None,
            spectrum=None,
            projection=None,
            converged=True,
            failed_reason="stereo_changed",
        )
    if not check_connectivity(candidate):
        logger.warning(
            "%s: post-relaxation geometry failed connectivity check; skipping thermochemistry.",
            name,
        )
        set_converged(target, True)
        target.SetProp(THERMO_FAILED_PROP, "connectivity")
        _clear_stale_thermo(target)
        return MolThermoResult(
            mol=target,
            terms=None,
            spectrum=None,
            projection=None,
            converged=True,
            failed_reason="connectivity",
        )

    relaxed_geometry = MolecularGeometry(
        coords_angstrom=relaxed.coords,
        atomic_numbers=initial_geometry.atomic_numbers,
        masses_amu=initial_geometry.masses_amu,
        charge=initial_geometry.charge,
        multiplicity=initial_geometry.multiplicity,
        symmetry_number=initial_geometry.symmetry_number,
        mass_convention=initial_geometry.mass_convention,
    )

    if len(relaxed_geometry.atomic_numbers) == 1:
        projection = project_hessian(
            None,
            relaxed_geometry.coords_angstrom,
            relaxed_geometry.masses_amu,
            temperature_k=temp,
            name=name,
        )
    else:
        hessian = compute_hessian(
            relaxed_geometry.coords_angstrom,
            relaxed_geometry.atomic_numbers,
            relaxed_geometry.charge,
            relaxed_geometry.multiplicity,
            potential,
        )
        projection = project_hessian(
            hessian,
            relaxed_geometry.coords_angstrom,
            relaxed_geometry.masses_amu,
            temperature_k=temp,
            name=name,
        )

    spectrum = analyze_spectrum(projection, imag_cutoff_cm=config.imag_cutoff_cm)
    _warn_spectrum(spectrum, name, config.imag_cutoff_cm)

    terms = model.evaluate(
        geometry=relaxed_geometry,
        spectrum=spectrum,
        rotor_geometry=projection.rotor_geometry,
        electronic_energy_ev=relaxed.energy_ev,
        temperature_k=temp,
        pressure_pa=config.pressure_pa,
    )

    _stamp_thermo_properties(
        target,
        geometry=relaxed_geometry,
        projection=projection,
        spectrum=spectrum,
        terms=terms,
        pressure_pa=config.pressure_pa,
    )
    apply_optimized_coords(target, relaxed_xyz)

    failed_reason = TRANSITION_STATE_FAILURE if spectrum.is_transition_state else None
    return MolThermoResult(
        mol=target,
        terms=terms,
        spectrum=spectrum,
        projection=projection,
        converged=True,
        failed_reason=failed_reason,
    )


def compute_thermo_mols(
    mols: Sequence[Chem.Mol],
    potential: Potential,
    config: ThermoConfig,
    *,
    temperature: float | Callable[[Chem.Mol], float] | None = None,
    thermo_model: ThermoModel | None = None,
    relaxer: SingleMolRelaxer | None = None,
    copy: bool = True,
) -> list[MolThermoResult]:
    """Run thermochemistry across ``mols`` in input order with per-molecule error isolation.

    Uses a single run-scoped :class:`SymmetryWarningState` and annotates relative
    electronic energies (``E_rel(kcal/mol)``) and optional relative Gibbs energies
    (``G_rel(kcal/mol)`` when ``config.relative_gibbs=True``) over successful minima.
    """
    static_temp: float | None = None
    if temperature is not None and not callable(temperature):
        static_temp = _validate_temperature(temperature, "batch")

    model = (
        thermo_model
        if thermo_model is not None
        else create_thermo_model(
            config.thermo_model,
            low_freq_cutoff_cm=config.low_freq_cutoff_cm,
        )
    )
    active_relaxer: SingleMolRelaxer = NativeBFGSRelaxer() if relaxer is None else relaxer

    if not mols:
        return []

    warning_state = SymmetryWarningState()
    logger.info(
        "Thermochemistry uses symmetry number sigma=1 unless a 'symmetry_number' "
        "molecule property is set."
    )

    results: list[MolThermoResult] = []
    for mol in mols:
        work_mol = Chem.Mol(mol) if copy else mol
        name = record_name(work_mol, fallback="molecule")

        skip_reason = record_skip_reason(work_mol)
        if skip_reason is not None:
            logger.warning("%s: %s; skipping thermochemistry.", name, skip_reason)
            work_mol.SetProp(THERMO_FAILED_PROP, skip_reason)
            _clear_stale_thermo(work_mol)
            results.append(
                MolThermoResult(
                    mol=work_mol,
                    terms=None,
                    spectrum=None,
                    projection=None,
                    converged=False,
                    failed_reason=skip_reason,
                )
            )
            continue

        try:
            mol_temp: float | None = temperature(work_mol) if callable(temperature) else static_temp
            result = compute_mol_thermo(
                work_mol,
                potential,
                config,
                temperature=mol_temp,
                thermo_model=model,
                relaxer=active_relaxer,
                warning_state=warning_state,
                copy=False,
            )
            results.append(result)
        except (
            Auto3DError,
            RuntimeError,
            ValueError,
            TypeError,
            ZeroDivisionError,
            np.linalg.LinAlgError,
        ) as exc:
            reason = type(exc).__name__
            logger.warning("Thermochemistry failed for %s: %s: %s", name, reason, exc)
            work_mol.SetProp(THERMO_FAILED_PROP, reason)
            _clear_stale_thermo(work_mol)
            results.append(
                MolThermoResult(
                    mol=work_mol,
                    terms=None,
                    spectrum=None,
                    projection=None,
                    converged=False,
                    failed_reason=reason,
                )
            )
        except Exception as exc:
            reason = type(exc).__name__
            logger.error("Unexpected thermochemistry error for %s: %s: %s", name, reason, exc)
            work_mol.SetProp(THERMO_FAILED_PROP, reason)
            _clear_stale_thermo(work_mol)
            results.append(
                MolThermoResult(
                    mol=work_mol,
                    terms=None,
                    spectrum=None,
                    projection=None,
                    converged=False,
                    failed_reason=reason,
                )
            )

    succeeded = [r.mol for r in results if r.failed_reason is None]
    failed = [r.mol for r in results if r.failed_reason is not None]
    logger.info(
        "Thermochemistry complete: %d succeeded, %d failed.",
        len(succeeded),
        len(failed),
    )

    annotate_relative_energies(succeeded, basis=EnergyBasis.ELECTRONIC)
    if config.relative_gibbs:
        annotate_relative_energies(succeeded, basis=EnergyBasis.GIBBS)
    clear_relative_energies(failed)

    return results
