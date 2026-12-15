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
    EnergyBasis,
    PropertyKey,
    clear_prop,
    get_mol_id,
    is_stereo_changed,
    set_converged,
    set_energy,
    set_enthalpy,
    set_entropy,
    set_fmax,
    set_gibbs,
    set_is_transition_state,
    set_max_imaginary_cm,
    set_n_imaginary_modes,
    set_n_inverted_imaginary_modes,
    set_n_raised_modes,
    set_pressure_pa,
    set_stereo_changed,
    set_symmetry_number,
    set_temperature_k,
    set_thermo_convention,
    set_thermo_failed,
    set_thermo_linearity,
    set_thermo_model,
    set_thermo_standard_state,
    set_thermo_vib_modes,
    set_zpe,
)
from Auto3D.domain.stereo import apply_optimized_coords
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.thermo.hessian import compute_hessian
from Auto3D.engines.thermo.properties import (
    MolecularGeometry,
    SymmetryWarningState,
    geometry_from_mol,
)
from Auto3D.engines.thermo.relaxer import NativeBFGSRelaxer, NoOpRelaxer, SingleMolRelaxer
from Auto3D.engines.thermo.rrho import ThermoModel, ThermoTerms, create_thermo_model
from Auto3D.engines.thermo.vibrations import (
    Projection,
    VibrationSpectrum,
    analyze_spectrum,
    project_hessian,
)
from Auto3D.foundation.config import ThermoConfig
from Auto3D.foundation.constants import STANDARD_PRESSURE_PA, STANDARD_STATE_LABEL
from Auto3D.foundation.events import EventSink, ItemProgressEvent, StageId
from Auto3D.foundation.exceptions import Auto3DError, ConfigurationError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name, record_skip_reason

logger = get_logger(__name__)

TRANSITION_STATE_FAILURE: Final[str] = "transition_state"

_STALE_THERMO_KEYS: Final[tuple[PropertyKey, ...]] = (
    PropertyKey.G_HARTREE,
    PropertyKey.H_HARTREE,
    PropertyKey.S_HARTREE_PER_K,
    PropertyKey.ZPE_HARTREE,
    PropertyKey.IS_TRANSITION_STATE,
    PropertyKey.N_IMAGINARY_MODES,
    PropertyKey.N_INVERTED_IMAGINARY_MODES,
    PropertyKey.MAX_IMAGINARY_CM,
    PropertyKey.N_RAISED_MODES,
    PropertyKey.TEMPERATURE_K,
    PropertyKey.PRESSURE_PA,
    PropertyKey.THERMO_MODEL,
    PropertyKey.THERMO_CONVENTION,
    PropertyKey.THERMO_STANDARD_STATE,
    PropertyKey.THERMO_LINEARITY,
    PropertyKey.THERMO_VIB_MODES,
)

__all__ = [
    "MolThermoResult",
    "TRANSITION_STATE_FAILURE",
    "compute_mol_thermo",
    "compute_thermo_mols",
]


@dataclass(frozen=True, slots=True)
class MolThermoResult:
    """Thermochemistry result and diagnostics for one molecule.

    Structurally satisfies :class:`Auto3D.io.results.ThermoRecordProtocol`.
    """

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
            f"temperature_k must be finite and positive, got {value!r} K for {context}."
        )
    return float(value)


def _resolve_model(config: ThermoConfig, thermo_model: ThermoModel | None) -> ThermoModel:
    if thermo_model is not None:
        return thermo_model
    if "low_freq_cutoff_cm" in config.model_options:
        raise ConfigurationError(
            "Specify 'low_freq_cutoff_cm' on ThermoConfig directly, not in model_options."
        )
    return create_thermo_model(
        config.model,
        low_freq_cutoff_cm=config.low_freq_cutoff_cm,
        **config.model_options,
    )


def _resolve_relaxer(
    config: ThermoConfig,
    relaxer: SingleMolRelaxer | None,
) -> SingleMolRelaxer:
    if relaxer is not None:
        return relaxer
    if config.max_steps == 0:
        return NoOpRelaxer()
    return NativeBFGSRelaxer()


def _emit_item_event(on_event: EventSink | None, event: ItemProgressEvent) -> None:
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        logger.debug(
            "Event sink %r raised during thermo progress; ignoring.", on_event, exc_info=True
        )


def _standard_state_label(pressure_pa: float) -> str:
    if math.isclose(pressure_pa, STANDARD_PRESSURE_PA, rel_tol=1e-9, abs_tol=0.0):
        return STANDARD_STATE_LABEL
    return f"{pressure_pa:g} Pa"


def _clear_stale_thermo(mol: Chem.Mol) -> None:
    for key in _STALE_THERMO_KEYS:
        clear_prop(mol, key)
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
            PropertyKey.THERMO_FAILED.value,
            TRANSITION_STATE_FAILURE,
        )


def _stamp_thermo_properties(
    mol: Chem.Mol,
    *,
    geometry: MolecularGeometry,
    projection: Projection,
    spectrum: VibrationSpectrum,
    terms: ThermoTerms,
    model_name: str,
    fmax_ev_a: float,
    pressure_pa: float,
) -> None:
    standard_state = _standard_state_label(pressure_pa)
    set_energy(mol, terms.electronic_hartree, basis=EnergyBasis.ELECTRONIC)
    set_zpe(mol, terms.zpe_hartree)
    set_enthalpy(mol, terms.enthalpy_hartree)
    set_entropy(mol, terms.entropy_hartree_per_k)
    set_gibbs(mol, terms.gibbs_hartree)
    set_temperature_k(mol, terms.temperature_k)
    set_pressure_pa(mol, terms.pressure_pa)
    set_symmetry_number(mol, geometry.symmetry_number)
    set_thermo_model(mol, model_name)
    set_thermo_standard_state(mol, standard_state)
    set_thermo_convention(
        mol,
        f"{terms.convention}; {standard_state}; {geometry.mass_convention}",
    )
    set_thermo_linearity(mol, projection.linearity_verdict)
    set_thermo_vib_modes(mol, len(spectrum.real_wavenumbers_cm))
    set_n_imaginary_modes(mol, spectrum.n_imaginary)
    set_n_inverted_imaginary_modes(mol, spectrum.n_inverted)
    set_max_imaginary_cm(mol, spectrum.max_imag_cm)
    set_n_raised_modes(mol, terms.n_raised_modes)
    set_is_transition_state(mol, spectrum.is_transition_state)
    set_thermo_failed(
        mol,
        TRANSITION_STATE_FAILURE if spectrum.is_transition_state else "",
    )
    set_converged(mol, True)
    set_fmax(mol, fmax_ev_a)
    clear_prop(mol, PropertyKey.OPT_FAILED)
    clear_relative_energies((mol,))


def _run_single_mol_thermo(
    target: Chem.Mol,
    potential: Potential,
    config: ThermoConfig,
    *,
    temperature: float | None,
    model: ThermoModel,
    relaxer: SingleMolRelaxer,
    warning_state: SymmetryWarningState | None,
    on_phase: Callable[[str], None] | None,
) -> MolThermoResult:
    name = record_name(target, fallback="molecule")
    temp = _validate_temperature(config.temperature_k if temperature is None else temperature, name)

    multiplicity = resolve_multiplicity(target)
    initial_geometry = geometry_from_mol(
        target,
        multiplicity=multiplicity,
        warning_state=warning_state,
    )

    if on_phase is not None:
        on_phase("relax")
    relaxed = relaxer.relax(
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
        set_fmax(target, relaxed.fmax)
        set_thermo_failed(target, "not_converged")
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
        set_fmax(target, relaxed.fmax)
        set_stereo_changed(target, True)
        set_thermo_failed(target, "stereo_changed")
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
        set_fmax(target, relaxed.fmax)
        set_thermo_failed(target, "connectivity")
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

    if on_phase is not None:
        on_phase("hessian")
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

    if on_phase is not None:
        on_phase("rrho")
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
        model_name=model.name,
        fmax_ev_a=relaxed.fmax,
        pressure_pa=config.pressure_pa,
    )
    had_stereo_changed = is_stereo_changed(target)
    apply_optimized_coords(target, relaxed_xyz)
    if had_stereo_changed:
        set_stereo_changed(target, True)

    failed_reason = TRANSITION_STATE_FAILURE if spectrum.is_transition_state else None
    return MolThermoResult(
        mol=target,
        terms=terms,
        spectrum=spectrum,
        projection=projection,
        converged=True,
        failed_reason=failed_reason,
    )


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

    Stamps canonical :class:`PropertyKey` SD properties onto the returned molecule
    and preserves the pristine input conformer whenever relaxation fails to converge
    or post-relaxation stereochemistry/connectivity validation fails.
    """
    target = Chem.Mol(mol) if copy else mol
    model = _resolve_model(config, thermo_model)
    active_relaxer = _resolve_relaxer(config, relaxer)
    return _run_single_mol_thermo(
        target,
        potential,
        config,
        temperature=temperature,
        model=model,
        relaxer=active_relaxer,
        warning_state=warning_state,
        on_phase=None,
    )


def compute_thermo_mols(
    mols: Sequence[Chem.Mol],
    potential: Potential,
    config: ThermoConfig,
    *,
    temperature: float | Callable[[Chem.Mol], float] | None = None,
    thermo_model: ThermoModel | None = None,
    relaxer: SingleMolRelaxer | None = None,
    on_event: EventSink | None = None,
    copy: bool = True,
) -> list[MolThermoResult]:
    """Run thermochemistry across ``mols`` in input order with per-molecule error isolation.

    Uses a single run-scoped :class:`SymmetryWarningState`, emits per-molecule
    :class:`ItemProgressEvent` updates to ``on_event`` when supplied, and annotates
    relative electronic energies (``e_rel_kcal_mol``) and optional relative Gibbs
    energies (``g_rel_kcal_mol`` when ``config.relative_gibbs=True``) over successful
    minima.
    """
    static_temp: float | None = None
    if temperature is not None and not callable(temperature):
        static_temp = _validate_temperature(temperature, "batch")

    model = _resolve_model(config, thermo_model)
    active_relaxer = _resolve_relaxer(config, relaxer)

    total = len(mols)
    if total == 0:
        return []

    warning_state = SymmetryWarningState()
    logger.info(
        "Thermochemistry uses symmetry number sigma=1 unless a %r molecule property is set.",
        PropertyKey.SYMMETRY_NUMBER.value,
    )

    results: list[MolThermoResult] = []
    completed = 0
    n_succeeded = 0
    n_failed = 0
    n_skipped = 0
    n_transition_states = 0

    for idx, mol in enumerate(mols):
        work_mol = Chem.Mol(mol) if copy else mol
        name = record_name(work_mol, fallback="molecule")
        current_id = get_mol_id(work_mol) or record_name(work_mol, fallback=f"mol_{idx}")

        skip_reason = record_skip_reason(work_mol)
        if skip_reason is not None:
            logger.warning("%s: %s; skipping thermochemistry.", name, skip_reason)
            set_thermo_failed(work_mol, skip_reason)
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
            completed += 1
            n_failed += 1
            n_skipped += 1
            _emit_item_event(
                on_event,
                ItemProgressEvent(
                    stage=StageId.THERMO,
                    completed=completed,
                    total=total,
                    succeeded=n_succeeded,
                    failed=n_failed,
                    skipped=n_skipped,
                    n_transition_states=n_transition_states,
                    current_id=current_id,
                    detail="done",
                ),
            )
            continue

        def _emit_phase(
            phase: str,
            *,
            _completed: int = completed,
            _succeeded: int = n_succeeded,
            _failed: int = n_failed,
            _skipped: int = n_skipped,
            _n_ts: int = n_transition_states,
            _current_id: str = current_id,
        ) -> None:
            _emit_item_event(
                on_event,
                ItemProgressEvent(
                    stage=StageId.THERMO,
                    completed=_completed,
                    total=total,
                    succeeded=_succeeded,
                    failed=_failed,
                    skipped=_skipped,
                    n_transition_states=_n_ts,
                    current_id=_current_id,
                    detail=phase,
                ),
            )

        try:
            mol_temp: float | None = (
                _validate_temperature(temperature(work_mol), name)
                if callable(temperature)
                else static_temp
            )
            result = _run_single_mol_thermo(
                work_mol,
                potential,
                config,
                temperature=mol_temp,
                model=model,
                relaxer=active_relaxer,
                warning_state=warning_state,
                on_phase=_emit_phase if on_event is not None else None,
            )
            results.append(result)
            completed += 1
            if result.failed_reason is None:
                n_succeeded += 1
            else:
                n_failed += 1
                if (
                    result.spectrum is not None and result.spectrum.is_transition_state
                ) or result.failed_reason == TRANSITION_STATE_FAILURE:
                    n_transition_states += 1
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
            set_thermo_failed(work_mol, reason)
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
            completed += 1
            n_failed += 1
        except Exception as exc:
            reason = type(exc).__name__
            logger.error("Unexpected thermochemistry error for %s: %s: %s", name, reason, exc)
            set_thermo_failed(work_mol, reason)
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
            completed += 1
            n_failed += 1

        _emit_item_event(
            on_event,
            ItemProgressEvent(
                stage=StageId.THERMO,
                completed=completed,
                total=total,
                succeeded=n_succeeded,
                failed=n_failed,
                skipped=n_skipped,
                n_transition_states=n_transition_states,
                current_id=current_id,
                detail="done",
            ),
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
