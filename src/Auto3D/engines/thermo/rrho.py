"""Native CODATA 2018 ideal-gas RRHO and pluggable qRRHO thermochemistry."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol, runtime_checkable

from Auto3D.foundation.constants import (
    AMU_KG,
    ANGSTROM_M,
    BOLTZMANN_K,
    DEFAULT_LOW_FREQ_CUTOFF_CM,
    EV_PER_WAVENUMBER,
    EV_TO_HARTREE,
    GAS_CONSTANT_EV_PER_K,
    PLANCK_H,
    SPEED_OF_LIGHT_CM,
    STANDARD_PRESSURE_PA,
)
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError
from Auto3D.foundation.registry import Registry

if TYPE_CHECKING:
    from Auto3D.engines.thermo.properties import GeometryClass, MolecularGeometry
    from Auto3D.engines.thermo.vibrations import VibrationSpectrum

DEFAULT_GRIMME_ALPHA: Final[float] = 4.0
DEFAULT_GRIMME_B_AV_KG_M2: Final[float] = 1e-44

# Exact CODATA 2018 / 2019 SI conversion h * c / e (eV per cm^-1).
_WAVENUMBER_TO_EV: Final[float] = EV_PER_WAVENUMBER
_EXP_OVERFLOW_GUARD: Final[float] = 700.0
_SMALL_X_GUARD: Final[float] = 1e-8
_VALID_ROTORS: Final[frozenset[str]] = frozenset({"monatomic", "linear", "nonlinear"})

__all__ = [
    "DEFAULT_GRIMME_ALPHA",
    "DEFAULT_GRIMME_B_AV_KG_M2",
    "DEFAULT_LOW_FREQ_CUTOFF_CM",
    "GrimmeQRRHOModel",
    "RRHOModel",
    "THERMO_MODELS",
    "ThermoModel",
    "ThermoTerms",
    "TruhlarQRRHOModel",
    "create_thermo_model",
    "list_thermo_models",
    "register_thermo_model",
    "unregister_thermo_model",
]


@dataclass(frozen=True, slots=True)
class ThermoTerms:
    """Thermodynamic quantities for one molecular state (stored in eV / K)."""

    electronic_energy_ev: float
    zpe_ev: float
    enthalpy_ev: float
    entropy_ev_per_k: float
    gibbs_ev: float
    temperature_k: float
    pressure_pa: float
    n_raised_modes: int
    convention: str

    @property
    def electronic_hartree(self) -> float:
        """Electronic energy in Hartree."""
        return self.electronic_energy_ev * EV_TO_HARTREE

    @property
    def zpe_hartree(self) -> float:
        """Harmonic zero-point vibrational energy in Hartree."""
        return self.zpe_ev * EV_TO_HARTREE

    @property
    def enthalpy_hartree(self) -> float:
        """Ideal-gas enthalpy ``H(T)`` in Hartree."""
        return self.enthalpy_ev * EV_TO_HARTREE

    @property
    def entropy_hartree_per_k(self) -> float:
        """Ideal-gas entropy ``S(T, P)`` in Hartree/K."""
        return self.entropy_ev_per_k * EV_TO_HARTREE

    @property
    def gibbs_hartree(self) -> float:
        """Ideal-gas Gibbs free energy ``G(T, P) = H - T*S`` in Hartree."""
        return self.gibbs_ev * EV_TO_HARTREE


@runtime_checkable
class ThermoModel(Protocol):
    """Contract for ideal-gas / quasi-harmonic thermochemistry models."""

    @property
    def name(self) -> str: ...

    def evaluate(
        self,
        *,
        geometry: MolecularGeometry,
        spectrum: VibrationSpectrum,
        rotor_geometry: GeometryClass,
        electronic_energy_ev: float,
        temperature_k: float,
        pressure_pa: float = STANDARD_PRESSURE_PA,
    ) -> ThermoTerms: ...


def _validate_finite_float(value: float, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigurationError(f"{label} must be a finite real number, got {value!r}.")
    result = float(value)
    if positive and result <= 0.0:
        raise ConfigurationError(f"{label} must be > 0, got {value!r}.")
    if not positive and result < 0.0:
        raise ConfigurationError(f"{label} must be >= 0, got {value!r}.")
    return result


def _validate_eval_inputs(
    electronic_energy_ev: float,
    temperature_k: float,
    pressure_pa: float,
    rotor_geometry: GeometryClass,
) -> tuple[float, float, float]:
    if (
        isinstance(electronic_energy_ev, bool)
        or not isinstance(electronic_energy_ev, (int, float))
        or not math.isfinite(electronic_energy_ev)
    ):
        raise NumericalError(f"electronic_energy_ev must be finite, got {electronic_energy_ev!r}.")
    temp = _validate_finite_float(temperature_k, "temperature_k", positive=True)
    pres = _validate_finite_float(pressure_pa, "pressure_pa", positive=True)
    if rotor_geometry not in _VALID_ROTORS:
        raise ValueError(
            f"Unsupported rotor_geometry {rotor_geometry!r}; expected one of {sorted(_VALID_ROTORS)}."
        )
    return float(electronic_energy_ev), temp, pres


def _translational_enthalpy_and_entropy(
    total_mass_amu: float,
    temperature_k: float,
    pressure_pa: float,
) -> tuple[float, float]:
    """Return ``(H_trans, S_trans)`` in ``(eV, eV/K)`` including the ``PV = k_B T`` term."""
    h_trans = 2.5 * GAS_CONSTANT_EV_PER_K * temperature_k
    mass_kg = total_mass_amu * AMU_KG
    ln_q_trans = 1.5 * math.log(
        2.0 * math.pi * mass_kg * BOLTZMANN_K * temperature_k / (PLANCK_H * PLANCK_H)
    ) + math.log(BOLTZMANN_K * temperature_k / pressure_pa)
    s_trans = GAS_CONSTANT_EV_PER_K * (ln_q_trans + 2.5)
    return h_trans, s_trans


def _rotational_enthalpy_and_entropy(
    geometry: MolecularGeometry,
    rotor_geometry: GeometryClass,
    temperature_k: float,
) -> tuple[float, float]:
    """Return ``(H_rot, S_rot)`` in ``(eV, eV/K)`` for monatomic, linear, or nonlinear rotors."""
    if rotor_geometry == "monatomic":
        return 0.0, 0.0

    import numpy as np

    from Auto3D.engines.thermo.properties import inertia_tensor_and_moments

    moments, _ = inertia_tensor_and_moments(geometry.coords_angstrom, geometry.masses_amu)
    si_scale = AMU_KG * (ANGSTROM_M**2)
    sigma = geometry.symmetry_number

    if rotor_geometry == "linear":
        inertia_si = float(moments[2]) * si_scale
        if inertia_si <= 0.0:
            raise ValueError(
                "Linear rotor requires a strictly positive principal moment of inertia."
            )
        h_rot = GAS_CONSTANT_EV_PER_K * temperature_k
        ln_q_rot = math.log(
            8.0 * math.pi**2 * inertia_si * BOLTZMANN_K * temperature_k / (sigma * PLANCK_H**2)
        )
        s_rot = GAS_CONSTANT_EV_PER_K * (ln_q_rot + 1.0)
        return h_rot, s_rot

    inertias_si = moments * si_scale
    if not bool(np.all(inertias_si > 0.0)):
        raise ValueError(
            "Nonlinear rotor requires three strictly positive principal moments of inertia."
        )
    h_rot = 1.5 * GAS_CONSTANT_EV_PER_K * temperature_k
    ln_q_rot = (
        0.5
        * (
            math.log(math.pi)
            + math.log(float(inertias_si[0]))
            + math.log(float(inertias_si[1]))
            + math.log(float(inertias_si[2]))
        )
        - math.log(sigma)
        + 1.5 * math.log(8.0 * math.pi**2 * BOLTZMANN_K * temperature_k / (PLANCK_H**2))
    )
    s_rot = GAS_CONSTANT_EV_PER_K * (ln_q_rot + 1.5)
    return h_rot, s_rot


def _validate_wavenumbers(wavenumbers_cm: tuple[float, ...]) -> None:
    for nu in wavenumbers_cm:
        if isinstance(nu, bool) or not isinstance(nu, (int, float)) or not math.isfinite(nu):
            raise NumericalError(
                f"Vibrational wavenumbers must be finite real numbers, got {nu!r}."
            )


def _harmonic_zpe_and_thermal_enthalpy(
    wavenumbers_cm: tuple[float, ...],
    temperature_k: float,
) -> tuple[float, float]:
    """Return unfloored harmonic ``(ZPE, dH_vib)`` in eV for positive real modes."""
    k_t = GAS_CONSTANT_EV_PER_K * temperature_k
    zpe_ev = 0.0
    d_h_vib_ev = 0.0
    for nu in wavenumbers_cm:
        if nu <= 0.0:
            continue
        energy_ev = nu * _WAVENUMBER_TO_EV
        zpe_ev += 0.5 * energy_ev
        x = energy_ev / k_t
        if x > _EXP_OVERFLOW_GUARD:
            continue
        if x < _SMALL_X_GUARD or math.expm1(x) == 0.0:
            d_h_vib_ev += k_t * (1.0 - 0.5 * x)
        else:
            d_h_vib_ev += energy_ev / math.expm1(x)
    return zpe_ev, d_h_vib_ev


def _harmonic_mode_entropy(nu_cm: float, temperature_k: float) -> float:
    """Return harmonic vibrational entropy ``S_V(nu, T)`` in eV/K."""
    if nu_cm <= 0.0:
        return 0.0
    k_t = GAS_CONSTANT_EV_PER_K * temperature_k
    x = (nu_cm * _WAVENUMBER_TO_EV) / k_t
    if x > _EXP_OVERFLOW_GUARD:
        return 0.0
    if x < _SMALL_X_GUARD or math.expm1(x) == 0.0:
        log_x = math.log(nu_cm) + math.log(_WAVENUMBER_TO_EV / k_t)
        return GAS_CONSTANT_EV_PER_K * max(0.0, 1.0 - log_x)
    return GAS_CONSTANT_EV_PER_K * (x / math.expm1(x) - math.log(-math.expm1(-x)))


def _grimme_mode_entropy(
    nu_cm: float,
    temperature_k: float,
    *,
    cutoff_cm: float,
    alpha: float,
    b_av_kg_m2: float,
) -> float:
    """Return Grimme (2012) damped free-rotor interpolated entropy ``S_vib(nu, T)`` in eV/K."""
    if cutoff_cm == 0.0:
        return _harmonic_mode_entropy(nu_cm, temperature_k)

    if nu_cm <= 0.0:
        weight = 0.0
        one_minus_weight = 1.0
        mu_prime = b_av_kg_m2
    else:
        log_ratio_pow = alpha * (math.log(cutoff_cm) - math.log(nu_cm))
        if log_ratio_pow > _EXP_OVERFLOW_GUARD:
            weight = 0.0
            one_minus_weight = 1.0
        elif log_ratio_pow < -_EXP_OVERFLOW_GUARD:
            weight = 1.0
            one_minus_weight = 0.0
        else:
            ratio_pow = math.exp(log_ratio_pow)
            weight = 1.0 / (1.0 + ratio_pow)
            one_minus_weight = ratio_pow / (1.0 + ratio_pow)
        # mu = h / (8 pi^2 c nu) -> mu * b_av / (mu + b_av) = b_av / (1 + b_av / mu)
        mu_inv = 8.0 * math.pi**2 * SPEED_OF_LIGHT_CM * nu_cm / PLANCK_H
        mu_prime = b_av_kg_m2 / (1.0 + b_av_kg_m2 * mu_inv)

    s_harm = _harmonic_mode_entropy(nu_cm, temperature_k) if weight > 0.0 else 0.0
    if one_minus_weight > 0.0:
        q_free_sq = (
            8.0 * math.pi**3 * mu_prime * BOLTZMANN_K * temperature_k / (PLANCK_H * PLANCK_H)
        )
        s_free = GAS_CONSTANT_EV_PER_K * (0.5 + 0.5 * math.log(q_free_sq))
    else:
        s_free = 0.0
    return weight * s_harm + one_minus_weight * s_free


def _assemble_terms(
    *,
    geometry: MolecularGeometry,
    spectrum: VibrationSpectrum,
    rotor_geometry: GeometryClass,
    electronic_energy_ev: float,
    temperature_k: float,
    pressure_pa: float,
    s_vib_ev_per_k: float,
    n_raised_modes: int,
    convention: str,
) -> ThermoTerms:
    e_ev, temp, pres = _validate_eval_inputs(
        electronic_energy_ev, temperature_k, pressure_pa, rotor_geometry
    )
    _validate_wavenumbers(spectrum.real_wavenumbers_cm)
    h_trans, s_trans = _translational_enthalpy_and_entropy(geometry.total_mass_amu, temp, pres)
    h_rot, s_rot = _rotational_enthalpy_and_entropy(geometry, rotor_geometry, temp)
    s_elec = GAS_CONSTANT_EV_PER_K * math.log(geometry.multiplicity)
    zpe_ev, d_h_vib_ev = _harmonic_zpe_and_thermal_enthalpy(spectrum.real_wavenumbers_cm, temp)

    enthalpy_ev = e_ev + zpe_ev + h_trans + h_rot + d_h_vib_ev
    entropy_ev_per_k = s_trans + s_rot + s_elec + s_vib_ev_per_k
    gibbs_ev = enthalpy_ev - temp * entropy_ev_per_k
    return ThermoTerms(
        electronic_energy_ev=e_ev,
        zpe_ev=zpe_ev,
        enthalpy_ev=enthalpy_ev,
        entropy_ev_per_k=entropy_ev_per_k,
        gibbs_ev=gibbs_ev,
        temperature_k=temp,
        pressure_pa=pres,
        n_raised_modes=n_raised_modes,
        convention=convention,
    )


@dataclass(frozen=True, slots=True)
class RRHOModel:
    """Unfloored harmonic rigid-rotor ideal-gas RRHO statistical mechanics."""

    @property
    def name(self) -> str:
        return "rrho"

    def evaluate(
        self,
        *,
        geometry: MolecularGeometry,
        spectrum: VibrationSpectrum,
        rotor_geometry: GeometryClass,
        electronic_energy_ev: float,
        temperature_k: float,
        pressure_pa: float = STANDARD_PRESSURE_PA,
    ) -> ThermoTerms:
        temp = _validate_finite_float(temperature_k, "temperature_k", positive=True)
        _validate_wavenumbers(spectrum.real_wavenumbers_cm)
        s_vib = sum(_harmonic_mode_entropy(nu, temp) for nu in spectrum.real_wavenumbers_cm)
        return _assemble_terms(
            geometry=geometry,
            spectrum=spectrum,
            rotor_geometry=rotor_geometry,
            electronic_energy_ev=electronic_energy_ev,
            temperature_k=temp,
            pressure_pa=pressure_pa,
            s_vib_ev_per_k=s_vib,
            n_raised_modes=0,
            convention="RRHO",
        )


@dataclass(frozen=True, slots=True)
class TruhlarQRRHOModel:
    """Truhlar entropy-only qRRHO: unfloored ZPE/H, S_vib evaluated at ``max(nu, cutoff_cm)``."""

    cutoff_cm: float = DEFAULT_LOW_FREQ_CUTOFF_CM

    def __post_init__(self) -> None:
        _validate_finite_float(self.cutoff_cm, "cutoff_cm", positive=False)

    @property
    def name(self) -> str:
        return "truhlar"

    def evaluate(
        self,
        *,
        geometry: MolecularGeometry,
        spectrum: VibrationSpectrum,
        rotor_geometry: GeometryClass,
        electronic_energy_ev: float,
        temperature_k: float,
        pressure_pa: float = STANDARD_PRESSURE_PA,
    ) -> ThermoTerms:
        temp = _validate_finite_float(temperature_k, "temperature_k", positive=True)
        _validate_wavenumbers(spectrum.real_wavenumbers_cm)
        cutoff = float(self.cutoff_cm)
        s_vib = 0.0
        n_raised = 0
        for nu in spectrum.real_wavenumbers_cm:
            if cutoff > 0.0 and nu < cutoff:
                s_vib += _harmonic_mode_entropy(cutoff, temp)
                n_raised += 1
            else:
                s_vib += _harmonic_mode_entropy(nu, temp)
        convention = f"qRRHO-Truhlar({cutoff:g}cm-1)" if cutoff > 0.0 else "RRHO"
        return _assemble_terms(
            geometry=geometry,
            spectrum=spectrum,
            rotor_geometry=rotor_geometry,
            electronic_energy_ev=electronic_energy_ev,
            temperature_k=temp,
            pressure_pa=pressure_pa,
            s_vib_ev_per_k=s_vib,
            n_raised_modes=n_raised,
            convention=convention,
        )


@dataclass(frozen=True, slots=True)
class GrimmeQRRHOModel:
    """Grimme (2012) damped free-rotor qRRHO entropy interpolation with unfloored ZPE/H."""

    cutoff_cm: float = DEFAULT_LOW_FREQ_CUTOFF_CM
    alpha: float = DEFAULT_GRIMME_ALPHA
    b_av_kg_m2: float = DEFAULT_GRIMME_B_AV_KG_M2

    def __post_init__(self) -> None:
        _validate_finite_float(self.cutoff_cm, "cutoff_cm", positive=False)
        _validate_finite_float(self.alpha, "alpha", positive=True)
        _validate_finite_float(self.b_av_kg_m2, "b_av_kg_m2", positive=True)

    @property
    def name(self) -> str:
        return "grimme"

    def evaluate(
        self,
        *,
        geometry: MolecularGeometry,
        spectrum: VibrationSpectrum,
        rotor_geometry: GeometryClass,
        electronic_energy_ev: float,
        temperature_k: float,
        pressure_pa: float = STANDARD_PRESSURE_PA,
    ) -> ThermoTerms:
        temp = _validate_finite_float(temperature_k, "temperature_k", positive=True)
        _validate_wavenumbers(spectrum.real_wavenumbers_cm)
        cutoff = float(self.cutoff_cm)
        s_vib = sum(
            _grimme_mode_entropy(
                nu,
                temp,
                cutoff_cm=cutoff,
                alpha=float(self.alpha),
                b_av_kg_m2=float(self.b_av_kg_m2),
            )
            for nu in spectrum.real_wavenumbers_cm
        )
        convention = f"qRRHO-Grimme({cutoff:g}cm-1)" if cutoff > 0.0 else "RRHO"
        return _assemble_terms(
            geometry=geometry,
            spectrum=spectrum,
            rotor_geometry=rotor_geometry,
            electronic_energy_ev=electronic_energy_ev,
            temperature_k=temp,
            pressure_pa=pressure_pa,
            s_vib_ev_per_k=s_vib,
            n_raised_modes=0,
            convention=convention,
        )


def _build_rrho(
    *,
    low_freq_cutoff_cm: float = DEFAULT_LOW_FREQ_CUTOFF_CM,
    **model_options: Any,
) -> ThermoModel:
    _validate_finite_float(low_freq_cutoff_cm, "low_freq_cutoff_cm", positive=False)
    if model_options:
        unknown = ", ".join(repr(k) for k in sorted(model_options))
        raise ConfigurationError(f"Thermo model 'rrho' does not accept model_options: {unknown}.")
    return RRHOModel()


def _build_truhlar(
    *,
    low_freq_cutoff_cm: float = DEFAULT_LOW_FREQ_CUTOFF_CM,
    **model_options: Any,
) -> ThermoModel:
    if model_options:
        unknown = ", ".join(repr(k) for k in sorted(model_options))
        raise ConfigurationError(
            f"Thermo model 'truhlar' does not accept model_options: {unknown}."
        )
    return TruhlarQRRHOModel(cutoff_cm=low_freq_cutoff_cm)


def _build_grimme(
    *,
    low_freq_cutoff_cm: float = DEFAULT_LOW_FREQ_CUTOFF_CM,
    alpha: float = DEFAULT_GRIMME_ALPHA,
    b_av_kg_m2: float = DEFAULT_GRIMME_B_AV_KG_M2,
    **model_options: Any,
) -> ThermoModel:
    if model_options:
        unknown = ", ".join(repr(k) for k in sorted(model_options))
        raise ConfigurationError(
            f"Thermo model 'grimme' received unknown model_options: {unknown}. "
            "Supported options: 'alpha', 'b_av_kg_m2'."
        )
    return GrimmeQRRHOModel(
        cutoff_cm=low_freq_cutoff_cm,
        alpha=_validate_finite_float(alpha, "alpha", positive=True),
        b_av_kg_m2=_validate_finite_float(b_av_kg_m2, "b_av_kg_m2", positive=True),
    )


THERMO_MODELS: Registry[Callable[..., ThermoModel], str] = Registry(
    kind="thermo model",
    case_insensitive=True,
    entry_point_group="auto3d.thermo",
)


def register_thermo_model(
    name: str,
    factory: Callable[..., ThermoModel],
    *,
    aliases: tuple[str, ...] = (),
    meta: str | None = None,
    replace: bool = False,
) -> None:
    """Register a thermochemistry model factory under ``name``."""
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("Thermo model name must be a non-empty string.")
    if not callable(factory):
        raise ConfigurationError(
            f"Thermo model factory for {name!r} must be callable, got {type(factory).__name__}."
        )
    THERMO_MODELS.register(
        name.strip(),
        factory,
        "" if meta is None else meta,
        aliases=tuple(aliases),
        replace=replace,
    )


def unregister_thermo_model(name: str) -> bool:
    """Unregister a thermochemistry model by canonical name or alias."""
    return THERMO_MODELS.unregister(name.strip())


def list_thermo_models() -> tuple[str, ...]:
    """Return canonical names of all registered thermochemistry models sorted alphabetically."""
    return tuple(THERMO_MODELS.names())


register_thermo_model(
    "rrho",
    _build_rrho,
    meta="Unfloored harmonic rigid-rotor ideal-gas RRHO",
)
register_thermo_model(
    "truhlar",
    _build_truhlar,
    meta="Truhlar entropy-only quasi-harmonic RRHO",
)
register_thermo_model(
    "grimme",
    _build_grimme,
    meta="Grimme (2012) damped free-rotor qRRHO",
)


def create_thermo_model(
    name: str,
    *,
    low_freq_cutoff_cm: float = DEFAULT_LOW_FREQ_CUTOFF_CM,
    **model_options: Any,
) -> ThermoModel:
    """Resolve and instantiate a registered thermochemistry model by ``name``."""
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("Thermo model name must be a non-empty string.")
    cutoff = _validate_finite_float(low_freq_cutoff_cm, "low_freq_cutoff_cm", positive=False)
    entry = THERMO_MODELS.entry(name.strip())
    factory = entry.value

    try:
        sig: inspect.Signature | None = inspect.signature(factory)
    except (TypeError, ValueError):
        sig = None

    accepts_cutoff = True
    if sig is not None:
        accepts_var_kw = any(
            param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
        )
        kw_names = {
            param_name
            for param_name, param in sig.parameters.items()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        accepts_cutoff = accepts_var_kw or "low_freq_cutoff_cm" in kw_names
        if model_options and not accepts_var_kw:
            allowed = kw_names - {"low_freq_cutoff_cm"}
            unknown = sorted(k for k in model_options if k not in allowed)
            if unknown:
                joined = ", ".join(repr(k) for k in unknown)
                raise ConfigurationError(
                    f"Thermo model {entry.name!r} received unsupported model_options: {joined}."
                )

    if accepts_cutoff:
        model = factory(low_freq_cutoff_cm=cutoff, **model_options)
    else:
        model = factory(**model_options)

    if not isinstance(model, ThermoModel):
        raise ConfigurationError(
            f"Thermo model factory for {entry.name!r} returned {type(model).__name__}, "
            "which does not satisfy the ThermoModel protocol."
        )
    return model
