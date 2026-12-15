"""Eckart/Sayvetz Hessian projection and vibrational spectrum analysis (pure NumPy)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from Auto3D.engines.thermo.properties import (
    LINEARITY_MAX_PERP_ANGSTROM,
    LINEARITY_MOMENT_RATIO,
    GeometryClass,
    classify_geometry,
)
from Auto3D.foundation.constants import (
    AMU_KG,
    ANGSTROM_M,
    BOLTZMANN_K,
    DEFAULT_IMAG_CUTOFF_CM,
    ELECTRON_CHARGE_C,
    PLANCK_H,
    SPEED_OF_LIGHT_CM,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

# Vibrational classification and projection thresholds.
IMAGINARY_MODE_CUTOFF_CM: Final[float] = DEFAULT_IMAG_CUTOFF_CM
LINEAR_AXIS_ROTATION_GATE: Final[float] = 1e-8
PROJECTION_RESIDUAL_FRACTION: Final[float] = 0.05
LINEARITY_MARGINAL_RATIO: Final[float] = 0.5

# Linearity verdicts when the Hessian overrules a geometric linear classification.
BENT_RECLASSIFIED: Final[str] = "bent_reclassified_nonlinear"
BENT_QUASILINEAR: Final[str] = "bent_quasilinear_linear_rotor"

# Crossover moment h^2 / (8 pi^3 k_B) in amu * A^2 * K where pi * T = Theta_A.
# Below floor / T, classical q_A drops under 1 and the linear rotor is the quantum limit.
CLASSICAL_ROTOR_FLOOR_AMU_A2_K: Final[float] = PLANCK_H**2 / (
    8.0 * math.pi**3 * BOLTZMANN_K * AMU_KG * ANGSTROM_M**2
)

# Conversion from sqrt(eV / (amu * A^2)) to wavenumber in cm^-1 (exact CODATA 2018).
_EIGENVALUE_TO_WAVENUMBER_CM: Final[float] = math.sqrt(
    ELECTRON_CHARGE_C / (AMU_KG * ANGSTROM_M**2)
) / (2.0 * math.pi * SPEED_OF_LIGHT_CM)

_EXTERNAL_DOF: Final[dict[GeometryClass, int]] = {
    "monatomic": 3,
    "linear": 5,
    "nonlinear": 6,
}

__all__ = [
    "BENT_QUASILINEAR",
    "BENT_RECLASSIFIED",
    "CLASSICAL_ROTOR_FLOOR_AMU_A2_K",
    "DEFAULT_IMAG_CUTOFF_CM",
    "IMAGINARY_MODE_CUTOFF_CM",
    "LINEARITY_MARGINAL_RATIO",
    "LINEARITY_MAX_PERP_ANGSTROM",
    "LINEARITY_MOMENT_RATIO",
    "LINEAR_AXIS_ROTATION_GATE",
    "PROJECTION_RESIDUAL_FRACTION",
    "Projection",
    "VibrationSpectrum",
    "analyze_spectrum",
    "n_vibrational_modes",
    "project_hessian",
]


@dataclass(frozen=True, slots=True)
class Projection:
    """Projected internal vibrational modes and effective rotor/mode geometries."""

    wavenumbers_cm: tuple[float, ...]
    mode_geometry: GeometryClass
    rotor_geometry: GeometryClass
    linearity_verdict: str
    max_discarded_cm: float
    min_kept_cm: float
    projection_warning: bool


@dataclass(frozen=True, slots=True)
class VibrationSpectrum:
    """Analyzed vibrational spectrum with saddle diagnostics and cleaned real modes."""

    raw_wavenumbers_cm: tuple[float, ...]
    real_wavenumbers_cm: tuple[float, ...]
    n_imaginary: int
    n_inverted: int
    n_removed: int
    max_imag_cm: float
    is_transition_state: bool
    is_higher_order_saddle: bool


def n_vibrational_modes(n_atoms: int, geometry: GeometryClass) -> int:
    """Return the internal vibrational mode count: ``3N-6``, ``3N-5``, or ``0``."""
    if n_atoms < 1:
        raise ValueError(f"n_atoms must be >= 1, got {n_atoms}.")
    if geometry not in _EXTERNAL_DOF:
        raise ValueError(
            f"Unsupported geometry {geometry!r}; expected one of {sorted(_EXTERNAL_DOF)}."
        )
    return max(0, 3 * n_atoms - _EXTERNAL_DOF[geometry])


def _validate_positive_temperature(temperature_k: float, context: str) -> float:
    if (
        isinstance(temperature_k, bool)
        or not isinstance(temperature_k, (int, float))
        or not (math.isfinite(temperature_k) and temperature_k > 0.0)
    ):
        raise ConfigurationError(
            f"temperature_k must be finite and positive, got {temperature_k!r} K for {context}."
        )
    return float(temperature_k)


def _external_mode_basis(
    coords: NDArray[np.float64],
    masses: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build orthonormal external subspace ``(3N, 6)`` and rotational singular values ``(3,)``.

    Constructs the 3 orthonormal translation columns ``T / sqrt(M)`` separately and
    runs SVD exclusively on the 3 COM-shifted rotational columns ``R`` (orthogonal to
    ``T``, consistent units ``amu^(1/2) * A``), ensuring columns ``0..2`` are
    translations, columns ``3..5`` are rotations ordered by decreasing principal
    moment ``sqrt(I_2) >= sqrt(I_1) >= sqrt(I_0)``, and column ``5`` is always the
    smallest-moment axis rotation.
    """
    n_atoms = coords.shape[0]
    total_mass = float(masses.sum())
    sqrt_m = np.sqrt(masses)
    norm_sqrt_m = sqrt_m / math.sqrt(total_mass)

    trans_cols: list[NDArray[np.float64]] = []
    for axis in range(3):
        translation = np.zeros((n_atoms, 3), dtype=np.float64)
        translation[:, axis] = norm_sqrt_m
        trans_cols.append(translation.reshape(-1))
    trans_basis = np.column_stack(trans_cols)

    com = (masses[:, np.newaxis] * coords).sum(axis=0) / total_mass
    offsets = coords - com
    rot_cols: list[NDArray[np.float64]] = []
    for axis in range(3):
        unit = np.zeros(3, dtype=np.float64)
        unit[axis] = 1.0
        rotation = np.cross(unit, offsets) * sqrt_m[:, np.newaxis]
        rot_cols.append(rotation.reshape(-1))
    rot_raw = np.column_stack(rot_cols)
    rot_perp = rot_raw - trans_basis @ (trans_basis.T @ rot_raw)
    rot_u, rot_singular, _ = np.linalg.svd(rot_perp, full_matrices=False)

    # Re-orthogonalize rotational left singular vectors against translations and each other
    # while preserving column order (decreasing principal moment).
    rot_basis = np.empty_like(rot_u)
    for col_idx in range(rot_u.shape[1]):
        vec = rot_u[:, col_idx] - trans_basis @ (trans_basis.T @ rot_u[:, col_idx])
        for prev_idx in range(col_idx):
            prev = rot_basis[:, prev_idx]
            vec = vec - float(np.dot(prev, vec)) * prev
        norm = float(np.linalg.norm(vec))
        rot_basis[:, col_idx] = vec / norm if norm > 0.0 else 0.0

    basis = np.column_stack((trans_basis, rot_basis))
    return basis, np.asarray(rot_singular, dtype=np.float64)


def _projected_spectrum(
    mass_weighted: NDArray[np.float64],
    external_basis: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Return ``(kept, ext_evals, coupling_norm)`` for ``P H P`` and unprojected ``H``."""
    n_external = external_basis.shape[1]
    projector = np.eye(mass_weighted.shape[0], dtype=np.float64) - external_basis @ external_basis.T
    projected = projector @ mass_weighted @ projector
    projected = 0.5 * (projected + projected.T)
    eigenvalues = np.asarray(np.linalg.eigvalsh(projected), dtype=np.float64)
    by_magnitude = np.argsort(np.abs(eigenvalues))
    kept = np.sort(eigenvalues[by_magnitude[n_external:]])

    # Measure true external-subspace residual on the UNPROJECTED mass-weighted Hessian.
    ext_block = external_basis.T @ mass_weighted @ external_basis
    ext_block = 0.5 * (ext_block + ext_block.T)
    ext_evals = np.asarray(np.linalg.eigvalsh(ext_block), dtype=np.float64)
    coupling = projector @ mass_weighted @ external_basis
    coupling_norm = float(np.linalg.norm(coupling, ord=2)) if coupling.size else 0.0
    return kept, ext_evals, coupling_norm


def _eigenvalue_to_signed_cm(eigenvalue: float) -> float:
    if eigenvalue == 0.0:
        return 0.0
    mag = math.sqrt(abs(eigenvalue)) * _EIGENVALUE_TO_WAVENUMBER_CM
    return mag if eigenvalue > 0.0 else -mag


def project_hessian(
    hessian_ev_a2: NDArray[np.float64] | None,
    coords_angstrom: NDArray[np.float64],
    masses_amu: NDArray[np.float64],
    *,
    temperature_k: float = STANDARD_TEMPERATURE_K,
    geometry: GeometryClass | None = None,
    name: str = "molecule",
) -> Projection:
    """Project external translations/rotations out of a Cartesian Hessian (eV/A^2).

    Symmetrizes the Hessian, mass-weights ``M^{-1/2} H M^{-1/2}``, constructs the
    Eckart/Sayvetz external subspace via SVD, tests near-axis curvature inside the
    linearity window against the temperature-dependent classical-rotor floor
    ``h^2 / (8 pi^3 k_B T)``, and returns signed wavenumbers in cm^-1.
    """
    temp = _validate_positive_temperature(temperature_k, name)

    coords = np.asarray(coords_angstrom, dtype=np.float64)
    masses = np.asarray(masses_amu, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3 or coords.shape[0] < 1:
        raise ValueError(f"coords_angstrom must have shape (N, 3), got {coords.shape}.")
    if not np.all(np.isfinite(coords)):
        raise NumericalError(f"{name}: coordinates contain non-finite values.")
    n_atoms = coords.shape[0]
    if masses.ndim != 1 or masses.shape != (n_atoms,):
        raise ValueError(f"masses_amu must have shape ({n_atoms},), got {masses.shape}.")
    if not (np.all(np.isfinite(masses)) and bool(np.all(masses > 0.0))):
        raise ValueError(f"{name}: atomic masses must be strictly positive and finite.")

    initial_geometry: GeometryClass = (
        classify_geometry(coords, masses) if geometry is None else geometry
    )
    n_vib = n_vibrational_modes(n_atoms, initial_geometry)
    if n_vib == 0:
        return Projection(
            wavenumbers_cm=(),
            mode_geometry=initial_geometry,
            rotor_geometry=initial_geometry,
            linearity_verdict=initial_geometry,
            max_discarded_cm=0.0,
            min_kept_cm=0.0,
            projection_warning=False,
        )

    if hessian_ev_a2 is None:
        raise ValueError(f"{name}: Hessian is required for non-monatomic geometry.")
    hess_raw = np.asarray(hessian_ev_a2, dtype=np.float64)
    if hess_raw.shape not in ((3 * n_atoms, 3 * n_atoms), (n_atoms, 3, n_atoms, 3)):
        raise ValueError(
            f"{name}: Hessian must have shape ({3 * n_atoms}, {3 * n_atoms}) or "
            f"({n_atoms}, 3, {n_atoms}, 3), got {hess_raw.shape}."
        )
    hessian_2d = hess_raw.reshape(3 * n_atoms, 3 * n_atoms)
    if not np.all(np.isfinite(hessian_2d)):
        raise NumericalError(f"{name}: Hessian contains non-finite values.")

    hessian_2d = 0.5 * (hessian_2d + hessian_2d.T)
    inv_sqrt_m = np.repeat(masses**-0.5, 3)
    mass_weighted = inv_sqrt_m[:, np.newaxis] * hessian_2d * inv_sqrt_m[np.newaxis, :]

    external_basis, rot_singular = _external_mode_basis(coords, masses)
    n_external = _EXTERNAL_DOF[initial_geometry]
    mode_geometry: GeometryClass = initial_geometry
    rotor_geometry: GeometryClass = initial_geometry
    linearity_verdict: str = initial_geometry
    kept, ext_evals, coupling_norm = _projected_spectrum(
        mass_weighted, external_basis[:, :n_external]
    )

    if (
        initial_geometry == "linear"
        and n_atoms > 2
        and float(rot_singular[2]) >= LINEAR_AXIS_ROTATION_GATE * float(rot_singular[0])
    ):
        axis_rotation = external_basis[:, 5]
        curvature = float(axis_rotation @ mass_weighted @ axis_rotation)
        kept_nonlinear, ext_evals_nl, coupling_nl = _projected_spectrum(
            mass_weighted, external_basis[:, :6]
        )
        smallest_nonlinear = float(np.min(np.abs(kept_nonlinear)))
        ratio = abs(curvature) / smallest_nonlinear if smallest_nonlinear > 0.0 else float("inf")
        i_min = float(rot_singular[2] ** 2)
        classical_floor = CLASSICAL_ROTOR_FLOOR_AMU_A2_K / temp
        theta_a_over_t = math.pi * CLASSICAL_ROTOR_FLOOR_AMU_A2_K / (i_min * temp)
        curvature_cm = math.sqrt(abs(curvature)) * _EIGENVALUE_TO_WAVENUMBER_CM
        smallest_cm = math.sqrt(smallest_nonlinear) * _EIGENVALUE_TO_WAVENUMBER_CM

        if abs(curvature) < PROJECTION_RESIDUAL_FRACTION * smallest_nonlinear:
            mode_geometry = "nonlinear"
            kept, ext_evals, coupling_norm = kept_nonlinear, ext_evals_nl, coupling_nl
            if i_min >= classical_floor:
                rotor_geometry = "nonlinear"
                linearity_verdict = BENT_RECLASSIFIED
                logger.warning(
                    "%s: bent stationary point inside the %.2f A linearity window "
                    "(near-axis curvature %.1f cm-1 vs smallest vibration %.1f cm-1, "
                    "eigenvalue ratio %.1e < %.2f; I_min=%.3e >= %.3e amu*A^2 at %.2f K, "
                    "Theta_A/T=%.2f); reclassifying to 3N-6 modes and nonlinear rotor.",
                    name,
                    LINEARITY_MAX_PERP_ANGSTROM,
                    curvature_cm,
                    smallest_cm,
                    ratio,
                    PROJECTION_RESIDUAL_FRACTION,
                    i_min,
                    classical_floor,
                    temp,
                    theta_a_over_t,
                )
            else:
                rotor_geometry = "linear"
                linearity_verdict = BENT_QUASILINEAR
                logger.warning(
                    "%s: quasilinear bent stationary point (near-axis curvature %.1f cm-1 "
                    "vs %.1f cm-1, ratio %.1e; I_min=%.3e < %.3e amu*A^2 floor at %.2f K, "
                    "Theta_A/T=%.2f); dropping phantom mode (3N-6) while keeping linear rotor "
                    "so G remains continuous across the quantum crossover.",
                    name,
                    curvature_cm,
                    smallest_cm,
                    ratio,
                    i_min,
                    classical_floor,
                    temp,
                    theta_a_over_t,
                )
        elif ratio < LINEARITY_MARGINAL_RATIO:
            logger.warning(
                "%s: marginal linearity test (near-axis curvature %.1f cm-1 vs %.1f cm-1, "
                "eigenvalue ratio %.2f in [%.2f, %.2f)); keeping linear 3N-5 modes.",
                name,
                curvature_cm,
                smallest_cm,
                ratio,
                PROJECTION_RESIDUAL_FRACTION,
                LINEARITY_MARGINAL_RATIO,
            )

    largest_discarded = max(float(np.max(np.abs(ext_evals))), coupling_norm)
    smallest_kept = float(np.min(np.abs(kept)))
    max_discarded_cm = math.sqrt(largest_discarded) * _EIGENVALUE_TO_WAVENUMBER_CM
    min_kept_cm = math.sqrt(smallest_kept) * _EIGENVALUE_TO_WAVENUMBER_CM
    projection_warning = bool(largest_discarded >= PROJECTION_RESIDUAL_FRACTION * smallest_kept)
    if projection_warning:
        sep_ratio = largest_discarded / smallest_kept if smallest_kept > 0.0 else float("inf")
        logger.warning(
            "%s: translation/rotation subspace is not cleanly separated from vibrations "
            "(max discarded %.3e [%.1f cm-1] vs min kept %.3e [%.1f cm-1], ratio %.2f >= %.2f).",
            name,
            largest_discarded,
            max_discarded_cm,
            smallest_kept,
            min_kept_cm,
            sep_ratio,
            PROJECTION_RESIDUAL_FRACTION,
        )

    wavenumbers_cm = tuple(_eigenvalue_to_signed_cm(float(v)) for v in kept)
    return Projection(
        wavenumbers_cm=wavenumbers_cm,
        mode_geometry=mode_geometry,
        rotor_geometry=rotor_geometry,
        linearity_verdict=linearity_verdict,
        max_discarded_cm=max_discarded_cm,
        min_kept_cm=min_kept_cm,
        projection_warning=projection_warning,
    )


def analyze_spectrum(
    projection: Projection,
    *,
    imag_cutoff_cm: float = DEFAULT_IMAG_CUTOFF_CM,
) -> VibrationSpectrum:
    """Classify untouched projected modes, invert soft imaginary artifacts, and drop saddles.

    Diagnostics (``n_imaginary``, ``max_imag_cm``) are evaluated on the untouched
    projected modes first. Imaginary modes with ``0 < |nu| < imag_cutoff_cm`` are
    inverted to ``|nu|`` to conserve the ``3N-6`` / ``3N-5`` mode count; modes with
    ``|nu| >= imag_cutoff_cm`` are removed as reaction coordinates.
    """
    if (
        isinstance(imag_cutoff_cm, bool)
        or not isinstance(imag_cutoff_cm, (int, float))
        or not (math.isfinite(imag_cutoff_cm) and imag_cutoff_cm >= 0.0)
    ):
        raise ConfigurationError(f"imag_cutoff_cm must be finite and >= 0, got {imag_cutoff_cm!r}.")
    cutoff = float(imag_cutoff_cm)
    raw = projection.wavenumbers_cm

    # Diagnostics first, on the untouched projected spectrum.
    n_imaginary = 0
    max_imag_cm = 0.0
    for nu in raw:
        if nu < 0.0:
            n_imaginary += 1
            mag = -nu
            if mag > max_imag_cm:
                max_imag_cm = mag

    real_modes: list[float] = []
    n_inverted = 0
    n_removed = 0
    for nu in raw:
        if nu < 0.0:
            mag = -nu
            if mag < cutoff:
                real_modes.append(mag)
                n_inverted += 1
            else:
                n_removed += 1
        else:
            real_modes.append(nu)

    real_modes.sort()
    return VibrationSpectrum(
        raw_wavenumbers_cm=raw,
        real_wavenumbers_cm=tuple(real_modes),
        n_imaginary=n_imaginary,
        n_inverted=n_inverted,
        n_removed=n_removed,
        max_imag_cm=max_imag_cm,
        is_transition_state=n_removed >= 1,
        is_higher_order_saddle=n_removed >= 2,
    )
