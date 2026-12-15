"""ASE-free single-molecule BFGS geometry relaxation for stationary-point thermochemistry."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

import numpy as np
import torch
from numpy.typing import NDArray

from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError

DEFAULT_BFGS_ALPHA: Final[float] = 70.0
DEFAULT_BFGS_MAXSTEP: Final[float] = 0.2
_CURVATURE_TOL: Final[float] = 1e-12
_EIGVAL_TOL: Final[float] = 1e-12

__all__ = [
    "DEFAULT_BFGS_ALPHA",
    "DEFAULT_BFGS_MAXSTEP",
    "NativeBFGSRelaxer",
    "NoOpRelaxer",
    "RelaxResult",
    "SingleMolRelaxer",
]


@dataclass(frozen=True, slots=True)
class RelaxResult:
    """Outcome of single-molecule geometry relaxation to a stationary point."""

    coords: NDArray[np.float64]
    energy_ev: float
    fmax: float
    steps: int
    converged: bool


@runtime_checkable
class SingleMolRelaxer(Protocol):
    """Contract for single-molecule geometry relaxers used prior to Hessian evaluation."""

    def relax(
        self,
        coords: NDArray[np.float64],
        atomic_numbers: Sequence[int],
        charge: int,
        multiplicity: int,
        potential: Potential,
        *,
        force_tol: float,
        max_steps: int,
    ) -> RelaxResult: ...


def _validate_positive_float(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"{label} must be a finite positive number, got {value!r}.")
    result = float(value)
    if not (math.isfinite(result) and result > 0.0):
        raise ConfigurationError(f"{label} must be a finite positive number, got {value!r}.")
    return result


def _validate_relax_inputs(
    coords: NDArray[np.float64],
    atomic_numbers: Sequence[int],
    multiplicity: int,
    force_tol: float,
    max_steps: int,
) -> tuple[NDArray[np.float64], float, int]:
    tol = _validate_positive_float(force_tol, "force_tol")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ConfigurationError(f"max_steps must be an integer >= 0, got {max_steps!r}.")

    pos = np.array(coords, dtype=np.float64, copy=True)
    if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 1:
        raise ValueError(f"coords must have shape (N, 3) with N >= 1, got {pos.shape}.")
    if not np.all(np.isfinite(pos)):
        raise NumericalError("coords contains non-finite values.")
    if len(atomic_numbers) != pos.shape[0]:
        raise ValueError(
            f"atomic_numbers length ({len(atomic_numbers)}) does not match coords ({pos.shape[0]})."
        )
    if isinstance(multiplicity, bool) or not isinstance(multiplicity, int) or multiplicity < 1:
        raise ValueError(f"multiplicity must be an integer >= 1, got {multiplicity!r}.")
    return pos, tol, max_steps


def _build_single_mol_tensors(
    atomic_numbers: Sequence[int],
    charge: int,
    multiplicity: int,
    potential: Potential,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    n_atoms = len(atomic_numbers)
    device = potential.device
    dtype = potential.dtype
    species_t = torch.tensor(
        [potential.encode_species(atomic_numbers)],
        dtype=torch.long,
        device=device,
    )
    charges_t = torch.tensor([float(charge)], dtype=dtype, device=device)
    atom_mask_t = torch.ones((1, n_atoms), dtype=torch.bool, device=device)
    mults_t: torch.Tensor | None = (
        None
        if multiplicity == 1
        else torch.tensor([float(multiplicity)], dtype=dtype, device=device)
    )
    return species_t, charges_t, atom_mask_t, mults_t


def _single_point_result(
    pos: NDArray[np.float64],
    atomic_numbers: Sequence[int],
    charge: int,
    multiplicity: int,
    potential: Potential,
) -> RelaxResult:
    n_atoms = int(pos.shape[0])
    device = potential.device
    dtype = potential.dtype
    species_t, charges_t, atom_mask_t, mults_t = _build_single_mol_tensors(
        atomic_numbers, charge, multiplicity, potential
    )
    batch = MolecularBatch(
        coords=torch.as_tensor(pos, dtype=dtype, device=device).unsqueeze(0),
        species=species_t,
        charges=charges_t,
        atom_mask=atom_mask_t,
        mults=mults_t,
    )
    if n_atoms == 1:
        with torch.no_grad():
            energies = potential.energy(batch)
        energy_ev = float(energies.reshape(-1)[0].item())
        if not math.isfinite(energy_ev):
            raise NumericalError(f"Non-finite single-atom energy: {energy_ev!r}.")
        return RelaxResult(
            coords=pos,
            energy_ev=energy_ev,
            fmax=0.0,
            steps=0,
            converged=True,
        )

    with torch.enable_grad():
        energies, forces_t = potential.energy_and_forces(batch)
    energy_ev = float(energies.reshape(-1)[0].item())
    forces = np.asarray(forces_t.squeeze(0).detach().cpu().numpy(), dtype=np.float64)
    if not math.isfinite(energy_ev) or not np.all(np.isfinite(forces)):
        raise NumericalError("Non-finite energy or forces during single-point evaluation.")
    fmax = float(np.max(np.linalg.norm(forces, axis=1)))
    return RelaxResult(
        coords=pos,
        energy_ev=energy_ev,
        fmax=fmax,
        steps=0,
        converged=True,
    )


@dataclass(frozen=True, slots=True)
class NoOpRelaxer:
    """Single-point evaluator that leaves coordinates unchanged (for ``max_steps=0`` / ``--no-relax``)."""

    def relax(
        self,
        coords: NDArray[np.float64],
        atomic_numbers: Sequence[int],
        charge: int,
        multiplicity: int,
        potential: Potential,
        *,
        force_tol: float,
        max_steps: int,
    ) -> RelaxResult:
        """Evaluate single-point energy and forces without moving ``coords``."""
        pos, _tol, _limit = _validate_relax_inputs(
            coords, atomic_numbers, multiplicity, force_tol, max_steps
        )
        return _single_point_result(pos, atomic_numbers, charge, multiplicity, potential)


@dataclass(frozen=True, slots=True)
class NativeBFGSRelaxer:
    """Pure NumPy/PyTorch BFGS relaxer matching ASE's proven defaults without ASE.

    Uses initial Hessian ``H_0 = alpha * I`` (``alpha = 70.0`` eV/A^2), per-atom
    step cap ``maxstep = 0.2`` A, standard rank-2 BFGS secant updates guarded by
    scale-invariant Cauchy-Schwarz curvature thresholds, and resets ``H`` to
    ``alpha * I`` on non-positive-definite curvature, non-finite updates, or
    non-positive-definite spectra.
    """

    alpha: float = DEFAULT_BFGS_ALPHA
    maxstep: float = DEFAULT_BFGS_MAXSTEP

    def __post_init__(self) -> None:
        _validate_positive_float(self.alpha, "alpha")
        _validate_positive_float(self.maxstep, "maxstep")

    def relax(
        self,
        coords: NDArray[np.float64],
        atomic_numbers: Sequence[int],
        charge: int,
        multiplicity: int,
        potential: Potential,
        *,
        force_tol: float,
        max_steps: int,
    ) -> RelaxResult:
        """Relax ``coords`` under ``potential`` until ``fmax <= force_tol`` or ``max_steps``."""
        pos, tol, limit = _validate_relax_inputs(
            coords, atomic_numbers, multiplicity, force_tol, max_steps
        )
        n_atoms = int(pos.shape[0])
        if n_atoms == 1 or limit == 0:
            return _single_point_result(pos, atomic_numbers, charge, multiplicity, potential)

        device = potential.device
        dtype = potential.dtype
        species_t, charges_t, atom_mask_t, mults_t = _build_single_mol_tensors(
            atomic_numbers, charge, multiplicity, potential
        )

        def _make_batch(xyz: NDArray[np.float64]) -> MolecularBatch:
            return MolecularBatch(
                coords=torch.as_tensor(xyz, dtype=dtype, device=device).unsqueeze(0),
                species=species_t,
                charges=charges_t,
                atom_mask=atom_mask_t,
                mults=mults_t,
            )

        def _eval(xyz: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            with torch.enable_grad():
                energies, forces_t = potential.energy_and_forces(_make_batch(xyz))
            e_val = float(energies.reshape(-1)[0].item())
            f_arr = np.asarray(
                forces_t.squeeze(0).detach().cpu().numpy(),
                dtype=np.float64,
            )
            if not math.isfinite(e_val) or not np.all(np.isfinite(f_arr)):
                raise NumericalError("Non-finite energy or forces during BFGS relaxation.")
            return e_val, f_arr

        energy_ev, forces = _eval(pos)
        fmax = float(np.max(np.linalg.norm(forces, axis=1)))
        if fmax <= tol:
            return RelaxResult(
                coords=pos,
                energy_ev=energy_ev,
                fmax=fmax,
                steps=0,
                converged=True,
            )

        ndof = 3 * n_atoms
        eye = np.eye(ndof, dtype=np.float64)
        hessian = self.alpha * eye
        prev_pos: NDArray[np.float64] | None = None
        prev_forces: NDArray[np.float64] | None = None

        for step in range(1, limit + 1):
            pos_flat = pos.reshape(-1)
            forces_flat = forces.reshape(-1)

            if prev_pos is not None and prev_forces is not None:
                dr = pos_flat - prev_pos
                # Gradient difference dg = g_k - g_{k-1} = -(F_k - F_{k-1}).
                df = prev_forces - forces_flat
                curvature = float(np.dot(dr, df))
                h_dr = hessian @ dr
                denom_h = float(np.dot(dr, h_dr))
                dr_norm = float(np.linalg.norm(dr))
                df_norm = float(np.linalg.norm(df))
                hdr_norm = float(np.linalg.norm(h_dr))
                if (
                    dr_norm > 0.0
                    and df_norm > 0.0
                    and curvature > _CURVATURE_TOL * dr_norm * df_norm
                    and denom_h > _CURVATURE_TOL * dr_norm * hdr_norm
                ):
                    hessian = (
                        hessian + np.outer(df, df) / curvature - np.outer(h_dr, h_dr) / denom_h
                    )
                    hessian = 0.5 * (hessian + hessian.T)
                    if not np.all(np.isfinite(hessian)):
                        hessian = self.alpha * eye
                elif curvature <= 0.0 or denom_h <= 0.0:
                    hessian = self.alpha * eye

            eigvals, eigvecs = np.linalg.eigh(hessian)
            if float(eigvals[0]) <= _EIGVAL_TOL:
                hessian = self.alpha * eye
                step_flat = forces_flat / self.alpha
            else:
                step_flat = eigvecs @ ((eigvecs.T @ forces_flat) / eigvals)

            step_3d = step_flat.reshape(n_atoms, 3)
            max_disp = float(np.max(np.linalg.norm(step_3d, axis=1)))
            if max_disp > self.maxstep:
                step_3d = step_3d * (self.maxstep / max_disp)

            prev_pos = pos_flat.copy()
            prev_forces = forces_flat.copy()
            pos = pos + step_3d

            energy_ev, forces = _eval(pos)
            fmax = float(np.max(np.linalg.norm(forces, axis=1)))
            if fmax <= tol:
                return RelaxResult(
                    coords=pos,
                    energy_ev=energy_ev,
                    fmax=fmax,
                    steps=step,
                    converged=True,
                )

        return RelaxResult(
            coords=pos,
            energy_ev=energy_ev,
            fmax=fmax,
            steps=limit,
            converged=False,
        )
