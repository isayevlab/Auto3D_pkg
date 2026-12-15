"""Capability-driven potential loading and Cartesian Hessian evaluation (eV/A^2)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.potentials.registry import create_potential, resolve_potential
from Auto3D.foundation.exceptions import NumericalError

__all__ = [
    "compute_hessian",
    "load_hessian_potential",
]


def load_hessian_potential(
    engine: str,
    device: torch.device | str,
    *,
    offline: bool = False,
    use_cache: bool = True,
) -> Potential:
    """Load a potential configured for accurate Hessian evaluation on ``device``.

    Uses :class:`PotentialSpec` capabilities rather than name checks: requests
    float64 weights whenever the potential supports fp64 and does not provide
    a native analytic Hessian, with ``compile_model=False``.
    """
    resolved = resolve_potential(engine)
    caps = resolved.spec.capabilities
    use_double = bool(caps.supports_fp64 and not caps.has_analytic_hessian)
    return create_potential(
        engine,
        device=device,
        offline=offline,
        compile_model=False,
        use_cache=use_cache,
        double=use_double,
    )


def _single_mol_batch(
    coords_angstrom: NDArray[np.float64],
    atomic_numbers: Sequence[int],
    charge: int,
    multiplicity: int,
    potential: Potential,
) -> MolecularBatch:
    coords_arr = np.asarray(coords_angstrom, dtype=np.float64)
    if coords_arr.ndim != 2 or coords_arr.shape[1] != 3 or coords_arr.shape[0] < 1:
        raise ValueError(
            f"coords_angstrom must have shape (N, 3) with N >= 1, got {coords_arr.shape}."
        )
    if not np.all(np.isfinite(coords_arr)):
        raise NumericalError("coords_angstrom contains non-finite values.")
    n_atoms = int(coords_arr.shape[0])
    if len(atomic_numbers) != n_atoms:
        raise ValueError(
            f"atomic_numbers length ({len(atomic_numbers)}) does not match coords ({n_atoms})."
        )
    if isinstance(multiplicity, bool) or not isinstance(multiplicity, int) or multiplicity < 1:
        raise ValueError(f"multiplicity must be an integer >= 1, got {multiplicity!r}.")

    device = potential.device
    dtype = potential.dtype
    coords_t = torch.as_tensor(coords_arr, dtype=dtype, device=device).unsqueeze(0)
    species_t = torch.tensor(
        [potential.encode_species(atomic_numbers)],
        dtype=torch.long,
        device=device,
    )
    charges_t = torch.tensor([float(charge)], dtype=dtype, device=device)
    mults_t: torch.Tensor | None = (
        None
        if multiplicity == 1
        else torch.tensor([float(multiplicity)], dtype=dtype, device=device)
    )
    return MolecularBatch.unpadded(coords_t, species_t, charges_t, mults=mults_t)


def compute_hessian(
    coords_angstrom: NDArray[np.float64],
    atomic_numbers: Sequence[int],
    charge: int,
    multiplicity: int,
    potential: Potential,
) -> NDArray[np.float64]:
    """Compute the ``(3N, 3N)`` float64 Cartesian Hessian in ``eV / A^2``.

    Uses :meth:`Potential.analytic_hessian` when provided by ``potential`` (e.g.
    AIMNet2's full energy pipeline including D3 and Coulomb); otherwise computes
    exact second derivatives of :meth:`Potential.energy` via PyTorch autograd at
    ``potential.dtype``.
    """
    batch = _single_mol_batch(coords_angstrom, atomic_numbers, charge, multiplicity, potential)
    n_atoms = batch.max_atoms
    ndof = 3 * n_atoms

    with torch.enable_grad():
        hess_t = potential.analytic_hessian(batch)
        if hess_t is None:

            def _energy(xyz: torch.Tensor) -> torch.Tensor:
                return potential.energy(batch.with_coords(xyz)).sum()

            hess_raw = torch.autograd.functional.hessian(_energy, batch.coords)
            if not isinstance(hess_raw, torch.Tensor):
                raise TypeError(
                    f"Expected a Tensor from autograd hessian, got {type(hess_raw).__name__}."
                )
            hess_t = hess_raw

    if hess_t.numel() != ndof * ndof:
        raise ValueError(
            f"Hessian has {hess_t.numel()} elements; expected {ndof * ndof} for {n_atoms} atoms."
        )

    hess_np = np.asarray(
        hess_t.reshape(ndof, ndof).detach().cpu().numpy(),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(hess_np)):
        raise NumericalError(
            f"Potential {potential.spec.name!r} produced a non-finite Cartesian Hessian."
        )
    return hess_np
