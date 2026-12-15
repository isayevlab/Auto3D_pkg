"""Sub-batched potential evaluator with persistent CUDA OOM halving and NaN bisection."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

import torch

from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.protocol import Potential, validate_energies
from Auto3D.foundation.constants import DEFAULT_BATCH_ATOMS
from Auto3D.foundation.exceptions import NumericalError, OptimizationError
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

_T = TypeVar("_T")

__all__ = [
    "BatchedEvaluator",
    "is_oom_error",
]


def is_oom_error(exc: BaseException) -> bool:
    """Return True for a CUDA OOM error (typed ``OutOfMemoryError`` or matching ``RuntimeError``)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class BatchedEvaluator:
    """Atom-budgeted sub-batch evaluator with persistent OOM halving and NaN isolation.

    Holds ``_bsize_by_n`` across buckets and chunks so an OOM-reduced molecule count
    for atom width ``N`` is remembered without repeating failed forwards.
    """

    def __init__(
        self,
        potential: Potential,
        batch_atoms: int = DEFAULT_BATCH_ATOMS,
    ) -> None:
        if not (
            callable(getattr(potential, "energy_and_forces", None))
            and callable(getattr(potential, "energy", None))
        ):
            raise TypeError(
                "BatchedEvaluator requires a Potential with energy_and_forces() and energy() "
                f"methods, got {type(potential).__name__}."
            )
        if isinstance(batch_atoms, bool) or not isinstance(batch_atoms, int) or batch_atoms < 1:
            raise ValueError(f"batch_atoms must be a positive integer, got {batch_atoms!r}.")
        self.potential: Potential = potential
        self.batch_atoms: int = batch_atoms
        self._bsize_by_n: dict[int, int] = {}

    @staticmethod
    def _non_finite_placeholder(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Substitute ``(NaN float64 energy, zero forces)`` for an isolated failing molecule."""
        energy = torch.full(
            (sub.batch_size,),
            float("nan"),
            dtype=torch.float64,
            device=sub.coords.device,
        )
        forces = torch.zeros_like(sub.coords)
        return energy, forces

    @staticmethod
    def _retry_once_on_oom(build: Callable[[], _T]) -> _T:
        """Run a single ``torch.cat``, retrying once after clearing CUDA cache on OOM.

        ``torch.cuda.empty_cache()`` runs strictly outside the ``except`` block so
        the handled exception traceback no longer pins failed GPU allocations.
        """
        try:
            return build()
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return build()
        except RuntimeError as exc:
            if not is_oom_error(exc):
                raise
            raise OptimizationError(
                f"Out of memory while assembling sub-batch outputs ({exc}); "
                "lower batch_atoms or memory budget."
            ) from exc

    def _run_in_sub_batches(
        self,
        batch: MolecularBatch,
        compute: Callable[[MolecularBatch], _T],
        *,
        placeholder: Callable[[MolecularBatch], _T] | None = None,
    ) -> list[_T]:
        """Evaluate ``batch`` in atom-budgeted slices, handling OOM and optional NaN bisection."""
        n_mols = batch.batch_size
        n_atoms = batch.max_atoms
        bsize = self._bsize_by_n.get(n_atoms, max(1, self.batch_atoms // max(1, n_atoms)))
        remaining = torch.arange(n_mols, dtype=torch.long, device=batch.coords.device)
        results: list[_T] = []
        nan_cap: int | None = None
        failed_rows: list[int] = []

        while remaining.numel() > 0:
            step = bsize if nan_cap is None else min(bsize, nan_cap)
            sub_idx, remaining = remaining[:step], remaining[step:]
            sub_batch = batch.select(sub_idx)
            oom = False
            try:
                out = compute(sub_batch)
            except RuntimeError as exc:
                if not is_oom_error(exc):
                    raise
                oom = True
            except NumericalError:
                if placeholder is None:
                    raise
                sub_len = int(sub_idx.numel())
                if sub_len > 1:
                    half = sub_len // 2
                    nan_cap = half if nan_cap is None else min(nan_cap, half)
                    nan_cap = max(1, nan_cap)
                    remaining = torch.cat((sub_idx[:half], sub_idx[half:], remaining))
                    continue
                failed_rows.append(int(sub_idx.item()))
                out = placeholder(sub_batch)
                nan_cap = None

            if oom:
                # Strictly outside ``except`` so the failed forward's locals are freed first.
                del sub_batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                sub_len = int(sub_idx.numel())
                if sub_len == 1:
                    raise OptimizationError(
                        f"A single molecule with {n_atoms} atoms exhausted GPU memory even at "
                        "batch size 1. Reduce batch_atoms or use a smaller potential."
                    )
                bsize = max(1, min(bsize // 2, max(1, sub_len // 2)))
                self._bsize_by_n[n_atoms] = bsize
                logger.warning(
                    "CUDA out of memory at %d molecules x %d atoms; continuing at %d "
                    "molecules per sub-batch.",
                    sub_len,
                    n_atoms,
                    bsize,
                )
                remaining = torch.cat((sub_idx, remaining))
                continue

            results.append(out)

        if failed_rows:
            logger.warning(
                "%d molecule(s) returned a non-finite energy/force and will leave optimization "
                "as not converged.",
                len(failed_rows),
            )

        return results

    def energy_and_forces(
        self,
        batch: MolecularBatch,
        *,
        isolate_non_finite: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-molecule energies (eV) and forces (eV/A) in OOM-safe sub-batches.

        When ``isolate_non_finite`` is True, any sub-batch raising :class:`NumericalError`
        is bisected locally (without shrinking ``_bsize_by_n``) down to size 1 in
        ascending molecule order, substituting ``(NaN float64 energy, zero forces)``.
        """
        if batch.batch_size == 0:
            return (
                torch.empty((0,), dtype=torch.float64, device=batch.coords.device),
                torch.empty_like(batch.coords),
            )

        placeholder = self._non_finite_placeholder if isolate_non_finite else None
        results = self._run_in_sub_batches(
            batch,
            self.potential.energy_and_forces,
            placeholder=placeholder,
        )
        if len(results) == 1:
            return results[0]

        energies = self._retry_once_on_oom(lambda: torch.cat([e for e, _ in results], dim=0))
        forces = self._retry_once_on_oom(lambda: torch.cat([f for _, f in results], dim=0))
        return energies, forces

    def energies(self, batch: MolecularBatch) -> torch.Tensor:
        """Compute detached per-molecule energies (eV) via ``potential.energy`` (no forces).

        Propagates :class:`NumericalError` and validates finiteness across the assembled output.
        """
        if batch.batch_size == 0:
            return torch.empty((0,), dtype=torch.float64, device=batch.coords.device)

        def _compute(sub: MolecularBatch) -> torch.Tensor:
            with torch.no_grad():
                return self.potential.energy(sub).detach()

        results = self._run_in_sub_batches(batch, _compute, placeholder=None)
        energies_out = (
            results[0]
            if len(results) == 1
            else self._retry_once_on_oom(lambda: torch.cat(results, dim=0))
        )
        validate_energies(energies_out)
        return energies_out
