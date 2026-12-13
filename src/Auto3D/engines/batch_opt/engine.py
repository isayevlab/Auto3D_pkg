"""Typed, low-synchronization batched geometry optimization loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator, is_oom_error
from Auto3D.engines.batch_opt.steppers import StepOptimizer, StepperFactory, create_stepper_factory
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.exceptions import OptimizationError
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class OptimizationState:
    """Mutable full-batch tensor state maintained across optimization iterations."""

    coords: torch.Tensor
    energies: torch.Tensor
    fmax: torch.Tensor
    converged: torch.Tensor
    oscillating: torch.Tensor
    non_finite: torch.Tensor
    oscillating_count: torch.Tensor
    converged_step: torch.Tensor
    smallest_fmax: torch.Tensor


@dataclass(frozen=True, slots=True)
class ProgressSnapshot:
    """Periodic live-progress counts emitted to optional UI callbacks."""

    step: int
    total: int
    converged: int
    dropped: int
    active: int


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Final typed outcome of optimizing one :class:`MolecularBatch`."""

    coords: torch.Tensor
    energies: torch.Tensor
    fmax: torch.Tensor
    converged: torch.Tensor
    oscillating: torch.Tensor
    non_finite: torch.Tensor
    oscillating_count: torch.Tensor
    converged_step: torch.Tensor
    steps_run: int


@dataclass(frozen=True, slots=True)
class _StepResult:
    coords: torch.Tensor
    energies: torch.Tensor
    fmax: torch.Tensor
    converged: torch.Tensor
    oscillating: torch.Tensor
    non_finite: torch.Tensor
    smallest_fmax: torch.Tensor
    oscillating_count: torch.Tensor
    keep_idx: torch.Tensor


def _compute_fmax(forces: torch.Tensor) -> torch.Tensor:
    if forces.shape[1] == 0:
        return torch.zeros(forces.shape[0], dtype=forces.dtype, device=forces.device)
    fmax: torch.Tensor = torch.linalg.vector_norm(forces, dim=-1).max(dim=-1).values
    return fmax


def _snapshot(state: OptimizationState, step: int) -> ProgressSnapshot:
    total = int(state.coords.shape[0])
    converged = int(state.converged.sum().item())
    dropped = int(state.oscillating.sum().item())
    non_finite = int(state.non_finite.sum().item())
    active = total - converged - dropped - non_finite
    return ProgressSnapshot(
        step=step,
        total=total,
        converged=converged,
        dropped=dropped,
        active=active,
    )


def _log_stats(state: OptimizationState, step: int) -> None:
    snap = _snapshot(state, step)
    logger.info(
        "Total 3D structures: %d  Converged: %d   Dropped(Oscillating): %d    Active: %d",
        snap.total,
        snap.converged,
        snap.dropped,
        snap.active,
    )


def _emit_progress(
    state: OptimizationState,
    progress_cb: Callable[[ProgressSnapshot], None] | None,
    step: int,
) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(_snapshot(state, step))
    except Exception:
        pass


def _step_active_subset(
    batch: MolecularBatch,
    state: OptimizationState,
    evaluator: BatchedEvaluator,
    stepper: StepOptimizer,
    active_idx: torch.Tensor,
    force_tol: float,
    patience: int | None,
) -> _StepResult:
    """Evaluate active rows, apply convergence/oscillation gates, and advance the stepper."""
    sub_batch = batch.with_coords(state.coords).select(active_idx)
    coords = sub_batch.coords
    smallest_fmax = state.smallest_fmax.index_select(0, active_idx)
    oscillating_count = state.oscillating_count.index_select(0, active_idx)

    energies_raw, forces_raw = evaluator.energy_and_forces(sub_batch, isolate_non_finite=True)
    e_detached = energies_raw.detach()
    pad_mask = ~sub_batch.atom_mask.to(device=forces_raw.device, dtype=torch.bool).unsqueeze(-1)
    forces = forces_raw.detach().masked_fill(pad_mask, 0.0)
    fmax_raw = _compute_fmax(forces)

    finite = torch.isfinite(e_detached) & torch.isfinite(forces).flatten(1).all(dim=1)
    non_finite = ~finite

    # Gate convergence BEFORE stepping so converged rows retain the exact geometry
    # at which fmax <= force_tol was measured.
    converged_now = finite & (fmax_raw <= force_tol)
    needs_step = finite & (fmax_raw > force_tol)

    try:
        stepped = stepper.step(coords, forces).detach()
    except RuntimeError as exc:
        if not is_oom_error(exc):
            raise
        raise OptimizationError(
            f"Out of memory during optimizer step ({exc}); lower batch_atoms or memory budget."
        ) from exc

    coords_next = torch.where(needs_step.view(-1, 1, 1), stepped, coords)

    nan_e = torch.full_like(e_detached, float("nan"))
    nan_f = torch.full_like(fmax_raw, float("nan"))
    energies_out = torch.where(finite, e_detached, nan_e)
    fmax_out = torch.where(finite, fmax_raw, nan_f)

    # Use torch.where (not torch.minimum) so NaN fmax never poisons smallest_fmax.
    fmax_f32 = fmax_out.to(smallest_fmax.dtype)
    fmax_reduced = fmax_f32 < smallest_fmax
    smallest_fmax_next = torch.where(fmax_reduced, fmax_f32, smallest_fmax)
    osc_updated = torch.where(
        fmax_reduced,
        torch.zeros_like(oscillating_count),
        oscillating_count + 1,
    )
    osc_next = torch.where(finite, osc_updated, oscillating_count)

    if patience is None:
        oscillating_now = torch.zeros_like(finite)
    else:
        oscillating_now = needs_step & (osc_next >= patience)

    still_active = needs_step & (~oscillating_now)
    keep_idx = torch.nonzero(still_active, as_tuple=True)[0]
    stepper.retain(keep_idx)

    return _StepResult(
        coords=coords_next,
        energies=energies_out,
        fmax=fmax_out,
        converged=converged_now,
        oscillating=oscillating_now,
        non_finite=non_finite,
        smallest_fmax=smallest_fmax_next,
        oscillating_count=osc_next,
        keep_idx=keep_idx,
    )


def _scatter_back(
    state: OptimizationState,
    active_idx: torch.Tensor,
    result: _StepResult,
    step: int,
) -> None:
    """Write active-subset step results into full-batch state via sync-free ``index_copy_``."""
    state.coords.index_copy_(0, active_idx, result.coords.to(state.coords.dtype))
    state.energies.index_copy_(0, active_idx, result.energies.to(state.energies.dtype))
    state.fmax.index_copy_(0, active_idx, result.fmax.to(state.fmax.dtype))
    state.converged.index_copy_(0, active_idx, result.converged.to(state.converged.dtype))
    state.oscillating.index_copy_(0, active_idx, result.oscillating.to(state.oscillating.dtype))
    state.non_finite.index_copy_(0, active_idx, result.non_finite.to(state.non_finite.dtype))
    state.smallest_fmax.index_copy_(
        0, active_idx, result.smallest_fmax.to(state.smallest_fmax.dtype)
    )
    state.oscillating_count.index_copy_(
        0, active_idx, result.oscillating_count.to(state.oscillating_count.dtype)
    )
    step_vals = torch.where(
        result.converged,
        torch.full_like(active_idx, step),
        torch.full_like(active_idx, -1),
    )
    state.converged_step.index_copy_(0, active_idx, step_vals.to(state.converged_step.dtype))


def _recompute_final_energy_and_fmax(
    batch: MolecularBatch,
    state: OptimizationState,
    evaluator: BatchedEvaluator,
) -> None:
    """Re-evaluate energy and fmax at final coordinates over ``~non_finite`` rows only."""
    finite_idx = torch.nonzero(~state.non_finite, as_tuple=True)[0]
    if finite_idx.numel() == 0:
        return

    final_batch = batch.with_coords(state.coords).select(finite_idx)
    e_final, f_final = evaluator.energy_and_forces(final_batch, isolate_non_finite=True)
    e_detached = e_final.detach()
    pad_mask = ~final_batch.atom_mask.to(device=f_final.device, dtype=torch.bool).unsqueeze(-1)
    f_detached = f_final.detach().masked_fill(pad_mask, 0.0)
    fmax_raw = _compute_fmax(f_detached)

    finite_final = torch.isfinite(e_detached) & torch.isfinite(f_detached).flatten(1).all(dim=1)
    non_finite_final = ~finite_final

    nan_e = torch.full_like(e_detached, float("nan"))
    nan_f = torch.full_like(fmax_raw, float("nan"))
    state.energies.index_copy_(
        0, finite_idx, torch.where(finite_final, e_detached, nan_e).to(state.energies.dtype)
    )
    state.fmax.index_copy_(
        0, finite_idx, torch.where(finite_final, fmax_raw, nan_f).to(state.fmax.dtype)
    )
    state.non_finite.index_copy_(0, finite_idx, non_finite_final.to(state.non_finite.dtype))

    prev_converged = state.converged.index_select(0, finite_idx)
    state.converged.index_copy_(
        0, finite_idx, (prev_converged & finite_final).to(state.converged.dtype)
    )
    prev_oscillating = state.oscillating.index_select(0, finite_idx)
    state.oscillating.index_copy_(
        0, finite_idx, (prev_oscillating & finite_final).to(state.oscillating.dtype)
    )
    prev_step = state.converged_step.index_select(0, finite_idx)
    state.converged_step.index_copy_(
        0,
        finite_idx,
        torch.where(finite_final, prev_step, torch.full_like(prev_step, -1)).to(
            state.converged_step.dtype
        ),
    )


def optimize_batch(
    batch: MolecularBatch,
    evaluator: BatchedEvaluator,
    config: OptimizationConfig,
    *,
    stepper_factory: StepperFactory | None = None,
    progress_cb: Callable[[ProgressSnapshot], None] | None = None,
) -> BatchResult:
    """Optimize a padded :class:`MolecularBatch` to ``config.force_tol`` or ``config.max_steps``."""
    n_mols = batch.batch_size
    device = batch.coords.device

    state = OptimizationState(
        coords=batch.coords.detach().clone(),
        energies=torch.full((n_mols,), float("nan"), dtype=torch.float64, device=device),
        fmax=torch.full((n_mols,), float("nan"), dtype=torch.float32, device=device),
        converged=torch.zeros(n_mols, dtype=torch.bool, device=device),
        oscillating=torch.zeros(n_mols, dtype=torch.bool, device=device),
        non_finite=torch.zeros(n_mols, dtype=torch.bool, device=device),
        oscillating_count=torch.zeros(n_mols, dtype=torch.long, device=device),
        converged_step=torch.full((n_mols,), -1, dtype=torch.long, device=device),
        smallest_fmax=torch.full((n_mols,), float("inf"), dtype=torch.float32, device=device),
    )

    if n_mols == 0:
        return BatchResult(
            coords=state.coords,
            energies=state.energies,
            fmax=state.fmax,
            converged=state.converged,
            oscillating=state.oscillating,
            non_finite=state.non_finite,
            oscillating_count=state.oscillating_count,
            converged_step=state.converged_step,
            steps_run=0,
        )

    factory = (
        stepper_factory
        if stepper_factory is not None
        else create_stepper_factory(config.optimizer, preset=config.fire_preset)
    )
    stepper = factory(state.coords)

    max_steps = config.max_steps
    log_interval = max_steps // 10
    active_idx = torch.arange(n_mols, dtype=torch.long, device=device)
    steps_run = 0

    for step in range(1, max_steps + 1):
        steps_run = step
        result = _step_active_subset(
            batch,
            state,
            evaluator,
            stepper,
            active_idx,
            config.force_tol,
            config.patience,
        )
        _scatter_back(state, active_idx, result, step)
        active_idx = active_idx.index_select(0, result.keep_idx)

        if log_interval > 0 and step % log_interval == 0:
            _log_stats(state, step)
        if step % 10 == 0:
            _emit_progress(state, progress_cb, step)
        if active_idx.numel() == 0:
            break

    _recompute_final_energy_and_fmax(batch, state, evaluator)
    _emit_progress(state, progress_cb, steps_run)

    if active_idx.numel() > 0:
        logger.info("Reached maximum optimization steps (%d):", max_steps)
    else:
        logger.info("Optimization finished at step %d:", steps_run)
    _log_stats(state, steps_run)

    return BatchResult(
        coords=state.coords,
        energies=state.energies,
        fmax=state.fmax,
        converged=state.converged,
        oscillating=state.oscillating,
        non_finite=state.non_finite,
        oscillating_count=state.oscillating_count,
        converged_step=state.converged_step,
        steps_run=steps_run,
    )
