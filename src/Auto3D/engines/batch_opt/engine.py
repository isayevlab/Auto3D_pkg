"""Typed, low-synchronization batched geometry optimization loop."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator, is_oom_error
from Auto3D.engines.batch_opt.steppers import StepOptimizer, StepperFactory, create_stepper
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.events import ProgressEvent, StageId
from Auto3D.foundation.exceptions import OptimizationError
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

__all__ = [
    "BatchResult",
    "OptimizationState",
    "optimize_batch",
]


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


def _snapshot(
    state: OptimizationState,
    step: int,
    *,
    job_index: int = 0,
    device_label: str = "",
    bucket_idx: int = 0,
    n_buckets: int = 0,
    max_steps: int = 0,
) -> ProgressEvent:
    """Build a :class:`ProgressEvent` using a single fused GPU-to-CPU transfer."""
    total = int(state.coords.shape[0])
    if total == 0:
        return ProgressEvent(
            job=job_index,
            step=step,
            total=0,
            converged=0,
            dropped=0,
            active=0,
            non_finite=0,
            device=device_label,
            bucket=bucket_idx,
            n_buckets=n_buckets,
            max_steps=max_steps,
            median_fmax=None,
            stage=StageId.OPTIMIZE.value,
        )

    active_mask = ~(state.converged | state.oscillating | state.non_finite)
    nan_f = torch.full_like(state.fmax, float("nan"))
    active_fmax = torch.where(active_mask, state.fmax, nan_f)
    packed: list[float] = torch.stack(
        (
            state.converged.sum().to(torch.float64),
            state.oscillating.sum().to(torch.float64),
            state.non_finite.sum().to(torch.float64),
            torch.nanmedian(active_fmax).to(torch.float64),
        )
    ).tolist()

    converged = int(packed[0])
    dropped = int(packed[1])
    non_finite = int(packed[2])
    active = total - converged - dropped - non_finite
    med_raw = float(packed[3])
    median_fmax: float | None = med_raw if (active > 0 and math.isfinite(med_raw)) else None

    return ProgressEvent(
        job=job_index,
        step=step,
        total=total,
        converged=converged,
        dropped=dropped,
        active=active,
        non_finite=non_finite,
        device=device_label,
        bucket=bucket_idx,
        n_buckets=n_buckets,
        max_steps=max_steps,
        median_fmax=median_fmax,
        stage=StageId.OPTIMIZE.value,
    )


def _log_stats(state: OptimizationState, step: int) -> None:
    if not logger.isEnabledFor(logging.INFO):
        return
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
    progress_cb: Callable[[ProgressEvent], None] | None,
    step: int,
    *,
    job_index: int = 0,
    device_label: str = "",
    bucket_idx: int = 0,
    n_buckets: int = 0,
    max_steps: int = 0,
) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(
            _snapshot(
                state,
                step,
                job_index=job_index,
                device_label=device_label,
                bucket_idx=bucket_idx,
                n_buckets=n_buckets,
                max_steps=max_steps,
            )
        )
    except Exception:
        logger.debug("Progress callback raised at step %d; ignoring.", step, exc_info=True)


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
    fmax_cmp = fmax_out.to(smallest_fmax.dtype)
    fmax_reduced = fmax_cmp < smallest_fmax
    smallest_fmax_next = torch.where(fmax_reduced, fmax_cmp, smallest_fmax)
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
    *,
    force_tol: float,
    steps_run: int,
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
    prev_oscillating = state.oscillating.index_select(0, finite_idx)
    newly_converged = (
        (~prev_converged) & (~prev_oscillating) & finite_final & (fmax_raw <= force_tol)
    )
    final_converged = (prev_converged & finite_final) | newly_converged
    state.converged.index_copy_(0, finite_idx, final_converged.to(state.converged.dtype))
    state.oscillating.index_copy_(
        0, finite_idx, (prev_oscillating & finite_final).to(state.oscillating.dtype)
    )
    prev_step = state.converged_step.index_select(0, finite_idx)
    step_out = torch.where(
        newly_converged,
        torch.full_like(prev_step, steps_run),
        torch.where(finite_final, prev_step, torch.full_like(prev_step, -1)),
    )
    state.converged_step.index_copy_(0, finite_idx, step_out.to(state.converged_step.dtype))


def optimize_batch(
    batch: MolecularBatch,
    evaluator: BatchedEvaluator,
    config: OptimizationConfig,
    *,
    stepper_factory: StepperFactory | None = None,
    progress_cb: Callable[[ProgressEvent], None] | None = None,
    progress_every: int = 10,
    job_index: int = 0,
    device_label: str = "",
    bucket_idx: int = 0,
    n_buckets: int = 0,
) -> BatchResult:
    """Optimize a padded :class:`MolecularBatch` to ``config.force_tol`` or ``config.max_steps``."""
    n_mols = batch.batch_size
    device = batch.coords.device
    effective_device = device_label or str(device)

    state = OptimizationState(
        coords=batch.coords.detach().clone(),
        energies=torch.full((n_mols,), float("nan"), dtype=torch.float64, device=device),
        fmax=torch.full((n_mols,), float("nan"), dtype=torch.float64, device=device),
        converged=torch.zeros(n_mols, dtype=torch.bool, device=device),
        oscillating=torch.zeros(n_mols, dtype=torch.bool, device=device),
        non_finite=torch.zeros(n_mols, dtype=torch.bool, device=device),
        oscillating_count=torch.zeros(n_mols, dtype=torch.long, device=device),
        converged_step=torch.full((n_mols,), -1, dtype=torch.long, device=device),
        smallest_fmax=torch.full((n_mols,), float("inf"), dtype=torch.float64, device=device),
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
        else create_stepper(config.optimizer, **config.options)
    )
    stepper = factory(state.coords)

    max_steps = config.max_steps
    log_interval = max_steps // 10
    active_idx = torch.arange(n_mols, dtype=torch.long, device=device)
    steps_run = 0

    _emit_progress(
        state,
        progress_cb,
        0,
        job_index=job_index,
        device_label=effective_device,
        bucket_idx=bucket_idx,
        n_buckets=n_buckets,
        max_steps=max_steps,
    )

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
        if progress_every > 0 and step % progress_every == 0:
            _emit_progress(
                state,
                progress_cb,
                step,
                job_index=job_index,
                device_label=effective_device,
                bucket_idx=bucket_idx,
                n_buckets=n_buckets,
                max_steps=max_steps,
            )
        if active_idx.numel() == 0:
            break

    _recompute_final_energy_and_fmax(
        batch,
        state,
        evaluator,
        force_tol=config.force_tol,
        steps_run=steps_run,
    )
    _emit_progress(
        state,
        progress_cb,
        steps_run,
        job_index=job_index,
        device_label=effective_device,
        bucket_idx=bucket_idx,
        n_buckets=n_buckets,
        max_steps=max_steps,
    )

    still_unconverged = ~(state.converged | state.oscillating | state.non_finite)
    if bool(still_unconverged.any()):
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
