"""Optimization loop for batch geometry optimization.

This module contains the main optimization loop (n_steps) and status reporting
(print_stats) functions extracted from batchopt.py for better modularity.

Host-device synchronization
---------------------------
``n_steps`` runs up to 2000 iterations per bucket, so a per-step
host-device serialization point costs 2000 of them. Every subset read and write
in the loop therefore goes through **one** ``torch.nonzero`` per step, whose
int64 result feeds ``index_select`` (reads) and ``index_copy_`` (writes) --
neither of which synchronizes.

Subsetting with boolean masks instead would cost 18 syncs per step: ATen has
to ``nonzero()`` each mask and copy the element count to the
host to size the output, once per masked read and once per masked write, six of
each here plus four more inside ``FIRE.clean``. Reusing a single ``nonzero``
result across all twelve gathers and scatters takes that to **2 per step** --
one for the active subset, one inside the step for ``FIRE.clean``, whose mask is
indexed within the active subset rather than the full batch.

Two, not zero: ``nonzero`` is *itself* the sync, which is precisely why boolean
masking synced. The win is amortizing one over twelve uses, not eliminating it.
``tests/test_optimization_engine_indexing.py`` counts this on CPU (the sync is a
property of the operator, not the device) and fails if boolean-mask indexing
reappears.

``index_copy_`` is stricter than masked assignment about dtype: mismatched
writes raise rather than cast. Every write below therefore casts explicitly to
the destination dtype. That is not merely tidiness -- it is what lets a custom
NNP return float64 forces, which the boolean-mask loop rejected with
``"Index put requires the source and destination dtypes match"`` whenever two or
more molecules reduced their force in the same step (with exactly one, the value
had ``numel() == 1``, hit ATen's ``masked_fill_`` fast path and silently cast,
so the crash was batch-size dependent).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from Auto3D.engines.batch_opt.fire_optimizer import FIRE
from Auto3D.engines.batch_opt.model_wrapper import is_oom
from Auto3D.engines.models.contract import spin_kwargs
from Auto3D.foundation.constants import FIRE_CONSTANT_SETS
from Auto3D.foundation.exceptions import OptimizationError
from Auto3D.foundation.utils.logging_config import get_logger

logger = get_logger(__name__)


def _validate_state(state: dict[str, Any]) -> None:
    """Validate optimization state tensors.

    Validates that the input tensors have the correct dimensionality:
    - coord: 3D tensor (batch, atoms, 3)
    - numbers: 2D tensor (batch, atoms)
    - charges: 1D tensor (batch,)
    - mults: 1D tensor (batch,) or None, one spin multiplicity per molecule.
      ``None`` means every molecule is a singlet, which is what every model
      assumes, so it is the ordinary closed-shell case and not a missing value.

    Args:
        state: Optimization state dictionary containing coord, numbers, charges
            and (optionally) mults.

    Raises:
        ValueError: If tensor shapes are invalid.
    """
    coord = state["coord"]
    numbers = state["numbers"]
    charges = state["charges"]
    # Normalized here, once, so every reader below can index state["mults"]
    # directly: a hand-built state (every one in the tests) omits the key, and
    # omitting it means the same thing as carrying None -- every molecule is a
    # singlet.
    mults = state.setdefault("mults", None)

    if len(coord.shape) != 3:
        raise ValueError(
            f"coord must be 3D tensor (batch, atoms, 3), got shape {tuple(coord.shape)}"
        )
    if len(numbers.shape) != 2:
        raise ValueError(
            f"numbers must be 2D tensor (batch, atoms), got shape {tuple(numbers.shape)}"
        )
    if len(charges.shape) != 1:
        raise ValueError(f"charges must be 1D tensor (batch,), got shape {tuple(charges.shape)}")
    if mults is not None:
        if len(mults.shape) != 1:
            raise ValueError(f"mults must be 1D tensor (batch,), got shape {tuple(mults.shape)}")
        if mults.shape[0] != charges.shape[0]:
            raise ValueError(
                f"mults must carry one multiplicity per molecule: got "
                f"{mults.shape[0]} for a batch of {charges.shape[0]}"
            )


def optimization_counts(state: dict[str, Any], patience: int) -> tuple[int, int, int, int]:
    """Return (total, converged, dropped, active) structure counts from state.

    ``converged`` excludes structures dropped for oscillation; ``active`` is the
    number still being optimized -- which excludes a row retired non-finite:
    such a row has ``converged_mask=False`` by design (it did not
    converge), but it also left the active set for good, so counting it
    "active" here would have `print_stats`/the live-progress callback report
    a retired row as still running for the rest of the budget. Performs a
    small host-device sync (sum of two or three boolean masks, depending on
    whether ``non_finite`` is present), so callers gate how often they invoke
    it.

    Args:
        state: Optimization state dictionary. ``state["non_finite"]`` is
            optional here (absent in a hand-built state that never went
            through :func:`n_steps`, e.g. in tests): absence is treated as
            zero non-finite rows, not an error.
    """
    num_total = int(state["numbers"].size()[0])
    num_converged_dropped = int(torch.sum(state["converged_mask"]).to("cpu"))
    num_dropped = int(torch.sum(state["oscillating_count"].to("cpu") >= patience))
    num_converged = num_converged_dropped - num_dropped
    non_finite = state.get("non_finite")
    num_non_finite = int(torch.sum(non_finite).to("cpu")) if non_finite is not None else 0
    num_active = num_total - num_converged_dropped - num_non_finite
    return num_total, num_converged, num_dropped, num_active


def print_stats(state: dict[str, Any], patience: int) -> None:
    """Print the optimization status.

    Outputs the current optimization progress including total structures,
    converged structures, dropped structures (oscillating), and active structures.

    Args:
        state: Optimization state dictionary containing:
            - numbers: Atomic numbers tensor, shape (batch, n_atoms)
            - converged_mask: Boolean convergence mask, shape (batch,)
            - oscillating_count: Oscillation counter tensor, shape (batch,)
        patience: Number of steps without force decrease before dropping a structure.
    """
    num_total, num_converged, num_dropped, num_active = optimization_counts(state, patience)
    logger.info(
        "Total 3D structures: %i  Converged: %i   Dropped(Oscillating): %i    Active: %i"
        % (num_total, num_converged, num_dropped, num_active)
    )


def _emit_progress(
    state: dict[str, Any],
    patience: int,
    progress_cb: Callable[[dict], None] | None,
    istep: int,
) -> None:
    """Emit one live-progress event, if a callback was supplied.

    Only active when the caller passed a callback (i.e. interactive
    ``auto3d run``), so the default library path adds nothing -- including the
    two host-device syncs ``optimization_counts`` performs. Wrapped so a
    progress-display hiccup can never abort an optimization that is otherwise
    fine.

    Args:
        state: Optimization state dictionary.
        patience: Oscillation patience, needed to split converged from dropped.
        progress_cb: Callback, or None to do nothing.
        istep: Step number to report.
    """
    if progress_cb is None:
        return
    try:
        total, converged, dropped, active = optimization_counts(state, patience)
        progress_cb(
            {
                "step": istep,
                "total": total,
                "converged": converged,
                "dropped": dropped,
                "active": active,
            }
        )
    except Exception:
        pass


class _StepResult(NamedTuple):
    """Per-molecule results for one step, ordered by position in the active subset.

    Every field has leading dimension ``active_idx.numel()``, so
    ``_scatter_back`` can write all seven with the same index.

    Attributes:
        coord: Post-step coordinates, ``(active, n_atoms, 3)``.
        energy: Energy at the *pre*-step geometry, ``(active,)``.
        fmax: Maximum force at the pre-step geometry, ``(active,)``.
        still_active: True for molecules that remain in the active set, i.e.
            neither force-converged, dropped as oscillating, nor non-finite,
            ``(active,)``.
        smallest_fmax: Running per-molecule force minimum, ``(active, 1)``.
        oscillating_count: Steps since that minimum last improved, ``(active,)``.
        non_finite: True for a molecule whose energy came back non-finite this
            step, ``(active,)``. Such a molecule is also False in
            ``still_active`` (it takes no further step), but needs its own
            flag because ``_scatter_back`` must NOT report it ``converged_mask
            = True`` the way every other row leaving ``still_active`` is --
            see ``_scatter_back``.
    """

    coord: torch.Tensor
    energy: torch.Tensor
    fmax: torch.Tensor
    still_active: torch.Tensor
    smallest_fmax: torch.Tensor
    oscillating_count: torch.Tensor
    non_finite: torch.Tensor


def _step_active_subset(
    state: dict[str, Any],
    optimizer: FIRE,
    active_idx: torch.Tensor,
    smallest_fmax0: torch.Tensor,
    opttol: float,
    patience: int,
) -> _StepResult:
    """Take one FIRE step over the still-active molecules.

    Gathers the active rows with ``index_select`` (no sync), evaluates the model,
    applies the force-convergence and oscillation criteria, steps the optimizer
    and subsets the optimizer's own state. Mutates ``optimizer`` in place;
    everything else is returned for ``_scatter_back`` to write.

    Args:
        state: Optimization state dictionary. Read, not written.
        optimizer: The FIRE optimizer, whose per-molecule state is subset here.
        active_idx: int64 row indices of still-active molecules, ascending.
        smallest_fmax0: Full-batch running force minimum, ``(batch, 1)``.
        opttol: Force convergence tolerance in eV/Angstrom.
        patience: Steps without force decrease before dropping as oscillating.

    Returns:
        A ``_StepResult`` aligned with ``active_idx``.
    """
    coord = state["coord"].index_select(0, active_idx)
    numbers = state["numbers"].index_select(0, active_idx)
    charges = state["charges"].index_select(0, active_idx)
    # The multiplicities ride along with the charges, selected the same way, so
    # a molecule's spin cannot drift onto another row as the active set shrinks.
    mults = state["mults"]
    mults_sub = None if mults is None else mults.index_select(0, active_idx)
    atom_mask_subset = state["atom_mask"].index_select(0, active_idx)
    smallest_fmax = smallest_fmax0.index_select(0, active_idx)
    oscillating_count = state["oscillating_count"].index_select(0, active_idx)

    coord.requires_grad_(True)
    # atom_mask goes to the model too, not just to the force reduction below:
    # an adapter that has to flatten a padded batch (AIMNet2) needs to know
    # which slots are real, and deriving that from a species sentinel is not
    # reliable.
    # `spin_kwargs` states the convention: a singlet is never passed, so an
    # all-singlet bucket calls `forward_batched` exactly as it always did.
    e, f = state["nn"].forward_batched(
        coord,
        numbers,
        charges,
        atom_mask=atom_mask_subset,
        **spin_kwargs(mults_sub),
    )  # Key step to calculate all energies and forces.
    coord.requires_grad_(False)

    # Zero forces on padded atom slots so convergence is independent of how the
    # model treats ghost atoms. atom_mask is True for real atoms. Deriving this
    # from a sentinel value (numbers == species_pad) broke for any model whose
    # species_pad collides with a real index. Masking before the
    # optimizer step also keeps padded atoms from drifting.
    #
    # `.detach()` HERE, not only on `stepped` below (issue #22): `f` is what
    # `optimizer(coord, f)` folds into FIRE's own persistent velocity state
    # (`self.v`, set in `fire_optimizer.py`), which survives across steps
    # rather than being rebuilt fresh each call. Production adapters already
    # return detached forces, so this is a no-op for them -- but a
    # nonconforming third-party adapter whose forces still carried a grad
    # graph would have grown that graph into `self.v` on every step, one
    # `optimizer(coord, f)` call our own detach on `stepped` below never
    # touches, since `self.v` is optimizer-internal state, not the returned
    # geometry.
    pad_mask = ~atom_mask_subset.unsqueeze(-1)
    f = f.detach().masked_fill(pad_mask, 0.0)
    # Norm is the length of each force vector; the max over atoms is the
    # per-molecule convergence measure.
    fmax = f.norm(dim=-1).max(dim=-1)[0]

    # A molecule whose energy OR forces came back non-finite is
    # finished: it took no FIRE step (folded into `not_converged_post1`
    # below, so `coord` stays at the pre-step geometry) and is retired from
    # the active set, but it is NOT "converged" -- `_scatter_back` reads
    # `non_finite` separately to keep that distinction, because
    # `~still_active` alone means converged there for every other reason a
    # row leaves the active set (oscillation included).
    #
    # `forward_batched`'s `tolerate_non_finite=True` already turns a
    # non-finite row into a NaN-energy, zero-force placeholder before this
    # point (`BatchedEnergyForce._non_finite_placeholder`), so `fmax` above is
    # already 0 for such a row and `fmax > opttol` would already be False --
    # the explicit `& finite` term below is not load-bearing for THAT
    # placeholder, but makes the exclusion a property of the output itself
    # rather than an accident of what the placeholder's forces happen to be.
    #
    # Checking `f` too (not energy alone) is defense in depth, not dead code:
    # every shipped adapter's `forward` already rejects a non-finite force
    # via `_validate_outputs` before this method ever sees it (so a finite
    # energy with non-finite forces is unreachable through any adapter
    # Auto3D ships), but nothing in the `ModelAdapter` Protocol enforces that
    # for a third-party adapter -- see its `forward` docstring. Without this
    # term, such a row would have `fmax` be NaN, `fmax > opttol` false (IEEE
    # 754: any comparison against NaN is false) and leave `still_active`, yet
    # `non_finite` would stay False and `_scatter_back` would report it
    # `converged_mask=True` -- a false convergence. `.flatten(1).all(dim=1)`
    # reduces every atom/axis to one bool per molecule with no host sync,
    # like `torch.isfinite(e.detach())` above.
    finite = torch.isfinite(e.detach()) & torch.isfinite(f.detach()).flatten(1).all(dim=1)
    non_finite = ~finite

    # The force-convergence test runs BEFORE the FIRE step, and must stay there.
    # Otherwise a structure would take one more FIRE step after the force that
    # declared it converged, so `Converged` would describe the pre-step
    # geometry while the `fmax` that `n_steps` recomputes at the end describes
    # the post-step one -- both written onto the same record, so a consumer
    # filtering on `fmax <= opt_tol` and one filtering on `Converged == "True"`
    # get different sets from one file (measured at up to 6.9x the tolerance
    # on a stiff harmonic potential; a soft test case hides it entirely).
    not_converged_post1 = (fmax > opttol) & finite
    # Detach the optimizer's own OUTPUT (the stepped geometry) so the next
    # step starts from a leaf tensor -- `coord`'s graph history from THIS
    # step's `forward_batched`/FIRE-step call must not carry into the next
    # one. This is now the full story, not merely the claim: `f`'s detach
    # above already keeps a nonconforming adapter's graph out of FIRE's
    # persistent `self.v`, so this detach only has coord's own step to worry
    # about, and the loop is robust to both (otherwise the next
    # `requires_grad_` would error, or `self.v` would grow a graph forever).
    #
    # A CUDA out-of-memory here is NOT a `_run_in_sub_batches` forward
    # failure -- that halving loop has already returned by this point -- so
    # it would otherwise surface as a bare CUDA error with no actionable
    # next step. Converted to the same `OptimizationError` a single molecule
    # that OOMs at batch size 1 already gets: exit 7 under `auto3d optimize`
    # and `opt_geometry`, but under `auto3d run` the per-chunk worker
    # (`orchestration/workflow_workers.py`) logs it and skips the chunk
    # instead of exiting (the per-chunk handler is revisited in a later PR).
    # `from exc` chains the original CUDA message either way, so the
    # allocation numbers (which the fixed string below does not repeat)
    # still reach the log.
    try:
        stepped = optimizer(coord, f).detach()
    except RuntimeError as exc:
        if not is_oom(exc):
            raise
        raise OptimizationError(
            f"out of memory during the FIRE step ({exc}); lower "
            "--batchsize-atoms (or --memory under auto3d run)"
        ) from exc
    # A structure that has just met the force criterion keeps the geometry its
    # force was measured at; only the ones still moving take the step.
    #
    # Structures leaving the active set as oscillating are stepped like any
    # other: they are reported `Converged=False`, so no consistency is claimed
    # for them, and n_steps' end-of-function recompute makes their `fmax` match
    # their coordinates regardless.
    coord = torch.where(not_converged_post1.view(-1, 1, 1), stepped, coord)

    # Update the running force minimum and the oscillation counter. Both are
    # per-molecule elementwise updates that need no index at all, so they are
    # `torch.where` rather than masked assignment.
    #
    # `torch.where`, NOT `torch.minimum`: `<` is False for NaN, so the masked
    # assignment this replaced *kept* the previous smallest_fmax when a
    # molecule's force went NaN, whereas `minimum` propagates the NaN and would
    # poison that molecule's oscillation tracking for the rest of the run.
    # `_validate_outputs` should make NaN unreachable through the adapters, but
    # "should be unreachable" is not a reason to change semantics.
    fmax_col = fmax.reshape(-1, 1)
    fmax_reduced = (fmax_col < smallest_fmax).reshape(
        -1,
    )
    smallest_fmax = torch.where(fmax_reduced.unsqueeze(-1), fmax_col, smallest_fmax)
    # Reduced -> reset to 0; not reduced -> increment. This is one `where` in
    # place of "zero the reduced entries, then add ~reduced", whose ordering was
    # load-bearing: a reduced molecule was zeroed and then incremented by False.
    oscillating_count = torch.where(
        fmax_reduced, torch.zeros_like(oscillating_count), oscillating_count + 1
    )
    not_oscillating = oscillating_count < patience

    # Combine the convergence criteria. An `& ~energy_converged` term stood
    # here until 3.0.0; `energy_converged` required `fmax < opttol` while
    # `not_converged_post1` is `fmax > opttol`, so the term was the identity
    # of `&` wherever it was consulted and false-dominated elsewhere -- it
    # could never change an outcome, including at the `fmax == opttol`
    # boundary where both comparisons are false.
    still_active = not_converged_post1 & not_oscillating

    # Second nonzero of the step: `still_active` is indexed within the active
    # subset, not the full batch, so it cannot reuse `active_idx`. FIRE.clean
    # takes an int64 index precisely so this is one sync instead of four.
    optimizer.clean(torch.nonzero(still_active, as_tuple=True)[0])

    return _StepResult(
        coord=coord,
        energy=e.detach(),
        fmax=fmax,
        still_active=still_active,
        smallest_fmax=smallest_fmax,
        oscillating_count=oscillating_count,
        non_finite=non_finite,
    )


def _scatter_back(
    state: dict[str, Any],
    active_idx: torch.Tensor,
    smallest_fmax0: torch.Tensor,
    result: _StepResult,
    istep: int,
) -> None:
    """Write one step's results back into the full-batch state tensors.

    Every write reuses ``active_idx``, so they cost no synchronization.
    ``index_copy_`` requires the source dtype to match the destination exactly
    (it will not cast, in either direction), so each source is cast at the call
    site -- which is also the only reason a custom NNP returning float64 forces
    works here.

    Args:
        state: Optimization state dictionary, mutated in place.
        active_idx: int64 row indices the results correspond to.
        smallest_fmax0: Full-batch running force minimum, mutated in place.
        result: The values returned by ``_step_active_subset``.
        istep: The 1-based number of the step these results came from, which
            is what ``state["converged_step"]`` records for a row leaving the
            active set here.
    """
    # Converged structures are excluded from every subsequent step. A row
    # leaving `still_active` is normally reported converged (`~still_active`)
    # -- that is also how an oscillation-dropped row is marked, with
    # `batchopt` distinguishing the two downstream via `oscillating_count`.
    # A non-finite row must NOT take that path: `& ~result.non_finite` is
    # what keeps `converged_mask` False for it, rather than True
    # with the failure visible only in a separate flag nobody who reads
    # `converged_mask` alone would see.
    left_active = (~result.still_active) & (~result.non_finite)
    state["converged_mask"].index_copy_(
        0, active_idx, left_active.to(state["converged_mask"].dtype)
    )
    # The step a row left the active set, -1 while it is still active. A row
    # dropped for oscillation leaves the active set too and is recorded here;
    # `oscillating_count` tells the two apart downstream. A row retired
    # non-finite is the one exception, left at -1 on the same grounds as its
    # `converged_mask=False` above: it reached no geometry a step count would
    # describe, and `non_finite` is what reports it.
    #
    # Writing -1 back for a row that is still active is not a read-modify-write
    # of an unknown value, it restates the one value such a row can hold: a row
    # is in `active_idx` only while `~converged_mask & ~non_finite`, and a step
    # is stamped here exactly where `converged_mask` becomes True, so a row
    # arriving in this call still carries the -1 it was allocated with. That
    # makes the index_select of the old column unnecessary.
    state["converged_step"].index_copy_(
        0,
        active_idx,
        torch.where(
            left_active, torch.full_like(active_idx, istep), torch.full_like(active_idx, -1)
        ),
    )
    state["fmax"].index_copy_(0, active_idx, result.fmax.to(state["fmax"].dtype))
    state["energy"].index_copy_(0, active_idx, result.energy.to(state["energy"].dtype))
    state["coord"].index_copy_(0, active_idx, result.coord.to(state["coord"].dtype))
    smallest_fmax0.index_copy_(0, active_idx, result.smallest_fmax.to(smallest_fmax0.dtype))
    state["oscillating_count"].index_copy_(
        0, active_idx, result.oscillating_count.to(state["oscillating_count"].dtype)
    )
    # Persisted so `n_steps` can exclude this row from every later
    # `active_idx` (via `~state["non_finite"]`) without relying on
    # `converged_mask`, which is deliberately NOT set True for it above.
    state["non_finite"].index_copy_(0, active_idx, result.non_finite.to(state["non_finite"].dtype))


def _recompute_final_energy_and_fmax(state: dict[str, Any]) -> None:
    """Re-evaluate energy and fmax at the final reported geometry, for finite rows only.

    Energy and fmax stored during the loop are evaluated at the *pre*-step
    geometry, while the stored coordinates are post-step (the loop always takes
    one FIRE step after measuring forces). Recompute both once at the end so
    ``state['energy']`` and ``state['fmax']`` correspond to the reported
    ``state['coord']``. The adapters differentiate internally for forces, so
    grad must be enabled.

    A row already flagged ``state["non_finite"]`` is EXCLUDED from
    this recompute: its geometry is frozen at the exact pre-failure
    point that produced the ``NumericalError`` the first time, so including
    it would deterministically re-bisect and re-placeholder it -- paying the
    bisection cost a second time and firing ``BatchedEnergyForce``'s non-finite
    warning a second time for no new information. Its
    ``state["energy"]``/``state["fmax"]`` already hold the NaN-energy,
    zero-force placeholder ``_scatter_back`` wrote during the loop, and are
    left untouched by only ``index_copy_``-ing the finite rows back.

    Args:
        state: Optimization state dictionary, mutated in place.
    """
    finite_idx = torch.nonzero(~state["non_finite"], as_tuple=True)[0]
    if finite_idx.numel() == 0:
        # Every row in this bucket is non-finite: nothing left to recompute,
        # and forward_batched -> _run_in_sub_batches would have an empty
        # `remaining` to torch.cat over if called anyway.
        return
    final_coord = state["coord"].index_select(0, finite_idx).detach().clone().requires_grad_(True)
    numbers = state["numbers"].index_select(0, finite_idx)
    charges = state["charges"].index_select(0, finite_idx)
    mults = state["mults"]
    mults_sub = None if mults is None else mults.index_select(0, finite_idx)
    atom_mask = state["atom_mask"].index_select(0, finite_idx)
    e_final, f_final = state["nn"].forward_batched(
        final_coord,
        numbers,
        charges,
        atom_mask=atom_mask,
        **spin_kwargs(mults_sub),
    )
    e_detached = e_final.detach()
    # Zero padded-atom force slots before finiteness checking and reduction,
    # matching `_step_active_subset`, so reported fmax and finiteness are
    # independent of how the model treats ghost atoms. atom_mask is True for
    # real atoms.
    f_detached = f_final.detach().masked_fill(~atom_mask.unsqueeze(-1), 0.0)
    finite_final = torch.isfinite(e_detached) & torch.isfinite(f_detached).flatten(1).all(dim=1)
    non_finite_final = ~finite_final

    nan_energy = torch.full_like(e_detached, float("nan"))
    energy_out = torch.where(finite_final, e_detached, nan_energy)
    state["energy"].index_copy_(0, finite_idx, energy_out.to(state["energy"].dtype))

    fmax_raw = f_detached.norm(dim=-1).max(dim=-1)[0]
    nan_fmax = torch.full_like(fmax_raw, float("nan"))
    fmax_out = torch.where(finite_final, fmax_raw, nan_fmax)
    state["fmax"].index_copy_(0, finite_idx, fmax_out.to(state["fmax"].dtype))

    state["non_finite"].index_copy_(0, finite_idx, non_finite_final.to(state["non_finite"].dtype))
    prev_converged = state["converged_mask"].index_select(0, finite_idx)
    state["converged_mask"].index_copy_(
        0, finite_idx, (prev_converged & finite_final).to(state["converged_mask"].dtype)
    )
    if "converged_step" in state:
        prev_step = state["converged_step"].index_select(0, finite_idx)
        state["converged_step"].index_copy_(
            0,
            finite_idx,
            torch.where(finite_final, prev_step, torch.full_like(prev_step, -1)),
        )


def n_steps(
    state: dict[str, Any],
    n: int,
    opttol: float,
    patience: int,
    atom_mask: torch.Tensor | None = None,
    progress_cb: Callable[[dict], None] | None = None,
    fire_constants: str = "auto3d",
) -> None:
    """Run n optimization steps for each input structure.

    Only non-converged structures are modified at each step. n_steps does not
    change input conformer order.

    A structure leaves the active set for one of two reasons:
    1. Force convergence: maximum force at or below opttol
    2. Oscillation detection: drops structures that don't improve for patience steps

    There is deliberately no energy-stability criterion. One existed until
    3.0.0 but could never fire: it required ``fmax < opttol``, which is
    exactly the condition under which the force criterion has already stopped
    the structure, so the term was the identity of ``&`` at every element (see
    ``test_convergence_outcome_never_depends_on_energy_stability``).

    The per-step work is split across ``_step_active_subset`` (gather, model,
    criteria, FIRE step) and ``_scatter_back`` (the writes), both driven by a
    single ``torch.nonzero`` of the active set -- see the module docstring for
    why that matters and what it costs.

    Args:
        state: Optimization state dictionary containing:
            - numbers: Atomic numbers, shape (batch, n_atoms)
            - charges: Molecular charges, shape (batch,)
            - mults: 1D tensor (batch,) of spin multiplicities, or None when
              every molecule is a singlet -- in which case the keyword is not
              passed to the model wrapper at all
            - coord: Coordinates, shape (batch, n_atoms, 3)
            - nn: Neural network model wrapper (BatchedEnergyForce)
            - converged_mask: Boolean convergence mask, shape (batch,)
            - fmax: Maximum force per molecule, shape (batch,)
            - energy: Energy per molecule, shape (batch,)
        n: Maximum number of optimization steps.
        opttol: Force convergence tolerance in eV/Angstrom.
        patience: Number of steps without force decrease before dropping a structure
            as oscillating.
        atom_mask: Boolean mask, shape (batch, n_atoms), True for real atoms and
            False for padded (ghost) atom slots. Forces on padded slots are
            zeroed before the force-convergence reduction so convergence does
            not depend on how the model treats padded atoms. Stored into
            ``state['atom_mask']`` and subset alongside ``numbers``/``coord``
            each step. Deriving this mask from a species sentinel value
            (``numbers == species_pad``) breaks whenever a custom NNP's
            padding value collides with a real species index -- the exact
            convention Auto3D itself uses for ANI2xt, where 0 is hydrogen.
            Defaults to None, which is a no-op (every atom
            treated as real) for unpadded batches or any caller that omits it.
        progress_cb: Optional callback invoked every 10 steps and once at the
            end with a dict of step/total/converged/dropped/active counts.
        fire_constants: Name of the FIRE constant set to run
            (``Auto3D.foundation.constants.FIRE_CONSTANT_SETS``). Defaults to
            the set every release has run, so an omitted keyword is the
            shipped optimizer; the other set exists for
            ``benchmarks/measure_fire_constants.py``. A name no set answers to
            raises ``ValueError``.

    Besides the keys it reads, this allocates three of its own in ``state``:
    ``oscillating_count``, ``non_finite`` and ``converged_step`` (full-batch
    int64, the step at which each row left the active set and -1 for a row
    that never did).
    """
    numbers = state["numbers"]
    coord = state["coord"]

    if atom_mask is None:
        atom_mask = torch.ones_like(numbers, dtype=torch.bool)
    state["atom_mask"] = atom_mask

    # Validate input state tensors before processing
    _validate_state(state)

    # Checked here as well as in `OptimizationConfig.__post_init__`, because a
    # caller handing `ensemble_opt` a hand-written param dict never passes
    # through that class: without this the name would surface as a bare
    # KeyError from the subscript below, naming neither the argument nor the
    # names it accepts.
    if fire_constants not in FIRE_CONSTANT_SETS:
        raise ValueError(
            f"fire_constants must be one of {sorted(FIRE_CONSTANT_SETS)}, got {fire_constants!r}"
        )

    # The constants come from the named set, never from literals here: the
    # defaults of `FIRE.__init__` are the "auto3d" set, so this spelling and
    # the bare `FIRE(coord)` it replaced build the same optimizer.
    optimizer = FIRE(coord, **FIRE_CONSTANT_SETS[fire_constants])

    # The following two terms are used to detect oscillating conformers.
    # Allocated directly on `coord.device` (issue #24): the previous spelling
    # built a numpy array, materialized it as a CPU tensor, and only then
    # moved it to the target device -- a numpy allocation plus a host-to-device
    # copy for what is, on CUDA, a single fill instruction the device can do
    # itself. `torch.full` needs neither the intermediate array nor the
    # `.to()`; dtype (float32, via `torch.float`) and shape (`len(coord), 1`)
    # are unchanged.
    #
    # Seeded at +inf, not a hardcoded finite sentinel: a finite
    # sentinel like the old 999.0 is only "larger than any real fmax" by
    # assumption, and a first-step fmax that happened to exceed it (an
    # unconverged, far-from-equilibrium starting geometry) made
    # `fmax_col < smallest_fmax` False below, incrementing
    # `oscillating_count` on step one for a molecule that had not taken a
    # single step yet. +inf is larger than every finite measurement, so the
    # very first fmax is always a reduction.
    smallest_fmax0 = torch.full(
        (len(coord), 1), float("inf"), dtype=torch.float, device=coord.device
    )
    # Integer step counter: only ever compared to `patience` and reset to zero,
    # so use torch.long rather than float for a quantity that is conceptually
    # an integer count.
    state["oscillating_count"] = torch.zeros(len(coord), dtype=torch.long, device=coord.device)
    # True once a row's energy has come back non-finite; see
    # `_scatter_back`. Allocated here, beside `oscillating_count`, for the
    # same reason: nothing before the loop can produce one.
    state["non_finite"] = torch.zeros(len(coord), dtype=torch.bool, device=coord.device)
    # The step each row left the active set, -1 for a row still active (and so
    # for every row that never leaves). Written by `_scatter_back`; read by
    # `benchmarks/measure_fire_constants.py`, which compares two constant sets
    # by how many steps each conformer needed. Not part of `ensemble_opt`'s
    # return, whose key set its callers pin.
    state["converged_step"] = torch.full((len(coord),), -1, dtype=torch.long, device=coord.device)

    istep = 0  # Initialize in case loop doesn't execute (n=0)
    # Plain range, not tqdm. A bar over `range(1, n+1)` measures the *step
    # budget*, which is not the work: a run that converges at step 300 of 2000
    # showed 15% and then disappeared, and a run where nothing converged
    # marched confidently to 100%. It also wrote carriage returns into stderr
    # unconditionally -- tqdm only auto-disables on `disable=None`, so every
    # redirected log and CI transcript collected the control characters too.
    # Real progress is reported by `print_stats` (every 10% of the budget) and
    # by the `progress_cb` events below, both of which carry converged/active/
    # dropped counts rather than a step ratio.
    for istep in range(1, n + 1):
        # `~state["non_finite"]` is required here, not merely defensive:
        # `_scatter_back` deliberately leaves `converged_mask` False for a
        # non-finite row, so without this term `not_converged`
        # would stay True for it forever and `active_idx` would reselect it
        # every remaining step -- re-running the model on an unchanged,
        # already-failed geometry for the rest of the budget.
        not_converged = (
            ~state["converged_mask"] & ~state["non_finite"]
        )  # Essential tracker handle, size fixed
        # Stop optimization if all structures converged. The all-converged check
        # `not not_converged.any()` forces a GPU->CPU sync, so throttle it to
        # every 10 steps. `not_converged` itself is still recomputed every step
        # because the loop body subsets the batch with it below.
        if istep % 10 == 0 and not not_converged.any():
            break

        # THE one sync of the gather half of the step. Its int64 result is
        # reused by six index_select reads and six index_copy_ writes; the
        # boolean-mask spelling would have paid a nonzero() for each of the
        # twelve. Indices come out ascending, so gathered row order -- and
        # therefore every downstream reduction -- is unchanged.
        active_idx = torch.nonzero(not_converged, as_tuple=True)[0]
        # On non-throttle steps we may reach here after every molecule has
        # converged (the .any() break only runs every 10 steps). Stepping then
        # would feed a zero-length batch through the model, so bail out first.
        # `numel()` on the nonzero result is host-side metadata that the nonzero
        # already made available, so this guard adds no further sync.
        if active_idx.numel() == 0:
            break

        result = _step_active_subset(state, optimizer, active_idx, smallest_fmax0, opttol, patience)
        _scatter_back(state, active_idx, smallest_fmax0, result, istep)

        # Print stats every 10% of steps (avoid division by zero for small n)
        if n >= 10 and (istep % (n // 10)) == 0:
            print_stats(state, patience)

        # Live-progress event for the CLI display, on the same 10-step cadence
        # as the throttled sync above.
        if istep % 10 == 0:
            _emit_progress(state, patience, progress_cb, istep)

    # Final event so the display reflects the converged end state.
    _emit_progress(state, patience, progress_cb, istep)

    _recompute_final_energy_and_fmax(state)

    if istep == (n):
        logger.info("Reaching maximum optimization step:")
    else:
        logger.info(f"Optimization finished at step {istep}:")
    print_stats(state, patience)
