"""First-class in-memory and SDF drivers for batched optimization and single-point energy."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import torch
from rdkit import Chem

from Auto3D.domain.multiplicity import drawn_closed_shell_but_open_shell
from Auto3D.domain.properties import (
    clear_prop,
    get_mol_id,
    set_converged,
    set_energy_from_ev,
    set_fmax,
    set_mol_id,
    set_opt_failed,
    set_oscillating,
)
from Auto3D.domain.stereo import apply_optimized_coords
from Auto3D.engines.batch_opt.engine import optimize_batch
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import StepperFactory, create_stepper
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.constants import DEFAULT_BATCH_ATOMS
from Auto3D.foundation.events import (
    EventSink,
    ItemProgressEvent,
    ProgressEvent,
    RunEvent,
    StageId,
)
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.properties import PropertyKey
from Auto3D.io.records import record_name
from Auto3D.io.sdf import classify_sdf, write_sdf_atomic

logger = get_logger(__name__)

DEFAULT_BUCKET_MAX_COUNT: Final[int] = 1024
DEFAULT_BUCKET_SIZE_FACTOR: Final[float] = 4.0

__all__ = [
    "DEFAULT_BUCKET_MAX_COUNT",
    "DEFAULT_BUCKET_SIZE_FACTOR",
    "make_size_buckets",
    "optimize_mols",
    "optimize_sdf",
    "single_point_mols",
]


def make_size_buckets(
    mols: Sequence[Chem.Mol],
    *,
    max_count: int = DEFAULT_BUCKET_MAX_COUNT,
    size_factor: float = DEFAULT_BUCKET_SIZE_FACTOR,
) -> list[list[int]]:
    """Group molecule indices into size-homogeneous buckets for low-waste padded batching.

    Sorts indices ascending by atom count and opens a new bucket whenever adding a
    molecule would exceed ``max_count`` or ``size_factor`` times the bucket's smallest
    molecule. Every index ``0..len(mols)-1`` appears in exactly one bucket.
    """
    if isinstance(max_count, bool) or not isinstance(max_count, int) or max_count < 1:
        raise ValueError(f"max_count must be an integer >= 1, got {max_count!r}.")
    if (
        isinstance(size_factor, bool)
        or not isinstance(size_factor, (int, float))
        or not math.isfinite(size_factor)
        or size_factor < 1.0
    ):
        raise ValueError(f"size_factor must be finite and >= 1.0, got {size_factor!r}.")

    order = sorted(range(len(mols)), key=lambda i: mols[i].GetNumAtoms())
    buckets: list[list[int]] = []
    cur: list[int] = []
    cur_min = 0
    for idx in order:
        n_atoms = mols[idx].GetNumAtoms()
        if cur and (len(cur) >= max_count or n_atoms > size_factor * cur_min):
            buckets.append(cur)
            cur = []
        if not cur:
            cur_min = n_atoms
        cur.append(idx)
    if cur:
        buckets.append(cur)
    return buckets


def _resolve_device_label(
    potential: Potential,
    device: str | torch.device | None = None,
) -> str:
    if device is not None:
        text = str(device).strip()
        if text:
            return text
    pot_device = getattr(potential, "device", None)
    return str(pot_device) if pot_device is not None else ""


def _emit_event(sink: EventSink | None, event: RunEvent) -> None:
    if sink is None:
        return
    try:
        sink(event)
    except Exception:
        logger.debug(
            "Event sink raised while handling %s; ignoring.",
            type(event).__name__,
            exc_info=True,
        )


def _emit_progress_cb(
    progress_cb: Callable[[ProgressEvent], None] | None,
    event: ProgressEvent,
) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(event)
    except Exception:
        logger.debug("Progress callback raised; ignoring.", exc_info=True)


def _warn_open_shell_advisories(
    bucket_mols: Sequence[Chem.Mol],
    batch: MolecularBatch,
    *,
    noted_open_shell: bool,
    noted_drawn_closed: bool,
) -> tuple[bool, bool]:
    """Emit at most one open-shell info notice and one closed-shell-drawn warning per run."""
    if not noted_open_shell and batch.mults is not None:
        noted_open_shell = True
        logger.info(
            "Open-shell records detected; per-molecule spin multiplicity is passed to the "
            "potential (spin-aware models use it; closed-shell models treat them as singlets)."
        )

    if not noted_drawn_closed:
        if batch.mults is None:
            has_hidden_open_shell = any(drawn_closed_shell_but_open_shell(m) for m in bucket_mols)
        else:
            mults_host: list[float] = batch.mults.cpu().tolist()
            has_hidden_open_shell = any(
                mult == 1.0 and drawn_closed_shell_but_open_shell(m)
                for m, mult in zip(bucket_mols, mults_host, strict=True)
            )
        if has_hidden_open_shell:
            noted_drawn_closed = True
            logger.warning(
                "Species drawn closed-shell with an open-shell ground state (e.g. O=O) detected; "
                "multiplicity 1 is used unless the molecule's '%s' property is set.",
                PropertyKey.MULTIPLICITY.value,
            )

    return noted_open_shell, noted_drawn_closed


def optimize_mols(
    mols: Sequence[Chem.Mol],
    potential: Potential,
    config: OptimizationConfig | None = None,
    *,
    evaluator: BatchedEvaluator | None = None,
    copy: bool = True,
    stepper_factory: StepperFactory | None = None,
    progress_cb: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
    progress_every: int = 10,
    job_index: int = 0,
    device_label: str | None = None,
) -> list[Chem.Mol]:
    """Optimize 3D RDKit molecules in size-homogeneous buckets, returning exact input order."""
    if not mols:
        return []

    cfg = OptimizationConfig() if config is None else config
    effective_stepper_factory = (
        stepper_factory
        if stepper_factory is not None
        else create_stepper(cfg.optimizer, **cfg.options)
    )

    work_mols = [Chem.Mol(m) for m in mols] if copy else list(mols)
    total_all = len(work_mols)

    eval_ = (
        evaluator
        if evaluator is not None
        else BatchedEvaluator(
            potential,
            batch_atoms=cfg.batch_atoms if cfg.batch_atoms is not None else DEFAULT_BATCH_ATOMS,
        )
    )

    buckets = make_size_buckets(work_mols)
    n_buckets = len(buckets)
    effective_device = _resolve_device_label(potential, device_label)
    logger.info(
        "Optimizing %d 3D conformer(s) in %d size bucket(s) (max_steps=%d)",
        total_all,
        n_buckets,
        cfg.max_steps,
    )

    energies: list[float] = [float("nan")] * total_all
    fmaxs: list[float] = [float("nan")] * total_all
    converged_flags: list[bool] = [False] * total_all
    oscillating_flags: list[bool] = [False] * total_all
    non_finite_flags: list[bool] = [False] * total_all
    coords_out: list[list[list[float]] | None] = [None] * total_all

    noted_open_shell = False
    noted_drawn_closed = False

    has_progress_listener = progress_cb is not None or on_event is not None
    done_total = 0
    done_converged = 0
    done_dropped = 0
    done_non_finite = 0

    for bucket_idx, bucket in enumerate(buckets, start=1):
        bucket_mols = [work_mols[i] for i in bucket]
        batch = MolecularBatch.from_mols(bucket_mols, potential, potential.device)
        noted_open_shell, noted_drawn_closed = _warn_open_shell_advisories(
            bucket_mols,
            batch,
            noted_open_shell=noted_open_shell,
            noted_drawn_closed=noted_drawn_closed,
        )

        bucket_progress_cb: Callable[[ProgressEvent], None] | None = None
        if has_progress_listener:
            remaining_future = total_all - done_total - len(bucket)

            def _emit_chunk_progress(
                ev: ProgressEvent,
                *,
                _done_conv: int = done_converged,
                _done_drop: int = done_dropped,
                _done_nf: int = done_non_finite,
                _remaining_future: int = remaining_future,
                _bucket_idx: int = bucket_idx,
            ) -> None:
                conv = _done_conv + ev.converged
                drop = _done_drop + ev.dropped
                nf = _done_nf + ev.non_finite
                chunk_ev = ProgressEvent(
                    job=job_index,
                    step=ev.step,
                    total=total_all,
                    converged=conv,
                    dropped=drop,
                    active=_remaining_future + ev.active,
                    non_finite=nf,
                    device=effective_device,
                    bucket=_bucket_idx,
                    n_buckets=n_buckets,
                    max_steps=cfg.max_steps,
                    median_fmax=ev.median_fmax,
                    stage=StageId.OPTIMIZE.value,
                )
                _emit_progress_cb(progress_cb, chunk_ev)
                _emit_event(on_event, chunk_ev)

            bucket_progress_cb = _emit_chunk_progress

        res = optimize_batch(
            batch,
            eval_,
            cfg,
            stepper_factory=effective_stepper_factory,
            progress_cb=bucket_progress_cb,
            progress_every=progress_every,
            job_index=job_index,
            device_label=effective_device,
            bucket_idx=bucket_idx,
            n_buckets=n_buckets,
        )
        b_coords: list[list[list[float]]] = res.coords.cpu().tolist()
        b_energies: list[float] = res.energies.cpu().tolist()
        b_fmaxs: list[float] = res.fmax.cpu().tolist()
        b_conv: list[bool] = res.converged.cpu().tolist()
        b_osc: list[bool] = res.oscillating.cpu().tolist()
        b_nf: list[bool] = res.non_finite.cpu().tolist()

        done_total += len(bucket)
        done_converged += sum(b_conv)
        done_dropped += sum(b_osc)
        done_non_finite += sum(b_nf)

        for local_i, orig_i in enumerate(bucket):
            n_atoms = work_mols[orig_i].GetNumAtoms()
            coords_out[orig_i] = b_coords[local_i][:n_atoms]
            energies[orig_i] = b_energies[local_i]
            fmaxs[orig_i] = b_fmaxs[local_i]
            converged_flags[orig_i] = b_conv[local_i]
            oscillating_flags[orig_i] = b_osc[local_i]
            non_finite_flags[orig_i] = b_nf[local_i]

    n_stereo_changed = 0
    non_finite_ids: list[str] = []

    for idx, mol in enumerate(work_mols):
        name = record_name(mol)
        if name and get_mol_id(mol) is None:
            set_mol_id(mol, name)

        if non_finite_flags[idx]:
            set_converged(mol, False)
            set_opt_failed(mol, "non_finite_energy")
            for prop in (PropertyKey.E_HARTREE, PropertyKey.FMAX_EV_A, PropertyKey.OSCILLATING):
                clear_prop(mol, prop)
            non_finite_ids.append(name or f"record {idx}")
        else:
            set_energy_from_ev(mol, energies[idx])
            set_fmax(mol, fmaxs[idx])
            set_converged(mol, converged_flags[idx])
            if oscillating_flags[idx]:
                set_oscillating(mol, True)
            else:
                clear_prop(mol, PropertyKey.OSCILLATING)
            clear_prop(mol, PropertyKey.OPT_FAILED)

        mol_coords = coords_out[idx]
        assert mol_coords is not None
        if not apply_optimized_coords(mol, mol_coords):
            n_stereo_changed += 1

    if n_stereo_changed:
        logger.warning(
            "%d conformer(s) changed stereochemistry during optimization and will be excluded "
            "from selection.",
            n_stereo_changed,
        )
    if non_finite_ids:
        logger.warning(
            "%d conformer(s) had a non-finite energy/force and are marked %s=False "
            "(%s=non_finite_energy): %s.",
            len(non_finite_ids),
            PropertyKey.CONVERGED.value,
            PropertyKey.OPT_FAILED.value,
            non_finite_ids,
        )

    return work_mols


def single_point_mols(
    mols: Sequence[Chem.Mol],
    potential: Potential,
    *,
    batch_atoms: int = DEFAULT_BATCH_ATOMS,
    evaluator: BatchedEvaluator | None = None,
    copy: bool = True,
    progress_cb: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
    job_index: int = 0,
    device_label: str | None = None,
) -> list[Chem.Mol]:
    """Compute single-point energies via ``BatchedEvaluator.energies()`` (no forces/backward)."""
    if not mols:
        return []

    work_mols = [Chem.Mol(m) for m in mols] if copy else list(mols)
    total_all = len(work_mols)
    eval_ = (
        evaluator if evaluator is not None else BatchedEvaluator(potential, batch_atoms=batch_atoms)
    )
    buckets = make_size_buckets(work_mols)
    n_buckets = len(buckets)
    effective_device = _resolve_device_label(potential, device_label)

    energies_ev: list[float] = [float("nan")] * total_all
    noted_open_shell = False
    noted_drawn_closed = False
    completed = 0

    for bucket_idx, bucket in enumerate(buckets, start=1):
        bucket_mols = [work_mols[i] for i in bucket]
        batch = MolecularBatch.from_mols(bucket_mols, potential, potential.device)
        noted_open_shell, noted_drawn_closed = _warn_open_shell_advisories(
            bucket_mols,
            batch,
            noted_open_shell=noted_open_shell,
            noted_drawn_closed=noted_drawn_closed,
        )
        e_host: list[float] = eval_.energies(batch).cpu().tolist()
        for local_i, orig_i in enumerate(bucket):
            energies_ev[orig_i] = e_host[local_i]

        completed += len(bucket)
        if on_event is not None:
            _emit_event(
                on_event,
                ItemProgressEvent(
                    stage=StageId.ENERGY,
                    completed=completed,
                    total=total_all,
                    succeeded=completed,
                    detail=f"bucket {bucket_idx}/{n_buckets}" if n_buckets > 1 else "",
                ),
            )
        if progress_cb is not None:
            _emit_progress_cb(
                progress_cb,
                ProgressEvent(
                    job=job_index,
                    step=bucket_idx,
                    total=total_all,
                    converged=completed,
                    dropped=0,
                    active=total_all - completed,
                    non_finite=0,
                    device=effective_device,
                    bucket=bucket_idx,
                    n_buckets=n_buckets,
                    max_steps=n_buckets,
                    median_fmax=None,
                    stage=StageId.ENERGY.value,
                ),
            )

    for mol, energy_ev in zip(work_mols, energies_ev, strict=True):
        set_energy_from_ev(mol, energy_ev)

    return work_mols


def optimize_sdf(
    in_path: Path | str,
    out_path: Path | str,
    potential: Potential,
    config: OptimizationConfig | None = None,
    *,
    evaluator: BatchedEvaluator | None = None,
    stepper_factory: StepperFactory | None = None,
    progress_cb: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
    progress_every: int = 10,
    job_index: int = 0,
    device_label: str | None = None,
) -> bool:
    """Classify ``in_path`` in one pass, optimize usable conformers, and write ``out_path`` atomically.

    Returns ``False`` without creating or modifying ``out_path`` if ``in_path`` is missing,
    empty, or contains zero usable records.
    """
    src = Path(in_path)
    if not src.exists():
        logger.warning("Input file %s does not exist. Skipping optimization.", src)
        return False
    if src.stat().st_size == 0:
        logger.warning("Input file %s is empty. Skipping optimization.", src)
        return False

    classified = classify_sdf(src)
    for skipped in classified.skipped:
        logger.warning(
            "Skipping SDF record %d (%r): %s.",
            skipped.index,
            skipped.name,
            skipped.reason,
        )
    if not classified.kept:
        logger.warning("No usable molecules in %s. Skipping optimization.", src)
        return False

    optimized = optimize_mols(
        [rec.mol for rec in classified.kept],
        potential,
        config,
        evaluator=evaluator,
        copy=False,
        stepper_factory=stepper_factory,
        progress_cb=progress_cb,
        on_event=on_event,
        progress_every=progress_every,
        job_index=job_index,
        device_label=device_label,
    )
    write_sdf_atomic(out_path, optimized)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return True
