"""First-class in-memory and SDF drivers for batched optimization and single-point energy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import torch
from rdkit import Chem

from Auto3D.domain.multiplicity import drawn_closed_shell_but_open_shell
from Auto3D.domain.properties import (
    E_TOT_PROP,
    FMAX_PROP,
    OPT_FAILED_PROP,
    set_converged,
    set_e_hartree_from_ev,
    set_e_tot_from_ev,
)
from Auto3D.domain.stereo import apply_optimized_coords
from Auto3D.engines.batch_opt.engine import ProgressSnapshot, optimize_batch
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import StepperFactory
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.constants import DEFAULT_BATCH_ATOMS
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name
from Auto3D.io.sdf import classify_sdf, write_sdf_atomic

logger = get_logger(__name__)

DEFAULT_BUCKET_MAX_COUNT: Final[int] = 1024
DEFAULT_BUCKET_SIZE_FACTOR: Final[float] = 4.0
_DROPPED_OSCILLATING_PROP: Final[str] = "Dropped_Oscillating"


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
    if max_count < 1:
        raise ValueError(f"max_count must be >= 1, got {max_count}.")
    if size_factor < 1.0:
        raise ValueError(f"size_factor must be >= 1.0, got {size_factor}.")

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
                "multiplicity 1 is used unless the molecule's 'multiplicity' property is set."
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
    progress_cb: Callable[[ProgressSnapshot], None] | None = None,
) -> list[Chem.Mol]:
    """Optimize 3D RDKit molecules in size-homogeneous buckets, returning exact input order."""
    if not mols:
        return []

    cfg = OptimizationConfig() if config is None else config
    work_mols = [Chem.Mol(m) for m in mols] if copy else list(mols)
    n_mols = len(work_mols)

    eval_ = (
        evaluator
        if evaluator is not None
        else BatchedEvaluator(
            potential,
            batch_atoms=cfg.batch_atoms if cfg.batch_atoms is not None else DEFAULT_BATCH_ATOMS,
        )
    )

    buckets = make_size_buckets(work_mols)
    logger.info(
        "Optimizing %d 3D conformer(s) in %d size bucket(s) (max_steps=%d)",
        n_mols,
        len(buckets),
        cfg.max_steps,
    )

    energies: list[float] = [float("nan")] * n_mols
    fmaxs: list[float] = [float("nan")] * n_mols
    converged_flags: list[bool] = [False] * n_mols
    oscillating_flags: list[bool] = [False] * n_mols
    non_finite_flags: list[bool] = [False] * n_mols
    coords_out: list[list[list[float]] | None] = [None] * n_mols

    noted_open_shell = False
    noted_drawn_closed = False

    for bucket in buckets:
        bucket_mols = [work_mols[i] for i in bucket]
        batch = MolecularBatch.from_mols(bucket_mols, potential, potential.device)
        noted_open_shell, noted_drawn_closed = _warn_open_shell_advisories(
            bucket_mols,
            batch,
            noted_open_shell=noted_open_shell,
            noted_drawn_closed=noted_drawn_closed,
        )

        res = optimize_batch(
            batch,
            eval_,
            cfg,
            stepper_factory=stepper_factory,
            progress_cb=progress_cb,
        )
        b_coords: list[list[list[float]]] = res.coords.cpu().tolist()
        b_energies: list[float] = res.energies.cpu().tolist()
        b_fmaxs: list[float] = res.fmax.cpu().tolist()
        b_conv: list[bool] = res.converged.cpu().tolist()
        b_osc: list[bool] = res.oscillating.cpu().tolist()
        b_nf: list[bool] = res.non_finite.cpu().tolist()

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
        if name and not mol.HasProp("ID"):
            mol.SetProp("ID", name)

        if non_finite_flags[idx]:
            set_converged(mol, False)
            mol.SetProp(OPT_FAILED_PROP, "non_finite_energy")
            for prop in (E_TOT_PROP, FMAX_PROP, _DROPPED_OSCILLATING_PROP):
                if mol.HasProp(prop):
                    mol.ClearProp(prop)
            non_finite_ids.append(name or f"record {idx}")
        else:
            set_e_tot_from_ev(mol, energies[idx])
            mol.SetProp(FMAX_PROP, str(fmaxs[idx]))
            set_converged(mol, converged_flags[idx])
            mol.SetProp(_DROPPED_OSCILLATING_PROP, str(oscillating_flags[idx]))
            if mol.HasProp(OPT_FAILED_PROP):
                mol.ClearProp(OPT_FAILED_PROP)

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
            "%d conformer(s) had a non-finite energy/force and are marked Converged=False "
            "(%s=non_finite_energy): %s.",
            len(non_finite_ids),
            OPT_FAILED_PROP,
            non_finite_ids,
        )

    return work_mols


def single_point_mols(
    mols: Sequence[Chem.Mol],
    potential: Potential,
    *,
    batch_atoms: int = DEFAULT_BATCH_ATOMS,
    copy: bool = True,
) -> list[Chem.Mol]:
    """Compute single-point energies via ``BatchedEvaluator.energies()`` (no forces/backward)."""
    if not mols:
        return []

    work_mols = [Chem.Mol(m) for m in mols] if copy else list(mols)
    evaluator = BatchedEvaluator(potential, batch_atoms=batch_atoms)
    buckets = make_size_buckets(work_mols)

    energies_ev: list[float] = [float("nan")] * len(work_mols)
    noted_open_shell = False
    noted_drawn_closed = False

    for bucket in buckets:
        bucket_mols = [work_mols[i] for i in bucket]
        batch = MolecularBatch.from_mols(bucket_mols, potential, potential.device)
        noted_open_shell, noted_drawn_closed = _warn_open_shell_advisories(
            bucket_mols,
            batch,
            noted_open_shell=noted_open_shell,
            noted_drawn_closed=noted_drawn_closed,
        )
        e_host: list[float] = evaluator.energies(batch).cpu().tolist()
        for local_i, orig_i in enumerate(bucket):
            energies_ev[orig_i] = e_host[local_i]

    for mol, energy_ev in zip(work_mols, energies_ev, strict=True):
        set_e_hartree_from_ev(mol, energy_ev)
        set_e_tot_from_ev(mol, energy_ev)

    return work_mols


def optimize_sdf(
    in_path: Path | str,
    out_path: Path | str,
    potential: Potential,
    config: OptimizationConfig | None = None,
    *,
    evaluator: BatchedEvaluator | None = None,
    stepper_factory: StepperFactory | None = None,
    progress_cb: Callable[[ProgressSnapshot], None] | None = None,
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
    )
    write_sdf_atomic(out_path, optimized)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return True
