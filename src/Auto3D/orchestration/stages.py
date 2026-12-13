"""Composable file-based and true zero-disk in-memory conformer pipeline stages."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from rdkit import Chem

from Auto3D.domain.ranking import EnergyWindow, Selector, TopK, rank_conformers, rank_sdf
from Auto3D.engines.batch_opt.driver import optimize_mols, optimize_sdf
from Auto3D.engines.batch_opt.engine import ProgressSnapshot
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.isomers.registry import create_isomer_backend, create_tautomer_backend
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import Auto3DConfig, OptimizationConfig, SelectionConfig
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import (
    MolRecord,
    detect_input_format,
    has_dummy_atoms,
    record_name,
    species_id,
    strip_taut_suffix,
)
from Auto3D.io.results import FailedRecord, ProgressEvent
from Auto3D.orchestration.resources import ComputeBudget
from Auto3D.orchestration.workspace import ChunkPaths, ChunkWorkspace

logger = get_logger(__name__)

InT = TypeVar("InT", contravariant=True)
OutT = TypeVar("OutT", covariant=True)


@dataclass(frozen=True, slots=True)
class StageContext:
    """Shared immutable execution context passed across composable pipeline stages."""

    config: Auto3DConfig
    budget: ComputeBudget
    opt_config: OptimizationConfig
    workspace: ChunkPaths | None = None
    device: str = "cpu"
    potential: Potential | None = None
    evaluator: BatchedEvaluator | None = None
    on_progress: Callable[[ProgressEvent], None] | None = None
    job_index: int = 0


class Stage(Protocol[InT, OutT]):
    """Protocol implemented by composable pipeline stages."""

    name: str

    def run(self, data: InT, ctx: StageContext) -> OutT: ...


def build_selector(selection: SelectionConfig) -> Selector:
    """Validate and materialize a :class:`SelectionConfig` into :data:`Selector`."""
    selection.require()
    if selection.k is not None:
        return TopK(selection.k)
    assert selection.window is not None
    return EnergyWindow(selection.window)


def resolve_opt_config(config: Auto3DConfig, budget: ComputeBudget) -> OptimizationConfig:
    """Materialize absolute ``batch_atoms`` into ``OptimizationConfig`` without mutating config."""
    if config.optimization.batch_atoms is not None:
        return config.optimization
    return config.optimization.with_overrides(batch_atoms=budget.batch_atoms)


def _adapt_progress(
    on_progress: Callable[[ProgressEvent], None] | None,
    job_index: int,
) -> Callable[[ProgressSnapshot], None] | None:
    if on_progress is None:
        return None

    def _cb(snap: ProgressSnapshot) -> None:
        try:
            on_progress(
                ProgressEvent(
                    job=job_index,
                    step=snap.step,
                    total=snap.total,
                    converged=snap.converged,
                    dropped=snap.dropped,
                    active=snap.active,
                )
            )
        except Exception:
            logger.debug("Progress callback failed on job %d", job_index, exc_info=True)

    return _cb


def run_tautomer_file_stage(chunk: ChunkPaths, config: Auto3DConfig) -> Path:
    """Enumerate tautomers for a chunk file when enabled, returning the path for isomer stage."""
    if not config.tautomers.enumerate:
        return chunk.input_path
    if detect_input_format(chunk.input_path) != "smi":
        raise ConfigurationError(
            "Tautomer enumeration on files requires a '.smi' input file, "
            f"got {chunk.input_path.suffix!r}."
        )

    logger.info("Enumerating tautomers for %s...", chunk.input_path.name)
    backend = create_tautomer_backend(config.tautomers.engine)
    out_path = backend.run_file(
        chunk.input_path,
        chunk.tautomer_path,
        config.tautomers,
        expand_cleared_stereo=not config.isomers.enumerate,
    )
    logger.info("Tautomers saved to %s.", out_path)
    return out_path


def run_isomer_file_stage(in_path: Path, chunk: ChunkPaths, config: Auto3DConfig) -> Path:
    """Enumerate stereoisomers and embed 3D conformers from ``in_path`` into ``chunk.isomer_sdf``."""
    backend = create_isomer_backend(config.isomers.engine)
    return backend.run_file(
        in_path,
        chunk.isomer_sdf,
        config.isomers,
        rmsd_tol=config.selection.rmsd_tol,
    )


def run_optimize_rank_file_stage(
    chunk: ChunkPaths,
    potential: Potential,
    evaluator: BatchedEvaluator,
    config: Auto3DConfig,
    *,
    job_index: int,
    opt_config: OptimizationConfig | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
) -> Path | None:
    """Optimize, rank, and clean up/archive one chunk workspace; return ``ranked_sdf`` or ``None``."""
    effective_opt = (
        opt_config
        if opt_config is not None
        else (
            config.optimization
            if config.optimization.batch_atoms is not None
            else config.optimization.with_overrides(batch_atoms=evaluator.batch_atoms)
        )
    )
    progress_cb = _adapt_progress(on_progress, job_index)
    wrote_output = optimize_sdf(
        chunk.isomer_sdf,
        chunk.optimized_sdf,
        potential,
        effective_opt,
        evaluator=evaluator,
        progress_cb=progress_cb,
    )
    if not wrote_output or not chunk.optimized_sdf.exists():
        logger.warning(
            "job%d: no optimized structures were produced; skipping ranking for this chunk.",
            job_index,
        )
        ChunkWorkspace.archive_or_cleanup(chunk, keep_intermediates=config.keep_intermediates)
        return None

    selector = build_selector(config.selection)
    rank_sdf(
        chunk.optimized_sdf,
        chunk.ranked_sdf,
        selector,
        overwrite=True,
        rmsd_tol=config.selection.rmsd_tol,
        duplicate_energy_tol=potential.spec.capabilities.duplicate_energy_tol,
    )
    ChunkWorkspace.archive_or_cleanup(chunk, keep_intermediates=config.keep_intermediates)
    return chunk.ranked_sdf


def run_in_memory_pipeline(
    records: Sequence[MolRecord],
    config: Auto3DConfig,
    *,
    potential: Potential,
    evaluator: BatchedEvaluator,
    parallel_embedding: bool = False,
    on_progress: Callable[[ProgressEvent], None] | None = None,
) -> tuple[list[Chem.Mol], list[FailedRecord]]:
    """Run the complete conformer workflow directly on RDKit ``Mol`` objects without disk I/O."""
    selector = build_selector(config.selection)
    if not records:
        return [], []

    strip_tautomers = config.tautomers.enumerate
    expected_ids: list[str] = []
    failure_reasons: dict[str, str] = {}
    active_records: list[MolRecord] = []
    dummy_ids: list[str] = []

    for rec in records:
        name = rec.name.strip() or record_name(rec.mol, fallback=f"mol_{rec.index}")
        expected_ids.append(name)
        if has_dummy_atoms(rec.mol):
            dummy_ids.append(name)
            failure_reasons.setdefault(name, "dummy_atoms")
            continue
        copy_mol = Chem.Mol(rec.mol)
        copy_mol.SetProp("_Name", name)
        active_records.append(MolRecord(mol=copy_mol, name=name, index=rec.index))

    if dummy_ids:
        logger.warning(
            "%d record(s) contain dummy atoms and will be skipped: %s",
            len(dummy_ids),
            ", ".join(dummy_ids[:5])
            + (f", ... ({len(dummy_ids) - 5} more)" if len(dummy_ids) > 5 else ""),
        )

    isomer_input: list[MolRecord]
    if config.tautomers.enumerate:
        taut_backend = create_tautomer_backend(config.tautomers.engine)
        expand_cleared = not config.isomers.enumerate
        isomer_input = []
        for rec in active_records:
            tauts = taut_backend.enumerate(
                rec.mol,
                config.tautomers,
                name=rec.name,
                expand_cleared_stereo=expand_cleared,
            )
            if not tauts:
                failure_reasons.setdefault(rec.name, "tautomer_enumeration_failed")
                continue
            for taut_idx, taut_mol in enumerate(tauts, start=1):
                taut_name = f"{rec.name}@taut{taut_idx}"
                taut_mol.SetProp("_Name", taut_name)
                isomer_input.append(
                    MolRecord(mol=taut_mol, name=taut_name, index=len(isomer_input))
                )
    else:
        isomer_input = active_records

    isomer_cfg = config.isomers.with_overrides(parallel=parallel_embedding)
    isomer_backend = create_isomer_backend(isomer_cfg.engine)
    embedded_records = list(
        isomer_backend.generate(
            isomer_input,
            isomer_cfg,
            rmsd_tol=config.selection.rmsd_tol,
        )
    )

    embedded_base_ids: set[str] = set()
    for rec in embedded_records:
        sp = species_id(rec.name)
        embedded_base_ids.add(strip_taut_suffix(sp) if strip_tautomers else sp)
    for rec in active_records:
        if rec.name not in embedded_base_ids:
            failure_reasons.setdefault(rec.name, "embedding_failed")

    if not embedded_records:
        return [], [
            FailedRecord(id=mol_id, reason=failure_reasons.get(mol_id, "embedding_failed"))
            for mol_id in dict.fromkeys(expected_ids)
        ]

    effective_opt = (
        config.optimization
        if config.optimization.batch_atoms is not None
        else config.optimization.with_overrides(batch_atoms=evaluator.batch_atoms)
    )
    optimized = optimize_mols(
        [rec.mol for rec in embedded_records],
        potential,
        effective_opt,
        evaluator=evaluator,
        copy=False,
        progress_cb=_adapt_progress(on_progress, job_index=1),
    )

    ranking = rank_conformers(
        optimized,
        selector,
        rmsd_tol=config.selection.rmsd_tol,
        duplicate_energy_tol=potential.spec.capabilities.duplicate_energy_tol,
        strip_suffixes=True,
    )

    by_base_id: dict[str, list[Chem.Mol]] = defaultdict(list)
    for mol in ranking.selected:
        raw = record_name(mol)
        key = strip_taut_suffix(raw) if strip_tautomers else raw
        by_base_id[key].append(mol)

    ordered_selected: list[Chem.Mol] = []
    seen_order: set[str] = set()
    for mol_id in expected_ids:
        if mol_id in seen_order:
            continue
        seen_order.add(mol_id)
        ordered_selected.extend(by_base_id.pop(mol_id, ()))
    for leftover in by_base_id.values():
        ordered_selected.extend(leftover)

    surviving_ids = {
        strip_taut_suffix(record_name(mol)) if strip_tautomers else record_name(mol)
        for mol in ordered_selected
    }
    failures: list[FailedRecord] = []
    seen_failed: set[str] = set()
    for mol_id in expected_ids:
        if mol_id not in surviving_ids and mol_id not in seen_failed:
            seen_failed.add(mol_id)
            failures.append(
                FailedRecord(
                    id=mol_id,
                    reason=failure_reasons.get(mol_id, "no_converged_conformers"),
                )
            )

    return ordered_selected, failures
