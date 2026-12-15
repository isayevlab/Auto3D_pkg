"""File-based and true zero-disk in-memory conformer pipeline stages."""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from rdkit import Chem

from Auto3D.domain.filtering import ConformerFilter
from Auto3D.domain.ranking import rank_conformers, rank_sdf, selector_from_config
from Auto3D.engines.batch_opt.driver import optimize_mols, optimize_sdf
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import StepperFactory
from Auto3D.engines.isomers.registry import create_isomer_backend, create_tautomer_backend
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.foundation.config import Auto3DConfig, OptimizationConfig
from Auto3D.foundation.events import (
    AdvisoryEvent,
    EventSink,
    ItemProgressEvent,
    ProgressEvent,
    RunEvent,
    StageEvent,
    StageId,
    StageStatus,
)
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
from Auto3D.io.results import FailedRecord
from Auto3D.orchestration.resources import ComputeBudget
from Auto3D.orchestration.workspace import ChunkPaths, ChunkWorkspace

logger = get_logger(__name__)

__all__ = [
    "emit_event",
    "load_potential_stage",
    "resolve_opt_config",
    "run_in_memory_pipeline",
    "run_isomer_file_stage",
    "run_optimize_rank_file_stage",
    "run_tautomer_file_stage",
]


def emit_event(on_event: EventSink | None, event: RunEvent) -> None:
    """Deliver ``event`` to ``on_event`` if provided, isolating sink errors."""
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        logger.debug(
            "Event sink raised while handling %s; ignoring.",
            type(event).__name__,
            exc_info=True,
        )


def resolve_opt_config(config: Auto3DConfig, budget: ComputeBudget) -> OptimizationConfig:
    """Materialize absolute ``batch_atoms`` into ``OptimizationConfig`` without mutating config."""
    if config.optimization.batch_atoms is not None:
        return config.optimization
    return config.optimization.with_overrides(batch_atoms=budget.batch_atoms)


def load_potential_stage(
    config: Auto3DConfig,
    device_str: str,
    *,
    job_index: int = 0,
    on_event: EventSink | None = None,
    allow_unsafe_pickle: bool = False,
) -> Potential:
    """Apply :class:`TorchConfig`, resolve ``device_str``, and load ``config.potential``."""
    from Auto3D.engines.potentials.registry import create_potential
    from Auto3D.engines.torch_config import (
        TorchConfig,
        apply_torch_config,
        resolve_single_device,
    )

    started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.MODEL_LOAD,
            status=StageStatus.RUNNING,
            job=job_index,
            device=device_str,
            detail=config.potential,
        ),
    )
    try:
        apply_torch_config(TorchConfig.from_compute_config(config.compute))
        device = resolve_single_device(device_str)
        potential = create_potential(
            config.potential,
            device,
            offline=config.compute.offline,
            compile_model=config.compute.compile_model,
            allow_unsafe_pickle=allow_unsafe_pickle,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.MODEL_LOAD,
                status=StageStatus.FAILED,
                job=job_index,
                device=device_str,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.MODEL_LOAD,
            status=StageStatus.COMPLETED,
            job=job_index,
            device=str(potential.device),
            detail=config.potential,
            elapsed_seconds=time.monotonic() - started,
        ),
    )
    return potential


def run_tautomer_file_stage(
    chunk: ChunkPaths,
    config: Auto3DConfig,
    *,
    job_index: int = 0,
    on_event: EventSink | None = None,
) -> Path:
    """Enumerate tautomers for a chunk file when enabled, returning the path for isomer stage."""
    if not config.tautomers.enabled:
        return chunk.input_path
    if detect_input_format(chunk.input_path) != "smi":
        raise ConfigurationError(
            "Tautomer enumeration on files requires a '.smi' input file, "
            f"got {chunk.input_path.suffix!r}."
        )

    started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.TAUTOMERS,
            status=StageStatus.RUNNING,
            job=job_index,
            detail=chunk.input_path.name,
        ),
    )
    logger.info("Enumerating tautomers for %s...", chunk.input_path.name)
    try:
        backend = create_tautomer_backend(config.tautomers.backend)
        out_path = backend.run_file(
            chunk.input_path,
            chunk.tautomer_path,
            config.tautomers,
            expand_cleared_stereo=not config.isomers.enumerate_stereo,
            on_event=on_event,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.TAUTOMERS,
                status=StageStatus.FAILED,
                job=job_index,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        raise

    logger.info("Tautomers saved to %s.", out_path)
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.TAUTOMERS,
            status=StageStatus.COMPLETED,
            job=job_index,
            detail=out_path.name,
            elapsed_seconds=time.monotonic() - started,
        ),
    )
    return out_path


def run_isomer_file_stage(
    in_path: Path,
    chunk: ChunkPaths,
    config: Auto3DConfig,
    *,
    job_index: int = 0,
    on_event: EventSink | None = None,
) -> Path:
    """Enumerate stereoisomers and embed 3D conformers from ``in_path`` into ``chunk.isomer_sdf``."""
    started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.ISOMERS,
            status=StageStatus.RUNNING,
            job=job_index,
            detail=in_path.name,
        ),
    )
    try:
        backend = create_isomer_backend(config.isomers.backend)
        out_path = backend.run_file(
            in_path,
            chunk.isomer_sdf,
            config.isomers,
            rmsd_tol=config.selection.rmsd_tol,
            on_event=on_event,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.ISOMERS,
                status=StageStatus.FAILED,
                job=job_index,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.ISOMERS,
            status=StageStatus.COMPLETED,
            job=job_index,
            detail=out_path.name,
            elapsed_seconds=time.monotonic() - started,
        ),
    )
    return out_path


def run_optimize_rank_file_stage(
    chunk: ChunkPaths,
    potential: Potential,
    evaluator: BatchedEvaluator,
    config: Auto3DConfig,
    *,
    job_index: int,
    opt_config: OptimizationConfig | None = None,
    conformer_filter: ConformerFilter | None = None,
    stepper_factory: StepperFactory | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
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
    device_label = str(potential.device)

    opt_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.OPTIMIZE,
            status=StageStatus.RUNNING,
            job=job_index,
            device=device_label,
        ),
    )
    try:
        wrote_output = optimize_sdf(
            chunk.isomer_sdf,
            chunk.optimized_sdf,
            potential,
            effective_opt,
            evaluator=evaluator,
            stepper_factory=stepper_factory,
            progress_cb=on_progress,
            on_event=on_event,
            job_index=job_index,
            device_label=device_label,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.OPTIMIZE,
                status=StageStatus.FAILED,
                job=job_index,
                device=device_label,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - opt_started,
            ),
        )
        raise

    if not wrote_output or not chunk.optimized_sdf.exists():
        logger.warning(
            "job%d: no optimized structures were produced; skipping ranking for this chunk.",
            job_index,
        )
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.OPTIMIZE,
                status=StageStatus.SKIPPED,
                job=job_index,
                device=device_label,
                detail="no usable structures",
                elapsed_seconds=time.monotonic() - opt_started,
            ),
        )
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.RANK,
                status=StageStatus.SKIPPED,
                job=job_index,
                device=device_label,
                detail="no optimized structures",
            ),
        )
        ChunkWorkspace.archive_or_cleanup(chunk, keep_intermediates=config.keep_intermediates)
        return None

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.OPTIMIZE,
            status=StageStatus.COMPLETED,
            job=job_index,
            device=device_label,
            elapsed_seconds=time.monotonic() - opt_started,
        ),
    )

    rank_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.RANK,
            status=StageStatus.RUNNING,
            job=job_index,
            device=device_label,
        ),
    )
    selector = selector_from_config(config.selection)
    try:
        ranking = rank_sdf(
            chunk.optimized_sdf,
            chunk.ranked_sdf,
            selector,
            overwrite=True,
            conformer_filter=conformer_filter,
            rmsd_tol=config.selection.rmsd_tol,
            duplicate_energy_tol=potential.spec.capabilities.duplicate_energy_tol,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.RANK,
                status=StageStatus.FAILED,
                job=job_index,
                device=device_label,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - rank_started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.RANK,
            status=StageStatus.COMPLETED,
            job=job_index,
            device=device_label,
            completed=len(ranking.selected),
            total=ranking.n_input_records,
            elapsed_seconds=time.monotonic() - rank_started,
        ),
    )
    ChunkWorkspace.archive_or_cleanup(chunk, keep_intermediates=config.keep_intermediates)
    return chunk.ranked_sdf


def run_in_memory_pipeline(
    records: Sequence[MolRecord],
    config: Auto3DConfig,
    *,
    potential: Potential,
    evaluator: BatchedEvaluator,
    conformer_filter: ConformerFilter | None = None,
    stepper_factory: StepperFactory | None = None,
    on_progress: Callable[[ProgressEvent], None] | None = None,
    on_event: EventSink | None = None,
) -> tuple[list[Chem.Mol], list[FailedRecord]]:
    """Run the complete conformer workflow directly on RDKit ``Mol`` objects without disk I/O."""
    selector = selector_from_config(config.selection)
    if not records:
        return [], []

    device_label = str(potential.device)
    strip_tautomers = config.tautomers.enabled
    expected_ids: list[str] = []
    source_indices: dict[str, int] = {}
    failure_info: dict[str, tuple[str, str]] = {}
    active_records: list[MolRecord] = []
    dummy_ids: list[str] = []

    for rec in records:
        name = rec.name.strip() or record_name(rec.mol, fallback=f"mol_{rec.index}")
        expected_ids.append(name)
        source_indices.setdefault(name, rec.index)
        if has_dummy_atoms(rec.mol):
            dummy_ids.append(name)
            failure_info.setdefault(name, ("dummy_atoms", StageId.PREFLIGHT.value))
            continue
        copy_mol = Chem.Mol(rec.mol)
        copy_mol.SetProp("_Name", name)
        active_records.append(MolRecord(mol=copy_mol, name=name, index=rec.index))

    if dummy_ids:
        listed = ", ".join(dummy_ids[:5]) + (
            f", ... ({len(dummy_ids) - 5} more)" if len(dummy_ids) > 5 else ""
        )
        msg = f"{len(dummy_ids)} record(s) contain dummy atoms and will be skipped: {listed}"
        logger.warning("%s", msg, extra={"_auto3d_advisory_emitted": True})
        emit_event(
            on_event,
            AdvisoryEvent(level="WARNING", message=msg, source=__name__, job=1),
        )

    isomer_input: list[MolRecord]
    if config.tautomers.enabled:
        taut_started = time.monotonic()
        total_taut = len(active_records)
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.TAUTOMERS,
                status=StageStatus.RUNNING,
                job=1,
                total=total_taut,
            ),
        )
        try:
            taut_backend = create_tautomer_backend(config.tautomers.backend)
            expand_cleared = not config.isomers.enumerate_stereo
            isomer_input = []
            taut_succeeded = 0
            taut_failed = 0
            for idx, rec in enumerate(active_records, start=1):
                tauts = taut_backend.enumerate(
                    rec.mol,
                    config.tautomers,
                    name=rec.name,
                    expand_cleared_stereo=expand_cleared,
                    on_event=None,
                )
                if not tauts:
                    taut_failed += 1
                    failure_info.setdefault(
                        rec.name,
                        ("tautomer_enumeration_failed", StageId.TAUTOMERS.value),
                    )
                    emit_event(
                        on_event,
                        ItemProgressEvent(
                            stage=StageId.TAUTOMERS,
                            completed=idx,
                            total=total_taut,
                            succeeded=taut_succeeded,
                            failed=taut_failed,
                            current_id=rec.name,
                            detail="no tautomers generated",
                        ),
                    )
                    continue
                taut_succeeded += 1
                for taut_idx, taut_mol in enumerate(tauts, start=1):
                    taut_name = f"{rec.name}@taut{taut_idx}"
                    taut_mol.SetProp("_Name", taut_name)
                    isomer_input.append(
                        MolRecord(mol=taut_mol, name=taut_name, index=len(isomer_input))
                    )
                emit_event(
                    on_event,
                    ItemProgressEvent(
                        stage=StageId.TAUTOMERS,
                        completed=idx,
                        total=total_taut,
                        succeeded=taut_succeeded,
                        failed=taut_failed,
                        current_id=rec.name,
                        detail=f"{len(tauts)} tautomer(s)",
                    ),
                )
        except BaseException as exc:
            emit_event(
                on_event,
                StageEvent(
                    stage=StageId.TAUTOMERS,
                    status=StageStatus.FAILED,
                    job=1,
                    detail=f"{type(exc).__name__}: {exc}",
                    elapsed_seconds=time.monotonic() - taut_started,
                ),
            )
            raise
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.TAUTOMERS,
                status=StageStatus.COMPLETED,
                job=1,
                completed=len(isomer_input),
                total=total_taut,
                elapsed_seconds=time.monotonic() - taut_started,
            ),
        )
    else:
        isomer_input = active_records

    iso_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.ISOMERS,
            status=StageStatus.RUNNING,
            job=1,
            total=len(isomer_input),
        ),
    )
    try:
        # Honor config.isomers (including config.isomers.parallel) directly without overwriting.
        isomer_backend = create_isomer_backend(config.isomers.backend)
        embedded_records = list(
            isomer_backend.generate(
                isomer_input,
                config.isomers,
                rmsd_tol=config.selection.rmsd_tol,
                on_event=on_event,
            )
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.ISOMERS,
                status=StageStatus.FAILED,
                job=1,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - iso_started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.ISOMERS,
            status=StageStatus.COMPLETED,
            job=1,
            completed=len(embedded_records),
            total=len(isomer_input),
            elapsed_seconds=time.monotonic() - iso_started,
        ),
    )

    embedded_base_ids: set[str] = set()
    for rec in embedded_records:
        sp = species_id(rec.name)
        embedded_base_ids.add(strip_taut_suffix(sp) if strip_tautomers else sp)
    for rec in active_records:
        if rec.name not in embedded_base_ids:
            failure_info.setdefault(rec.name, ("embedding_failed", StageId.ISOMERS.value))

    if not embedded_records:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.OPTIMIZE,
                status=StageStatus.SKIPPED,
                job=1,
                device=device_label,
                detail="no embedded conformers",
            ),
        )
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.RANK,
                status=StageStatus.SKIPPED,
                job=1,
                device=device_label,
                detail="no embedded conformers",
            ),
        )
        return [], [
            FailedRecord(
                id=mol_id,
                reason=failure_info.get(mol_id, ("embedding_failed", StageId.ISOMERS.value))[0],
                stage=failure_info.get(mol_id, ("embedding_failed", StageId.ISOMERS.value))[1],
                source_index=source_indices.get(mol_id),
            )
            for mol_id in dict.fromkeys(expected_ids)
        ]

    effective_opt = (
        config.optimization
        if config.optimization.batch_atoms is not None
        else config.optimization.with_overrides(batch_atoms=evaluator.batch_atoms)
    )
    opt_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.OPTIMIZE,
            status=StageStatus.RUNNING,
            job=1,
            device=device_label,
            total=len(embedded_records),
        ),
    )
    try:
        optimized = optimize_mols(
            [rec.mol for rec in embedded_records],
            potential,
            effective_opt,
            evaluator=evaluator,
            copy=False,
            stepper_factory=stepper_factory,
            progress_cb=on_progress,
            on_event=on_event,
            job_index=1,
            device_label=device_label,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.OPTIMIZE,
                status=StageStatus.FAILED,
                job=1,
                device=device_label,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - opt_started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.OPTIMIZE,
            status=StageStatus.COMPLETED,
            job=1,
            device=device_label,
            completed=len(optimized),
            total=len(embedded_records),
            elapsed_seconds=time.monotonic() - opt_started,
        ),
    )

    rank_started = time.monotonic()
    emit_event(
        on_event,
        StageEvent(
            stage=StageId.RANK,
            status=StageStatus.RUNNING,
            job=1,
            device=device_label,
            total=len(optimized),
        ),
    )
    try:
        ranking = rank_conformers(
            optimized,
            selector,
            conformer_filter=conformer_filter,
            rmsd_tol=config.selection.rmsd_tol,
            duplicate_energy_tol=potential.spec.capabilities.duplicate_energy_tol,
            strip_suffixes=True,
        )
    except BaseException as exc:
        emit_event(
            on_event,
            StageEvent(
                stage=StageId.RANK,
                status=StageStatus.FAILED,
                job=1,
                device=device_label,
                detail=f"{type(exc).__name__}: {exc}",
                elapsed_seconds=time.monotonic() - rank_started,
            ),
        )
        raise

    emit_event(
        on_event,
        StageEvent(
            stage=StageId.RANK,
            status=StageStatus.COMPLETED,
            job=1,
            device=device_label,
            completed=len(ranking.selected),
            total=ranking.n_input_records,
            elapsed_seconds=time.monotonic() - rank_started,
        ),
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
            reason, stage = failure_info.get(
                mol_id,
                ("no_converged_conformers", StageId.RANK.value),
            )
            failures.append(
                FailedRecord(
                    id=mol_id,
                    reason=reason,
                    stage=stage,
                    source_index=source_indices.get(mol_id),
                )
            )

    return ordered_selected, failures
