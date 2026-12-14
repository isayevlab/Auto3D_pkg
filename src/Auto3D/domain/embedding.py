"""ETKDGv3 conformer embedding, budget calculation, and serial/parallel dispatch."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Final, cast

from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdMolDescriptors

from Auto3D.domain.geometry import relieve_clash
from Auto3D.foundation.constants import (
    DEFAULT_EMBED_TIMEOUT_S,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RMSD_TOL,
)
from Auto3D.foundation.events import EventSink, ItemProgressEvent, StageId
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.process import exit_when_parent_dies
from Auto3D.io.records import has_dummy_atoms

logger = get_logger(__name__)

CONFORMER_RANDOM_SEED: Final[int] = DEFAULT_RANDOM_SEED
EMBED_TIMEOUT_S: Final[int] = DEFAULT_EMBED_TIMEOUT_S
EMBED_BATCH_SIZE: Final[int] = 100
MAX_CONFORMERS_CAP: Final[int] = 1000
PARALLEL_EMBED_MAX_WORKERS: Final[int] = 32

_CONFORMER_MIN_REQUEST: Final[int] = 16
_CONFORMER_MULTIPLIER: Final[int] = 2
_CONFORMER_ROTATABLE_COEFF: Final[float] = 8.481
_CONFORMER_ROTATABLE_EXP: Final[float] = 1.642

#: Explicit spawn context so worker pools never lock or mutate the global start method.
EMBEDDING_MP_CONTEXT = mp.get_context("spawn")

_PICKLE_OPTIONS: Final[int] = int(
    Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
)


class SpeciesSkipped(Exception):  # noqa: N818 - skip signal across process boundary
    """Raised by an embedding worker when a species is skipped before embedding."""


def calculate_conformer_count(mol: Chem.Mol) -> int:
    """Compute the conformer budget from heavy-atom rotatable bonds (Chan-Morris-Hutchison refit).

    Counts rotatable bonds on ``Chem.RemoveAllHs(mol)`` so SMILES and SDF paths agree
    regardless of explicit or isotope-labeled hydrogens. Floored at 16 for molecules with
    ``>= 2`` heavy atoms (1 for single-atom / H-only species) and capped at 1000.
    """
    num_rotatable = int(rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveAllHs(mol)))
    num_heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    formula_count = int(
        _CONFORMER_MULTIPLIER
        * _CONFORMER_ROTATABLE_COEFF
        * (num_rotatable**_CONFORMER_ROTATABLE_EXP)
    )
    minimum = _CONFORMER_MIN_REQUEST if num_heavy >= 2 else 1
    return min(max(1, minimum, num_heavy, formula_count), MAX_CONFORMERS_CAP)


def available_cpu_count() -> int:
    """Return CPUs available to this process via ``sched_getaffinity`` or ``os.cpu_count``."""
    getter = getattr(os, "sched_getaffinity", None)
    if getter is not None:
        try:
            return max(1, len(getter(0)))
        except OSError:
            pass
    return os.cpu_count() or 1


def resolve_embedding_workers(
    requested: int | None,
    n_species: int,
    *,
    threads_per_worker: int = 1,
) -> int:
    """Resolve worker process count for parallel embedding (always >= 1)."""
    if requested is not None:
        return max(1, requested)
    usable_cores = max(1, available_cpu_count() // max(1, threads_per_worker))
    return max(1, min(usable_cores, n_species, PARALLEL_EMBED_MAX_WORKERS))


def _mol_from_binary(mol_bytes: bytes) -> Chem.Mol:
    """Reconstruct a ``Chem.Mol`` from ``ToBinary`` bytes (RDKit stubs type ``pklString`` as str)."""
    return Chem.Mol(cast(str, mol_bytes))


def _emit_item_progress(
    on_event: EventSink | None,
    *,
    completed: int,
    total: int,
    succeeded: int,
    failed: int,
    skipped: int,
    current_id: str,
    detail: str = "",
) -> None:
    if on_event is None:
        return
    try:
        on_event(
            ItemProgressEvent(
                stage=StageId.ISOMERS,
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                skipped=skipped,
                current_id=current_id,
                detail=detail,
            )
        )
    except Exception:
        logger.debug("Embedding event sink raised; ignoring.", exc_info=True)


def embed_params(
    *,
    n_threads: int,
    prune_rms_thresh: float,
    timeout_s: int = DEFAULT_EMBED_TIMEOUT_S,
    random_seed: int = DEFAULT_RANDOM_SEED,
    clear_confs: bool = True,
    use_random_coords: bool = False,
) -> rdDistGeom.EmbedParameters:
    """Build Auto3D's canonical ``ETKDGv3`` embedding parameters."""
    params = rdDistGeom.ETKDGv3()
    attrs: dict[str, int | float | bool] = {
        "randomSeed": random_seed,
        "numThreads": n_threads,
        "pruneRmsThresh": prune_rms_thresh,
        "onlyHeavyAtomsForRMS": True,
        "useSymmetryForPruning": True,
        "clearConfs": clear_confs,
        "useRandomCoords": use_random_coords,
    }
    if hasattr(params, "timeout"):
        attrs["timeout"] = timeout_s
    else:
        logger.warning(
            "RDKit EmbedParameters has no 'timeout' attribute; slow embeddings are unbounded."
        )
    for attr, value in attrs.items():
        setattr(params, attr, value)
    return params


def _embed_attempt(
    mol: Chem.Mol,
    *,
    n_conformers: int,
    n_threads: int,
    prune_rms_thresh: float,
    timeout_s: int,
    started: float,
    use_random_coords: bool,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> None:
    """Run one ETKDG attempt in deterministic chunks within a shared ``timeout_s`` budget."""
    remaining_confs = n_conformers
    batch_idx = 0
    while remaining_confs > 0:
        batch_size = min(remaining_confs, EMBED_BATCH_SIZE)
        if batch_idx == 0:
            batch_timeout = timeout_s
        else:
            remaining_s = timeout_s - (time.monotonic() - started)
            if remaining_s < 1:
                logger.warning(
                    "ETKDG embedding reached its %d s budget after %d conformer(s) "
                    "across %d batch(es); keeping completed conformers.",
                    timeout_s,
                    mol.GetNumConformers(),
                    batch_idx,
                )
                break
            batch_timeout = min(timeout_s, math.ceil(remaining_s))

        batch_seed = random_seed + batch_idx if random_seed >= 0 else random_seed
        params = embed_params(
            n_threads=n_threads,
            prune_rms_thresh=prune_rms_thresh,
            timeout_s=batch_timeout,
            random_seed=batch_seed,
            clear_confs=batch_idx == 0,
            use_random_coords=use_random_coords,
        )

        ids = rdDistGeom.EmbedMultipleConfs(mol, numConfs=batch_size, params=params)
        if any(cid < 0 for cid in ids):
            if mol.GetNumConformers() > 0:
                logger.warning(
                    "ETKDG batch %d timed out within %d s budget; keeping %d "
                    "conformer(s) from earlier batch(es).",
                    batch_idx,
                    timeout_s,
                    mol.GetNumConformers(),
                )
            break

        if batch_idx == 0 and mol.GetNumConformers() == 0:
            break

        remaining_confs -= batch_size
        batch_idx += 1


def embed_with_retry(
    mol: Chem.Mol,
    *,
    n_conformers: int,
    n_threads: int,
    prune_rms_thresh: float,
    timeout_s: int = DEFAULT_EMBED_TIMEOUT_S,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> int:
    """Embed up to ``n_conformers`` conformers, retrying once with random coordinates on failure.

    Inspects ``mol.GetNumConformers()`` rather than ``len(ids)`` because RDKit returns
    ``[-1]`` on timeout while adding zero conformers. Both attempts share ``timeout_s``.
    """
    started = time.monotonic()
    _embed_attempt(
        mol,
        n_conformers=n_conformers,
        n_threads=n_threads,
        prune_rms_thresh=prune_rms_thresh,
        timeout_s=timeout_s,
        started=started,
        use_random_coords=False,
        random_seed=random_seed,
    )
    if mol.GetNumConformers() == 0:
        remaining = timeout_s - (time.monotonic() - started)
        if remaining < 1:
            logger.debug(
                "First ETKDG attempt embedded nothing and exhausted its %d s budget; not retrying.",
                timeout_s,
            )
            return 0
        retry_timeout = math.ceil(remaining)
        logger.debug(
            "First ETKDG attempt embedded nothing; retrying with random coordinates (%d s left).",
            retry_timeout,
        )
        _embed_attempt(
            mol,
            n_conformers=n_conformers,
            n_threads=n_threads,
            prune_rms_thresh=prune_rms_thresh,
            timeout_s=retry_timeout,
            started=time.monotonic(),
            use_random_coords=True,
            random_seed=random_seed,
        )
    return int(mol.GetNumConformers())


def _embedding_worker_init() -> None:
    """Arm parent-death termination and double-precision coordinate pickling in pool workers."""
    exit_when_parent_dies()
    Chem.SetDefaultPickleProperties(
        Chem.GetDefaultPickleProperties() | Chem.PropertyPickleOptions.CoordsAsDouble
    )


def _embed_single_mol(
    mol: Chem.Mol,
    name: str,
    max_confs: int | None,
    rmsd_tol: float,
    n_threads: int,
    random_seed: int = DEFAULT_RANDOM_SEED,
    embed_timeout_s: int = DEFAULT_EMBED_TIMEOUT_S,
) -> tuple[Chem.Mol, list[tuple[int, str]], int]:
    """Embed and clash-relieve conformers for one ``Chem.Mol``."""
    if has_dummy_atoms(mol):
        raise SpeciesSkipped("contains a dummy atom (atomic number 0)")

    mol_h = Chem.AddHs(mol)
    n_conformers = calculate_conformer_count(mol_h) if max_confs is None else max_confs
    n_embedded = embed_with_retry(
        mol_h,
        n_conformers=n_conformers,
        n_threads=n_threads,
        prune_rms_thresh=rmsd_tol,
        timeout_s=embed_timeout_s,
        random_seed=random_seed,
    )

    clean_name = name.strip()
    surviving: list[tuple[int, str]] = []
    for conf_idx, conf in enumerate(mol_h.GetConformers()):
        cid = int(conf.GetId())
        if relieve_clash(mol_h, cid):
            surviving.append((cid, f"{clean_name}_{conf_idx}"))
    return mol_h, surviving, n_embedded


def _embed_worker(
    mol_bytes: bytes,
    name: str,
    max_confs: int | None,
    rmsd_tol: float,
    n_threads: int,
    random_seed: int = DEFAULT_RANDOM_SEED,
    embed_timeout_s: int = DEFAULT_EMBED_TIMEOUT_S,
) -> tuple[bytes, list[tuple[int, str]], int]:
    """Process-pool worker entrypoint preserving full properties and float64 coordinates."""
    mol = _mol_from_binary(mol_bytes)
    mol_h, surviving, n_embedded = _embed_single_mol(
        mol,
        name,
        max_confs,
        rmsd_tol,
        n_threads,
        random_seed,
        embed_timeout_s,
    )
    return bytes(mol_h.ToBinary(_PICKLE_OPTIONS)), surviving, n_embedded


def _warn_empty_embedding(name: str, n_embedded: int) -> None:
    if n_embedded == 0:
        logger.warning(
            "Embedding produced no conformers for %r; this species is absent from the output.",
            name,
        )
    else:
        logger.warning(
            "%r produced no conformers after clash relief; this species is absent from the output.",
            name,
        )


def embed_molecules(
    items: Sequence[tuple[Chem.Mol, str]],
    *,
    max_confs: int | None = None,
    rmsd_tol: float = DEFAULT_RMSD_TOL,
    threads: int = 4,
    parallel: bool = False,
    parallel_threshold: int = 10,
    parallel_workers: int | None = None,
    random_seed: int = DEFAULT_RANDOM_SEED,
    embed_timeout_s: int = DEFAULT_EMBED_TIMEOUT_S,
    on_event: EventSink | None = None,
) -> Iterator[tuple[Chem.Mol, int, str]]:
    """Embed and clash-relieve conformers for ``(mol, name)`` pairs in submission order.

    Operates directly on ``Chem.Mol`` objects so both SMILES and SDF pipelines share
    the same serial and ``spawn``-parallel embedding implementation. Yields
    ``(mol_with_confs, conf_id, f"{name}_{conf_idx}")`` for every surviving conformer
    and emits :class:`ItemProgressEvent` updates when ``on_event`` is provided.
    """
    if not items:
        return

    total = len(items)
    completed = 0
    succeeded = 0
    failed = 0
    skipped = 0

    use_parallel = parallel and total >= parallel_threshold
    if not use_parallel:
        for mol, name in items:
            try:
                mol_h, surviving, n_embedded = _embed_single_mol(
                    mol,
                    name,
                    max_confs,
                    rmsd_tol,
                    threads,
                    random_seed,
                    embed_timeout_s,
                )
            except SpeciesSkipped as skipped_exc:
                logger.warning("Skipping molecule %r: %s", name, skipped_exc)
                completed += 1
                skipped += 1
                _emit_item_progress(
                    on_event,
                    completed=completed,
                    total=total,
                    succeeded=succeeded,
                    failed=failed,
                    skipped=skipped,
                    current_id=name,
                    detail=str(skipped_exc),
                )
                continue
            except Exception as exc:
                logger.warning("Failed to embed %r: %s: %s", name, type(exc).__name__, exc)
                completed += 1
                failed += 1
                _emit_item_progress(
                    on_event,
                    completed=completed,
                    total=total,
                    succeeded=succeeded,
                    failed=failed,
                    skipped=skipped,
                    current_id=name,
                    detail=f"{type(exc).__name__}: {exc}",
                )
                continue
            if not surviving:
                _warn_empty_embedding(name, n_embedded)
                completed += 1
                failed += 1
                detail = (
                    "no conformers embedded"
                    if n_embedded == 0
                    else "no conformers survived clash relief"
                )
                _emit_item_progress(
                    on_event,
                    completed=completed,
                    total=total,
                    succeeded=succeeded,
                    failed=failed,
                    skipped=skipped,
                    current_id=name,
                    detail=detail,
                )
                continue
            completed += 1
            succeeded += 1
            _emit_item_progress(
                on_event,
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                skipped=skipped,
                current_id=name,
                detail=f"{len(surviving)} conformer(s)",
            )
            for cid, conf_name in surviving:
                yield mol_h, cid, conf_name
        return

    n_workers = resolve_embedding_workers(
        parallel_workers,
        total,
        threads_per_worker=threads,
    )
    logger.info(
        "Using parallel embedding with %d worker processes for %d species.",
        n_workers,
        total,
    )

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=EMBEDDING_MP_CONTEXT,
        initializer=_embedding_worker_init,
    ) as executor:
        futures: list[tuple[Future[tuple[bytes, list[tuple[int, str]], int]], str]] = [
            (
                executor.submit(
                    _embed_worker,
                    bytes(mol.ToBinary(_PICKLE_OPTIONS)),
                    name,
                    max_confs,
                    rmsd_tol,
                    threads,
                    random_seed,
                    embed_timeout_s,
                ),
                name,
            )
            for mol, name in items
        ]
        try:
            for future, name in futures:
                try:
                    mol_bytes, surviving, n_embedded = future.result()
                except BrokenProcessPool as exc:
                    exc.add_note(
                        "Parallel embedding spawns worker processes that re-import the "
                        'calling script. Guard entry points with if __name__ == "__main__": '
                        "or run with parallel=False."
                    )
                    raise
                except SpeciesSkipped as skipped_exc:
                    logger.warning("Skipping molecule %r: %s", name, skipped_exc)
                    completed += 1
                    skipped += 1
                    _emit_item_progress(
                        on_event,
                        completed=completed,
                        total=total,
                        succeeded=succeeded,
                        failed=failed,
                        skipped=skipped,
                        current_id=name,
                        detail=str(skipped_exc),
                    )
                    continue
                except Exception as exc:
                    logger.warning("Failed to embed %r: %s: %s", name, type(exc).__name__, exc)
                    completed += 1
                    failed += 1
                    _emit_item_progress(
                        on_event,
                        completed=completed,
                        total=total,
                        succeeded=succeeded,
                        failed=failed,
                        skipped=skipped,
                        current_id=name,
                        detail=f"{type(exc).__name__}: {exc}",
                    )
                    continue
                if not surviving:
                    _warn_empty_embedding(name, n_embedded)
                    completed += 1
                    failed += 1
                    detail = (
                        "no conformers embedded"
                        if n_embedded == 0
                        else "no conformers survived clash relief"
                    )
                    _emit_item_progress(
                        on_event,
                        completed=completed,
                        total=total,
                        succeeded=succeeded,
                        failed=failed,
                        skipped=skipped,
                        current_id=name,
                        detail=detail,
                    )
                    continue
                completed += 1
                succeeded += 1
                _emit_item_progress(
                    on_event,
                    completed=completed,
                    total=total,
                    succeeded=succeeded,
                    failed=failed,
                    skipped=skipped,
                    current_id=name,
                    detail=f"{len(surviving)} conformer(s)",
                )
                mol_h = _mol_from_binary(mol_bytes)
                for cid, conf_name in surviving:
                    yield mol_h, cid, conf_name
        finally:
            for future, _ in futures:
                future.cancel()
