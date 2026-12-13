#!/usr/bin/env python
"""Where a run puts its files, and what happens to them afterwards.

Pipeline policy, not generic file I/O: :func:`create_chunk_meta_names` is the
single place that decides every intermediate file's name inside a chunk's job
directory, and :func:`housekeeping` is what sweeps those same files into the
folder the caller then tars and deletes. The two are a matched pair -- the
sweep is only safe because the names it collects were all minted inside a
directory Auto3D created -- so they live together, above ``Auto3D.foundation.utils``.

:func:`optimizer_worker_indices` is the other per-run layout decision a chunk
needs: not where its files go, but how many optimizer processes it spawns and
at which indices. It has only orchestration readers -- the spawn loop in
``workflow.py`` and the matching sentinel count in ``workflow_workers.py`` --
so it lives here rather than in ``Auto3D.foundation``.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from Auto3D.foundation.utils.logging_config import get_logger

logger = get_logger(__name__)


def create_chunk_meta_names(path: str, dir: str) -> dict[str, str]:
    """Create output file names based on chunk input path and directory.

    Generates a dictionary of standardized file paths for all intermediate
    and output files used in the Auto3D workflow.

    Args:
        path: Chunk input .smi file path.
        dir: Chunk job folder path.

    Returns:
        Dictionary mapping meta names to file paths with the following keys:
        - output: Final 3D structure output file
        - optimized_og: Original optimized structures
        - output_taut: Tautomer SMILES output
        - smiles_enumerated: Enumerated SMILES file
        - smiles_reduced: Reduced enumerated SMILES file
        - smiles_hashed: Hashed enumerated SMILES file
        - enumerated_sdf: Enumerated SDF file
        - sorted_sdf: Sorted SDF file
        - housekeeping_folder: Verbose output folder
        - path: Original input path
        - dir: Job directory

    Example:
        >>> meta = create_chunk_meta_names("chunk1.smi", "/tmp/job")
        >>> meta["output"]
        '/tmp/job/chunk1_3d.sdf'
    """
    dct: dict[str, str] = {}
    dir_path = Path(dir)
    stem = Path(path).stem

    output = str(dir_path / f"{stem}_3d.sdf")
    optimized_og = str(dir_path / f"{stem}_3d0.sdf")
    output_taut = str(dir_path / "smi_taut.smi")
    smiles_enumerated = str(dir_path / "smiles_enumerated.smi")
    smiles_reduced = str(dir_path / "smiles_enumerated_reduced.smi")
    smiles_hashed = str(dir_path / "smiles_enumerated_hashed.smi")
    enumerated_sdf = str(dir_path / "smiles_enumerated.sdf")
    sorted_sdf = str(dir_path / "enumerated_sorted.sdf")
    housekeeping_folder = str(dir_path / "verbose")

    dct["output"] = output
    dct["optimized_og"] = optimized_og
    dct["output_taut"] = output_taut
    dct["smiles_enumerated"] = smiles_enumerated
    dct["smiles_reduced"] = smiles_reduced
    dct["smiles_hashed"] = smiles_hashed
    dct["enumerated_sdf"] = enumerated_sdf
    dct["sorted_sdf"] = sorted_sdf
    dct["housekeeping_folder"] = housekeeping_folder
    dct["path"] = path
    dct["dir"] = dir
    return dct


def optimizer_worker_indices(use_gpu: bool, gpu_idx: int | list[int]) -> list[int]:
    """Return the per-process indices for the optimizer worker pool.

    One worker per GPU when running on GPU with a list of indices; a single
    worker otherwise. On CPU the index is unused (the worker runs on
    ``torch.device('cpu')``), so a list of indices must NOT fan out into N
    processes that all contend for the same cores -- that wastes memory (N model
    loads) and risks OOM on a small box. The isomer worker uses this same count
    to emit exactly one "Done" sentinel per optimizer, so both call sites must
    agree to avoid deadlock.
    """
    if isinstance(gpu_idx, int):
        return [gpu_idx]
    if use_gpu:
        return list(gpu_idx)
    # CPU with a list of indices: collapse to a single worker (index unused).
    return [gpu_idx[0] if gpu_idx else 0]


def _is_same_path(candidate: Path, target: Path) -> bool:
    """Return True when ``candidate`` and ``target`` identify the same filesystem entry."""
    try:
        return os.path.samefile(candidate, target)
    except OSError:
        return candidate.resolve() == target.resolve()


def housekeeping(job_name: str, folder: str, optimized_structures: str) -> None:
    """Move this job directory's metadata files into a folder.

    Moves every entry of ``job_name`` except ``folder`` itself and the
    optimized structures file into ``folder``. **Nothing outside ``job_name``
    is ever touched**, which is a correctness requirement and not a style
    preference: the caller (``workflow_workers.optim_rank_wrapper``) runs this
    only when ``verbose=True``, tars ``folder`` into ``verbose.tar.gz``, and
    ``rmtree``s ``folder`` afterwards. (When ``verbose=False``, intermediates
    are removed directly via :func:`cleanup_intermediates` without creating or
    tarring ``verbose/``.)

    The OpenEye logfiles (``oeomega_*``, ``flipper_*``) land inside the chunk
    directory -- ``isomer_engine.oe_isomer`` runs the OpenEye section
    with its working directory set to the directory it owns -- so the loop
    below collects them like any other metadata file, rather than sweeping
    the **process working directory**.

    Each move is guarded individually: a single file that cannot be moved
    (permissions, a vanished file) must not abandon the rest of the sweep and
    leave a half-populated ``verbose`` folder plus a spurious traceback
    behind. Everything here is diagnostic -- the ranked output is excluded and
    has already been written by the time this runs.

    Args:
        job_name: Path to the job directory containing files to move.
        folder: Destination folder for metadata files.
        optimized_structures: Path to the final output file (not moved).

    Returns:
        None. Moves files to the destination folder.

    Example:
        >>> housekeeping("/tmp/job1", "/tmp/job1/verbose", "/tmp/job1/output.sdf")
    """
    folder_path = Path(folder)
    output_path = Path(optimized_structures)
    for entry in Path(job_name).iterdir():
        if _is_same_path(entry, folder_path) or _is_same_path(entry, output_path):
            continue
        try:
            shutil.move(str(entry), folder)
        except OSError:
            logger.warning("Could not move %s into %s; leaving it where it is.", entry, folder)


def cleanup_intermediates(job_dir: str, optimized_structures: str) -> None:
    """Directly delete intermediate files/directories inside ``job_dir``.

    Preserves ``optimized_structures`` (compared via ``os.path.samefile`` with
    ``Path.resolve()`` fallback) and leaves everything outside ``job_dir``
    untouched. Used when ``verbose=False`` so non-verbose runs neither create
    a ``verbose/`` staging directory nor compress intermediates into a tarball
    only to delete it immediately afterwards.

    Args:
        job_dir: Chunk job directory containing intermediate files.
        optimized_structures: Path to the final output file to preserve.
    """
    output_path = Path(optimized_structures)
    for entry in Path(job_dir).iterdir():
        if _is_same_path(entry, output_path):
            continue
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        except OSError:
            logger.warning("Could not remove %s; leaving it where it is.", entry)
