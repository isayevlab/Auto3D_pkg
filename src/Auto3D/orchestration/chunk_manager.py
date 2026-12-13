"""Chunk management for Auto3D parallel processing.

This module provides the ChunkManager class for handling the division
of input data into chunks for parallel processing.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

import psutil

from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.utils.logging_config import get_logger
from Auto3D.foundation.utils.sdf_io import SDF2chunks
from Auto3D.foundation.utils.smi_io import iter_smi_records, write_smi_records

if TYPE_CHECKING:
    import logging

    from Auto3D.foundation.config import Auto3DOptions

logger = get_logger(__name__)

# Where this process' cgroup memory limit, if any, is published: v2
# (the unified hierarchy) first, with the v1 layout as a fallback for hosts
# that have not migrated. Module-level `Path` constants, not inline literals,
# so a test can point either at a controlled file instead of the real
# filesystem -- which may or may not have either path, depending on the host.
_DEFAULT_CGROUP_MEMORY_MAX_PATH = Path("/sys/fs/cgroup/memory.max")
_DEFAULT_CGROUP_V1_LIMIT_PATH = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
CGROUP_MEMORY_MAX_PATH = _DEFAULT_CGROUP_MEMORY_MAX_PATH
CGROUP_V1_LIMIT_PATH = _DEFAULT_CGROUP_V1_LIMIT_PATH
PROC_SELF_CGROUP_PATH = Path("/proc/self/cgroup")
CGROUP_FS_ROOT = Path("/sys/fs/cgroup")
# cgroup v1 encodes "unlimited" as a PAGE_SIZE-aligned LLONG_MAX (~9e18 bytes).
_CGROUP_UNLIMITED_THRESHOLD_BYTES = 1 << 60


def _read_cgroup_int(path: Path) -> int | None:
    """Read a non-negative integer from a cgroup file, or None if unavailable/max."""
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value >= 0 else None


def _read_cgroup_limit_bytes(path: Path) -> int | None:
    """One cgroup memory-limit file's value in bytes, or None.

    None covers every "nothing to report" case alike: the file does not
    exist (no cgroup, or a different layout), this process cannot read it
    (sandboxed), its content is the literal ``"max"`` (cgroup v2's spelling
    for "no limit"), its content is the cgroup v1 unlimited sentinel
    (>= 1 EiB), or its content is not a whole number of bytes at all.
    The caller's fallback -- the host's available memory -- is the same
    answer regardless of which of these it was.
    """
    value = _read_cgroup_int(path)
    if value is None or value >= _CGROUP_UNLIMITED_THRESHOLD_BYTES:
        return None
    return value


def _cgroup_dir_headroom_bytes(
    cgroup_dir: Path,
    limit_file: str,
    usage_files: tuple[str, ...],
) -> int | None:
    """Effective memory headroom (``max(0, limit - current)``) at one cgroup dir."""
    limit = _read_cgroup_limit_bytes(cgroup_dir / limit_file)
    if limit is None:
        return None
    for usage_file in usage_files:
        current = _read_cgroup_int(cgroup_dir / usage_file)
        if current is not None:
            return max(0, limit - current)
    return limit


def _walk_cgroup_hierarchy_bytes(
    leaf_dir: Path,
    root_dir: Path,
    limit_file: str,
    usage_files: tuple[str, ...],
) -> int | None:
    """Walk from ``leaf_dir`` up to ``root_dir`` returning minimum cgroup headroom."""
    headrooms: list[int] = []
    cur = leaf_dir
    while True:
        headroom = _cgroup_dir_headroom_bytes(cur, limit_file, usage_files)
        if headroom is not None:
            headrooms.append(headroom)
        if cur == root_dir or cur.parent == cur:
            break
        cur = cur.parent
    return min(headrooms) if headrooms else None


def _parse_proc_self_cgroup(proc_path: Path) -> tuple[str | None, str | None]:
    """Parse ``/proc/self/cgroup`` into ``(v2_rel_path, v1_memory_rel_path)``."""
    try:
        content = proc_path.read_text()
    except OSError:
        return None, None

    v2_path: str | None = None
    v1_memory_path: str | None = None
    for line in content.splitlines():
        parts = line.strip().split(":", 2)
        if len(parts) != 3:
            continue
        hid, controllers, cg_path = parts
        if any(part == ".." for part in cg_path.split("/")):
            continue
        if hid == "0" and controllers == "":
            v2_path = cg_path
        elif "memory" in controllers.split(","):
            v1_memory_path = cg_path
    return v2_path, v1_memory_path


def _cgroup_memory_limit_bytes() -> int | None:
    """This process' effective available cgroup memory headroom in bytes, or None if unconfined.

    Parses ``/proc/self/cgroup`` and walks from the process's cgroup directory
    up to ``/sys/fs/cgroup`` to find the tightest effective limit (``memory.max``
    minus ``memory.current`` for v2, or ``memory.limit_in_bytes`` minus
    ``memory.usage_in_bytes`` for v1). Falls back to ``CGROUP_MEMORY_MAX_PATH``
    and ``CGROUP_V1_LIMIT_PATH`` (and uses them directly when overridden by
    tests).
    """
    legacy_override = (
        CGROUP_MEMORY_MAX_PATH != _DEFAULT_CGROUP_MEMORY_MAX_PATH
        or CGROUP_V1_LIMIT_PATH != _DEFAULT_CGROUP_V1_LIMIT_PATH
    )
    if not legacy_override:
        v2_path, v1_path = _parse_proc_self_cgroup(PROC_SELF_CGROUP_PATH)
        if v2_path is not None:
            rel = v2_path.lstrip("/")
            leaf = CGROUP_FS_ROOT / rel if rel else CGROUP_FS_ROOT
            v2_headroom = _walk_cgroup_hierarchy_bytes(
                leaf, CGROUP_FS_ROOT, "memory.max", ("memory.current",)
            )
            if v2_headroom is not None:
                return v2_headroom
        if v1_path is not None:
            rel = v1_path.lstrip("/")
            v1_root = CGROUP_FS_ROOT / "memory"
            leaf = v1_root / rel if rel else v1_root
            v1_headroom = _walk_cgroup_hierarchy_bytes(
                leaf,
                v1_root,
                "memory.limit_in_bytes",
                ("memory.usage_in_bytes", "memory.current"),
            )
            if v1_headroom is not None:
                return v1_headroom

    limit = _read_cgroup_limit_bytes(CGROUP_MEMORY_MAX_PATH)
    if limit is not None:
        current = _read_cgroup_int(CGROUP_MEMORY_MAX_PATH.parent / "memory.current")
        return max(0, limit - current) if current is not None else limit
    v1_limit = _read_cgroup_limit_bytes(CGROUP_V1_LIMIT_PATH)
    if v1_limit is not None:
        for usage_name in ("memory.usage_in_bytes", "memory.current"):
            current = _read_cgroup_int(CGROUP_V1_LIMIT_PATH.parent / usage_name)
            if current is not None:
                return max(0, v1_limit - current)
        return v1_limit
    return None


# Ceiling for the memory-scaled `batchsize_atoms` multiplier. A
# bare `batchsize_atoms * memory_gb` has no upper bound: on an 80 GB GPU the
# documented default (1024 atoms/GB) scales to 81,920 atoms in a single NN
# forward call, which -- combined with `Optimizer.BUCKET_MAX_COUNT = 1024`
# molecules per bucket -- can mean one flattened AIMNet2 call over an entire
# max-size bucket. 1024 * 16 is bounded by a direct measurement, not by
# coincidence with some other default: a 2026-10-09 bucket-policy run merged
# 24 molecules (14 to 53 atoms, 240 conformers total) through both AIMNet2
# and ANI2xt at this batch size with no failure, which confirms a merged
# bucket this size is safe even though the two engines pay for it
# differently -- AIMNet2 skips its padded slots while ANI2xt still computes
# descriptors on them, so ANI2xt is the more expensive of the two at the same
# nominal batch size.
_MAX_SCALED_BATCHSIZE_ATOMS = 1024 * 16


def scaled_batchsize_atoms(batchsize_atoms: int, memory_gb: int) -> int:
    """The absolute atoms-per-batch for a per-gigabyte setting and a memory budget.

    ``Auto3DOptions.batchsize_atoms`` is a per-gigabyte figure and
    ``OptimizationConfig.batchsize_atoms`` is an absolute one; this is the rule
    between them. A module-level function rather than a ``ChunkManager`` method
    because ``smiles2mols`` needs the same rule and has no chunking step to hang
    it off -- it read the field absolutely instead, which left the two entry
    points up to 16x apart on one config.

    The product is clamped to ``_MAX_SCALED_BATCHSIZE_ATOMS`` but
    never to below the caller's own unscaled ``batchsize_atoms``: the cap bounds
    what memory-scaling can produce, it does not second-guess an explicit,
    already-large user setting that made no use of scaling at all (e.g. a fixed
    ``memory=1``).

    Args:
        batchsize_atoms: Atoms per batch per gigabyte, from the config.
        memory_gb: The memory budget in GB, as set or measured by
            ``ChunkManager.calculate_memory_and_chunks``.

    Returns:
        The absolute number of atoms per optimization batch.
    """
    return max(batchsize_atoms, min(batchsize_atoms * memory_gb, _MAX_SCALED_BATCHSIZE_ATOMS))


def _gpu_free_memory_gb(gpu_idx: int) -> int | None:
    """Free memory (GB, floor) for one GPU, without initializing a CUDA context.

    This orchestrator process never runs a model -- it only sizes chunks
    before workers are spawned. Two torch.cuda calls look like the obvious
    way to answer "how much memory does this GPU have", and both are wrong
    here:

    * ``torch.cuda.get_device_properties()`` calls ``torch.cuda._lazy_init()``
      directly (see ``torch/cuda/__init__.py``), which runs
      ``torch._C._cuda_init()`` and brings up the full CUDA runtime state
      (caching allocator, streams, RNG) for the calling process.
    * ``torch.cuda.mem_get_info()`` does not call ``_lazy_init()`` itself, but
      it reaches the CUDA Runtime's ``cudaMemGetInfo``, which -- like nearly
      every runtime call that touches a specific device -- lazily creates
      that device's primary CUDA context if one does not already exist. It
      swaps "total memory" for "free memory" (the other half of this finding)
      without avoiding the context-creation hazard.

    ``nvidia-smi`` is a separate process built on NVML, Nvidia's *management*
    library, which is deliberately decoupled from the CUDA driver/runtime for
    exactly this reason -- it is the same property ``torch.cuda.
    is_available()``/``device_count()`` use internally to offer an
    NVML-based check that "will NOT poison fork" (see the ``_nvml_based_avail``
    path in ``torch/cuda/__init__.py``). Shelling out to it is the only way
    this process can answer the question without paying the cost the question
    is trying to measure.

    ``gpu_idx`` is a **CUDA-visible** index, which is not an ``nvidia-smi``
    index. PyTorch numbers devices after ``CUDA_VISIBLE_DEVICES`` remapping,
    while ``nvidia-smi -i`` numbers physical cards: under
    ``CUDA_VISIBLE_DEVICES=4,5``, ``gpu_idx=0`` is physical GPU 4, so passing 0
    straight through would report a different card's free memory and size every
    chunk from it. Shared multi-GPU boxes -- the environment this scaling exists
    for -- are exactly where that is set, so the index is translated first. An
    entry may be a UUID rather than an ordinal (``CUDA_VISIBLE_DEVICES=GPU-abc...``),
    which ``-i`` also accepts, so entries are passed through as-is.

    Returns:
        Free memory in whole GB (floored, minimum 1), or ``None`` if
        ``nvidia-smi`` is unavailable, times out, or returns something
        unparsable (no NVIDIA driver, non-NVIDIA GPU, sandboxed/minimal
        container), or if ``CUDA_VISIBLE_DEVICES`` does not contain
        ``gpu_idx``. Never raises, and never touches ``torch.cuda``.
    """
    if isinstance(gpu_idx, bool) or not isinstance(gpu_idx, int) or gpu_idx < 0:
        return None

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        smi_id = str(gpu_idx)
    else:
        entries = [e.strip() for e in visible.split(",") if e.strip()]
        if gpu_idx >= len(entries):
            # The caller asked for a device CUDA cannot see. Reporting some
            # other card's memory would be worse than declining to guess;
            # get_device() raises GPUError for this case anyway.
            return None
        smi_id = entries[gpu_idx]

    try:
        result = subprocess.run(
            [
                exe,
                "-i",
                smi_id,
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        free_mib = float(result.stdout.strip().splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return max(1, int(free_mib / 1024))


class ChunkManager:
    """Manages the division of input data into chunks for parallel processing.

    This class encapsulates the logic for calculating memory availability,
    determining chunk sizes, and creating chunk files for parallel execution.

    Args:
        config: Auto3D configuration options.
        input_path: Path to the input file.
        input_format: Format of input file ('smi' or 'sdf').
        job_dir: Directory for job output.
        workflow_logger: Optional logger for workflow-level logging.
    """

    def __init__(
        self,
        config: Auto3DOptions,
        input_path: Path,
        input_format: str,
        job_dir: Path,
        workflow_logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.input_path = input_path
        self.input_format = input_format
        self.job_dir = job_dir
        self.workflow_logger = workflow_logger
        # Memory-scaled atom batch size, computed in prepare_chunks() by the
        # module-level `scaled_batchsize_atoms` function above -- which shares
        # this attribute's name, so `self.scaled_batchsize_atoms =
        # scaled_batchsize_atoms(...)` there is an assignment from the function,
        # not a recursive one. Kept on the manager (not written back to the
        # shared config) so that calling main() twice with the same
        # Auto3DOptions does not compound the multiplier (OOM risk). Defaults to
        # the unscaled config value.
        self.scaled_batchsize_atoms: int = config.batchsize_atoms

    def _validated_gpu_indices(self) -> list[int]:
        """Return validated non-negative GPU device indices when ``use_gpu=True``."""
        raw = self.config.gpu_idx
        if isinstance(raw, list):
            if not raw:
                raise ConfigurationError("gpu_idx must not be empty when use_gpu=True.")
            indices = raw
        else:
            indices = [raw]
        for idx in indices:
            if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
                raise ConfigurationError(
                    f"gpu_idx must contain non-negative integers, got {raw!r}."
                )
        return indices

    def _available_cpu_memory_gb(self, *, log: bool = True) -> int:
        """Detect available host CPU memory in GB, clamped by cgroup headroom, floored at 1 GB."""
        available = psutil.virtual_memory().available
        limit = _cgroup_memory_limit_bytes()
        if limit is not None and limit < available:
            raw_gb = int(limit / (1024**3))
            cpu_gb = max(1, raw_gb)
            if log:
                floor_note = " (floored to 1 GB)" if raw_gb < 1 else ""
                self._log_info(
                    f"cgroup memory limit ({int(limit / 1024**3)} GB) is lower "
                    f"than the host's available memory "
                    f"({int(available / 1024**3)} GB); using the cgroup "
                    f"limit{floor_note}."
                )
            return cpu_gb
        raw_gb = int(available / (1024**3))
        cpu_gb = max(1, raw_gb)
        if log:
            floor_note = " (floored to 1 GB)" if raw_gb < 1 else ""
            self._log_info(
                f"Using the host's available memory: {int(available / 1024**3)} GB{floor_note}."
            )
        return cpu_gb

    def calculate_memory_and_chunks(self) -> tuple[int, int, int]:
        """Calculate available memory and chunk configuration.

        Returns:
            Tuple of (memory_gb, chunk_size, num_jobs).
        """
        # num_jobs reflects every GPU the caller listed, independent of which
        # branch below ends up supplying memory_gb: an explicit
        # --memory must not collapse several listed GPUs back down to a
        # single job just because memory_gb no longer needs measuring.
        if self.config.use_gpu:
            gpu_indices = self._validated_gpu_indices()
            num_jobs = len(gpu_indices)
        else:
            gpu_indices = []
            num_jobs = 1

        if self.config.memory is not None:
            memory_gb = int(self.config.memory)
            chunk_memory_gb = memory_gb
        elif self.config.use_gpu:
            probed = [_gpu_free_memory_gb(idx) for idx in gpu_indices]
            if any(gb is None for gb in probed):
                # nvidia-smi unavailable/unparsable (no NVIDIA driver,
                # non-NVIDIA GPU, minimal container). Fall back to a
                # conservative default instead of reaching for torch.cuda,
                # which would trade an unmeasured multiplier for the exact
                # parent-process CUDA context this function exists to avoid.
                # 1 GB keeps batchsize_atoms/chunk_size at their
                # unscaled defaults, matching what an explicit --memory=1
                # would do.
                self._log_info(
                    "nvidia-smi unavailable; could not detect GPU memory for all "
                    "requested devices. Falling back to a 1 GB budget, so "
                    "`batchsize_atoms` (and chunk sizing, where it applies) stays "
                    "unscaled. Pass `memory=<GB>` to set the budget explicitly."
                )
                memory_gb = 1
            else:
                # Take the minimum free VRAM across all requested GPUs so
                # shared batch sizing never oversubscribes the tightest card.
                memory_gb = min(gb for gb in probed if gb is not None)

            # Cap CPU-RAM-bound chunk_size against available host CPU RAM
            # (including cgroup headroom) so e.g. an 80 GB GPU on a 16 GB Slurm
            # job does not generate huge CPU-OOM chunks during isomer generation,
            # while keeping memory_gb (GPU batch sizing) tied to VRAM.
            cpu_memory_gb = self._available_cpu_memory_gb(log=False)
            if cpu_memory_gb < memory_gb:
                self._log_info(
                    f"Available host CPU memory ({cpu_memory_gb} GB) is lower than "
                    f"GPU memory ({memory_gb} GB); capping chunk size to host CPU RAM."
                )
                chunk_memory_gb = cpu_memory_gb
            else:
                chunk_memory_gb = memory_gb
        else:
            # `available`, not `total`: `total` ignores every other
            # process already resident on a shared box, which makes chunk
            # sizing -- and the batchsize_atoms scaling derived from it --
            # wildly optimistic. Further clamped to this process' cgroup
            # memory headroom, if any, and floored at 1 GB.
            memory_gb = self._available_cpu_memory_gb(log=True)
            chunk_memory_gb = memory_gb

        # Clamp to at least 1: a fractional/zero capacity would otherwise make
        # data_size // chunk_size explode num_chunks or raise ZeroDivisionError.
        chunk_size = max(1, int(chunk_memory_gb * self.config.capacity))
        return memory_gb, chunk_size, num_jobs

    def prepare_chunks(self) -> list[tuple[str, str]]:
        """Prepare input chunks for parallel processing.

        Returns:
            List of (chunk_path, chunk_dir) tuples.
        """
        memory_gb, chunk_size, num_jobs = self.calculate_memory_and_chunks()

        # Scale batchsize by available memory. Store on the manager rather than
        # mutating self.config: the config is shared with the caller and the
        # optimization workers, and mutating it in place would compound the
        # multiplier on repeated main() calls. The
        # rule itself is `scaled_batchsize_atoms` above, which smiles2mols --
        # which never chunks, so never reaches this method -- calls directly.
        self.scaled_batchsize_atoms = scaled_batchsize_atoms(self.config.batchsize_atoms, memory_gb)

        # Read input data
        if self.input_format == "smi":
            # iter_smi_records is the single parser for this format: the
            # same one `auto3d validate` and the run pipeline use,
            # so an already-ID-encoded `.smi` cannot be read one way here and
            # a different way everywhere else. on_malformed left at its
            # lenient default ("skip") matches what the previous pandas read
            # did for a short/blank line: skip it rather than raise.
            records = [
                (smi, mol_id) for _line_no, smi, mol_id in iter_smi_records(str(self.input_path))
            ]
        else:  # sdf
            records = SDF2chunks(str(self.input_path))

        data_size = len(records)
        # math.ceil, not `data_size // chunk_size + 1`: the "+1" added
        # an extra chunk even when data_size divides chunk_size evenly, which
        # _create_chunk_files' empty-chunk skip then dropped -- but only after
        # it had already been allocated and counted toward num_chunks, one
        # more job than the work needs.
        num_chunks = max(math.ceil(data_size / chunk_size), num_jobs)

        self._log_info(f"The available memory is {memory_gb} GB.")
        self._log_info(f"The task will be divided into {num_chunks} jobs.")

        # Calculate chunk indices (round-robin distribution)
        chunk_idxes: list[list[int]] = [[] for _ in range(num_chunks)]
        for i in range(num_chunks):
            idx = i
            while idx < data_size:
                chunk_idxes[i].append(idx)
                idx += num_chunks

        # Create chunk files
        return self._create_chunk_files(records, chunk_idxes, num_chunks)

    def _create_chunk_files(
        self,
        records: list[tuple[str, str]] | list[list[str]],
        chunk_idxes: list[list[int]],
        num_chunks: int,
    ) -> list[tuple[str, str]]:
        """Create individual chunk files for parallel processing.

        Args:
            records: Input data -- (smiles, id) pairs for SMI, or SDF2chunks'
                per-molecule line lists for SDF.
            chunk_idxes: Indices for each chunk.
            num_chunks: Number of chunks to create.

        Returns:
            List of (chunk_path, chunk_dir) tuples.
        """
        chunk_info: list[tuple[str, str]] = []
        basename = self.input_path.stem

        for i in range(num_chunks):
            # Skip empty chunks (can happen with multi-GPU and few molecules)
            if not chunk_idxes[i]:
                self._log_info(f"Job{i + 1}, number of inputs: 0 (skipped)")
                continue

            chunk_dir = self.job_dir / f"job{i + 1}"
            chunk_dir.mkdir()

            if self.input_format == "smi":
                chunk_path = chunk_dir / f"{basename}_{i + 1}.smi"
                chunk_records = [records[j] for j in chunk_idxes[i]]
                write_smi_records(chunk_path, chunk_records)
                count = len(chunk_records)
            else:  # sdf
                chunk_path = chunk_dir / f"{basename}_{i + 1}.sdf"
                chunks = [records[j] for j in chunk_idxes[i]]
                chunk_path.write_text("".join(line for chunk in chunks for line in chunk))
                count = len(chunks)

            self._log_info(f"Job{i + 1}, number of inputs: {count}")
            chunk_info.append((str(chunk_path), str(chunk_dir)))

        return chunk_info

    def _log_info(self, message: str) -> None:
        """Log message to both module logger and workflow logger.

        Args:
            message: Message to log.
        """
        logger.info(message)
        if self.workflow_logger:
            self.workflow_logger.info(message)
