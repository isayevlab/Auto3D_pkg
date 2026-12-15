"""Compute resource probing and memory-budgeted chunk/batch sizing (zero psutil, zero CUDA init)."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Protocol

from Auto3D.foundation.config import Auto3DConfig, ComputeConfig
from Auto3D.foundation.constants import MAX_SCALED_BATCH_ATOMS
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.host_memory import available_memory_gb
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

_CUDA_INDEX_RE = re.compile(r"^cuda:(\d+)$")

__all__ = [
    "ComputeBudget",
    "CpuMemoryProbe",
    "GpuProbe",
    "NvidiaSmiGpuProbe",
    "SystemCpuMemoryProbe",
    "plan_compute_budget",
    "scaled_batch_atoms",
]


class GpuProbe(Protocol):
    """Probes free GPU VRAM in whole GB without initializing a CUDA context."""

    def free_memory_gb(self, gpu_idx: int) -> int | None: ...


class CpuMemoryProbe(Protocol):
    """Probes available host/cgroup CPU memory in whole GB with a provenance label."""

    def available_gb(self) -> tuple[int, str]: ...


def _translate_cuda_visible_device(gpu_idx: int) -> str | None:
    """Map a CUDA-visible ordinal to its ``nvidia-smi -i`` identifier (ordinal or UUID)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(gpu_idx)
    entries: list[str] = []
    for raw in visible.split(","):
        entry = raw.strip()
        if not entry:
            continue
        if entry.startswith("-") or entry.casefold() == "nodevfiles":
            break
        entries.append(entry)
    if gpu_idx >= len(entries):
        return None
    return entries[gpu_idx]


class NvidiaSmiGpuProbe:
    """NVML-backed GPU memory probe via ``nvidia-smi`` (never calls ``torch.cuda``)."""

    def free_memory_gb(self, gpu_idx: int) -> int | None:
        """Return floored free VRAM in GB (>= 1) for CUDA-visible ``gpu_idx``, or ``None``."""
        if isinstance(gpu_idx, bool) or gpu_idx < 0:
            return None
        exe = shutil.which("nvidia-smi")
        if exe is None:
            return None
        smi_id = _translate_cuda_visible_device(gpu_idx)
        if smi_id is None:
            return None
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
            first_line = result.stdout.strip().splitlines()[0]
            free_mib = float(first_line)
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return None
        if not math.isfinite(free_mib) or free_mib < 0.0:
            return None
        return max(1, int(free_mib // 1024))


class SystemCpuMemoryProbe:
    """Stdlib host + cgroup CPU memory probe delegating to ``foundation.host_memory``."""

    def available_gb(self) -> tuple[int, str]:
        return available_memory_gb()


@dataclass(frozen=True, slots=True)
class ComputeBudget:
    """Resolved execution devices, memory ceiling, chunk size, and absolute atom batch size."""

    devices: tuple[str, ...]
    memory_gb: int
    memory_source: str
    chunk_size: int
    batch_atoms: int


def scaled_batch_atoms(batch_atoms_per_gb: int, memory_gb: int) -> int:
    """Scale per-GB atom budget by ``memory_gb``, capped at ``MAX_SCALED_BATCH_ATOMS``."""
    return max(batch_atoms_per_gb, min(batch_atoms_per_gb * memory_gb, MAX_SCALED_BATCH_ATOMS))


def _parse_cuda_index(device_str: str) -> int:
    match = _CUDA_INDEX_RE.fullmatch(device_str.strip().lower())
    if match is None:
        raise ConfigurationError(f"Invalid CUDA device entry {device_str!r}; expected 'cuda:N'.")
    return int(match.group(1))


def _resolve_device_targets(
    device_spec: str | tuple[str, ...],
    gpu_probe: GpuProbe,
) -> tuple[tuple[str, ...], tuple[int, ...], int | None]:
    """Resolve config device spec into ``(device_strings, gpu_indices, cached_gpu0_gb)``."""
    if isinstance(device_spec, str):
        normalized = device_spec.strip().lower()
        if normalized == "cpu":
            return ("cpu",), (), None
        if normalized == "auto":
            gpu0_gb = gpu_probe.free_memory_gb(0)
            if gpu0_gb is not None:
                return ("cuda:0",), (0,), gpu0_gb
            return ("cpu",), (), None
        if normalized == "cuda":
            return ("cuda:0",), (0,), None
        idx = _parse_cuda_index(normalized)
        return (f"cuda:{idx}",), (idx,), None

    if not device_spec:
        raise ConfigurationError("compute.device sequence must not be empty.")
    indices = tuple(_parse_cuda_index(item) for item in device_spec)
    devices = tuple(f"cuda:{idx}" for idx in indices)
    return devices, indices, None


def plan_compute_budget(
    config: Auto3DConfig | ComputeConfig,
    *,
    device_override: str | None = None,
    batch_atoms_override: int | None = None,
    gpu_probe: GpuProbe | None = None,
    cpu_probe: CpuMemoryProbe | None = None,
) -> ComputeBudget:
    """Compute devices, memory budget, chunk size, and absolute atom batch size.

    Accepts either a full :class:`Auto3DConfig` (honoring ``config.optimization.batch_atoms``)
    or a standalone :class:`ComputeConfig`. Never initializes CUDA in the calling process.
    For explicit GPU requests, probes all requested devices, takes ``min(free_vram)``, and
    caps CPU-RAM-bound ``chunk_size`` against host/cgroup CPU memory headroom.
    """
    if isinstance(config, Auto3DConfig):
        compute = config.compute
        explicit_batch_atoms = (
            batch_atoms_override
            if batch_atoms_override is not None
            else config.optimization.batch_atoms
        )
    else:
        compute = config
        explicit_batch_atoms = batch_atoms_override

    gpu = NvidiaSmiGpuProbe() if gpu_probe is None else gpu_probe
    cpu = SystemCpuMemoryProbe() if cpu_probe is None else cpu_probe

    if device_override is not None:
        normalized_override = device_override.strip().lower()
        if (
            normalized_override in ("cpu", "auto", "cuda")
            or _CUDA_INDEX_RE.fullmatch(normalized_override) is not None
        ):
            devices, gpu_indices, cached_gpu0 = _resolve_device_targets(normalized_override, gpu)
        else:
            devices, gpu_indices, cached_gpu0 = (device_override.strip(),), (), None
    else:
        devices, gpu_indices, cached_gpu0 = _resolve_device_targets(compute.device, gpu)

    if compute.memory_gb is not None:
        memory_gb = compute.memory_gb
        memory_source = f"explicit ({memory_gb} GB)"
        chunk_memory_gb = memory_gb
    elif gpu_indices:
        probed = [
            cached_gpu0 if idx == 0 and cached_gpu0 is not None else gpu.free_memory_gb(idx)
            for idx in gpu_indices
        ]
        if any(gb is None for gb in probed):
            logger.info(
                "Could not probe GPU free memory for all requested devices (%s); "
                "falling back to a 1 GB budget. Set compute.memory_gb explicitly to override.",
                ", ".join(devices),
            )
            memory_gb = 1
            memory_source = "fallback (1 GB; GPU probe unavailable)"
        else:
            memory_gb = min(gb for gb in probed if gb is not None)
            memory_source = f"GPU free memory ({memory_gb} GB across {len(gpu_indices)} device(s))"

        cpu_gb, cpu_source = cpu.available_gb()
        if cpu_gb < memory_gb:
            logger.info(
                "Available host CPU memory (%d GB, %s) is lower than GPU memory (%d GB); "
                "capping chunk size to host CPU RAM.",
                cpu_gb,
                cpu_source,
                memory_gb,
            )
            chunk_memory_gb = cpu_gb
        else:
            chunk_memory_gb = memory_gb
    else:
        memory_gb, memory_source = cpu.available_gb()
        chunk_memory_gb = memory_gb
        logger.info("Using %s.", memory_source)

    chunk_size = max(1, int(chunk_memory_gb * compute.molecules_per_gb))
    batch_atoms = (
        explicit_batch_atoms
        if explicit_batch_atoms is not None
        else scaled_batch_atoms(compute.batch_atoms_per_gb, memory_gb)
    )
    return ComputeBudget(
        devices=devices,
        memory_gb=memory_gb,
        memory_source=memory_source,
        chunk_size=chunk_size,
        batch_atoms=batch_atoms,
    )
