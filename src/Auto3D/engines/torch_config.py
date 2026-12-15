"""PyTorch backend configuration and strict hardware device resolution."""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from Auto3D.foundation.exceptions import ConfigurationError, GPUError

if TYPE_CHECKING:
    from Auto3D.foundation.config import ComputeConfig

_CUDA_INDEX_RE = re.compile(r"^cuda:(\d+)$")

__all__ = [
    "TorchConfig",
    "apply_torch_config",
    "configure_torch",
    "resolve_devices",
    "resolve_single_device",
]


@dataclass(frozen=True, slots=True)
class TorchConfig:
    """Process-global PyTorch precision and reproducibility settings.

    ``cudnn_benchmark`` and ``deterministic`` default to ``None``, leaving any
    caller-configured process state untouched.
    """

    allow_tf32: bool = False
    cudnn_benchmark: bool | None = None
    deterministic: bool | None = None
    deterministic_warn_only: bool = True
    random_seed: int | None = None

    def __post_init__(self) -> None:
        if self.random_seed is not None:
            if (
                isinstance(self.random_seed, bool)
                or not isinstance(self.random_seed, int)
                or not (0 <= self.random_seed < 2**32)
            ):
                raise ConfigurationError(
                    f"random_seed must be an integer in [0, 2**32 - 1], got {self.random_seed!r}."
                )

    @classmethod
    def from_compute_config(cls, compute: ComputeConfig) -> TorchConfig:
        """Build a :class:`TorchConfig` from a validated :class:`ComputeConfig`."""
        return cls(
            allow_tf32=compute.allow_tf32,
            cudnn_benchmark=False if compute.deterministic else None,
            deterministic=compute.deterministic,
            random_seed=compute.random_seed,
        )


def apply_torch_config(config: TorchConfig | None = None, *, allow_tf32: bool = False) -> None:
    """Apply PyTorch precision, seeding, and determinism settings globally.

    Sets both legacy ``allow_tf32`` flags and PyTorch 2.9+ ``fp32_precision``
    (``"ieee"`` or ``"tf32"``). Leaves ``cudnn_benchmark`` and ``deterministic``
    untouched when ``None`` (disabling ``cudnn.benchmark`` when ``deterministic=True``
    unless ``cudnn_benchmark`` was explicitly specified).
    """
    cfg = TorchConfig(allow_tf32=allow_tf32) if config is None else config

    fp32_mode = "tf32" if cfg.allow_tf32 else "ieee"
    torch.backends.cuda.matmul.allow_tf32 = cfg.allow_tf32
    torch.backends.cudnn.allow_tf32 = cfg.allow_tf32
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = fp32_mode
    if hasattr(torch.backends.cudnn, "fp32_precision"):
        torch.backends.cudnn.fp32_precision = fp32_mode

    if cfg.cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = cfg.cudnn_benchmark
    elif cfg.deterministic is True:
        torch.backends.cudnn.benchmark = False

    if cfg.random_seed is not None:
        random.seed(cfg.random_seed)
        torch.manual_seed(cfg.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.random_seed)
        import numpy as np

        np.random.seed(cfg.random_seed)

    if cfg.deterministic is not None:
        torch.use_deterministic_algorithms(cfg.deterministic, warn_only=cfg.deterministic_warn_only)
        torch.backends.cudnn.deterministic = cfg.deterministic


configure_torch = apply_torch_config


def _validate_cuda_index(index: int) -> torch.device:
    if not torch.cuda.is_available():
        raise GPUError(
            f"CUDA device 'cuda:{index}' requested, but no CUDA device is available.",
            reason="gpu_unavailable",
        )
    device_count = torch.cuda.device_count()
    if not 0 <= index < device_count:
        raise GPUError(
            f"CUDA device index {index} is out of range: {device_count} CUDA "
            f"device(s) visible (valid: 0-{device_count - 1}).",
            reason="gpu_index_out_of_range",
        )
    return torch.device(f"cuda:{index}")


def resolve_devices(device: str | Sequence[str] = "auto") -> list[torch.device]:
    """Resolve a device specification to validated concrete :class:`torch.device` instances.

    - ``"auto"`` selects ``cuda:0`` when CUDA is available, else ``cpu``.
    - ``"cpu"`` selects ``cpu``.
    - ``"cuda"`` selects ``cuda:0`` if CUDA is available, else raises :class:`GPUError`.
    - ``"cuda:N"`` or a sequence of ``"cuda:N"`` validates CUDA availability and bounds,
      raising :class:`GPUError` rather than falling back to CPU.
    """
    if isinstance(device, str):
        spec = device.strip().lower()
        if spec == "auto":
            return [torch.device("cuda:0")] if torch.cuda.is_available() else [torch.device("cpu")]
        if spec == "cpu":
            return [torch.device("cpu")]
        if spec == "cuda":
            if not torch.cuda.is_available():
                raise GPUError(
                    "CUDA device 'cuda' requested, but no CUDA device is available.",
                    reason="gpu_unavailable",
                )
            return [torch.device("cuda:0")]
        match = _CUDA_INDEX_RE.fullmatch(spec)
        if match is None:
            raise ConfigurationError(
                f"Invalid device specification {device!r}; expected 'auto', 'cpu', "
                "'cuda', or 'cuda:N'."
            )
        return [_validate_cuda_index(int(match.group(1)))]

    if isinstance(device, (bytes, bytearray)) or not isinstance(device, Sequence):
        raise ConfigurationError(
            f"Invalid device specification {device!r}; expected 'auto', 'cpu', "
            "'cuda', 'cuda:N', or a sequence of 'cuda:N' strings."
        )
    entries = list(device)
    if not entries:
        raise ConfigurationError("Device sequence must not be empty.")
    resolved: list[torch.device] = []
    for item in entries:
        if not isinstance(item, str):
            raise ConfigurationError(f"Device entries must be 'cuda:N' strings, got {item!r}.")
        match = _CUDA_INDEX_RE.fullmatch(item.strip().lower())
        if match is None:
            raise ConfigurationError(
                f"Device sequence entries must have form 'cuda:N', got {item!r}."
            )
        resolved.append(_validate_cuda_index(int(match.group(1))))
    return resolved


def resolve_single_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve a single device string or :class:`torch.device` to a normalized concrete device."""
    if isinstance(device, torch.device):
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise GPUError(
                    f"CUDA device {str(device)!r} requested, but no CUDA device is available.",
                    reason="gpu_unavailable",
                )
            index = torch.cuda.current_device() if device.index is None else device.index
            return _validate_cuda_index(index)
        return device
    if isinstance(device, str):
        return resolve_devices(device)[0]
    raise ConfigurationError(f"Expected device string or torch.device, got {device!r}.")
