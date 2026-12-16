"""Public potential discovery, weight fetching, loading, smoke-testing, and caching API.

Pure stdlib + ``foundation`` + lightweight potential metadata at module import time;
PyTorch is imported lazily only when loading or smoke-testing a potential.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal

from Auto3D.engines.potentials.registry import (
    clear_potential_cache as _clear_potential_cache,
)
from Auto3D.engines.potentials.registry import (
    create_potential,
    potential_cache_status,
    preflight_potential,
)
from Auto3D.engines.potentials.registry import (
    get_potential_info as _get_potential_info,
)
from Auto3D.engines.potentials.registry import (
    list_potentials as _list_potentials,
)
from Auto3D.engines.potentials.spec import CacheStatus, PotentialSpec
from Auto3D.foundation.constants import EV_TO_HARTREE
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

__all__ = [
    "clear_potential_cache",
    "fetch_potential",
    "get_potential_info",
    "list_potentials",
    "load_potential",
    "test_potential",
]


def _require_potential_name(potential: str) -> str:
    if not isinstance(potential, str):
        raise ConfigurationError(
            f"potential must be a name or local path string, got {type(potential).__name__}."
        )
    return potential


def load_potential(
    potential: str = "aimnet2",
    *,
    device: str | torch.device = "auto",
    dtype: Literal["float32", "float64"] | torch.dtype | None = None,
    compile_model: bool = False,
    allow_tf32: bool = False,
    offline: bool = False,
    allow_unsafe_pickle: bool = False,
) -> Potential:
    """Load (or retrieve from cache) a neural network :class:`~Auto3D.plugins.Potential`.

    Custom ``.pt`` files require TorchScript archives by default; pass
    ``allow_unsafe_pickle=True`` only for trusted eager pickled checkpoints (enables
    ``torch.load(..., weights_only=False)`` and emits a ``UserWarning``).
    """
    name = _require_potential_name(potential)

    from Auto3D.engines.torch_config import TorchConfig, apply_torch_config

    apply_torch_config(TorchConfig(allow_tf32=allow_tf32))
    return create_potential(
        name,
        device=device,
        offline=offline,
        compile_model=compile_model,
        use_cache=True,
        dtype=dtype,
        allow_unsafe_pickle=allow_unsafe_pickle,
    )


def list_potentials(*, include_unavailable: bool = True) -> tuple[PotentialSpec, ...]:
    """Return specifications for featured and registered neural network potentials."""
    specs = _list_potentials()
    if not include_unavailable:
        specs = [
            spec for spec in specs if spec.dependency is None or spec.dependency.is_available()
        ]
    return tuple(specs)


def get_potential_info(potential: str) -> PotentialSpec:
    """Resolve ``potential`` and return its :class:`~Auto3D.plugins.PotentialSpec` without loading weights."""
    return _get_potential_info(_require_potential_name(potential))


def fetch_potential(potential: str) -> CacheStatus:
    """Download and verify cached weights for ``potential`` without instantiating a model.

    Warm AIMNet2 caches verify SHA-256 checksums without loading PyTorch; cold
    downloads invoke the backend downloader.
    """
    name = _require_potential_name(potential)
    resolved = preflight_potential(name, offline=False)
    return potential_cache_status(resolved.canonical)


def test_potential(
    potential: str = "aimnet2",
    *,
    device: str | torch.device = "auto",
    dtype: Literal["float32", "float64"] | torch.dtype | None = None,
    compile_model: bool = False,
    offline: bool = False,
    allow_unsafe_pickle: bool = False,
) -> dict[str, Any]:
    """Preflight, load, and run a single-methane energy/force smoke test on ``potential``.

    Custom ``.pt`` files require TorchScript archives by default; pass
    ``allow_unsafe_pickle=True`` only for trusted eager pickled checkpoints (enables
    ``torch.load(..., weights_only=False)`` and emits a ``UserWarning``).
    """
    name = _require_potential_name(potential)
    resolved = preflight_potential(name, offline=offline)

    import torch

    from Auto3D.engines.potentials.batch import MolecularBatch
    from Auto3D.engines.torch_config import resolve_single_device

    torch_device = resolve_single_device(device)
    started = time.monotonic()
    loaded = create_potential(
        resolved.canonical,
        device=torch_device,
        offline=offline,
        compile_model=compile_model,
        use_cache=False,
        dtype=dtype,
        allow_unsafe_pickle=allow_unsafe_pickle,
    )
    coords = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [0.63, 0.63, 0.63],
                [-0.63, -0.63, 0.63],
                [0.63, -0.63, -0.63],
                [-0.63, 0.63, -0.63],
            ]
        ],
        dtype=loaded.dtype,
        device=loaded.device,
    )
    encoded = loaded.encode_species([6, 1, 1, 1, 1])
    species = torch.tensor([encoded], dtype=torch.long, device=loaded.device)
    charges = torch.tensor([0.0], dtype=loaded.dtype, device=loaded.device)
    batch = MolecularBatch.unpadded(coords, species, charges)
    with torch.enable_grad():
        energy, forces = loaded.energy_and_forces(batch)
    elapsed = time.monotonic() - started

    if not (bool(torch.isfinite(energy).all()) and bool(torch.isfinite(forces).all())):
        raise NumericalError(
            f"{resolved.canonical} produced non-finite energy or forces on methane."
        )

    e_ev = float(energy.detach().reshape(-1)[0].item())
    e_ha = e_ev * EV_TO_HARTREE
    f_norms = torch.linalg.vector_norm(forces.detach().squeeze(0), dim=-1)
    max_force = float(f_norms.max().item())

    return {
        "potential": name,
        "canonical_name": resolved.canonical,
        "device": str(loaded.device),
        "dtype": str(loaded.dtype).removeprefix("torch."),
        "energy_ev": e_ev,
        "energy_hartree": e_ha,
        "max_force_ev_a": max_force,
        "elapsed_seconds": elapsed,
    }


def clear_potential_cache() -> None:
    """Release all cached potential instances."""
    _clear_potential_cache()
