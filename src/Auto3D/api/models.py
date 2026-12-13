"""Public potential discovery, loading, caching, and plugin registration API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from Auto3D.engines.potentials.registry import (
    clear_potential_cache,
    create_potential,
    list_potentials,
    resolve_potential,
)
from Auto3D.engines.potentials.registry import (
    register_family as _register_family,
)
from Auto3D.engines.potentials.registry import (
    register_potential as _register_potential,
)
from Auto3D.engines.potentials.spec import BackendFamily, BackendSpec
from Auto3D.foundation.exceptions import ConfigurationError

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

__all__ = [
    "clear_model_cache",
    "get_model_info",
    "list_models",
    "load_model",
    "register_family",
    "register_potential",
]


def load_model(
    engine: str = "aimnet2",
    *,
    device: str | torch.device = "auto",
    compile_model: bool | None = None,
    dtype: Literal["float32", "float64"] = "float32",
    use_cache: bool = True,
) -> Potential:
    """Load (or retrieve from cache) a neural network :class:`Potential` for ``engine``."""
    if dtype not in ("float32", "float64"):
        raise ConfigurationError(f"dtype must be 'float32' or 'float64', got {dtype!r}.")
    return create_potential(
        engine,
        device=device,
        compile_model=compile_model,
        use_cache=use_cache,
        double=(dtype == "float64"),
    )


def list_models() -> list[BackendSpec]:
    """Return specifications for all featured and registered potential backends."""
    return list_potentials()


def get_model_info(engine: str) -> BackendSpec:
    """Resolve ``engine`` and return its :class:`BackendSpec` without loading weights."""
    return resolve_potential(engine).spec


def clear_model_cache() -> None:
    """Release all cached potential instances."""
    clear_potential_cache()


def register_potential(spec: BackendSpec) -> None:
    """Register a custom :class:`BackendSpec` in the default potential registry."""
    _register_potential(spec)


def register_family(family: BackendFamily) -> None:
    """Register a dynamic :class:`BackendFamily` in the default potential registry."""
    _register_family(family)
