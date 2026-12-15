"""Neural network potential specifications, batches, protocol, registry, policy, and backends.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.engines.potentials`` or
metadata/registry submodules never eagerly loads PyTorch, NumPy, or RDKit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Protocol & Autograd Base
    "BaseAutogradPotential",
    "CustomModule",
    "Potential",
    # Batches
    "MolecularBatch",
    "RaggedBatch",
    # Specs & Metadata
    "CacheStatus",
    "Capabilities",
    "DependencySpec",
    "ELEMENT_SYMBOLS",
    "PotentialDisplay",
    "PotentialFamily",
    "PotentialSpec",
    "ResolvedPotential",
    "format_elements",
    # Registry
    "POTENTIALS",
    "PotentialRegistry",
    "clear_potential_cache",
    "create_potential",
    "get_potential_info",
    "list_potentials",
    "potential_cache_status",
    "preflight_potential",
    "register_potential",
    "register_potential_family",
    "resolve_potential",
    "unregister_potential",
    # Compatibility Policy
    "check_molecule_compatibility",
    "validate_molecules",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Protocol & Autograd Base
    "BaseAutogradPotential": ("Auto3D.engines.potentials.protocol", "BaseAutogradPotential"),
    "CustomModule": ("Auto3D.engines.potentials.backends.custom", "CustomModule"),
    "Potential": ("Auto3D.engines.potentials.protocol", "Potential"),
    # Batches
    "MolecularBatch": ("Auto3D.engines.potentials.batch", "MolecularBatch"),
    "RaggedBatch": ("Auto3D.engines.potentials.batch", "RaggedBatch"),
    # Specs & Metadata
    "CacheStatus": ("Auto3D.engines.potentials.spec", "CacheStatus"),
    "Capabilities": ("Auto3D.engines.potentials.spec", "Capabilities"),
    "DependencySpec": ("Auto3D.engines.potentials.spec", "DependencySpec"),
    "ELEMENT_SYMBOLS": ("Auto3D.engines.potentials.spec", "ELEMENT_SYMBOLS"),
    "PotentialDisplay": ("Auto3D.engines.potentials.spec", "PotentialDisplay"),
    "PotentialFamily": ("Auto3D.engines.potentials.spec", "PotentialFamily"),
    "PotentialSpec": ("Auto3D.engines.potentials.spec", "PotentialSpec"),
    "ResolvedPotential": ("Auto3D.engines.potentials.spec", "ResolvedPotential"),
    "format_elements": ("Auto3D.engines.potentials.spec", "format_elements"),
    # Registry
    "POTENTIALS": ("Auto3D.engines.potentials.registry", "POTENTIALS"),
    "PotentialRegistry": ("Auto3D.engines.potentials.registry", "PotentialRegistry"),
    "clear_potential_cache": ("Auto3D.engines.potentials.registry", "clear_potential_cache"),
    "create_potential": ("Auto3D.engines.potentials.registry", "create_potential"),
    "get_potential_info": ("Auto3D.engines.potentials.registry", "get_potential_info"),
    "list_potentials": ("Auto3D.engines.potentials.registry", "list_potentials"),
    "potential_cache_status": ("Auto3D.engines.potentials.registry", "potential_cache_status"),
    "preflight_potential": ("Auto3D.engines.potentials.registry", "preflight_potential"),
    "register_potential": ("Auto3D.engines.potentials.registry", "register_potential"),
    "register_potential_family": (
        "Auto3D.engines.potentials.registry",
        "register_potential_family",
    ),
    "resolve_potential": ("Auto3D.engines.potentials.registry", "resolve_potential"),
    "unregister_potential": ("Auto3D.engines.potentials.registry", "unregister_potential"),
    # Compatibility Policy
    "check_molecule_compatibility": (
        "Auto3D.engines.potentials.policy",
        "check_molecule_compatibility",
    ),
    "validate_molecules": ("Auto3D.engines.potentials.policy", "validate_molecules"),
}

if TYPE_CHECKING:
    from Auto3D.engines.potentials.backends.custom import CustomModule as CustomModule
    from Auto3D.engines.potentials.batch import MolecularBatch as MolecularBatch
    from Auto3D.engines.potentials.batch import RaggedBatch as RaggedBatch
    from Auto3D.engines.potentials.policy import (
        check_molecule_compatibility as check_molecule_compatibility,
    )
    from Auto3D.engines.potentials.policy import validate_molecules as validate_molecules
    from Auto3D.engines.potentials.protocol import BaseAutogradPotential as BaseAutogradPotential
    from Auto3D.engines.potentials.protocol import Potential as Potential
    from Auto3D.engines.potentials.registry import POTENTIALS as POTENTIALS
    from Auto3D.engines.potentials.registry import PotentialRegistry as PotentialRegistry
    from Auto3D.engines.potentials.registry import clear_potential_cache as clear_potential_cache
    from Auto3D.engines.potentials.registry import create_potential as create_potential
    from Auto3D.engines.potentials.registry import get_potential_info as get_potential_info
    from Auto3D.engines.potentials.registry import list_potentials as list_potentials
    from Auto3D.engines.potentials.registry import (
        potential_cache_status as potential_cache_status,
    )
    from Auto3D.engines.potentials.registry import preflight_potential as preflight_potential
    from Auto3D.engines.potentials.registry import register_potential as register_potential
    from Auto3D.engines.potentials.registry import (
        register_potential_family as register_potential_family,
    )
    from Auto3D.engines.potentials.registry import resolve_potential as resolve_potential
    from Auto3D.engines.potentials.registry import unregister_potential as unregister_potential
    from Auto3D.engines.potentials.spec import ELEMENT_SYMBOLS as ELEMENT_SYMBOLS
    from Auto3D.engines.potentials.spec import CacheStatus as CacheStatus
    from Auto3D.engines.potentials.spec import Capabilities as Capabilities
    from Auto3D.engines.potentials.spec import DependencySpec as DependencySpec
    from Auto3D.engines.potentials.spec import PotentialDisplay as PotentialDisplay
    from Auto3D.engines.potentials.spec import PotentialFamily as PotentialFamily
    from Auto3D.engines.potentials.spec import PotentialSpec as PotentialSpec
    from Auto3D.engines.potentials.spec import ResolvedPotential as ResolvedPotential
    from Auto3D.engines.potentials.spec import format_elements as format_elements
else:

    def __getattr__(name: str) -> Any:
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            return getattr(importlib.import_module(module_name), attr)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    import types

    submodules = {
        name
        for name, obj in globals().items()
        if not name.startswith("_") and isinstance(obj, types.ModuleType)
    }
    return sorted(set(__all__) | submodules)
