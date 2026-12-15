"""Public API facade (L5): file-path and in-memory RDKit/SMILES workflows for Auto3D.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.api`` never eagerly loads
PyTorch, RDKit, NumPy, or Rich.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any as _Any

__all__ = [
    "clear_potential_cache",
    "compute_energy",
    "compute_thermo",
    "enumerate_tautomers",
    "fetch_potential",
    "generate_conformers",
    "generate_tautomers",
    "get_potential_info",
    "list_potentials",
    "load_potential",
    "optimize_geometry",
    "rank_conformers",
    "select_tautomers",
    "test_potential",
    "validate_input",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "clear_potential_cache": ("Auto3D.api.potentials", "clear_potential_cache"),
    "compute_energy": ("Auto3D.api.energy", "compute_energy"),
    "compute_thermo": ("Auto3D.api.thermo", "compute_thermo"),
    "enumerate_tautomers": ("Auto3D.api.tautomers", "enumerate_tautomers"),
    "fetch_potential": ("Auto3D.api.potentials", "fetch_potential"),
    "generate_conformers": ("Auto3D.api.conformers", "generate_conformers"),
    "generate_tautomers": ("Auto3D.api.tautomers", "generate_tautomers"),
    "get_potential_info": ("Auto3D.api.potentials", "get_potential_info"),
    "list_potentials": ("Auto3D.api.potentials", "list_potentials"),
    "load_potential": ("Auto3D.api.potentials", "load_potential"),
    "optimize_geometry": ("Auto3D.api.optimize", "optimize_geometry"),
    "rank_conformers": ("Auto3D.api.ranking", "rank_conformers"),
    "select_tautomers": ("Auto3D.api.tautomers", "select_tautomers"),
    "test_potential": ("Auto3D.api.potentials", "test_potential"),
    "validate_input": ("Auto3D.api.validation", "validate_input"),
}

if TYPE_CHECKING:
    from Auto3D.api.conformers import generate_conformers as generate_conformers
    from Auto3D.api.energy import compute_energy as compute_energy
    from Auto3D.api.optimize import optimize_geometry as optimize_geometry
    from Auto3D.api.potentials import clear_potential_cache as clear_potential_cache
    from Auto3D.api.potentials import fetch_potential as fetch_potential
    from Auto3D.api.potentials import get_potential_info as get_potential_info
    from Auto3D.api.potentials import list_potentials as list_potentials
    from Auto3D.api.potentials import load_potential as load_potential
    from Auto3D.api.potentials import test_potential as test_potential
    from Auto3D.api.ranking import rank_conformers as rank_conformers
    from Auto3D.api.tautomers import enumerate_tautomers as enumerate_tautomers
    from Auto3D.api.tautomers import generate_tautomers as generate_tautomers
    from Auto3D.api.tautomers import select_tautomers as select_tautomers
    from Auto3D.api.thermo import compute_thermo as compute_thermo
    from Auto3D.api.validation import validate_input as validate_input
else:

    def __getattr__(name: str) -> _Any:
        """Lazily resolve and cache public L5 API symbols."""
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            value = getattr(importlib.import_module(module_name), attr)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted public exports plus any already-imported child submodules."""
    import types

    submodules = {
        name
        for name, obj in globals().items()
        if not name.startswith("_") and isinstance(obj, types.ModuleType)
    }
    return sorted(set(__all__) | submodules)
