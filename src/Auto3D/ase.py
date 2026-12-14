"""Optional ASE interoperability facade (requires ``Auto3D[ase]``).

Pure stdlib at import time; symbols resolve lazily from
``Auto3D.engines.thermo.ase_bridge`` via PEP 562 ``__getattr__`` while remaining
strictly typed for PEP 561 type checkers.
"""

from typing import TYPE_CHECKING
from typing import Any as _Any

__all__ = [
    "ASEBFGSRelaxer",
    "Auto3DCalculator",
    "mol_to_atoms",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ASEBFGSRelaxer": ("Auto3D.engines.thermo.ase_bridge", "ASEBFGSRelaxer"),
    "Auto3DCalculator": ("Auto3D.engines.thermo.ase_bridge", "Auto3DCalculator"),
    "mol_to_atoms": ("Auto3D.engines.thermo.ase_bridge", "mol_to_atoms"),
}

if TYPE_CHECKING:
    from Auto3D.engines.thermo.ase_bridge import ASEBFGSRelaxer as ASEBFGSRelaxer
    from Auto3D.engines.thermo.ase_bridge import Auto3DCalculator as Auto3DCalculator
    from Auto3D.engines.thermo.ase_bridge import mol_to_atoms as mol_to_atoms
else:

    def __getattr__(name: str) -> _Any:
        """Lazily resolve and cache optional ASE bridge symbols."""
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            value = getattr(importlib.import_module(module_name), attr)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted public ASE bridge exports."""
    return sorted(__all__)
