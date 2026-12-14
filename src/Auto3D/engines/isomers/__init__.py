"""Isomer and tautomer backends (L3): protocol-driven RDKit and OpenEye implementations.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.engines.isomers`` or its
protocol/registry submodules never eagerly pulls in ``rdkit``, ``numpy``, or ``torch``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Protocols
    "IsomerBackend",
    "TautomerBackend",
    # Registries & Helpers
    "ISOMER_BACKENDS",
    "TAUTOMER_BACKENDS",
    "IsomerBackendFactory",
    "TautomerBackendFactory",
    "create_isomer_backend",
    "create_tautomer_backend",
    "list_isomer_backends",
    "list_tautomer_backends",
    "register_isomer_backend",
    "register_tautomer_backend",
    "unregister_isomer_backend",
    "unregister_tautomer_backend",
    # Built-in Backends
    "OMEGA_MODES",
    "OEChemTautomerBackend",
    "OmegaIsomerBackend",
    "RDKitIsomerBackend",
    "RDKitTautomerBackend",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Protocols
    "IsomerBackend": ("Auto3D.engines.isomers.protocols", "IsomerBackend"),
    "TautomerBackend": ("Auto3D.engines.isomers.protocols", "TautomerBackend"),
    # Registries & Helpers
    "ISOMER_BACKENDS": ("Auto3D.engines.isomers.registry", "ISOMER_BACKENDS"),
    "TAUTOMER_BACKENDS": ("Auto3D.engines.isomers.registry", "TAUTOMER_BACKENDS"),
    "IsomerBackendFactory": ("Auto3D.engines.isomers.registry", "IsomerBackendFactory"),
    "TautomerBackendFactory": ("Auto3D.engines.isomers.registry", "TautomerBackendFactory"),
    "create_isomer_backend": ("Auto3D.engines.isomers.registry", "create_isomer_backend"),
    "create_tautomer_backend": ("Auto3D.engines.isomers.registry", "create_tautomer_backend"),
    "list_isomer_backends": ("Auto3D.engines.isomers.registry", "list_isomer_backends"),
    "list_tautomer_backends": ("Auto3D.engines.isomers.registry", "list_tautomer_backends"),
    "register_isomer_backend": ("Auto3D.engines.isomers.registry", "register_isomer_backend"),
    "register_tautomer_backend": ("Auto3D.engines.isomers.registry", "register_tautomer_backend"),
    "unregister_isomer_backend": ("Auto3D.engines.isomers.registry", "unregister_isomer_backend"),
    "unregister_tautomer_backend": (
        "Auto3D.engines.isomers.registry",
        "unregister_tautomer_backend",
    ),
    # Built-in Backends
    "OMEGA_MODES": ("Auto3D.engines.isomers.omega", "OMEGA_MODES"),
    "OEChemTautomerBackend": ("Auto3D.engines.isomers.tautomer_oechem", "OEChemTautomerBackend"),
    "OmegaIsomerBackend": ("Auto3D.engines.isomers.omega", "OmegaIsomerBackend"),
    "RDKitIsomerBackend": ("Auto3D.engines.isomers.rdkit", "RDKitIsomerBackend"),
    "RDKitTautomerBackend": ("Auto3D.engines.isomers.tautomer_rdkit", "RDKitTautomerBackend"),
}

if TYPE_CHECKING:
    from Auto3D.engines.isomers.omega import OMEGA_MODES as OMEGA_MODES
    from Auto3D.engines.isomers.omega import OmegaIsomerBackend as OmegaIsomerBackend
    from Auto3D.engines.isomers.protocols import IsomerBackend as IsomerBackend
    from Auto3D.engines.isomers.protocols import TautomerBackend as TautomerBackend
    from Auto3D.engines.isomers.rdkit import RDKitIsomerBackend as RDKitIsomerBackend
    from Auto3D.engines.isomers.registry import ISOMER_BACKENDS as ISOMER_BACKENDS
    from Auto3D.engines.isomers.registry import TAUTOMER_BACKENDS as TAUTOMER_BACKENDS
    from Auto3D.engines.isomers.registry import IsomerBackendFactory as IsomerBackendFactory
    from Auto3D.engines.isomers.registry import TautomerBackendFactory as TautomerBackendFactory
    from Auto3D.engines.isomers.registry import create_isomer_backend as create_isomer_backend
    from Auto3D.engines.isomers.registry import create_tautomer_backend as create_tautomer_backend
    from Auto3D.engines.isomers.registry import list_isomer_backends as list_isomer_backends
    from Auto3D.engines.isomers.registry import list_tautomer_backends as list_tautomer_backends
    from Auto3D.engines.isomers.registry import register_isomer_backend as register_isomer_backend
    from Auto3D.engines.isomers.registry import (
        register_tautomer_backend as register_tautomer_backend,
    )
    from Auto3D.engines.isomers.registry import (
        unregister_isomer_backend as unregister_isomer_backend,
    )
    from Auto3D.engines.isomers.registry import (
        unregister_tautomer_backend as unregister_tautomer_backend,
    )
    from Auto3D.engines.isomers.tautomer_oechem import (
        OEChemTautomerBackend as OEChemTautomerBackend,
    )
    from Auto3D.engines.isomers.tautomer_rdkit import RDKitTautomerBackend as RDKitTautomerBackend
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
