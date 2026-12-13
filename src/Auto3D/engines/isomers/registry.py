"""Typed registries and direct constructors for isomer and tautomer backends."""

from __future__ import annotations

from Auto3D.engines.isomers.omega import OmegaIsomerBackend
from Auto3D.engines.isomers.protocols import IsomerBackend, TautomerBackend
from Auto3D.engines.isomers.rdkit import RDKitIsomerBackend
from Auto3D.engines.isomers.tautomer_oechem import OEChemTautomerBackend
from Auto3D.engines.isomers.tautomer_rdkit import RDKitTautomerBackend
from Auto3D.foundation.registry import Registry

ISOMER_BACKENDS: Registry[type[IsomerBackend], str] = Registry(
    "isomer backend",
    case_insensitive=True,
    entry_point_group="auto3d.isomers",
)

TAUTOMER_BACKENDS: Registry[type[TautomerBackend], str] = Registry(
    "tautomer backend",
    case_insensitive=True,
    entry_point_group="auto3d.tautomers",
)


def register_isomer_backend(
    name: str,
    cls: type[IsomerBackend],
    *,
    description: str = "",
    aliases: tuple[str, ...] = (),
) -> None:
    """Register an :class:`IsomerBackend` implementation under ``name``."""
    ISOMER_BACKENDS.register(name, cls, description, aliases=aliases)


def register_tautomer_backend(
    name: str,
    cls: type[TautomerBackend],
    *,
    description: str = "",
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a :class:`TautomerBackend` implementation under ``name``."""
    TAUTOMER_BACKENDS.register(name, cls, description, aliases=aliases)


def create_isomer_backend(name: str) -> IsomerBackend:
    """Instantiate the isomer backend registered under ``name``."""
    return ISOMER_BACKENDS.resolve(name)()


def create_tautomer_backend(name: str) -> TautomerBackend:
    """Instantiate the tautomer backend registered under ``name``."""
    return TAUTOMER_BACKENDS.resolve(name)()


def available_isomer_backends() -> list[str]:
    """Return canonical names of all registered isomer backends."""
    return ISOMER_BACKENDS.names()


def available_tautomer_backends() -> list[str]:
    """Return canonical names of all registered tautomer backends."""
    return TAUTOMER_BACKENDS.names()


register_isomer_backend(
    "rdkit",
    RDKitIsomerBackend,
    description="RDKit ETKDGv3 stereoisomer and conformer backend",
)
register_isomer_backend(
    "omega",
    OmegaIsomerBackend,
    description="OpenEye Omega/Flipper stereoisomer and conformer backend",
)

register_tautomer_backend(
    "rdkit",
    RDKitTautomerBackend,
    description="RDKit TautomerEnumerator with transition-graph stereochemistry policy",
)
register_tautomer_backend(
    "oechem",
    OEChemTautomerBackend,
    description="OpenEye OEQuacPac reasonable-tautomer backend",
)
