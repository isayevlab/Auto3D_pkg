"""Lazy, zero-RDKit typed registries for isomer and tautomer backends.

Built-in backends are registered via lazy zero-arg factories so importing this
module and querying :func:`list_isomer_backends` or :func:`list_tautomer_backends`
never loads ``rdkit``, ``numpy``, or ``torch``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeAlias, cast

from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.registry import Registry

if TYPE_CHECKING:
    from Auto3D.engines.isomers.protocols import IsomerBackend, TautomerBackend

IsomerBackendFactory: TypeAlias = type["IsomerBackend"] | Callable[[], "IsomerBackend"]
TautomerBackendFactory: TypeAlias = type["TautomerBackend"] | Callable[[], "TautomerBackend"]

ISOMER_BACKENDS: Registry[IsomerBackendFactory, str | None] = Registry(
    "isomer backend",
    case_insensitive=True,
    entry_point_group="auto3d.isomers",
)

TAUTOMER_BACKENDS: Registry[TautomerBackendFactory, str | None] = Registry(
    "tautomer backend",
    case_insensitive=True,
    entry_point_group="auto3d.tautomers",
)


def _require_str_name(kind: str, name: object) -> str:
    if not isinstance(name, str):
        raise ConfigurationError(f"{kind} name must be a string, got {type(name).__name__}.")
    return name.strip()


def _normalize_registration_names(
    kind: str,
    name: str,
    aliases: Sequence[str],
) -> tuple[str, tuple[str, ...]]:
    canonical = _require_str_name(kind, name)
    if not canonical:
        raise ConfigurationError(f"{kind} name must not be empty.")
    if isinstance(aliases, (str, bytes)) or not isinstance(aliases, Sequence):
        raise ConfigurationError(
            f"{kind} aliases must be a sequence of strings, got {type(aliases).__name__}."
        )
    normalized: list[str] = []
    for alias in aliases:
        if not isinstance(alias, str):
            raise ConfigurationError(
                f"{kind} aliases must contain only strings, got {type(alias).__name__}."
            )
        stripped = alias.strip()
        if not stripped:
            raise ConfigurationError(f"{kind} aliases must not be empty.")
        normalized.append(stripped)
    return canonical, tuple(normalized)


def register_isomer_backend(
    name: str,
    backend_cls_or_factory: IsomerBackendFactory,
    *,
    aliases: Sequence[str] = (),
    meta: str | None = None,
    replace: bool = False,
) -> None:
    """Register an :class:`IsomerBackend` class or zero-arg factory under ``name``."""
    if not callable(backend_cls_or_factory):
        raise ConfigurationError(
            f"Isomer backend {name!r} must be a class or zero-arg factory callable, "
            f"got {type(backend_cls_or_factory).__name__}."
        )
    canonical, alias_tuple = _normalize_registration_names("Isomer backend", name, aliases)
    ISOMER_BACKENDS.register(
        canonical,
        backend_cls_or_factory,
        meta=meta,
        aliases=alias_tuple,
        replace=replace,
    )


def unregister_isomer_backend(name: str) -> bool:
    """Remove the isomer backend registered under ``name`` (or alias)."""
    return ISOMER_BACKENDS.unregister(_require_str_name("Isomer backend", name))


def list_isomer_backends() -> tuple[str, ...]:
    """Return canonical names of all registered isomer backends sorted alphabetically."""
    return tuple(ISOMER_BACKENDS.names())


def create_isomer_backend(name: str) -> IsomerBackend:
    """Instantiate the isomer backend registered under ``name``."""
    factory = cast(
        "Callable[[], IsomerBackend]",
        ISOMER_BACKENDS.resolve(_require_str_name("Isomer backend", name)),
    )
    return factory()


def register_tautomer_backend(
    name: str,
    backend_cls_or_factory: TautomerBackendFactory,
    *,
    aliases: Sequence[str] = (),
    meta: str | None = None,
    replace: bool = False,
) -> None:
    """Register a :class:`TautomerBackend` class or zero-arg factory under ``name``."""
    if not callable(backend_cls_or_factory):
        raise ConfigurationError(
            f"Tautomer backend {name!r} must be a class or zero-arg factory callable, "
            f"got {type(backend_cls_or_factory).__name__}."
        )
    canonical, alias_tuple = _normalize_registration_names("Tautomer backend", name, aliases)
    TAUTOMER_BACKENDS.register(
        canonical,
        backend_cls_or_factory,
        meta=meta,
        aliases=alias_tuple,
        replace=replace,
    )


def unregister_tautomer_backend(name: str) -> bool:
    """Remove the tautomer backend registered under ``name`` (or alias)."""
    return TAUTOMER_BACKENDS.unregister(_require_str_name("Tautomer backend", name))


def list_tautomer_backends() -> tuple[str, ...]:
    """Return canonical names of all registered tautomer backends sorted alphabetically."""
    return tuple(TAUTOMER_BACKENDS.names())


def create_tautomer_backend(name: str) -> TautomerBackend:
    """Instantiate the tautomer backend registered under ``name``."""
    factory = cast(
        "Callable[[], TautomerBackend]",
        TAUTOMER_BACKENDS.resolve(_require_str_name("Tautomer backend", name)),
    )
    return factory()


def _create_rdkit_isomer_backend() -> IsomerBackend:
    from Auto3D.engines.isomers.rdkit import RDKitIsomerBackend

    return RDKitIsomerBackend()


def _create_omega_isomer_backend() -> IsomerBackend:
    from Auto3D.engines.isomers.omega import OmegaIsomerBackend

    return OmegaIsomerBackend()


def _create_rdkit_tautomer_backend() -> TautomerBackend:
    from Auto3D.engines.isomers.tautomer_rdkit import RDKitTautomerBackend

    return RDKitTautomerBackend()


def _create_oechem_tautomer_backend() -> TautomerBackend:
    from Auto3D.engines.isomers.tautomer_oechem import OEChemTautomerBackend

    return OEChemTautomerBackend()


register_isomer_backend(
    "rdkit",
    _create_rdkit_isomer_backend,
    meta="RDKit ETKDGv3 stereoisomer and conformer backend",
)
register_isomer_backend(
    "omega",
    _create_omega_isomer_backend,
    meta="OpenEye Omega/Flipper stereoisomer and conformer backend",
)

register_tautomer_backend(
    "rdkit",
    _create_rdkit_tautomer_backend,
    meta="RDKit TautomerEnumerator with transition-graph stereochemistry policy",
)
register_tautomer_backend(
    "oechem",
    _create_oechem_tautomer_backend,
    meta="OpenEye OEQuacPac reasonable-tautomer backend",
)


__all__ = [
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
]
