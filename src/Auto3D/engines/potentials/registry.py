"""Potential registry, CWD-hijack-safe resolution, preflight, cache status, and caching.

Pure stdlib + ``foundation`` + ``spec`` at module import time (zero top-level ``torch``,
``numpy``, or ``rdkit`` imports).
"""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from Auto3D.engines.potentials.spec import (
    CacheStatus,
    PotentialDisplay,
    PotentialFamily,
    PotentialSpec,
    ResolvedPotential,
)
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError, PotentialLoadError
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.registry import Registry

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

logger = get_logger(__name__)

ENTRY_POINT_GROUP = "auto3d.potentials"

__all__ = [
    "ENTRY_POINT_GROUP",
    "POTENTIALS",
    "PotentialRegistry",
    "clear_potential_cache",
    "create_potential",
    "get_potential_info",
    "is_explicit_local_path",
    "list_potentials",
    "potential_cache_status",
    "preflight_potential",
    "register_potential",
    "register_potential_family",
    "resolve_potential",
    "unregister_potential",
]


def is_explicit_local_path(name: str) -> bool:
    """Return True if ``name`` is syntactically an explicit filesystem path."""
    if not name:
        return False
    if os.sep in name or (os.altsep is not None and os.altsep in name):
        return True
    if name.startswith(("./", "../")):
        return True
    return Path(name).is_absolute()


def _is_regular_file(path: Path) -> bool:
    try:
        return path.is_file()
    except AttributeError:
        return os.path.isfile(path)


def _is_directory(path: Path) -> bool:
    try:
        return path.is_dir()
    except AttributeError:
        return os.path.isdir(path)


def _is_family_instance(obj: object) -> bool:
    return not isinstance(obj, type) and isinstance(obj, PotentialFamily)


def _resolve_double_flag(
    dtype: Literal["float32", "float64"] | torch.dtype | None,
    double: bool,
) -> bool:
    if dtype is None:
        return bool(double)
    if isinstance(dtype, str):
        norm = dtype.strip().lower()
        if norm == "float32":
            if double:
                raise ConfigurationError("Conflicting options: dtype='float32' and double=True.")
            return False
        if norm == "float64":
            return True
        raise ConfigurationError(f"dtype must be 'float32' or 'float64', got {dtype!r}.")

    import torch

    if dtype == torch.float32:
        if double:
            raise ConfigurationError("Conflicting options: dtype=torch.float32 and double=True.")
        return False
    if dtype == torch.float64:
        return True
    raise ConfigurationError(
        f"Unsupported dtype {dtype!r}; expected 'float32', 'float64', "
        "torch.float32, or torch.float64."
    )


class PotentialRegistry:
    """Registry of built-in, family, plugin, and local-file neural network potentials."""

    def __init__(self, *, load_builtins: bool = True, load_plugins: bool = True) -> None:
        self._registry: Registry[PotentialSpec, PotentialDisplay] = Registry(
            kind="potential",
            case_insensitive=True,
        )
        self._families: list[PotentialFamily] = []
        self._cache: dict[tuple[Any, ...], Potential] = {}
        self._load_builtins = load_builtins
        self._load_plugins = load_plugins
        self._builtins_loaded = False
        self._plugins_loaded = False
        self._initializing = False

    def _ensure_initialized(self) -> None:
        if self._initializing:
            return
        if (not self._load_builtins or self._builtins_loaded) and (
            not self._load_plugins or self._plugins_loaded
        ):
            return
        self._initializing = True
        try:
            if self._load_builtins and not self._builtins_loaded:
                self._builtins_loaded = True
                from Auto3D.engines.potentials.backends import register_builtins

                register_builtins(self)
            if self._load_plugins and not self._plugins_loaded:
                self._plugins_loaded = True
                self._discover_entry_points()
        finally:
            self._initializing = False

    def _discover_entry_points(self) -> None:
        for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
            try:
                loaded = ep.load()
                if isinstance(loaded, PotentialSpec):
                    self.register(loaded)
                elif _is_family_instance(loaded):
                    self.register_family(loaded)
                elif callable(loaded) and not isinstance(loaded, type):
                    result = loaded(self)
                    if isinstance(result, PotentialSpec):
                        self.register(result)
                    elif _is_family_instance(result):
                        self.register_family(result)
                else:
                    logger.warning(
                        "Ignoring potential entry point %r (%s): unsupported object %s.",
                        ep.name,
                        ENTRY_POINT_GROUP,
                        type(loaded).__name__,
                    )
            except Exception as exc:
                logger.warning(
                    "Failed to load potential entry point %r (%s): %s",
                    ep.name,
                    ENTRY_POINT_GROUP,
                    exc,
                )

    def _evict_builtin_cache(self, canonical: str) -> None:
        folded = canonical.casefold()
        stale = [k for k in self._cache if k[0] == "builtin" and str(k[1]).casefold() == folded]
        for key in stale:
            del self._cache[key]

    def register(self, spec: PotentialSpec, *, replace: bool = False) -> None:
        """Register a single :class:`PotentialSpec` (optionally replacing an existing entry)."""
        self._ensure_initialized()
        replaced_canonical: str | None = None
        if replace and spec.name in self._registry:
            replaced_canonical = self._registry.entry(spec.name).name
        self._registry.register(
            spec.name,
            spec,
            spec.display,
            aliases=spec.aliases,
            replace=replace,
        )
        if replace:
            self._evict_builtin_cache(spec.name)
            if replaced_canonical is not None and replaced_canonical != spec.name:
                self._evict_builtin_cache(replaced_canonical)

    def unregister(self, name: str) -> bool:
        """Unregister a single potential by canonical name or alias.

        Returns True if an entry was removed, False if ``name`` was not registered.
        """
        self._ensure_initialized()
        canonical = self._registry.entry(name).name if name in self._registry else None
        removed = self._registry.unregister(name)
        if removed and canonical is not None:
            self._evict_builtin_cache(canonical)
        return removed

    def register_family(self, family: PotentialFamily, *, replace: bool = False) -> None:
        """Register a dynamic :class:`PotentialFamily` (e.g. AIMNet2)."""
        self._ensure_initialized()
        prefix_key = family.prefix.casefold()
        for idx, existing in enumerate(self._families):
            if existing.prefix.casefold() == prefix_key:
                if not replace:
                    raise ConfigurationError(
                        f"Potential family with prefix {family.prefix!r} is already registered."
                    )
                self._families[idx] = family
                stale = [
                    k
                    for k in self._cache
                    if k[0] == "builtin" and str(k[1]).casefold().startswith(prefix_key)
                ]
                for key in stale:
                    del self._cache[key]
                return
        self._families.append(family)

    def unregister_family(self, prefix: str) -> bool:
        """Unregister a dynamic potential family by its ``prefix``."""
        self._ensure_initialized()
        prefix_key = prefix.casefold()
        for idx, existing in enumerate(self._families):
            if existing.prefix.casefold() == prefix_key:
                del self._families[idx]
                stale = [
                    k
                    for k in self._cache
                    if k[0] == "builtin" and str(k[1]).casefold().startswith(prefix_key)
                ]
                for key in stale:
                    del self._cache[key]
                return True
        return False

    def list_specs(self) -> list[PotentialSpec]:
        """Return featured family specs followed by registered single-backend specs."""
        self._ensure_initialized()
        specs: list[PotentialSpec] = []
        seen: set[str] = set()
        for family in self._families:
            for spec in family.featured_specs():
                key = spec.name.casefold()
                if key in seen:
                    continue
                seen.add(key)
                if spec.name in self._registry:
                    specs.append(self._registry.entry(spec.name).value)
                else:
                    specs.append(spec)
        for entry in self._registry.entries():
            key = entry.name.casefold()
            if key not in seen:
                seen.add(key)
                specs.append(entry.value)
        return specs

    def _custom_resolved(self, name: str) -> ResolvedPotential:
        from Auto3D.engines.potentials.backends.custom import make_custom_spec

        return ResolvedPotential(
            spec=make_custom_spec(name),
            canonical=name,
            is_custom_path=True,
        )

    def resolve(self, name: str) -> ResolvedPotential:
        """Resolve ``name`` to a :class:`ResolvedPotential` without CWD hijack.

        Order:
        1. Explicit local filesystem paths (must be an existing regular file).
        2. Registered single backends and their aliases (case-insensitive).
        3. Registered :class:`PotentialFamily` instances (e.g. AIMNet2).
        4. Bare filename in CWD (must be a regular file, never a directory).
        5. Otherwise raise :class:`ConfigurationError`.
        """
        if not name or not name.strip():
            raise ConfigurationError("Potential name must not be empty.")

        # 1. Explicit filesystem path.
        if is_explicit_local_path(name):
            path = Path(name)
            if _is_regular_file(path):
                return self._custom_resolved(name)
            if _is_directory(path):
                raise ConfigurationError(
                    f"Custom potential path {name!r} is a directory, not a model file."
                )
            raise ConfigurationError(f"Custom potential file {name!r} does not exist.")

        self._ensure_initialized()

        # 2. Registered single backends + aliases (case-insensitive).
        if name in self._registry:
            entry = self._registry.entry(name)
            return ResolvedPotential(spec=entry.value, canonical=entry.name, is_custom_path=False)

        # 3. Registered PotentialFamily instances (checked BEFORE CWD!).
        for family in self._families:
            family_spec = family.resolve(name)
            if family_spec is not None:
                return ResolvedPotential(
                    spec=family_spec,
                    canonical=family_spec.name,
                    is_custom_path=False,
                )

        # 4. Bare CWD filename (regular file only, never directories).
        cwd_path = Path(name)
        if _is_regular_file(cwd_path):
            return self._custom_resolved(name)
        if _is_directory(cwd_path):
            raise ConfigurationError(
                f"Potential {name!r} matches a directory in the current working directory, "
                "not a model file."
            )

        # 5. Unrecognized identifier.
        available = ", ".join(spec.name for spec in self.list_specs())
        raise ConfigurationError(
            f"Unknown potential {name!r}. Available built-ins: {available} "
            "(or pass a path to a custom PyTorch model file)."
        )

    def get_info(self, name: str) -> PotentialSpec:
        """Resolve ``name`` and return its :class:`PotentialSpec` without loading weights."""
        return self.resolve(name).spec

    def cache_status(self, name: str) -> CacheStatus:
        """Return lightweight zero-torch weight cache readiness status for ``name``."""
        return self.resolve(name).spec.cache_status()

    def preflight(self, name: str, *, offline: bool = False) -> ResolvedPotential:
        """Resolve ``name``, verify its dependency, and run backend-specific preflight."""
        resolved = self.resolve(name)
        if resolved.spec.dependency is not None:
            resolved.spec.dependency.require()
        if resolved.spec.preflight is not None:
            resolved.spec.preflight(resolved.canonical, offline)
        return resolved

    def create(
        self,
        name: str,
        device: str | torch.device = "auto",
        *,
        offline: bool = False,
        compile_model: bool = False,
        use_cache: bool = True,
        dtype: Literal["float32", "float64"] | torch.dtype | None = None,
        double: bool = False,
    ) -> Potential:
        """Instantiate (or retrieve from cache) a :class:`Potential` for ``name``."""
        use_double = _resolve_double_flag(dtype, double)
        resolved = self.resolve(name)

        if use_double and not resolved.spec.capabilities.supports_fp64:
            raise ConfigurationError(
                f"Potential {resolved.canonical!r} does not support float64 (fp64) precision."
            )

        if resolved.spec.dependency is not None:
            resolved.spec.dependency.require()

        from Auto3D.engines.potentials.protocol import (
            BaseAutogradPotential,
            verify_compiled_potential,
        )
        from Auto3D.engines.torch_config import resolve_single_device

        torch_device = resolve_single_device(device)
        device_key = str(torch_device)
        compile_flag = bool(compile_model)

        file_identity = ""
        file_stamp: tuple[int, int, int] = (0, 0, 0)
        if resolved.is_custom_path:
            path_obj = Path(resolved.canonical)
            if not _is_regular_file(path_obj):
                raise ConfigurationError(
                    f"Custom potential file {resolved.canonical!r} does not exist."
                )
            st = path_obj.stat()
            file_identity = str(path_obj.resolve())
            file_stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
            cache_key: tuple[Any, ...] = (
                "custom",
                file_identity,
                file_stamp,
                device_key,
                compile_flag,
                use_double,
            )
        else:
            cache_key = ("builtin", resolved.canonical, device_key, compile_flag, use_double)

        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        if resolved.spec.preflight is not None:
            resolved.spec.preflight(resolved.canonical, offline)

        potential: Potential = resolved.spec.loader(
            resolved.canonical,
            torch_device,
            compile_model=compile_flag,
        )
        if use_double:
            potential.to_double()

        if compile_flag and isinstance(potential, BaseAutogradPotential) and potential.is_compiled:
            eager = resolved.spec.loader(resolved.canonical, torch_device, compile_model=False)
            if use_double:
                eager.to_double()
            try:
                verify_compiled_potential(potential, eager, torch_device)
            except (NumericalError, PotentialLoadError):
                raise
            except Exception as exc:
                if not resolved.is_custom_path:
                    raise
                logger.warning(
                    "Skipping compile verification for custom potential %r: probe raised %s: %s",
                    name,
                    type(exc).__name__,
                    exc,
                )
            finally:
                potential.rebaseline_compile_counters()
                del eager

        if use_cache:
            if resolved.is_custom_path:
                stale_keys = [
                    k
                    for k in self._cache
                    if k[0] == "custom"
                    and k[1] == file_identity
                    and k[3:] == cache_key[3:]
                    and k[2] != file_stamp
                ]
                for stale_key in stale_keys:
                    del self._cache[stale_key]
            self._cache[cache_key] = potential

        return potential

    def clear_cache(self) -> None:
        """Release all cached potential instances."""
        self._cache.clear()


POTENTIALS: PotentialRegistry = PotentialRegistry()


def resolve_potential(name: str) -> ResolvedPotential:
    """Resolve a potential name, alias, family key, or local model file path."""
    return POTENTIALS.resolve(name)


def get_potential_info(name: str) -> PotentialSpec:
    """Resolve ``name`` and return its :class:`PotentialSpec` without loading weights."""
    return POTENTIALS.get_info(name)


def potential_cache_status(name: str) -> CacheStatus:
    """Return lightweight zero-torch weight cache readiness status for ``name``."""
    return POTENTIALS.cache_status(name)


def preflight_potential(name: str, *, offline: bool = False) -> ResolvedPotential:
    """Validate and preflight a potential before spawning compute workers."""
    return POTENTIALS.preflight(name, offline=offline)


def create_potential(
    name: str,
    device: str | torch.device = "auto",
    *,
    offline: bool = False,
    compile_model: bool = False,
    use_cache: bool = True,
    dtype: Literal["float32", "float64"] | torch.dtype | None = None,
    double: bool = False,
) -> Potential:
    """Create or retrieve a cached :class:`Potential` instance."""
    return POTENTIALS.create(
        name,
        device=device,
        offline=offline,
        compile_model=compile_model,
        use_cache=use_cache,
        dtype=dtype,
        double=double,
    )


def clear_potential_cache() -> None:
    """Clear the default potential instance cache."""
    POTENTIALS.clear_cache()


def list_potentials() -> list[PotentialSpec]:
    """Return all featured and registered potential specifications."""
    return POTENTIALS.list_specs()


def register_potential(spec: PotentialSpec, *, replace: bool = False) -> None:
    """Register a custom :class:`PotentialSpec` in the default registry."""
    POTENTIALS.register(spec, replace=replace)


def unregister_potential(name: str) -> bool:
    """Unregister a custom or built-in single potential from the default registry."""
    return POTENTIALS.unregister(name)


def register_potential_family(family: PotentialFamily, *, replace: bool = False) -> None:
    """Register a custom :class:`PotentialFamily` in the default registry."""
    POTENTIALS.register_family(family, replace=replace)
