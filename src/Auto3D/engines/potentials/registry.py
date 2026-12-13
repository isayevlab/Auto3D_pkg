"""Potential registry, CWD-hijack-safe resolution, preflight, and instance caching."""

from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from Auto3D.engines.potentials.spec import (
    BackendDisplay,
    BackendFamily,
    BackendSpec,
    ResolvedBackend,
)
from Auto3D.foundation.exceptions import ConfigurationError, ModelLoadError, NumericalError
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.registry import Registry

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.protocol import Potential

logger = get_logger(__name__)

ENTRY_POINT_GROUP = "auto3d.potentials"
_COMPILE_ENV_VAR = "AUTO3D_COMPILE_MODEL"
_OFFLINE_ENV_VAR = "AUTO3D_OFFLINE"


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


def _is_truthy_env(var: str) -> bool:
    return os.environ.get(var, "").strip().lower() in ("1", "true", "yes")


def _looks_like_family(obj: object) -> bool:
    return (
        hasattr(obj, "prefix")
        and callable(getattr(obj, "featured_specs", None))
        and callable(getattr(obj, "resolve", None))
    )


class PotentialRegistry:
    """Registry of built-in, family, plugin, and local-file neural network potentials."""

    def __init__(self, *, load_builtins: bool = True, load_plugins: bool = True) -> None:
        self._registry: Registry[BackendSpec, BackendDisplay] = Registry(
            kind="potential",
            case_insensitive=True,
        )
        self._families: list[BackendFamily] = []
        self._cache: dict[tuple[Any, ...], Potential] = {}
        self._load_builtins = load_builtins
        self._load_plugins = load_plugins
        self._builtins_loaded = False
        self._plugins_loaded = False

    def _ensure_initialized(self) -> None:
        if self._load_builtins and not self._builtins_loaded:
            self._builtins_loaded = True
            from Auto3D.engines.potentials.backends import register_builtins

            register_builtins(self)
        if self._load_plugins and not self._plugins_loaded:
            self._plugins_loaded = True
            self._discover_entry_points()

    def _discover_entry_points(self) -> None:
        for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
            try:
                loaded = ep.load()
                if isinstance(loaded, BackendSpec):
                    self.register(loaded)
                elif _looks_like_family(loaded):
                    self.register_family(loaded)
                elif callable(loaded) and not isinstance(loaded, type):
                    result = loaded(self)
                    if isinstance(result, BackendSpec):
                        self.register(result)
                    elif _looks_like_family(result):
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

    def register(self, spec: BackendSpec) -> None:
        """Register a single potential backend specification."""
        self._registry.register(spec.name, spec, spec.display, aliases=spec.aliases)

    def register_family(self, family: BackendFamily) -> None:
        """Register a dynamic potential family (e.g. AIMNet2)."""
        prefix_key = family.prefix.casefold()
        for existing in self._families:
            if existing.prefix.casefold() == prefix_key:
                raise ConfigurationError(
                    f"Potential family with prefix {family.prefix!r} is already registered."
                )
        self._families.append(family)

    def list_specs(self) -> list[BackendSpec]:
        """Return featured family specs followed by registered single-backend specs."""
        self._ensure_initialized()
        specs: list[BackendSpec] = []
        for family in self._families:
            specs.extend(family.featured_specs())
        specs.extend(entry.value for entry in self._registry.entries())
        return specs

    def _custom_resolved(self, name: str) -> ResolvedBackend:
        from Auto3D.engines.potentials.backends.custom import make_custom_spec

        return ResolvedBackend(
            spec=make_custom_spec(name),
            canonical=name,
            is_custom_path=True,
        )

    def resolve(self, name: str) -> ResolvedBackend:
        """Resolve ``name`` to a :class:`ResolvedBackend` without CWD hijack.

        Order:
        1. Explicit local filesystem paths (must be an existing regular file).
        2. Registered single backends and their aliases (case-insensitive).
        3. Registered :class:`BackendFamily` instances (e.g. AIMNet2).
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
            return ResolvedBackend(spec=entry.value, canonical=entry.name, is_custom_path=False)

        # 3. Registered BackendFamily instances (checked BEFORE CWD!).
        for family in self._families:
            family_spec = family.resolve(name)
            if family_spec is not None:
                return ResolvedBackend(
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

    def preflight(self, name: str, *, offline: bool = False) -> ResolvedBackend:
        """Resolve ``name``, verify its dependency, and run backend-specific preflight."""
        resolved = self.resolve(name)
        effective_offline = offline or _is_truthy_env(_OFFLINE_ENV_VAR)
        if resolved.spec.dependency is not None:
            resolved.spec.dependency.require()
        if resolved.spec.preflight is not None:
            resolved.spec.preflight(resolved.canonical, effective_offline)
        return resolved

    def create(
        self,
        name: str,
        device: str | torch.device = "auto",
        *,
        compile_model: bool | None = None,
        use_cache: bool = True,
        double: bool = False,
    ) -> Potential:
        """Instantiate (or retrieve from cache) a :class:`Potential` for ``name``."""
        from Auto3D.engines.potentials.protocol import (
            BaseAutogradPotential,
            verify_compiled_potential,
        )
        from Auto3D.engines.torch_config import resolve_single_device

        resolved = self.resolve(name)
        if resolved.spec.dependency is not None:
            resolved.spec.dependency.require()

        torch_device = resolve_single_device(device)
        device_key = str(torch_device)
        compile_flag = (
            _is_truthy_env(_COMPILE_ENV_VAR) if compile_model is None else bool(compile_model)
        )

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
                double,
            )
        else:
            cache_key = ("builtin", resolved.canonical, device_key, compile_flag, double)

        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        potential: Potential = resolved.spec.loader(
            resolved.canonical,
            torch_device,
            compile_model=compile_flag,
        )
        if double:
            potential.to_double()

        if compile_flag and isinstance(potential, BaseAutogradPotential) and potential.is_compiled:
            eager = resolved.spec.loader(resolved.canonical, torch_device, compile_model=False)
            if double:
                eager.to_double()
            try:
                verify_compiled_potential(potential, eager, torch_device)
            except (NumericalError, ModelLoadError):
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


_DEFAULT_REGISTRY = PotentialRegistry()


def resolve_potential(name: str) -> ResolvedBackend:
    """Resolve a potential name, alias, family key, or local model file path."""
    return _DEFAULT_REGISTRY.resolve(name)


def preflight_potential(name: str, *, offline: bool = False) -> ResolvedBackend:
    """Validate and preflight a potential before spawning compute workers."""
    return _DEFAULT_REGISTRY.preflight(name, offline=offline)


def create_potential(
    name: str,
    device: str | torch.device = "auto",
    *,
    compile_model: bool | None = None,
    use_cache: bool = True,
    double: bool = False,
) -> Potential:
    """Create or retrieve a cached :class:`Potential` instance."""
    return _DEFAULT_REGISTRY.create(
        name,
        device=device,
        compile_model=compile_model,
        use_cache=use_cache,
        double=double,
    )


def clear_potential_cache() -> None:
    """Clear the default potential instance cache."""
    _DEFAULT_REGISTRY.clear_cache()


def list_potentials() -> list[BackendSpec]:
    """Return all featured and registered potential specifications."""
    return _DEFAULT_REGISTRY.list_specs()


def register_potential(spec: BackendSpec) -> None:
    """Register a custom :class:`BackendSpec` in the default registry."""
    _DEFAULT_REGISTRY.register(spec)


def register_family(family: BackendFamily) -> None:
    """Register a custom :class:`BackendFamily` in the default registry."""
    _DEFAULT_REGISTRY.register_family(family)
