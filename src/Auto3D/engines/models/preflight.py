"""Parent-process model resolution, so a bad model name fails before forking.

Everything here runs in the process that parses the configuration, before any
worker is spawned. A name resolved here produces an error the user sees with a
traceback and a suggestion; the same failure inside a worker instead surfaces
at model construction, before any chunk is processed -- the worker dies
there, and the run's exit code is then decided by output reconciliation, so
it reports a convergence failure rather than naming the real cause directly.
Resolving a name and checking a cached model
are both done by reading aimnet's registry YAML and hashing a file directly
(``_registry_path``, ``_load_registry``, ``_cached_model_is_valid``), without
importing ``aimnet.calculators`` or ``aimnet.models`` -- that import builds
the calculator stack, which loads torch, warp and the CUDA runtime, in the
parent process, before any worker exists, for what is otherwise a dictionary
lookup. ``aimnet.calculators`` is imported only as a fallback: a cold
cache, a checksum mismatch, or a registry file that is missing or not in the
expected shape.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from Auto3D.engines.models.availability import require_aimnet
from Auto3D.foundation.constants import (
    DEFAULT_AIMNET_MODEL,
    MODEL_AIMNET,
    MODEL_ANI2X,
    MODEL_ANI2XT,
)
from Auto3D.foundation.exceptions import ConfigurationError, DependencyError, ModelLoadError


@dataclass(frozen=True)
class EngineSpec:
    """Classified ``optimizing_engine`` value.

    Attributes:
        kind: ``"ani"`` for built-in ANI engines (``ANI2x``/``ANI2xt``),
            ``"aimnet"`` for ``AIMNET`` or an aimnet registry name/alias, or
            ``"custom_path"`` for a user-supplied local model file.
        canonical: Canonical identifier -- ``"ANI2x"``/``"ANI2xt"`` for ANI,
            the resolved aimnet registry model key for AIMNet2, or the path
            unchanged for a custom NNP file.
    """

    kind: Literal["ani", "aimnet", "custom_path"]
    canonical: str


def is_explicit_local_path(name: str) -> bool:
    """True if ``name`` is syntactically an explicit filesystem path."""
    if not name:
        return False
    if os.sep in name or (os.altsep is not None and os.altsep in name):
        return True
    if name.startswith(("./", "../")):
        return True
    return Path(name).is_absolute()


def _is_offline_mode(offline: bool = False) -> bool:
    """True when offline mode is requested explicitly or via ``AUTO3D_OFFLINE``."""
    if offline:
        return True
    return os.environ.get("AUTO3D_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def _model_cache_dir() -> str:
    """Return the model cache directory the way aimnet resolves it, without creating it.

    Mirrors the path resolution in
    ``aimnet.calculators.model_registry.get_cache_dir`` (``AIMNET_CACHE_DIR``
    env var, falling back to ``~/.cache/aimnet``) but -- unlike that
    function -- never calls ``os.makedirs``, so it cannot itself raise.

    This must be computed before entering the ``try`` in ``preflight_model``
    and passed into every ``except`` handler as a plain string. Calling the
    real ``get_cache_dir()`` from inside a handler double-faults whenever the
    failure being diagnosed *is* an uncreatable cache directory:
    ``get_registry_model_path`` reaches that same directory via
    ``create_assets_dir() -> get_cache_dir() -> os.makedirs(...)``, so naming
    the directory by calling ``get_cache_dir()`` again just re-runs the
    identical failing ``os.makedirs`` call, raising a second, unhandled
    ``PermissionError`` instead of the intended ``ModelLoadError`` -- losing
    the ``AIMNET_CACHE_DIR`` hint and the ``Auto3DError`` -> exit-code mapping
    along with it.
    """
    cache_dir = os.environ.get("AIMNET_CACHE_DIR")
    if cache_dir is None:
        cache_dir = os.path.join(str(Path.home()), ".cache", "aimnet")
    return cache_dir


def _registry_path() -> Path:
    """Where the installed aimnet keeps its model registry.

    ``import aimnet`` is cheap (the package ``__init__`` imports nothing heavy;
    0.07 s measured) and is all this needs. ``aimnet.calculators`` is NOT
    imported: its ``__init__`` builds the calculator module, which loads torch,
    warp and the CUDA runtime -- 17 s on one box, 7.7 s on another -- in the
    parent process, before any worker exists, for what is a dictionary
    lookup.
    """
    import aimnet

    return Path(aimnet.__file__).resolve().parent / "calculators" / "model_registry.yaml"


def _load_registry(path: Path | None = None) -> dict[str, Any] | None:
    """The registry mapping, or ``None`` when the file is missing or not in the expected shape.

    The expected shape is aimnet's own: top-level ``models`` (name -> entry
    with ``file`` and ``sha256``) and ``aliases`` (alias -> name). Anything
    else -- the file gone, the keys renamed in a future aimnet -- returns
    ``None`` so the caller falls back to aimnet's own resolver and is slow
    rather than wrong.
    """
    try:
        with open(path or _registry_path()) as handle:
            registry = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(registry, dict):
        return None
    models, aliases = registry.get("models"), registry.get("aliases")
    if not isinstance(models, dict) or not isinstance(aliases, dict):
        return None
    return registry


def _resolve_locally(candidate: str, registry: dict[str, Any]) -> str | None:
    """aimnet's ``try_resolve_registry_model_name``, on an already-loaded mapping."""
    name = registry["aliases"].get(candidate, candidate)
    return name if name in registry["models"] else None


def _cached_model_is_valid(cfg: dict[str, Any], cache_dir: str) -> bool:
    """True when ``<cache_dir>/<cfg['file']>`` exists and hashes to ``cfg['sha256']``.

    The same check aimnet's ``get_registry_model_path`` makes before returning a
    cached path, done here so a warm cache never needs the heavy import. Any
    doubt -- missing file, unreadable directory, entry without a digest --
    returns False and the caller takes aimnet's path, which downloads, repairs
    or raises with its own diagnosis.

    A falsy ``cache_dir`` (a set-but-empty ``AIMNET_CACHE_DIR``) also returns
    False rather than being treated as a path. Folding it to the default
    ``~/.cache/aimnet`` would validate a different directory than the one
    aimnet's own ``os.makedirs("")`` fails on, which would let this check pass
    while aimnet still raises -- moving the gap instead of closing it. Leaving
    it False sends this case to the fallback below, which reaches aimnet and
    raises its own ``ModelLoadError``, same as before this function existed.
    """
    file, expected = cfg.get("file"), cfg.get("sha256")
    if not cache_dir or not isinstance(file, str) or not isinstance(expected, str):
        return False
    path = Path(cache_dir) / file
    try:
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return False
    return digest.hexdigest() == expected


def _resolve_aimnet_spec(name: str, candidate: str, *, allow_cwd_file: bool) -> EngineSpec:
    """Resolve ``candidate`` in the aimnet registry; fall back to a CWD file only if allowed."""
    registry = _load_registry()
    if registry is not None:
        resolved = _resolve_locally(candidate, registry)
        if resolved is not None:
            return EngineSpec("aimnet", resolved)
        if allow_cwd_file and Path(name).is_file():
            return EngineSpec("custom_path", name)
        aliases = sorted(registry["aliases"])
        dir_hint = (
            " (a directory with this name exists in the current working directory; "
            "pass a model file path instead)"
            if name and Path(name).is_dir()
            else ""
        )
        raise ConfigurationError(
            f"Unknown optimizing_engine {name!r}{dir_hint}. Use {MODEL_ANI2X!r}, "
            f"{MODEL_ANI2XT!r}, {MODEL_AIMNET!r}, a path to a custom NNP file, "
            f"or an aimnet registry name. Registry aliases: {', '.join(aliases)}."
        )

    # Fallback: the registry file is missing or not in the expected shape, so
    # ask aimnet itself. Slow (it imports the calculator stack) but never wrong.
    from aimnet.calculators.model_registry import (
        load_model_registry,
        resolve_registry_model_name,
    )

    try:
        resolved = resolve_registry_model_name(candidate)
    except ValueError as exc:
        if allow_cwd_file and Path(name).is_file():
            return EngineSpec("custom_path", name)
        aliases = sorted(load_model_registry().get("aliases", {}))
        raise ConfigurationError(
            f"Unknown optimizing_engine {name!r}. Use {MODEL_ANI2X!r}, "
            f"{MODEL_ANI2XT!r}, {MODEL_AIMNET!r}, a path to a custom NNP file, "
            f"or an aimnet registry name. Registry aliases: {', '.join(aliases)}."
        ) from exc
    return EngineSpec("aimnet", resolved)


def classify_engine(name: str) -> EngineSpec:
    """Classify an ``optimizing_engine`` value without CWD pickle hijacking.

    Resolution order:
    1. Explicit filesystem paths (containing a path separator, starting with
       ``./`` or ``../``, or absolute): must be an existing regular file
       (``Path(name).is_file()``), never a directory; missing paths or
       directories raise :class:`ConfigurationError`.
    2. Built-in ANI names (``ANI2x``, ``ANI2xt``, matched case-insensitively).
    3. The ``AIMNET`` literal (case-insensitive), resolved through the aimnet
       registry.
    4. AIMNet registry names and aliases (case-insensitively via
       ``name.lower()``), checked BEFORE the current working directory so a
       same-named file in CWD can never hijack a registry name into custom-NNP
       deserialization.
    5. Existing regular file in the current working directory
       (``Path(name).is_file()``, never ``.exists()`` which matches directories).
    6. Otherwise raises :class:`ConfigurationError`.

    Args:
        name: An engine name, aimnet registry name/alias, or custom NNP path.

    Returns:
        :class:`EngineSpec` with ``kind`` and ``canonical`` identifier.

    Raises:
        ConfigurationError: If ``name`` is not a recognized engine or valid file.
        DependencyError: If ``name`` requires ``aimnet`` and it is not installed.
    """
    if is_explicit_local_path(name):
        path = Path(name)
        if path.is_file():
            return EngineSpec("custom_path", name)
        if path.is_dir():
            raise ConfigurationError(
                f"Custom optimizing_engine path {name!r} is a directory, not a model file. "
                "Provide a path to a TorchScript or PyTorch custom NNP file."
            )
        raise ConfigurationError(
            f"Custom optimizing_engine file {name!r} was not found. Provide an existing "
            f"custom NNP file path, or use {MODEL_ANI2X!r}, {MODEL_ANI2XT!r}, "
            f"{MODEL_AIMNET!r}, or an aimnet registry name."
        )

    name_upper = name.upper()

    if name_upper == MODEL_ANI2X.upper():
        return EngineSpec("ani", MODEL_ANI2X)
    if name_upper == MODEL_ANI2XT.upper():
        return EngineSpec("ani", MODEL_ANI2XT)

    if name_upper == MODEL_AIMNET:
        require_aimnet()
        return _resolve_aimnet_spec(name, DEFAULT_AIMNET_MODEL, allow_cwd_file=False)

    # Check the aimnet registry BEFORE touching the local filesystem so a file
    # in CWD named after a registry alias/key (e.g. ``aimnet2``, ``aimnet2-2025``,
    # ``aimnet2-wb97m-d3_0``) cannot hijack resolution into CustomModelAdapter.
    # If aimnet is not installed, reserve the ``aimnet`` prefix (re-raising
    # DependencyError) while still allowing unrelated local filenames like
    # ``my_custom_model.pt``.
    try:
        require_aimnet()
    except DependencyError:
        if not name.lower().startswith("aimnet") and Path(name).is_file():
            return EngineSpec("custom_path", name)
        raise

    return _resolve_aimnet_spec(name, name.lower(), allow_cwd_file=True)


def resolve_engine_name(name: str) -> str:
    """Resolve an ``optimizing_engine`` value to a concrete model identifier.

    Backed by :func:`classify_engine`; returns its ``canonical`` identifier.

    Args:
        name: An engine name: ``ANI2x``, ``ANI2xt``, ``AIMNET``, an aimnet
            registry name or alias, or a path to a custom NNP file.

    Returns:
        The canonical name for the named engines (``ANI2x``/``ANI2xt``), the
        path unchanged for a custom NNP file, or the resolved registry model
        name for an aimnet name or alias.

    Raises:
        ConfigurationError: If the name is none of those.
        DependencyError: The name needs the aimnet registry (``AIMNET`` or a
            registry name/alias) but the ``aimnet`` package is not installed.
    """
    return classify_engine(name).canonical


def preflight_model(engine: str, offline: bool = False) -> None:
    """Resolve the engine name and verify the model is obtainable, before any fork.

    The three failure modes this function exists to catch -- a cold cache
    with no network, a cached file whose checksum no longer matches, and a
    cache directory that cannot be written -- are all raised by obtaining
    the model's on-disk path
    (``aimnet.calculators.model_registry.get_registry_model_path``, which
    downloads on a cache miss, verifies the checksum, and returns the path),
    without ever loading the checkpoint into a model, which costs seconds
    and hundreds of MB per call. The warm case -- the artifact already on
    disk with the digest the registry expects -- is now checked with a
    local file hash (``_cached_model_is_valid``), so a warm cache never
    imports ``aimnet.calculators``; that import, and this function's call
    into it, happen only on a cold cache or a mismatch.

    When offline mode is active (``offline=True`` or ``AUTO3D_OFFLINE`` set to
    ``1``/``true``/``yes``), a cache miss or invalid cached artifact fails
    immediately with :class:`ModelLoadError` naming the cache directory without
    attempting any network call.

    ANI2x, ANI2xt, and custom NNP paths are not aimnet registry models, so
    this function is a no-op for those engines. Classification goes through
    :func:`classify_engine`, so a file or directory in the current working
    directory matching a registry key can never bypass preflight.

    Args:
        engine: The configured ``optimizing_engine`` value.
        offline: If True (or ``AUTO3D_OFFLINE`` is truthy), refuse to attempt
            any network download when the cached artifact is missing or invalid.

    Raises:
        ConfigurationError: The engine name is not recognized.
        DependencyError: The name needs the aimnet registry (``AIMNET`` or a
            registry name/alias) but the ``aimnet`` package is not installed.
        ModelLoadError: The model could not be obtained -- offline mode with a
            cold/invalid cache, a network failure while downloading it, a
            checksum mismatch on the cached or downloaded file, or a cache
            directory that cannot be read or written.
    """
    spec = classify_engine(engine)
    if spec.kind != "aimnet":
        return
    resolved = spec.canonical

    # Resolved as a plain string before any fallible call, and reused in every
    # handler below -- never call the real get_cache_dir() from inside a
    # handler (see _model_cache_dir's docstring for why that double-faults).
    cache_dir = _model_cache_dir()

    # Warm cache: the artifact is on disk with the digest the registry
    # expects, so there is nothing aimnet's own path would do except import
    # the calculator stack to find that out. Cold cache, a mismatch or
    # an unreadable directory fall through to offline refusal or aimnet.
    registry = _load_registry()
    cfg = registry["models"].get(resolved) if registry is not None else None
    if isinstance(cfg, dict) and _cached_model_is_valid(cfg, cache_dir):
        return

    if _is_offline_mode(offline):
        expected_file = cfg.get("file") if isinstance(cfg, dict) else None
        file_hint = f" (expected file {expected_file!r})" if isinstance(expected_file, str) else ""
        raise ModelLoadError(
            f"Offline mode is enabled (AUTO3D_OFFLINE) and no valid cached model "
            f"was found for optimizing_engine={engine!r} ({resolved!r}){file_hint} "
            f"in cache directory {cache_dir!r} (override with AIMNET_CACHE_DIR). "
            "Pre-populate the cache directory with a verified model file or "
            "disable offline mode to allow downloading."
        )

    # Deferred: only needed on this call path, and keeps the module's other
    # (pure, offline) functions importable without pulling in the model stack.
    import requests

    # Deliberately redundant defense-in-depth: classify_engine (above) already
    # calls require_aimnet() before returning kind="aimnet", so this call is a
    # no-op today.
    require_aimnet()

    from aimnet.calculators.model_registry import get_registry_model_path

    try:
        get_registry_model_path(resolved)
    except ValueError as exc:
        # aimnet's own cache/download validation raises a plain ValueError for
        # a checksum mismatch (model_registry._validate_sha256 /
        # _download_asset_atomic); anything else shaped like a ValueError is
        # not ours to explain.
        exc_msg = str(exc)
        if "checksum" not in exc_msg.lower():
            raise

        if "http://" in exc_msg.lower() or "https://" in exc_msg.lower():
            raise ModelLoadError(
                f"The downloaded model artifact for optimizing_engine={engine!r} failed "
                f"a checksum integrity check: {exc}. This indicates a corrupted download, "
                "transient network/proxy error, or tampered response (MITM) rather than a "
                "stale local cache file -- retry the download, check network/proxy "
                f"settings, or pre-populate the cache directory ({cache_dir!r}; override "
                "with AIMNET_CACHE_DIR) from a trusted machine."
            ) from exc

        raise ModelLoadError(
            f"The cached model file for optimizing_engine={engine!r} failed a "
            f"checksum check: {exc}. The cached copy is corrupted, and "
            "aimnet will keep failing on it identically on every future run "
            "until it is removed -- delete the file named above from the "
            f"cache directory ({cache_dir!r}; override with "
            "AIMNET_CACHE_DIR) and rerun; it will be re-downloaded "
            "automatically."
        ) from exc
    except (ConnectionError, TimeoutError, requests.exceptions.RequestException) as exc:
        raise ModelLoadError(
            f"Could not download the model for optimizing_engine={engine!r}: "
            f"a network error occurred ({exc}). Check network connectivity, "
            f"or pre-populate the cache directory ({cache_dir!r}; "
            "override with AIMNET_CACHE_DIR) with the required file from a "
            "machine that has network access."
        ) from exc
    except OSError as exc:
        raise ModelLoadError(
            "Could not read or write the model cache directory for "
            f"optimizing_engine={engine!r} ({cache_dir!r}; override "
            f"with AIMNET_CACHE_DIR): {exc}"
        ) from exc
