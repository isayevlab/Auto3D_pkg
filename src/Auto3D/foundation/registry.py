"""Generic thread-safe typed backend registry with lazy entry-point plugin discovery."""

from __future__ import annotations

import importlib.metadata
import threading
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, overload

from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.logging import get_logger

T = TypeVar("T")
M = TypeVar("M")

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class Entry(Generic[T, M]):
    """A registered value paired with its canonical name, metadata, and aliases."""

    name: str
    value: T
    meta: M
    aliases: tuple[str, ...] = ()


class Registry(Generic[T, M]):
    """Thread-safe named-backend registry supporting aliases, case folding, and entry points."""

    def __init__(
        self,
        kind: str = "entry",
        *,
        case_insensitive: bool = False,
        entry_point_group: str | None = None,
    ) -> None:
        self._kind = kind
        self._case_insensitive = case_insensitive
        self._entry_point_group = entry_point_group
        self._lock = threading.RLock()
        self._entries: dict[str, Entry[T, M]] = {}
        self._lookup: dict[str, str] = {}
        self._discovered = False

    def _key(self, name: str) -> str:
        return name.casefold() if self._case_insensitive else name

    def _ensure_discovered(self) -> None:
        with self._lock:
            if self._discovered or self._entry_point_group is None:
                return
            self._discovered = True
            for ep in importlib.metadata.entry_points(group=self._entry_point_group):
                try:
                    loaded = ep.load()
                    if isinstance(loaded, Entry):
                        self._register_plugin_entry(loaded)
                    elif callable(loaded) and not isinstance(loaded, type):
                        result = loaded(self)
                        if isinstance(result, Entry):
                            self._register_plugin_entry(result)
                    else:
                        logger.warning(
                            "Ignoring %s entry point %r (%s): expected Entry or registrar callable.",
                            self._kind,
                            ep.name,
                            self._entry_point_group,
                        )
                except Exception as exc:
                    logger.warning(
                        "Failed to load %s entry point %r (%s): %s",
                        self._kind,
                        ep.name,
                        self._entry_point_group,
                        exc,
                    )

    def _register_plugin_entry(self, entry: Entry[T, M]) -> None:
        try:
            self.register(entry.name, entry.value, meta=entry.meta, aliases=entry.aliases)
        except ConfigurationError as exc:
            logger.warning("Skipping duplicate %s plugin entry %r: %s", self._kind, entry.name, exc)

    def _remove_canonical_unlocked(self, canonical: str) -> None:
        entry = self._entries.pop(canonical, None)
        if entry is None:
            return
        for candidate in (entry.name, *entry.aliases):
            self._lookup.pop(self._key(candidate), None)

    @overload
    def register(
        self,
        name: str,
        value: T,
        meta: M,
        *,
        aliases: tuple[str, ...] = (),
        replace: bool = False,
    ) -> None: ...

    @overload
    def register(
        self: Registry[T, None],
        name: str,
        value: T,
        meta: None = None,
        *,
        aliases: tuple[str, ...] = (),
        replace: bool = False,
    ) -> None: ...

    def register(
        self,
        name: str,
        value: T,
        meta: Any = None,
        *,
        aliases: tuple[str, ...] = (),
        replace: bool = False,
    ) -> None:
        """Register ``value`` under ``name`` (and optional ``aliases``).

        When ``replace=True``, any existing entry (and all of its aliases) registered
        under ``name`` is cleanly removed before registering the new entry. Collisions
        with other entries always raise :class:`ConfigurationError`.
        """
        with self._lock:
            seen_keys: set[str] = set()
            for candidate in (name, *aliases):
                key = self._key(candidate)
                if key in seen_keys:
                    raise ConfigurationError(
                        f"{self._kind} {candidate!r} is duplicated within the same registration."
                    )
                seen_keys.add(key)

            replaced_canonical = self._lookup.get(self._key(name)) if replace else None

            for candidate in (name, *aliases):
                key = self._key(candidate)
                existing = self._lookup.get(key)
                if existing is not None and existing != replaced_canonical:
                    raise ConfigurationError(
                        f"{self._kind} {candidate!r} is already registered "
                        f"(as {existing!r}); names must be unique."
                    )

            if replaced_canonical is not None:
                self._remove_canonical_unlocked(replaced_canonical)

            alias_tuple = tuple(aliases)
            self._entries[name] = Entry(name=name, value=value, meta=meta, aliases=alias_tuple)
            for candidate in (name, *alias_tuple):
                self._lookup[self._key(candidate)] = name

    def unregister(self, name: str) -> bool:
        """Remove the entry registered under ``name`` (or alias) and all of its aliases."""
        with self._lock:
            self._ensure_discovered()
            canonical = self._lookup.get(self._key(name))
            if canonical is None:
                return False
            self._remove_canonical_unlocked(canonical)
            return True

    def entry(self, name: str) -> Entry[T, M]:
        """Return the :class:`Entry` for ``name`` or raise :class:`ConfigurationError`."""
        with self._lock:
            self._ensure_discovered()
            key = self._key(name)
            if key not in self._lookup:
                available = ", ".join(repr(n) for n in sorted(self._entries))
                raise ConfigurationError(f"Unknown {self._kind} {name!r}. Available: {available}.")
            return self._entries[self._lookup[key]]

    def resolve(self, name: str) -> T:
        """Return the registered value for ``name``."""
        return self.entry(name).value

    def entries(self) -> tuple[Entry[T, M], ...]:
        """Return all registered canonical entries sorted by name."""
        with self._lock:
            self._ensure_discovered()
            return tuple(self._entries[name] for name in sorted(self._entries))

    def names(self) -> list[str]:
        """Return canonical registered names sorted alphabetically."""
        with self._lock:
            self._ensure_discovered()
            return sorted(self._entries)

    def __contains__(self, name: object) -> bool:
        with self._lock:
            self._ensure_discovered()
            if not isinstance(name, str):
                return False
            return self._key(name) in self._lookup

    def __len__(self) -> int:
        with self._lock:
            self._ensure_discovered()
            return len(self._entries)
