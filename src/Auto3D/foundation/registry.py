"""Generic typed backend registry with lazy entry-point plugin discovery."""

from __future__ import annotations

import importlib.metadata
from dataclasses import dataclass
from typing import Generic, TypeVar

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
    """Named-backend registry supporting aliases, case folding, and entry points."""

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
        self._entries: dict[str, Entry[T, M]] = {}
        self._lookup: dict[str, str] = {}
        self._discovered = False

    def _key(self, name: str) -> str:
        return name.casefold() if self._case_insensitive else name

    def _ensure_discovered(self) -> None:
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
            self.register(entry.name, entry.value, entry.meta, aliases=entry.aliases)
        except ConfigurationError as exc:
            logger.warning("Skipping duplicate %s plugin entry %r: %s", self._kind, entry.name, exc)

    def register(
        self,
        name: str,
        value: T,
        meta: M,
        *,
        aliases: tuple[str, ...] = (),
    ) -> None:
        """Register ``value`` under ``name`` (and optional ``aliases``); reject collisions."""
        seen_keys: set[str] = set()
        for candidate in (name, *aliases):
            key = self._key(candidate)
            if key in self._lookup:
                raise ConfigurationError(
                    f"{self._kind} {candidate!r} is already registered "
                    f"(as {self._lookup[key]!r}); names must be unique."
                )
            if key in seen_keys:
                raise ConfigurationError(
                    f"{self._kind} {candidate!r} is duplicated within the same registration."
                )
            seen_keys.add(key)

        self._entries[name] = Entry(name=name, value=value, meta=meta, aliases=aliases)
        for candidate in (name, *aliases):
            self._lookup[self._key(candidate)] = name

    def entry(self, name: str) -> Entry[T, M]:
        """Return the :class:`Entry` for ``name`` or raise :class:`ConfigurationError`."""
        self._ensure_discovered()
        key = self._key(name)
        if key not in self._lookup:
            available = ", ".join(repr(n) for n in self._entries)
            raise ConfigurationError(f"Unknown {self._kind} {name!r}. Available: {available}.")
        return self._entries[self._lookup[key]]

    def resolve(self, name: str) -> T:
        """Return the registered value for ``name``."""
        return self.entry(name).value

    def entries(self) -> list[Entry[T, M]]:
        """Return all registered entries in registration order."""
        self._ensure_discovered()
        return list(self._entries.values())

    def names(self) -> list[str]:
        """Return canonical registered names in registration order."""
        self._ensure_discovered()
        return list(self._entries)

    def __contains__(self, name: object) -> bool:
        self._ensure_discovered()
        if not isinstance(name, str):
            return False
        return self._key(name) in self._lookup

    def __len__(self) -> int:
        self._ensure_discovered()
        return len(self._entries)
