"""Lightweight potential metadata, capability descriptors, cache status, and family protocols.

Pure stdlib + ``foundation`` only (no torch, numpy, RDKit, or network imports) so CLI
help, listing, cache inspection, config validation, and tab-completion remain cheap.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

from Auto3D.foundation.constants import DEFAULT_DUPLICATE_ENERGY_TOL_EV
from Auto3D.foundation.exceptions import DependencyError

_SYMBOLS_ORDER: Final[tuple[str, ...]] = (
    "*",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)

ELEMENT_SYMBOLS: Final[dict[int, str]] = {z: sym for z, sym in enumerate(_SYMBOLS_ORDER)}


def format_elements(zs: Iterable[int]) -> str:
    """Render atomic numbers as comma-separated IUPAC symbols ordered by atomic number."""
    return ", ".join(ELEMENT_SYMBOLS.get(z, f"Z={z}") for z in sorted({int(z) for z in zs}))


@dataclass(frozen=True, slots=True)
class DependencySpec:
    """Optional third-party package requirement for a potential backend."""

    package: str
    install_hint: str
    python_ceiling: tuple[int, int] | None = None

    def is_available(self) -> bool:
        """Return True if ``package`` can be resolved without executing heavy imports."""
        if self.package in sys.modules:
            return sys.modules[self.package] is not None
        try:
            return importlib.util.find_spec(self.package) is not None
        except (ImportError, ValueError):
            return False

    def require(self) -> None:
        """Verify ``package`` is importable, else raise :class:`DependencyError`.

        Re-raises unrelated transitive ``ModuleNotFoundError`` failures unchanged so
        broken installations are not misdiagnosed as a missing top-level package.
        """
        try:
            importlib.import_module(self.package)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing != self.package and not missing.startswith(f"{self.package}."):
                raise
            running = (sys.version_info.major, sys.version_info.minor)
            if self.python_ceiling is not None and running >= self.python_ceiling:
                cap_major, cap_minor = self.python_ceiling
                hint = (
                    f"Use Python 3.11-{cap_major}.{cap_minor - 1} for {self.package!r}, "
                    "or choose another potential (e.g. ani2x or ani2xt)."
                )
                raise DependencyError(
                    f"Package {self.package!r} is not available on Python "
                    f"{running[0]}.{running[1]} (requires Python < {cap_major}.{cap_minor}).",
                    package=self.package,
                    install_hint=hint,
                ) from exc
            raise DependencyError(
                f"Package {self.package!r} is required but not installed. "
                f"Install with: {self.install_hint}",
                package=self.package,
                install_hint=self.install_hint,
            ) from exc


@dataclass(frozen=True, slots=True)
class Capabilities:
    """Chemical, numerical, and tensor-layout capabilities of a potential backend."""

    elements: frozenset[int] | None = None
    supports_charge: bool = True
    supports_spin: bool = False
    reject_open_shell: bool = False
    supports_fp64: bool = True
    has_analytic_hessian: bool = False
    coord_pad: float = 0.0
    species_pad: int = -1
    duplicate_energy_tol: float = DEFAULT_DUPLICATE_ENERGY_TOL_EV


@dataclass(frozen=True, slots=True)
class PotentialDisplay:
    """Human-readable metadata for CLI listings and potential info views."""

    title: str
    description: str
    networks_per_step: str
    accuracy: str = ""
    reference: str = ""
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CacheStatus:
    """Lightweight zero-torch weight cache readiness report for a potential."""

    cached: bool | None
    path: Path | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this cache status."""
        return {
            "cached": self.cached,
            "path": str(self.path) if self.path is not None else None,
            "detail": self.detail,
        }


class PotentialLoader(Protocol):
    """Callable that instantiates a potential backend on a target device."""

    def __call__(
        self,
        name: str,
        device: Any,
        *,
        compile_model: bool = False,
    ) -> Any: ...


@dataclass(frozen=True, slots=True)
class PotentialSpec:
    """Complete declarative descriptor for a registered neural network potential."""

    name: str
    loader: PotentialLoader
    capabilities: Capabilities
    display: PotentialDisplay
    aliases: tuple[str, ...] = ()
    dependency: DependencySpec | None = None
    preflight: Callable[[str, bool], None] | None = None
    cache_checker: Callable[[str], CacheStatus] | None = None

    def cache_status(self) -> CacheStatus:
        """Return lightweight zero-torch weight cache status for this potential."""
        if self.cache_checker is not None:
            return self.cache_checker(self.name)
        return CacheStatus(cached=None, path=None, detail="unknown")


@runtime_checkable
class PotentialFamily(Protocol):
    """Dynamic family of related potential models (e.g. AIMNet2 registry models)."""

    prefix: str

    def featured_specs(self) -> Sequence[PotentialSpec]: ...

    def resolve(self, name: str) -> PotentialSpec | None: ...


class PotentialRegistrar(Protocol):
    """Structural target accepted by built-in and plugin potential registrars."""

    def register(self, spec: PotentialSpec, *, replace: bool = False) -> None: ...

    def register_family(self, family: PotentialFamily, *, replace: bool = False) -> None: ...


@dataclass(frozen=True, slots=True)
class ResolvedPotential:
    """Result of resolving a user-supplied potential identifier or local file path."""

    spec: PotentialSpec
    canonical: str
    is_custom_path: bool = False


__all__ = [
    "CacheStatus",
    "Capabilities",
    "DependencySpec",
    "ELEMENT_SYMBOLS",
    "PotentialDisplay",
    "PotentialFamily",
    "PotentialLoader",
    "PotentialRegistrar",
    "PotentialSpec",
    "ResolvedPotential",
    "format_elements",
]
