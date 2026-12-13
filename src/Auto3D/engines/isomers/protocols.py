"""Protocols for 3D isomer/conformer generation and tautomer enumeration backends."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from rdkit import Chem

from Auto3D.foundation.config import IsomerConfig, TautomerConfig
from Auto3D.foundation.constants import DEFAULT_RMSD_TOL
from Auto3D.io.records import MolRecord


@runtime_checkable
class IsomerBackend(Protocol):
    """Protocol for 3D stereoisomer and conformer generation backends."""

    name: str

    def preflight(self, config: IsomerConfig) -> None:
        """Validate runtime prerequisites and configuration before execution."""
        ...

    def generate(
        self,
        records: Sequence[MolRecord],
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
    ) -> Iterator[MolRecord]:
        """Generate 3D stereoisomer conformers for in-memory molecule records.

        Yields one single-conformer :class:`MolRecord` per surviving conformer,
        named ``<species>_<isomer>_<conformer>`` with matching ``_Name`` and
        ``ID`` properties.
        """
        ...

    def run_file(
        self,
        input_path: Path,
        output_path: Path,
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
    ) -> Path:
        """Generate 3D conformers from ``input_path`` into ``output_path``."""
        ...


@runtime_checkable
class TautomerBackend(Protocol):
    """Protocol for tautomer enumeration backends."""

    name: str

    def preflight(self, config: TautomerConfig) -> None:
        """Validate runtime prerequisites and configuration before execution."""
        ...

    def enumerate(
        self,
        mol: Chem.Mol,
        config: TautomerConfig,
        *,
        name: str = "",
        expand_cleared_stereo: bool = False,
    ) -> list[Chem.Mol]:
        """Enumerate tautomers for a single RDKit molecule."""
        ...

    def run_file(
        self,
        input_path: Path,
        output_path: Path,
        config: TautomerConfig,
        *,
        expand_cleared_stereo: bool = False,
    ) -> Path:
        """Enumerate tautomers from a ``.smi`` file into an atomic ``@tautN`` ``.smi`` file."""
        ...
