"""Shared pytest fixtures and process-state hygiene guards for Auto3D 4.0."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Iterator
from pathlib import Path

import pytest
from helpers import make_3d_mol
from rdkit import Chem

from Auto3D.domain.geometry import reset_connectivity_warnings
from Auto3D.engines.potentials.registry import clear_potential_cache


@pytest.fixture(autouse=True)
def _reset_process_state() -> Iterator[None]:
    """Reset per-process warning/cache state and restore the global mp start method."""
    start_method_before = mp.get_start_method(allow_none=True)
    reset_connectivity_warnings()
    clear_potential_cache()
    try:
        yield
    finally:
        reset_connectivity_warnings()
        clear_potential_cache()
        if mp.get_start_method(allow_none=True) != start_method_before:
            mp.set_start_method(
                start_method_before or mp.get_all_start_methods()[0],
                force=True,
            )


@pytest.fixture(scope="session")
def files_dir() -> Path:
    """Return the path to the static ``tests/files/`` data directory."""
    return Path(__file__).resolve().parent / "files"


@pytest.fixture()
def water_mol() -> Chem.Mol:
    """Fresh 3D water molecule with explicit hydrogens."""
    return make_3d_mol("O", name="water", seed=42)


@pytest.fixture()
def methane_mol() -> Chem.Mol:
    """Fresh 3D methane molecule with explicit hydrogens."""
    return make_3d_mol("C", name="methane", seed=42)


@pytest.fixture()
def ethanol_mol() -> Chem.Mol:
    """Fresh 3D ethanol molecule with explicit hydrogens."""
    return make_3d_mol("CCO", name="ethanol", seed=42)
