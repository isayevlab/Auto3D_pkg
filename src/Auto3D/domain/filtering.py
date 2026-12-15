"""Validity gating and energy-partitioned heavy-atom RMSD conformer deduplication."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Protocol, runtime_checkable

from rdkit import Chem
from rdkit.Chem import rdMolAlign

from Auto3D.domain.geometry import check_connectivity
from Auto3D.domain.properties import (
    EnergyBasis,
    PropertyKey,
    converged_or_unfiltered,
    opt_succeeded_or_unfiltered,
    thermo_succeeded_or_unfiltered,
    try_energy_ev,
)
from Auto3D.domain.stereo import species_key, stereo_preserved
from Auto3D.foundation.constants import (
    DEFAULT_DUPLICATE_ENERGY_TOL_EV,
    DEFAULT_ENERGY_CLUSTER_WINDOW_EV,
    DEFAULT_RMSD_TOL,
)


class DropReason(StrEnum):
    """Canonical reasons a conformer record can be excluded from selection."""

    UNPARSED = "unparsed"
    UNCONVERGED = "unconverged"
    THERMO_FAILED = "thermo_failed"
    STEREOCHEMISTRY = "stereochemistry"
    CONNECTIVITY = "connectivity"
    DUPLICATE = "duplicate"
    ENERGY_WINDOW = "energy_window"


_REASON_PHRASES: Final[dict[DropReason, str]] = {
    DropReason.UNPARSED: "unparseable by RDKit",
    DropReason.UNCONVERGED: (
        f"marked {PropertyKey.CONVERGED.value}=false or {PropertyKey.OPT_FAILED.value} is set"
    ),
    DropReason.THERMO_FAILED: f"not a minimum ({PropertyKey.THERMO_FAILED.value} is set)",
    DropReason.STEREOCHEMISTRY: "changed stereochemistry during optimization",
    DropReason.CONNECTIVITY: "have broken or newly formed bonds",
    DropReason.DUPLICATE: "duplicates of a kept conformer",
    DropReason.ENERGY_WINDOW: "outside the energy window",
}


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Surviving conformers paired with per-reason drop counts."""

    kept: list[Chem.Mol]
    dropped: dict[DropReason, int]

    def __post_init__(self) -> None:
        invalid = [k for k in self.dropped if not isinstance(k, DropReason)]
        if invalid:
            raise ValueError(f"Unknown drop reason key(s): {invalid!r}")

    @property
    def reasons(self) -> tuple[DropReason, ...]:
        """Drop reasons that fired (count > 0), in canonical :class:`DropReason` order."""
        return tuple(reason for reason in DropReason if self.dropped.get(reason, 0) > 0)

    def summary(self) -> str:
        """Human-readable summary of all non-zero drop reasons, or ``''`` if none fired."""
        return ", ".join(
            f"{self.dropped[reason]} {_REASON_PHRASES[reason]}" for reason in self.reasons
        )


def validity_drop_reason(mol: Chem.Mol) -> DropReason | None:
    """Return the first validity check ``mol`` fails, or ``None`` if valid.

    Short-circuit order: convergence/opt_failed, thermochemistry, stereochemistry, connectivity.
    """
    if not converged_or_unfiltered(mol) or not opt_succeeded_or_unfiltered(mol):
        return DropReason.UNCONVERGED
    if not thermo_succeeded_or_unfiltered(mol):
        return DropReason.THERMO_FAILED
    if not stereo_preserved(mol):
        return DropReason.STEREOCHEMISTRY
    if not check_connectivity(mol):
        return DropReason.CONNECTIVITY
    return None


def _energy_sort_key(mol: Chem.Mol, basis: EnergyBasis) -> tuple[bool, float]:
    """Sort finite energies ascending, placing missing/non-finite energies stably last."""
    energy = try_energy_ev(mol, basis=basis)
    if energy is None:
        return (True, 0.0)
    return (False, energy)


def _heavy_rmsd(mol_a_noh: Chem.Mol, mol_b_noh: Chem.Mol) -> float:
    """Return symmetry-aware heavy-atom RMSD, or ``inf`` when molecules are incomparable."""
    try:
        return float(rdMolAlign.GetBestRMS(mol_a_noh, mol_b_noh))
    except (RuntimeError, ValueError):
        return float("inf")


def _filter_within_cluster(
    mols: Sequence[Chem.Mol],
    *,
    rmsd_tol: float,
    energy_tol: float,
    basis: EnergyBasis,
) -> list[Chem.Mol]:
    """Deduplicate conformers within one energy-linked cluster.

    Pre-strips hydrogens and computes 3D ``species_key`` once per molecule (O(n)).
    A pair is a duplicate iff it shares ``species_key``, agrees within ``energy_tol``
    (or either energy is missing), and has heavy-atom RMSD ``< rmsd_tol``.
    """
    if len(mols) <= 1:
        return list(mols)

    raw_energies = [try_energy_ev(mol, basis=basis) for mol in mols]
    all_finite = all(e is not None for e in raw_energies)
    if all_finite:
        finite_energies = [e for e in raw_energies if e is not None]
        is_sorted_finite = all(
            finite_energies[i] <= finite_energies[i + 1] for i in range(len(finite_energies) - 1)
        )
    else:
        finite_energies = []
        is_sorted_finite = False

    unique: list[Chem.Mol] = []
    unique_noh: list[Chem.Mol] = []
    unique_species: list[str] = []

    if is_sorted_finite:
        unique_finite_energies: list[float] = []
        for mol_i, e_i in zip(mols, finite_energies, strict=True):
            mol_i_noh = Chem.RemoveHs(mol_i)
            species_i = species_key(mol_i)
            is_unique = True
            for mol_j_noh, e_j, species_j in zip(
                reversed(unique_noh),
                reversed(unique_finite_energies),
                reversed(unique_species),
                strict=True,
            ):
                if e_i - e_j >= energy_tol:
                    break
                if species_i != species_j:
                    continue
                if _heavy_rmsd(mol_i_noh, mol_j_noh) < rmsd_tol:
                    is_unique = False
                    break
            if is_unique:
                unique.append(mol_i)
                unique_noh.append(mol_i_noh)
                unique_finite_energies.append(e_i)
                unique_species.append(species_i)
        return unique

    unique_energies: list[float | None] = []
    for mol_i, energy_i in zip(mols, raw_energies, strict=True):
        mol_i_noh = Chem.RemoveHs(mol_i)
        species_i = species_key(mol_i)
        is_unique = True
        for mol_j_noh, energy_j, species_j in zip(
            unique_noh,
            unique_energies,
            unique_species,
            strict=True,
        ):
            if species_i != species_j:
                continue
            if (
                energy_i is not None
                and energy_j is not None
                and abs(energy_i - energy_j) >= energy_tol
            ):
                continue
            if _heavy_rmsd(mol_i_noh, mol_j_noh) < rmsd_tol:
                is_unique = False
                break
        if is_unique:
            unique.append(mol_i)
            unique_noh.append(mol_i_noh)
            unique_energies.append(energy_i)
            unique_species.append(species_i)
    return unique


@runtime_checkable
class ConformerFilter(Protocol):
    """Runtime-checkable structural protocol for conformer validity and deduplication filters."""

    def filter(
        self,
        mols: Sequence[Chem.Mol | None],
        *,
        basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    ) -> FilterResult: ...


@dataclass(frozen=True, slots=True)
class RMSDConformerFilter:
    """Energy-gap-partitioned heavy-atom RMSD conformer filter."""

    rmsd_tol: float = DEFAULT_RMSD_TOL
    energy_tol: float = DEFAULT_DUPLICATE_ENERGY_TOL_EV
    energy_cluster_window: float = DEFAULT_ENERGY_CLUSTER_WINDOW_EV

    def filter(
        self,
        mols: Sequence[Chem.Mol | None],
        *,
        basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    ) -> FilterResult:
        """Gate validity, partition into single-linkage energy runs, and remove duplicates."""
        dropped: dict[DropReason, int] = {}
        valid_mols: list[Chem.Mol] = []
        for mol in mols:
            if mol is None:
                dropped[DropReason.UNPARSED] = dropped.get(DropReason.UNPARSED, 0) + 1
                continue
            reason = validity_drop_reason(mol)
            if reason is None:
                valid_mols.append(mol)
            else:
                dropped[reason] = dropped.get(reason, 0) + 1

        if not valid_mols:
            return FilterResult(kept=[], dropped=dropped)

        valid_mols.sort(key=lambda mol: _energy_sort_key(mol, basis))
        energies = [try_energy_ev(mol, basis=basis) for mol in valid_mols]

        if any(energy is None for energy in energies):
            clusters: list[list[Chem.Mol]] = [valid_mols]
        else:
            finite_energies = [e for e in energies if e is not None]
            split_gap = max(self.energy_tol, self.energy_cluster_window)
            clusters = []
            current_cluster: list[Chem.Mol] = [valid_mols[0]]
            previous_e = finite_energies[0]
            for mol, energy in zip(valid_mols[1:], finite_energies[1:], strict=True):
                if energy - previous_e <= split_gap:
                    current_cluster.append(mol)
                else:
                    clusters.append(current_cluster)
                    current_cluster = [mol]
                previous_e = energy
            clusters.append(current_cluster)

        unique_mols: list[Chem.Mol] = []
        for cluster in clusters:
            unique_mols.extend(
                _filter_within_cluster(
                    cluster,
                    rmsd_tol=self.rmsd_tol,
                    energy_tol=self.energy_tol,
                    basis=basis,
                )
            )

        n_duplicates = len(valid_mols) - len(unique_mols)
        if n_duplicates:
            dropped[DropReason.DUPLICATE] = n_duplicates
        return FilterResult(kept=unique_mols, dropped=dropped)


def filter_conformers(
    mols: Sequence[Chem.Mol | None],
    *,
    rmsd_tol: float = DEFAULT_RMSD_TOL,
    energy_cluster_window: float = DEFAULT_ENERGY_CLUSTER_WINDOW_EV,
    energy_tol: float = DEFAULT_DUPLICATE_ENERGY_TOL_EV,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
) -> FilterResult:
    """Filter invalid and duplicate conformers using :class:`RMSDConformerFilter`."""
    return RMSDConformerFilter(
        rmsd_tol=rmsd_tol,
        energy_tol=energy_tol,
        energy_cluster_window=energy_cluster_window,
    ).filter(mols, basis=basis)


__all__ = [
    "ConformerFilter",
    "DropReason",
    "FilterResult",
    "RMSDConformerFilter",
    "filter_conformers",
    "validity_drop_reason",
]
