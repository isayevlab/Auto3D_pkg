"""Relative electronic and Gibbs free-energy annotation with physical grouping guards."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from rdkit import Chem

from Auto3D.domain.properties import (
    ENERGY_BASIS_SPECS,
    EnergyBasis,
    PropertyKey,
    clear_prop,
    set_relative_energy,
    try_energy_hartree,
)
from Auto3D.domain.stereo import species_key
from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class GibbsTemperatureSummary:
    """Temperature-uniformity inspection across a group of Gibbs-energy records."""

    valid_temps: frozenset[float]
    invalid_labels: tuple[str, ...]
    n_missing: int
    n_present: int
    labels: tuple[str, ...]

    @property
    def has_invalid(self) -> bool:
        """Return True if any record has a non-numeric, non-finite, or non-positive temperature."""
        return bool(self.invalid_labels)

    @property
    def has_mixed_missing(self) -> bool:
        """Return True if some records carry ``temperature_k`` while others omit it."""
        return self.n_missing > 0 and self.n_present > 0

    @property
    def is_uniform_valid(self) -> bool:
        """Return True iff temperatures are all absent or agree on one finite positive value."""
        return not self.has_invalid and not self.has_mixed_missing and len(self.valid_temps) <= 1

    @property
    def uniform_temperature_k(self) -> float | None:
        """Return the single uniform finite positive temperature, or ``None``."""
        if self.is_uniform_valid and len(self.valid_temps) == 1:
            return next(iter(self.valid_temps))
        return None


def inspect_gibbs_temperatures(mols: Sequence[Chem.Mol]) -> GibbsTemperatureSummary:
    """Inspect ``temperature_k`` values across ``mols``, tracking missing and invalid entries.

    Finite positive numeric values compare numerically (so ``'298.15'`` and ``'298.150'``
    agree), while non-numeric, non-finite, or ``<= 0`` values are flagged as invalid, and
    partial omission (some records with ``temperature_k``, others missing it) is flagged
    as non-uniform.
    """
    valid_temps: set[float] = set()
    invalid_labels: set[str] = set()
    display: set[str] = set()
    n_missing = 0
    n_present = 0

    for mol in mols:
        if not mol.HasProp(PropertyKey.TEMPERATURE_K):
            n_missing += 1
            continue
        raw = str(mol.GetProp(PropertyKey.TEMPERATURE_K)).strip()
        if not raw:
            n_missing += 1
            continue
        n_present += 1
        display.add(raw)
        try:
            value = float(raw)
        except ValueError:
            invalid_labels.add(raw)
        else:
            if math.isfinite(value) and value > 0.0:
                valid_temps.add(value)
            else:
                invalid_labels.add(raw)

    if n_missing > 0 and n_present > 0:
        display.add("<missing>")

    return GibbsTemperatureSummary(
        valid_temps=frozenset(valid_temps),
        invalid_labels=tuple(sorted(invalid_labels)),
        n_missing=n_missing,
        n_present=n_present,
        labels=tuple(sorted(display)),
    )


def distinct_temperatures(mols: Sequence[Chem.Mol]) -> tuple[int, list[str]]:
    """Return ``(n_distinct, sorted_display_labels)`` across ``temperature_k`` in ``mols``.

    Finite positive numeric values compare numerically (so ``'298.15'`` and ``'298.150'``
    agree), invalid/non-finite/non-positive labels compare verbatim, and partial missing
    ``temperature_k`` entries are counted as an additional ``'<missing>'`` state.
    """
    summary = inspect_gibbs_temperatures(mols)
    n_distinct = (
        len(summary.valid_temps)
        + len(summary.invalid_labels)
        + (1 if summary.has_mixed_missing else 0)
    )
    return n_distinct, list(summary.labels)


def _clear_prop(mols: Iterable[Chem.Mol], prop: PropertyKey) -> None:
    for mol in mols:
        clear_prop(mol, prop)


def _identity_groups(
    mols: Sequence[Chem.Mol],
    rel_prop: PropertyKey,
) -> Iterator[tuple[str, list[Chem.Mol]]]:
    """Group ``mols`` by ``(_Name, species_key, formal_charge)``, clearing untitled records."""
    by_name: dict[str, list[Chem.Mol]] = {}
    for mol in mols:
        by_name.setdefault(record_name(mol), []).append(mol)

    for name, group in by_name.items():
        if not name:
            _clear_prop(group, rel_prop)
            logger.warning(
                "%d record(s) carry no name; %s is withheld because a title is required to group.",
                len(group),
                rel_prop.value,
            )
            continue

        subgroups: dict[tuple[str, int], list[Chem.Mol]] = {}
        for mol in group:
            identity = (species_key(mol), int(Chem.GetFormalCharge(mol)))
            subgroups.setdefault(identity, []).append(mol)

        if len(subgroups) > 1:
            logger.info(
                "%d record(s) named %r span %d distinct compounds; %s is referenced "
                "within each compound separately.",
                len(group),
                name,
                len(subgroups),
                rel_prop.value,
            )

        for subgroup in subgroups.values():
            yield name, subgroup


def annotate_relative_energies(
    mols: Sequence[Chem.Mol],
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    group_by_identity: bool = True,
) -> None:
    """Write ``e_rel_kcal_mol`` or ``g_rel_kcal_mol`` relative to each group minimum.

    Subtracts stored Hartree values BEFORE multiplying by ``HARTREE_TO_KCAL_PER_MOL``
    to avoid catastrophic cancellation. When ``basis == EnergyBasis.GIBBS``, any
    group spanning multiple ``temperature_k`` values has its relative Gibbs energy
    withheld and cleared.

    Args:
        mols: Molecules to annotate in place.
        basis: Electronic (``e_hartree``) or Gibbs (``g_hartree``) energy basis.
        group_by_identity: When True, partition by ``(_Name, species_key, formal_charge)``
            and withhold untitled records. When False, treat ``mols`` as one group.
    """
    if not mols:
        return

    spec = ENERGY_BASIS_SPECS[basis]
    rel_prop = spec.rel_prop
    groups: Iterable[tuple[str, list[Chem.Mol]]]
    if group_by_identity:
        groups = _identity_groups(mols, rel_prop)
    else:
        group_label = next((record_name(m) for m in mols if record_name(m)), "")
        groups = ((group_label, list(mols)),)

    for name, group in groups:
        with_energy = [(mol, try_energy_hartree(mol, basis=basis)) for mol in group]
        usable = [(mol, energy) for mol, energy in with_energy if energy is not None]
        _clear_prop((mol for mol, energy in with_energy if energy is None), rel_prop)
        if not usable:
            continue

        if basis == EnergyBasis.GIBBS:
            temp_summary = inspect_gibbs_temperatures([mol for mol, _ in usable])
            if not temp_summary.is_uniform_valid:
                _clear_prop(group, rel_prop)
                logger.warning(
                    "%d record(s) named %r have non-uniform or invalid temperatures (%s); "
                    "%s is withheld because G(T) carries a -T*S term.",
                    len(usable),
                    name,
                    ", ".join(temp_summary.labels),
                    rel_prop.value,
                )
                continue

        reference = min(energy for _, energy in usable)
        for mol, energy in usable:
            rel_kcal = (energy - reference) * HARTREE_TO_KCAL_PER_MOL
            if math.isfinite(rel_kcal):
                set_relative_energy(mol, rel_kcal, basis=basis)
            else:
                clear_prop(mol, rel_prop)


def clear_relative_energies(
    mols: Iterable[Chem.Mol],
    *,
    basis: EnergyBasis | None = None,
) -> None:
    """Remove relative-energy properties from ``mols`` (both bases when ``basis is None``)."""
    if basis is None:
        for mol in mols:
            clear_prop(mol, PropertyKey.E_REL_KCAL_MOL)
            clear_prop(mol, PropertyKey.G_REL_KCAL_MOL)
        return
    _clear_prop(mols, ENERGY_BASIS_SPECS[basis].rel_prop)
