"""Relative electronic and Gibbs free-energy annotation with physical grouping guards."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence

from rdkit import Chem

from Auto3D.domain.properties import (
    E_REL_PROP,
    ENERGY_BASIS_SPECS,
    G_REL_PROP,
    T_K_PROP,
    EnergyBasis,
    try_energy_hartree,
)
from Auto3D.domain.stereo import species_key
from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name

logger = get_logger(__name__)


def distinct_temperatures(mols: Sequence[Chem.Mol]) -> tuple[int, list[str]]:
    """Return ``(n_distinct, sorted_display_labels)`` across ``T_K`` properties in ``mols``.

    Finite numeric values compare numerically (so ``'298.15'`` and ``'298.150'``
    agree), while non-finite or non-numeric labels compare verbatim.
    """
    seen_numeric: set[float] = set()
    seen_raw: set[str] = set()
    display: set[str] = set()
    for mol in mols:
        if not mol.HasProp(T_K_PROP):
            continue
        raw = str(mol.GetProp(T_K_PROP)).strip()
        if not raw:
            continue
        display.add(raw)
        try:
            value = float(raw)
        except ValueError:
            seen_raw.add(raw)
        else:
            if math.isfinite(value):
                seen_numeric.add(value)
            else:
                seen_raw.add(raw)
    return len(seen_numeric) + len(seen_raw), sorted(display)


def _clear_prop(mols: Iterable[Chem.Mol], prop: str) -> None:
    for mol in mols:
        if mol.HasProp(prop):
            mol.ClearProp(prop)


def _identity_groups(
    mols: Sequence[Chem.Mol],
    rel_prop: str,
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
                rel_prop,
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
                rel_prop,
            )

        for subgroup in subgroups.values():
            yield name, subgroup


def annotate_relative_energies(
    mols: Sequence[Chem.Mol],
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    group_by_identity: bool = True,
) -> None:
    """Write ``E_rel(kcal/mol)`` or ``G_rel(kcal/mol)`` relative to each group minimum.

    Subtracts stored Hartree values BEFORE multiplying by ``HARTREE_TO_KCAL_PER_MOL``
    to avoid catastrophic cancellation. When ``basis == EnergyBasis.GIBBS``, any
    group spanning multiple ``T_K`` temperatures has its relative Gibbs energy
    withheld and cleared.

    Args:
        mols: Molecules to annotate in place.
        basis: Electronic (``E_tot``) or Gibbs (``G_hartree``) energy basis.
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
        if basis == EnergyBasis.GIBBS:
            n_temps, temp_labels = distinct_temperatures(group)
            if n_temps > 1:
                _clear_prop(group, rel_prop)
                logger.warning(
                    "%d record(s) named %r span %d temperatures (%s); %s is withheld "
                    "because G(T) carries a -T*S term.",
                    len(group),
                    name,
                    n_temps,
                    ", ".join(temp_labels),
                    rel_prop,
                )
                continue

        with_energy = [(mol, try_energy_hartree(mol, basis=basis)) for mol in group]
        usable = [(mol, energy) for mol, energy in with_energy if energy is not None]
        _clear_prop((mol for mol, energy in with_energy if energy is None), rel_prop)
        if not usable:
            continue

        reference = min(energy for _, energy in usable)
        for mol, energy in usable:
            rel_kcal = (energy - reference) * HARTREE_TO_KCAL_PER_MOL
            if math.isfinite(rel_kcal):
                mol.SetProp(rel_prop, str(rel_kcal))
            else:
                _clear_prop((mol,), rel_prop)


def clear_relative_energies(
    mols: Iterable[Chem.Mol],
    *,
    basis: EnergyBasis | None = None,
) -> None:
    """Remove relative-energy properties from ``mols`` (both bases when ``basis is None``)."""
    if basis is None:
        for mol in mols:
            if mol.HasProp(E_REL_PROP):
                mol.ClearProp(E_REL_PROP)
            if mol.HasProp(G_REL_PROP):
                mol.ClearProp(G_REL_PROP)
        return
    _clear_prop(mols, ENERGY_BASIS_SPECS[basis].rel_prop)
