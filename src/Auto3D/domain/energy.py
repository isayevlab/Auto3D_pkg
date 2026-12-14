"""Relative electronic and Gibbs free-energy annotation with physical grouping guards."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence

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


def distinct_temperatures(mols: Sequence[Chem.Mol]) -> tuple[int, list[str]]:
    """Return ``(n_distinct, sorted_display_labels)`` across ``temperature_k`` in ``mols``.

    Finite numeric values compare numerically (so ``'298.15'`` and ``'298.150'``
    agree), while non-finite or non-numeric labels compare verbatim.
    """
    seen_numeric: set[float] = set()
    seen_raw: set[str] = set()
    display: set[str] = set()
    for mol in mols:
        if not mol.HasProp(PropertyKey.TEMPERATURE_K):
            continue
        raw = str(mol.GetProp(PropertyKey.TEMPERATURE_K)).strip()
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
                    rel_prop.value,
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
