"""Pure-Python conformer and distinct-tautomer ranking (zero pandas)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from rdkit import Chem

from Auto3D.domain.energy import clear_relative_energies, inspect_gibbs_temperatures
from Auto3D.domain.filtering import (
    ConformerFilter,
    DropReason,
    FilterResult,
    RMSDConformerFilter,
    validity_drop_reason,
)
from Auto3D.domain.geometry import check_connectivity
from Auto3D.domain.multiplicity import resolve_multiplicity
from Auto3D.domain.properties import (
    ENERGY_BASIS_SPECS,
    EnergyBasis,
    PropertyKey,
    clear_prop,
    converged_or_unfiltered,
    has_convergence_flag,
    opt_succeeded_or_unfiltered,
    read_energy_hartree,
    set_relative_energy,
    set_tautomer_rel,
    thermo_succeeded_or_unfiltered,
)
from Auto3D.domain.stereo import formula_key, stereo_preserved
from Auto3D.foundation.config import SelectionConfig
from Auto3D.foundation.constants import (
    DEFAULT_DUPLICATE_ENERGY_TOL_EV,
    DEFAULT_ENERGY_CLUSTER_WINDOW_EV,
    DEFAULT_RMSD_TOL,
    HARTREE_TO_KCAL_PER_MOL,
)
from Auto3D.foundation.exceptions import ConfigurationError, InputValidationError
from Auto3D.foundation.fs import check_output_not_input, check_output_overwrite
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import (
    extract_taut_tag,
    has_dummy_atoms,
    record_name,
    species_id,
    strip_taut_suffix,
)
from Auto3D.io.sdf import open_sdf, write_sdf_atomic

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TopK:
    """Select the ``k`` lowest-energy conformers or tautomers per group."""

    k: int

    def __post_init__(self) -> None:
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ConfigurationError(f"k must be an integer >= 1, got {self.k!r}")


@dataclass(frozen=True, slots=True)
class EnergyWindow:
    """Select conformers or tautomers within ``kcal_per_mol`` of the group minimum."""

    kcal_per_mol: float

    def __post_init__(self) -> None:
        if isinstance(self.kcal_per_mol, bool) or not isinstance(self.kcal_per_mol, (int, float)):
            raise ConfigurationError(
                f"kcal_per_mol must be a finite number >= 0, got {self.kcal_per_mol!r}"
            )
        value = float(self.kcal_per_mol)
        if not math.isfinite(value) or value < 0.0:
            raise ConfigurationError(
                f"kcal_per_mol must be finite and >= 0, got {self.kcal_per_mol!r}"
            )
        object.__setattr__(self, "kcal_per_mol", value)


Selector: TypeAlias = TopK | EnergyWindow


def selector_from_config(selection: SelectionConfig) -> Selector:
    """Convert a validated :class:`SelectionConfig` into :class:`TopK` or :class:`EnergyWindow`."""
    if selection.top_k is not None:
        return TopK(selection.top_k)
    if selection.window_kcal_mol is not None:
        return EnergyWindow(selection.window_kcal_mol)
    raise ConfigurationError("SelectionConfig must specify either top_k or window_kcal_mol.")


@dataclass(frozen=True, slots=True)
class RankingResult:
    """Result of conformer ranking with selected molecules and aggregate drop counts."""

    selected: list[Chem.Mol]
    dropped: dict[DropReason, int]
    n_input_records: int


def _merge_drops(totals: dict[DropReason, int], local: dict[DropReason, int]) -> None:
    for reason, count in local.items():
        if count:
            totals[reason] = totals.get(reason, 0) + count


def _log_empty_group(name: str, local_dropped: dict[DropReason, int]) -> None:
    if set(local_dropped) <= {DropReason.UNCONVERGED}:
        logger.info("No structure converged for %s.", name)
    else:
        summary = FilterResult(kept=[], dropped=local_dropped).summary()
        logger.info("No structure selected for %s: %s.", name, summary)


def _resolve_selector_and_rmsd(
    selector: Selector | SelectionConfig,
    rmsd_tol: float | None,
) -> tuple[Selector, float]:
    if isinstance(selector, SelectionConfig):
        resolved_selector = selector_from_config(selector)
        resolved_rmsd = selector.rmsd_tol if rmsd_tol is None else rmsd_tol
        return resolved_selector, resolved_rmsd
    if not isinstance(selector, (TopK, EnergyWindow)):
        raise ConfigurationError(
            f"selector must be TopK, EnergyWindow, or SelectionConfig, got {type(selector).__name__}"
        )
    return selector, DEFAULT_RMSD_TOL if rmsd_tol is None else rmsd_tol


def _validate_ranking_args(
    selector: Selector,
    basis: EnergyBasis,
    conformer_filter: ConformerFilter | None,
    rmsd_tol: float,
) -> None:
    if not isinstance(selector, (TopK, EnergyWindow)):
        raise ConfigurationError(
            f"selector must be TopK or EnergyWindow, got {type(selector).__name__}"
        )
    if basis not in ENERGY_BASIS_SPECS:
        valid = ", ".join(b.value for b in EnergyBasis)
        raise ConfigurationError(f"basis must be one of ({valid}), got {basis!r}")
    if conformer_filter is None:
        if isinstance(rmsd_tol, bool) or not isinstance(rmsd_tol, (int, float)):
            raise ConfigurationError(f"rmsd_tol must be a positive finite number, got {rmsd_tol!r}")
        if not math.isfinite(rmsd_tol) or rmsd_tol <= 0.0:
            raise ConfigurationError(f"rmsd_tol must be > 0, got {rmsd_tol!r}")


def _ranking_group_name(mol: Chem.Mol, *, strip_suffixes: bool) -> str:
    """Resolve the grouping/output species name without double-stripping decoded molecule IDs."""
    raw_name = record_name(mol)
    if not strip_suffixes:
        return raw_name
    if raw_name and mol.HasProp(PropertyKey.ID):
        prop_id = str(mol.GetProp(PropertyKey.ID)).strip()
        if prop_id and prop_id != raw_name:
            return raw_name
    return species_id(raw_name)


def _stamp_selected_group(
    group: list[Chem.Mol],
    *,
    basis: EnergyBasis,
    strip_suffixes: bool,
) -> None:
    """Stamp exact Hartree-derived relative energy and clear the opposite basis's relative prop."""
    spec = ENERGY_BASIS_SPECS[basis]
    other_rel_prop = (
        PropertyKey.E_REL_KCAL_MOL
        if spec.rel_prop == PropertyKey.G_REL_KCAL_MOL
        else PropertyKey.G_REL_KCAL_MOL
    )
    ref_ha = read_energy_hartree(group[0], basis=basis)

    for mol in group:
        rel_kcal = (read_energy_hartree(mol, basis=basis) - ref_ha) * HARTREE_TO_KCAL_PER_MOL
        set_relative_energy(mol, rel_kcal, basis=basis)
        clear_prop(mol, other_rel_prop)
        if strip_suffixes and mol.HasProp("_Name"):
            mol.SetProp("_Name", _ranking_group_name(mol, strip_suffixes=True))


def rank_conformers(
    mols: Iterable[Chem.Mol | None],
    selector: Selector | SelectionConfig,
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    conformer_filter: ConformerFilter | None = None,
    rmsd_tol: float | None = None,
    duplicate_energy_tol: float = DEFAULT_DUPLICATE_ENERGY_TOL_EV,
    energy_cluster_window: float = DEFAULT_ENERGY_CLUSTER_WINDOW_EV,
    strip_suffixes: bool = True,
) -> RankingResult:
    """Rank and select conformers per species group in pure Python (preserving group order).

    Pre-skips ``converged=False``, ``opt_failed``, and ``thermo_failed`` records before
    reading the ranking-basis energy, enforces uniform ``temperature_k`` per group under
    ``GIBBS``, uses exact Hartree differences with a 2-ULP inclusive window tolerance,
    and stamps ``e_rel_kcal_mol`` or ``g_rel_kcal_mol`` directly.
    """
    resolved_selector, resolved_rmsd = _resolve_selector_and_rmsd(selector, rmsd_tol)
    _validate_ranking_args(resolved_selector, basis, conformer_filter, resolved_rmsd)
    spec = ENERGY_BASIS_SPECS[basis]
    active_filter: ConformerFilter = (
        conformer_filter
        if conformer_filter is not None
        else RMSDConformerFilter(
            rmsd_tol=resolved_rmsd,
            energy_tol=duplicate_energy_tol,
            energy_cluster_window=energy_cluster_window,
        )
    )

    groups: dict[str, list[tuple[float, Chem.Mol]]] = defaultdict(list)
    drop_totals: dict[DropReason, int] = {}
    n_input_records = 0
    n_unparsed = 0
    n_unconverged = 0
    n_thermo_failed = 0
    n_unflagged = 0

    for position, mol in enumerate(mols):
        if mol is None:
            n_unparsed += 1
            logger.warning("Skipping record %d: RDKit could not parse it.", position)
            continue
        n_input_records += 1

        if not converged_or_unfiltered(mol) or not opt_succeeded_or_unfiltered(mol):
            n_unconverged += 1
            continue
        if not thermo_succeeded_or_unfiltered(mol):
            n_thermo_failed += 1
            continue
        if not has_convergence_flag(mol):
            n_unflagged += 1

        raw_name = record_name(mol)
        try:
            energy_ha = read_energy_hartree(mol, basis=basis)
        except KeyError as exc:
            label = f" ({raw_name})" if raw_name else ""
            raise InputValidationError(
                f"Record {position}{label} has no {spec.prop.value!r} property; "
                f"ranking by {basis.value!r} requires a finite energy on every record."
            ) from exc
        except ValueError as exc:
            raw_val = mol.GetProp(spec.prop) if mol.HasProp(spec.prop) else None
            label = f" ({raw_name})" if raw_name else ""
            raise InputValidationError(
                f"Record {position}{label} has unreadable {spec.prop.value!r} value {raw_val!r}; "
                "every record requires a finite numeric energy."
            ) from exc

        group_key = _ranking_group_name(mol, strip_suffixes=strip_suffixes)
        groups[group_key].append((energy_ha, mol))

    if n_unflagged:
        logger.info(
            "%d of %d record(s) carry no %r property; not filtered on convergence.",
            n_unflagged,
            n_input_records,
            PropertyKey.CONVERGED.value,
        )

    for reason, count in (
        (DropReason.UNPARSED, n_unparsed),
        (DropReason.UNCONVERGED, n_unconverged),
        (DropReason.THERMO_FAILED, n_thermo_failed),
    ):
        if count:
            drop_totals[reason] = count

    selected: list[Chem.Mol] = []
    for group_name, entries in groups.items():
        entries.sort(key=lambda item: item[0])
        ordered_mols = [mol for _, mol in entries]

        if basis == EnergyBasis.GIBBS:
            temp_summary = inspect_gibbs_temperatures(ordered_mols)
            if not temp_summary.is_uniform_valid:
                if temp_summary.has_invalid:
                    raise InputValidationError(
                        f"Records for {group_name!r} contain invalid or non-positive temperatures "
                        f"({', '.join(temp_summary.labels)}); ranking by "
                        f"{PropertyKey.G_HARTREE.value!r} requires a uniform positive temperature "
                        "per group because G(T) carries a -T*S term."
                    )
                raise InputValidationError(
                    f"Records for {group_name!r} span multiple temperatures "
                    f"({', '.join(temp_summary.labels)}); ranking by {PropertyKey.G_HARTREE.value!r} "
                    "requires a uniform temperature per group because G(T) carries a -T*S term."
                )

        local_dropped: dict[DropReason, int] = {}
        group_selected: list[Chem.Mol] = []

        if (
            conformer_filter is None
            and isinstance(resolved_selector, TopK)
            and resolved_selector.k == 1
        ):
            for mol in ordered_mols:
                drop_reason = validity_drop_reason(mol)
                if drop_reason is None:
                    group_selected = [mol]
                    break
                local_dropped[drop_reason] = local_dropped.get(drop_reason, 0) + 1
        else:
            filter_result = active_filter.filter(ordered_mols, basis=basis)
            _merge_drops(local_dropped, filter_result.dropped)
            ranked = sorted(filter_result.kept, key=lambda m: read_energy_hartree(m, basis=basis))
            if isinstance(resolved_selector, TopK):
                group_selected = ranked[: resolved_selector.k]
            else:
                if ranked:
                    ref_ha = read_energy_hartree(ranked[0], basis=basis)
                    boundary_tol = 2.0 * math.ulp(abs(ref_ha)) * HARTREE_TO_KCAL_PER_MOL
                    for mol in ranked:
                        rel_kcal = (
                            read_energy_hartree(mol, basis=basis) - ref_ha
                        ) * HARTREE_TO_KCAL_PER_MOL
                        if rel_kcal <= resolved_selector.kcal_per_mol + boundary_tol:
                            group_selected.append(mol)
                        else:
                            break
                    n_outside = len(ranked) - len(group_selected)
                    if n_outside:
                        local_dropped[DropReason.ENERGY_WINDOW] = n_outside

        _merge_drops(drop_totals, local_dropped)
        if not group_selected:
            _log_empty_group(group_name, local_dropped)
            continue

        _stamp_selected_group(group_selected, basis=basis, strip_suffixes=strip_suffixes)
        selected.extend(group_selected)

    if n_input_records and not selected:
        summary = FilterResult(kept=[], dropped=drop_totals).summary()
        logger.warning(
            "Selected 0 structures from %d record(s): %s.",
            n_input_records,
            summary or "no filter reported a reason",
        )

    return RankingResult(selected=selected, dropped=drop_totals, n_input_records=n_input_records)


def rank_sdf(
    input_path: str | Path,
    out_path: str | Path,
    selector: Selector | SelectionConfig,
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
    overwrite: bool = False,
    conformer_filter: ConformerFilter | None = None,
    rmsd_tol: float | None = None,
    duplicate_energy_tol: float = DEFAULT_DUPLICATE_ENERGY_TOL_EV,
    energy_cluster_window: float = DEFAULT_ENERGY_CLUSTER_WINDOW_EV,
    strip_suffixes: bool = True,
) -> RankingResult:
    """Rank conformers from ``input_path`` SDF and write survivors atomically to ``out_path``."""
    check_output_not_input(input_path, out_path)
    check_output_overwrite(out_path, overwrite=overwrite)
    resolved_selector, resolved_rmsd = _resolve_selector_and_rmsd(selector, rmsd_tol)
    _validate_ranking_args(resolved_selector, basis, conformer_filter, resolved_rmsd)

    with open_sdf(input_path, remove_hs=False) as supplier:
        result = rank_conformers(
            supplier,
            resolved_selector,
            basis=basis,
            conformer_filter=conformer_filter,
            rmsd_tol=resolved_rmsd,
            duplicate_energy_tol=duplicate_energy_tol,
            energy_cluster_window=energy_cluster_window,
            strip_suffixes=strip_suffixes,
        )

    write_sdf_atomic(out_path, result.selected)
    return result


def _tautomer_identity(mol: Chem.Mol, raw_title: str) -> tuple[str, str]:
    """Identify a distinct tautomer by ``@tautN`` tag or canonical connectivity SMILES."""
    tag = extract_taut_tag(raw_title)
    if tag is not None:
        return ("tag", tag)
    try:
        canon = str(Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False))
    except (ValueError, RuntimeError):
        canon = str(Chem.MolToSmiles(mol, isomericSmiles=False))
    return ("smiles", canon)


def select_tautomers_mols(
    mols: Iterable[Chem.Mol | None],
    selector: Selector | SelectionConfig,
    *,
    basis: EnergyBasis = EnergyBasis.ELECTRONIC,
) -> list[Chem.Mol]:
    """Select the lowest-energy distinct tautomers per ``(base_id, formula, charge, mult)``.

    Collapses conformers of each distinct tautomer to its lowest-energy representative
    under ``basis`` (electronic ``e_hartree`` or Gibbs ``g_hartree``) before applying
    ``TopK`` or ``EnergyWindow`` slicing (exact Hartree differences with a 2-ULP
    inclusive window tolerance), enforcing uniform ``temperature_k`` under ``GIBBS``,
    stamping :attr:`PropertyKey.TAUTOMER_REL_KCAL_MOL`, and preserving input group order.
    """
    resolved_selector, _ = _resolve_selector_and_rmsd(selector, None)
    if basis not in ENERGY_BASIS_SPECS:
        valid = ", ".join(b.value for b in EnergyBasis)
        raise ConfigurationError(f"basis must be one of ({valid}), got {basis!r}")
    spec = ENERGY_BASIS_SPECS[basis]

    # base_id -> (formula, charge, mult) -> list[(energy_ha, mol, taut_key)]
    by_base_id: dict[
        str, dict[tuple[str, int, int], list[tuple[float, Chem.Mol, tuple[str, str]]]]
    ] = {}
    n_unconverged = 0
    n_invalid_structure = 0
    n_bad_energy = 0

    for mol in mols:
        if mol is None or has_dummy_atoms(mol):
            continue
        if (
            not converged_or_unfiltered(mol)
            or not opt_succeeded_or_unfiltered(mol)
            or not thermo_succeeded_or_unfiltered(mol)
        ):
            n_unconverged += 1
            continue
        if not stereo_preserved(mol) or (
            mol.GetNumConformers() > 0 and not check_connectivity(mol)
        ):
            n_invalid_structure += 1
            continue
        try:
            energy_ha = read_energy_hartree(mol, basis=basis)
        except (KeyError, ValueError):
            n_bad_energy += 1
            continue

        raw_title = record_name(mol)
        base_id = strip_taut_suffix(raw_title)
        taut_key = _tautomer_identity(mol, raw_title)
        part_key = (
            formula_key(mol),
            int(Chem.GetFormalCharge(mol)),
            resolve_multiplicity(mol, warn_open_shell=False),
        )
        by_base_id.setdefault(base_id, {}).setdefault(part_key, []).append(
            (energy_ha, mol, taut_key)
        )

    if n_unconverged:
        logger.warning(
            "Skipped %d unconverged or failed record(s) during tautomer selection.",
            n_unconverged,
        )
    if n_invalid_structure:
        logger.warning(
            "Skipped %d record(s) with changed stereochemistry or broken connectivity "
            "during tautomer selection.",
            n_invalid_structure,
        )
    if n_bad_energy:
        logger.warning(
            "Skipped %d record(s) with missing or non-finite %r during tautomer selection.",
            n_bad_energy,
            spec.prop.value,
        )

    selected: list[Chem.Mol] = []
    for base_id, partitions in by_base_id.items():
        if len(partitions) > 1:
            logger.warning(
                "Tautomer group %r spans %d distinct (formula, charge, multiplicity) states; "
                "ranking each separately.",
                base_id,
                len(partitions),
            )

        for records in partitions.values():
            if basis == EnergyBasis.GIBBS:
                temp_summary = inspect_gibbs_temperatures([mol for _, mol, _ in records])
                if not temp_summary.is_uniform_valid:
                    if temp_summary.has_invalid:
                        raise InputValidationError(
                            f"Tautomer records for {base_id!r} contain invalid or non-positive "
                            f"temperatures ({', '.join(temp_summary.labels)}); selecting by "
                            f"{PropertyKey.G_HARTREE.value!r} requires a uniform positive "
                            "temperature per group because G(T) carries a -T*S term."
                        )
                    raise InputValidationError(
                        f"Tautomer records for {base_id!r} span multiple temperatures "
                        f"({', '.join(temp_summary.labels)}); selecting by "
                        f"{PropertyKey.G_HARTREE.value!r} requires a uniform temperature per "
                        "group because G(T) carries a -T*S term."
                    )

            records.sort(key=lambda item: item[0])

            best_by_tautomer: list[tuple[float, Chem.Mol]] = []
            seen_tautomers: set[tuple[str, str]] = set()
            for energy_ha, mol, taut_key in records:
                if taut_key in seen_tautomers:
                    continue
                seen_tautomers.add(taut_key)
                best_by_tautomer.append((energy_ha, mol))

            ref_ha = best_by_tautomer[0][0]
            if isinstance(resolved_selector, TopK):
                chosen = best_by_tautomer[: resolved_selector.k]
            else:
                boundary_tol = 2.0 * math.ulp(abs(ref_ha)) * HARTREE_TO_KCAL_PER_MOL
                chosen = []
                for energy_ha, mol in best_by_tautomer:
                    rel_kcal = (energy_ha - ref_ha) * HARTREE_TO_KCAL_PER_MOL
                    if rel_kcal <= resolved_selector.kcal_per_mol + boundary_tol:
                        chosen.append((energy_ha, mol))
                    else:
                        break

            for energy_ha, mol in chosen:
                clear_relative_energies((mol,))
                rel_kcal = (energy_ha - ref_ha) * HARTREE_TO_KCAL_PER_MOL
                set_tautomer_rel(mol, rel_kcal)
                mol.SetProp("_Name", base_id)
                selected.append(mol)

    return selected


__all__ = [
    "EnergyWindow",
    "RankingResult",
    "Selector",
    "TopK",
    "rank_conformers",
    "rank_sdf",
    "select_tautomers_mols",
    "selector_from_config",
]
