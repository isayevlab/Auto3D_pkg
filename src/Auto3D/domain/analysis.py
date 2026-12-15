"""Single-source L2 chemical analysis engine for SDF inspection, Boltzmann stats, and export."""

from __future__ import annotations

import csv
import fnmatch
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

from rdkit import Chem
from rdkit.Chem import rdMolAlign, rdMolDescriptors

from Auto3D.domain.energy import inspect_gibbs_temperatures
from Auto3D.domain.multiplicity import peek_multiplicity
from Auto3D.domain.properties import (
    EnergyBasis,
    PropertyKey,
    get_energy,
    get_enthalpy,
    get_entropy,
    get_fmax,
    get_max_imaginary_cm,
    get_mol_id,
    get_n_imaginary_modes,
    get_opt_failed,
    get_relative_energy,
    get_symmetry_number,
    get_tautomer_rel,
    get_temperature_k,
    get_thermo_failed,
    get_thermo_linearity,
    get_thermo_model,
    get_zpe,
    read_bool_prop,
    resolve_energy_basis,
)
from Auto3D.domain.stereo import assign_pnictogen_tags
from Auto3D.foundation.constants import (
    HARTREE_TO_KCAL_PER_MOL,
    R_KCAL_PER_MOL_K,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.exceptions import InputValidationError
from Auto3D.foundation.fs import (
    atomic_write_path,
    check_output_not_input,
    check_output_overwrite,
)
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import extract_taut_tag, record_name, species_id
from Auto3D.io.sdf import open_sdf, write_sdf_atomic

logger = get_logger(__name__)

_CSV_COLUMNS: Final[tuple[str, ...]] = (
    "index",
    "mol_id",
    "name",
    "tautomer_tag",
    "smiles",
    "formula",
    "mol_weight",
    "n_atoms",
    "n_heavy_atoms",
    "n_rotatable_bonds",
    "formal_charge",
    PropertyKey.MULTIPLICITY.value,
    PropertyKey.E_HARTREE.value,
    PropertyKey.E_REL_KCAL_MOL.value,
    PropertyKey.G_HARTREE.value,
    PropertyKey.G_REL_KCAL_MOL.value,
    PropertyKey.H_HARTREE.value,
    PropertyKey.S_HARTREE_PER_K.value,
    PropertyKey.ZPE_HARTREE.value,
    PropertyKey.TAUTOMER_REL_KCAL_MOL.value,
    "boltzmann_weight",
    "cumulative_weight",
    PropertyKey.FMAX_EV_A.value,
    PropertyKey.CONVERGED.value,
    PropertyKey.STEREO_CHANGED.value,
    PropertyKey.OSCILLATING.value,
    PropertyKey.OPT_FAILED.value,
    PropertyKey.THERMO_FAILED.value,
    PropertyKey.TEMPERATURE_K.value,
    PropertyKey.SYMMETRY_NUMBER.value,
    PropertyKey.THERMO_MODEL.value,
    PropertyKey.THERMO_LINEARITY.value,
    PropertyKey.N_IMAGINARY_MODES.value,
    PropertyKey.MAX_IMAGINARY_CM.value,
    PropertyKey.IS_TRANSITION_STATE.value,
    "rmsd_to_best",
)


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _validate_positive_temperature(value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not (math.isfinite(value) and value > 0.0)
    ):
        raise ValueError(f"temperature_k must be a finite positive number, got {value!r}")
    return float(value)


def _record_smiles(mol: Chem.Mol) -> str:
    try:
        probe = Chem.Mol(mol)
        if probe.GetNumConformers() > 0 and probe.GetConformer().Is3D():
            Chem.AssignStereochemistryFrom3D(probe)
            assign_pnictogen_tags(probe)
        has_bonded_h = any(a.GetAtomicNum() == 1 and a.GetDegree() > 0 for a in probe.GetAtoms())
        clean = Chem.RemoveHs(probe) if has_bonded_h else probe
        return str(Chem.MolToSmiles(clean))
    except (ValueError, RuntimeError) as exc:
        logger.debug(
            "3D SMILES perception failed for %r; falling back to raw SMILES: %s",
            record_name(mol),
            exc,
        )
        try:
            return str(Chem.MolToSmiles(mol))
        except (ValueError, RuntimeError) as fallback_exc:
            logger.debug("Raw SMILES generation failed for %r: %s", record_name(mol), fallback_exc)
            return ""


def _resolve_mol_ids(mol: Chem.Mol, index: int) -> tuple[str, str, str | None]:
    """Resolve ``(mol_id, display_name, tautomer_tag)`` consistent with Auto3D ID conventions."""
    raw_title = record_name(mol)
    prop_id = get_mol_id(mol) or ""

    if raw_title:
        if prop_id and prop_id != raw_title:
            mol_id = raw_title
        else:
            mol_id = species_id(raw_title)
    elif prop_id:
        mol_id = species_id(prop_id)
    else:
        mol_id = f"mol_{index}"

    display_name = prop_id or raw_title or mol_id
    tautomer_tag = extract_taut_tag(prop_id) or extract_taut_tag(raw_title)
    return mol_id, display_name, tautomer_tag


def _record_from_mol(mol: Chem.Mol, index: int) -> ConformerRecord:
    mol_id, name, tautomer_tag = _resolve_mol_ids(mol, index)
    formula = str(rdMolDescriptors.CalcMolFormula(mol))
    mol_weight = float(rdMolDescriptors._CalcMolWt(mol))
    n_atoms = int(mol.GetNumAtoms()) + sum(int(a.GetTotalNumHs()) for a in mol.GetAtoms())
    n_heavy_atoms = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    n_rotatable_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(Chem.RemoveAllHs(mol)))
    formal_charge = int(Chem.GetFormalCharge(mol))
    multiplicity = peek_multiplicity(mol)
    raw_props = mol.GetPropsAsDict(includePrivate=False, includeComputed=False)
    properties = {str(k): str(v) for k, v in raw_props.items()}

    return ConformerRecord(
        index=index,
        mol_id=mol_id,
        name=name,
        tautomer_tag=tautomer_tag,
        smiles=_record_smiles(mol),
        formula=formula,
        mol_weight=mol_weight,
        n_atoms=n_atoms,
        n_heavy_atoms=n_heavy_atoms,
        n_rotatable_bonds=n_rotatable_bonds,
        formal_charge=formal_charge,
        multiplicity=multiplicity,
        e_hartree=get_energy(mol, basis=EnergyBasis.ELECTRONIC),
        e_rel_kcal_mol=get_relative_energy(mol, basis=EnergyBasis.ELECTRONIC),
        g_hartree=get_energy(mol, basis=EnergyBasis.GIBBS),
        g_rel_kcal_mol=get_relative_energy(mol, basis=EnergyBasis.GIBBS),
        h_hartree=get_enthalpy(mol),
        s_hartree_per_k=get_entropy(mol),
        zpe_hartree=get_zpe(mol),
        tautomer_rel_kcal_mol=get_tautomer_rel(mol),
        boltzmann_weight=None,
        cumulative_weight=None,
        fmax_ev_a=get_fmax(mol),
        converged=read_bool_prop(mol, PropertyKey.CONVERGED),
        stereo_changed=read_bool_prop(mol, PropertyKey.STEREO_CHANGED),
        oscillating=read_bool_prop(mol, PropertyKey.OSCILLATING),
        opt_failed=get_opt_failed(mol),
        thermo_failed=get_thermo_failed(mol),
        temperature_k=get_temperature_k(mol),
        symmetry_number=get_symmetry_number(mol),
        thermo_model=get_thermo_model(mol),
        thermo_linearity=get_thermo_linearity(mol),
        n_imaginary_modes=get_n_imaginary_modes(mol),
        max_imaginary_cm=get_max_imaginary_cm(mol),
        is_transition_state=read_bool_prop(mol, PropertyKey.IS_TRANSITION_STATE),
        rmsd_to_best=None,
        properties=properties,
        mol=mol,
    )


@dataclass(frozen=True, slots=True)
class ConformerRecord:
    """Rich chemical, energetic, thermodynamic, and diagnostic view of one SDF record."""

    index: int
    mol_id: str
    name: str
    tautomer_tag: str | None
    smiles: str
    formula: str
    mol_weight: float
    n_atoms: int
    n_heavy_atoms: int
    n_rotatable_bonds: int
    formal_charge: int
    multiplicity: int
    e_hartree: float | None
    e_rel_kcal_mol: float | None
    g_hartree: float | None
    g_rel_kcal_mol: float | None
    h_hartree: float | None
    s_hartree_per_k: float | None
    zpe_hartree: float | None
    tautomer_rel_kcal_mol: float | None
    boltzmann_weight: float | None
    cumulative_weight: float | None
    fmax_ev_a: float | None
    converged: bool | None
    stereo_changed: bool | None
    oscillating: bool | None
    opt_failed: str | None
    thermo_failed: str | None
    temperature_k: float | None
    symmetry_number: int | None
    thermo_model: str | None
    thermo_linearity: str | None
    n_imaginary_modes: int | None
    max_imaginary_cm: float | None
    is_transition_state: bool | None
    rmsd_to_best: float | None
    properties: dict[str, str]
    mol: Chem.Mol = field(repr=False)

    def energy_hartree(self, basis: EnergyBasis) -> float | None:
        """Return the Hartree energy for ``basis``, or ``None`` if absent."""
        return self.g_hartree if basis is EnergyBasis.GIBBS else self.e_hartree

    def rel_energy_kcal_mol(self, basis: EnergyBasis) -> float | None:
        """Return the relative energy (kcal/mol) for ``basis``, or ``None`` if absent."""
        return self.g_rel_kcal_mol if basis is EnergyBasis.GIBBS else self.e_rel_kcal_mol

    def is_failed(self) -> bool:
        """Return True if any failure, non-convergence, TS, or stereo-change flag fired."""
        return (
            self.converged is False
            or self.opt_failed is not None
            or self.thermo_failed is not None
            or self.is_transition_state is True
            or self.stereo_changed is True
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a flat JSON-safe dictionary of scalar record fields (excluding ``mol``)."""
        return {
            "index": self.index,
            "mol_id": self.mol_id,
            "name": self.name,
            "tautomer_tag": self.tautomer_tag,
            "smiles": self.smiles,
            "formula": self.formula,
            "mol_weight": _finite_or_none(self.mol_weight),
            "n_atoms": self.n_atoms,
            "n_heavy_atoms": self.n_heavy_atoms,
            "n_rotatable_bonds": self.n_rotatable_bonds,
            "formal_charge": self.formal_charge,
            PropertyKey.MULTIPLICITY.value: self.multiplicity,
            PropertyKey.E_HARTREE.value: _finite_or_none(self.e_hartree),
            PropertyKey.E_REL_KCAL_MOL.value: _finite_or_none(self.e_rel_kcal_mol),
            PropertyKey.G_HARTREE.value: _finite_or_none(self.g_hartree),
            PropertyKey.G_REL_KCAL_MOL.value: _finite_or_none(self.g_rel_kcal_mol),
            PropertyKey.H_HARTREE.value: _finite_or_none(self.h_hartree),
            PropertyKey.S_HARTREE_PER_K.value: _finite_or_none(self.s_hartree_per_k),
            PropertyKey.ZPE_HARTREE.value: _finite_or_none(self.zpe_hartree),
            PropertyKey.TAUTOMER_REL_KCAL_MOL.value: _finite_or_none(self.tautomer_rel_kcal_mol),
            "boltzmann_weight": _finite_or_none(self.boltzmann_weight),
            "cumulative_weight": _finite_or_none(self.cumulative_weight),
            PropertyKey.FMAX_EV_A.value: _finite_or_none(self.fmax_ev_a),
            PropertyKey.CONVERGED.value: self.converged,
            PropertyKey.STEREO_CHANGED.value: self.stereo_changed,
            PropertyKey.OSCILLATING.value: self.oscillating,
            PropertyKey.OPT_FAILED.value: self.opt_failed,
            PropertyKey.THERMO_FAILED.value: self.thermo_failed,
            PropertyKey.TEMPERATURE_K.value: _finite_or_none(self.temperature_k),
            PropertyKey.SYMMETRY_NUMBER.value: self.symmetry_number,
            PropertyKey.THERMO_MODEL.value: self.thermo_model,
            PropertyKey.THERMO_LINEARITY.value: self.thermo_linearity,
            PropertyKey.N_IMAGINARY_MODES.value: self.n_imaginary_modes,
            PropertyKey.MAX_IMAGINARY_CM.value: _finite_or_none(self.max_imaginary_cm),
            PropertyKey.IS_TRANSITION_STATE.value: self.is_transition_state,
            "rmsd_to_best": _finite_or_none(self.rmsd_to_best),
        }


@dataclass(frozen=True, slots=True)
class MoleculeGroup:
    """Conformers belonging to one molecule with Boltzmann ensemble summary metrics."""

    mol_id: str
    formula: str
    smiles: str
    formal_charge: int
    multiplicity: int
    basis: EnergyBasis
    temperature_k: float
    n_eff: float | None
    energy_span_kcal_mol: float | None
    min_energy_hartree: float | None
    records: tuple[ConformerRecord, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary representation of this molecule group."""
        return {
            "mol_id": self.mol_id,
            "formula": self.formula,
            "smiles": self.smiles,
            "formal_charge": self.formal_charge,
            PropertyKey.MULTIPLICITY.value: self.multiplicity,
            "basis": self.basis.value,
            "temperature_k": _finite_or_none(self.temperature_k),
            "n_conformers": len(self.records),
            "n_eff": _finite_or_none(self.n_eff),
            "energy_span_kcal_mol": _finite_or_none(self.energy_span_kcal_mol),
            "min_energy_hartree": _finite_or_none(self.min_energy_hartree),
            "warnings": list(self.warnings),
            "records": [rec.to_dict() for rec in self.records],
        }


@dataclass(frozen=True, slots=True)
class SdfDataset:
    """Analyzed multi-molecule SDF dataset powering ``auto3d inspect`` and TUI views."""

    source: Path | str
    groups: tuple[MoleculeGroup, ...]
    n_molecules: int
    n_conformers: int
    basis: EnergyBasis
    temperature_k: float
    warnings: tuple[str, ...] = ()

    def all_records(self) -> tuple[ConformerRecord, ...]:
        """Return all conformer records across every molecule group in group order."""
        return tuple(rec for group in self.groups for rec in group.records)

    def group_by_id(self, mol_id: str) -> MoleculeGroup | None:
        """Look up a :class:`MoleculeGroup` by exact ``mol_id``, or ``None`` if absent."""
        for group in self.groups:
            if group.mol_id == mol_id:
                return group
        return None

    def to_records(self) -> list[dict[str, Any]]:
        """Return flat JSON-safe dictionaries for every conformer record."""
        return [rec.to_dict() for rec in self.all_records()]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe structured summary of the entire dataset."""
        return {
            "source": str(self.source),
            "n_molecules": self.n_molecules,
            "n_conformers": self.n_conformers,
            "basis": self.basis.value,
            "temperature_k": _finite_or_none(self.temperature_k),
            "warnings": list(self.warnings),
            "groups": [group.to_dict() for group in self.groups],
        }


def boltzmann_weights_from_energies(
    energies_hartree: Sequence[float],
    temperature_k: float = STANDARD_TEMPERATURE_K,
) -> tuple[float, ...]:
    """Compute numerically stable Boltzmann weights from Hartree energies at ``temperature_k``.

    Subtracts ``min(energies_hartree)`` in Hartree BEFORE scaling by
    ``HARTREE_TO_KCAL_PER_MOL`` to avoid catastrophic cancellation and exponential overflow.
    """
    temp = _validate_positive_temperature(temperature_k)
    if not energies_hartree:
        return ()

    e_vals: list[float] = []
    for val in energies_hartree:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"All energies must be finite numbers, got {val!r}")
        e_vals.append(float(val))

    e_min = min(e_vals)
    kt_kcal = R_KCAL_PER_MOL_K * temp
    if kt_kcal <= 0.0:
        unnormalized = [1.0 if e == e_min else 0.0 for e in e_vals]
    else:
        unnormalized = [
            math.exp(-((e - e_min) * HARTREE_TO_KCAL_PER_MOL) / kt_kcal) for e in e_vals
        ]
    total = sum(unnormalized)
    return tuple(w / total for w in unnormalized)


def effective_conformer_count(weights: Sequence[float]) -> float:
    """Return the Shannon effective conformer count ``exp(-sum_{p_i > 0} p_i * ln(p_i))``."""
    if not weights:
        return 0.0

    positive: list[float] = []
    for w in weights:
        if (
            isinstance(w, bool)
            or not isinstance(w, (int, float))
            or not math.isfinite(w)
            or w < 0.0
        ):
            raise ValueError(f"Boltzmann weights must be finite and >= 0, got {w!r}")
        if w > 0.0:
            positive.append(float(w))

    total = sum(positive)
    if total <= 0.0:
        return 0.0

    entropy = -sum((p := w / total) * math.log(p) for w in positive)
    return float(math.exp(max(0.0, entropy)))


def _is_eligible_for_basis(rec: ConformerRecord, basis: EnergyBasis) -> bool:
    if rec.energy_hartree(basis) is None:
        return False
    if rec.converged is False or rec.opt_failed is not None or rec.stereo_changed is True:
        return False
    if basis is EnergyBasis.GIBBS and (
        rec.thermo_failed is not None or rec.is_transition_state is True
    ):
        return False
    return True


def compute_group_rmsds(group: MoleculeGroup) -> tuple[float | None, ...]:
    """Lazily compute heavy-atom RMSDs relative to the lowest-energy valid conformer.

    Uses symmetry-aware ``rdMolAlign.GetBestRMS`` on hydrogen-stripped copies. Returns
    ``0.0`` for the reference conformer and ``None`` for conformers lacking coordinates or
    with incompatible connectivity (e.g., distinct tautomers within one group).
    """
    if not group.records:
        return ()

    valid_candidates = [
        (i, energy)
        for i, rec in enumerate(group.records)
        if rec.mol.GetNumConformers() > 0
        and _is_eligible_for_basis(rec, group.basis)
        and (energy := rec.energy_hartree(group.basis)) is not None
    ]
    if not valid_candidates:
        valid_candidates = [
            (i, energy)
            for i, rec in enumerate(group.records)
            if rec.mol.GetNumConformers() > 0
            and (energy := rec.energy_hartree(group.basis)) is not None
        ]
    if not valid_candidates:
        return tuple(None for _ in group.records)

    ref_idx = min(valid_candidates, key=lambda pair: (pair[1], pair[0]))[0]
    ref_noh = Chem.RemoveHs(group.records[ref_idx].mol)

    rmsds: list[float | None] = []
    for i, rec in enumerate(group.records):
        if rec.mol.GetNumConformers() == 0:
            rmsds.append(None)
        elif i == ref_idx:
            rmsds.append(0.0)
        else:
            try:
                mol_noh = Chem.RemoveHs(rec.mol)
                rmsd = float(rdMolAlign.GetBestRMS(mol_noh, ref_noh))
                rmsds.append(rmsd if math.isfinite(rmsd) else None)
            except (RuntimeError, ValueError):
                rmsds.append(None)
    return tuple(rmsds)


def _assemble_group(
    mol_id: str,
    raw_records: Sequence[ConformerRecord],
    *,
    requested_basis: Literal["auto"] | EnergyBasis,
    requested_temp_k: float | None,
    compute_rmsd: bool,
    recompute_rel: bool = False,
    emit_warnings: bool = True,
) -> MoleculeGroup:
    """Resolve basis/temperature, sort by energy, compute Boltzmann weights, and build a group."""
    warnings: list[str] = []

    # Determine effective energy basis and Gibbs temperature uniformity independently of basis.
    gibbs_candidates = [
        rec
        for rec in raw_records
        if rec.converged is not False
        and rec.opt_failed is None
        and rec.stereo_changed is not True
        and rec.thermo_failed is None
        and rec.is_transition_state is not True
    ]
    gibbs_eligible = [rec for rec in raw_records if _is_eligible_for_basis(rec, EnergyBasis.GIBBS)]
    gibbs_temp_summary = inspect_gibbs_temperatures([rec.mol for rec in gibbs_eligible])
    has_mixed_gibbs_temps = bool(gibbs_eligible) and not gibbs_temp_summary.is_uniform_valid
    all_have_gibbs = bool(gibbs_candidates) and all(
        rec.g_hartree is not None for rec in gibbs_candidates
    )

    if not isinstance(requested_basis, EnergyBasis):
        if all_have_gibbs and not has_mixed_gibbs_temps:
            group_basis = EnergyBasis.GIBBS
        else:
            group_basis = EnergyBasis.ELECTRONIC
            if all_have_gibbs and has_mixed_gibbs_temps:
                msg = (
                    f"Group {mol_id!r} carries Gibbs free energies at non-uniform or invalid "
                    f"temperatures ({', '.join(gibbs_temp_summary.labels)}); falling back to "
                    "electronic energy."
                )
                warnings.append(msg)
                if emit_warnings:
                    logger.warning("%s", msg)
    else:
        group_basis = requested_basis
        if group_basis is EnergyBasis.GIBBS and has_mixed_gibbs_temps:
            msg = (
                f"Group {mol_id!r} spans non-uniform or invalid temperatures "
                f"({', '.join(gibbs_temp_summary.labels)}); relative Gibbs energies and "
                "Boltzmann weights are withheld because G(T) carries a -T*S term."
            )
            warnings.append(msg)
            if emit_warnings:
                logger.warning("%s", msg)

    withhold_active_basis = (group_basis is EnergyBasis.GIBBS) and has_mixed_gibbs_temps

    # Resolve Boltzmann temperature and warn on mismatch against a Gibbs dataset's T.
    uniform_data_temp = gibbs_temp_summary.uniform_temperature_k

    if group_basis is EnergyBasis.GIBBS:
        if requested_temp_k is None:
            eff_temp = (
                uniform_data_temp if uniform_data_temp is not None else STANDARD_TEMPERATURE_K
            )
        else:
            eff_temp = requested_temp_k
            if uniform_data_temp is not None and not math.isclose(
                eff_temp, uniform_data_temp, rel_tol=1e-6, abs_tol=1e-6
            ):
                msg = (
                    f"Requested Boltzmann temperature {eff_temp:g} K differs from Gibbs "
                    f"dataset temperature {uniform_data_temp:g} K for {mol_id!r}; G(T) "
                    f"includes a -T*S term evaluated at {uniform_data_temp:g} K."
                )
                warnings.append(msg)
                if emit_warnings:
                    logger.warning("%s", msg)
    else:
        eff_temp = requested_temp_k if requested_temp_k is not None else STANDARD_TEMPERATURE_K

    # Order records ascending by active basis energy (eligible first, failed/missing last).
    def _sort_key(rec: ConformerRecord) -> tuple[int, float, int]:
        if not withhold_active_basis and _is_eligible_for_basis(rec, group_basis):
            e_val = rec.energy_hartree(group_basis)
            assert e_val is not None
            return (0, e_val, rec.index)
        return (1, 0.0, rec.index)

    sorted_records = sorted(raw_records, key=_sort_key)

    # Compute missing (or post-filter refreshed) relative energies per basis.
    e_eligible = [
        rec.e_hartree
        for rec in sorted_records
        if _is_eligible_for_basis(rec, EnergyBasis.ELECTRONIC) and rec.e_hartree is not None
    ]
    min_e_ha = min(e_eligible) if e_eligible else None

    g_eligible = (
        [
            rec.g_hartree
            for rec in sorted_records
            if _is_eligible_for_basis(rec, EnergyBasis.GIBBS) and rec.g_hartree is not None
        ]
        if not has_mixed_gibbs_temps
        else []
    )
    min_g_ha = min(g_eligible) if g_eligible else None

    # Compute Boltzmann weights, cumulative weights, N_eff, and energy span on active basis.
    active_indices: list[int] = []
    active_energies: list[float] = []
    if not withhold_active_basis:
        for i, rec in enumerate(sorted_records):
            if _is_eligible_for_basis(rec, group_basis):
                energy = rec.energy_hartree(group_basis)
                if energy is not None:
                    active_indices.append(i)
                    active_energies.append(energy)

    weight_by_pos: dict[int, tuple[float, float]] = {}
    n_eff: float | None = None
    energy_span_kcal_mol: float | None = None
    min_energy_hartree: float | None = None

    if active_energies:
        min_energy_hartree = min(active_energies)
        energy_span_kcal_mol = (max(active_energies) - min_energy_hartree) * HARTREE_TO_KCAL_PER_MOL
        weights = boltzmann_weights_from_energies(active_energies, temperature_k=eff_temp)
        n_eff = effective_conformer_count(weights)
        cumulative = 0.0
        for pos, weight in zip(active_indices, weights, strict=True):
            cumulative = min(1.0, cumulative + weight)
            weight_by_pos[pos] = (weight, cumulative)

    finalized: list[ConformerRecord] = []
    for pos, rec in enumerate(sorted_records):
        e_eligible_rec = _is_eligible_for_basis(rec, EnergyBasis.ELECTRONIC)
        e_rel: float | None
        if recompute_rel:
            if e_eligible_rec and min_e_ha is not None and rec.e_hartree is not None:
                e_rel = (rec.e_hartree - min_e_ha) * HARTREE_TO_KCAL_PER_MOL
            else:
                e_rel = None
        else:
            e_rel = rec.e_rel_kcal_mol
            if (
                e_rel is None
                and e_eligible_rec
                and min_e_ha is not None
                and rec.e_hartree is not None
            ):
                e_rel = (rec.e_hartree - min_e_ha) * HARTREE_TO_KCAL_PER_MOL

        g_rel: float | None
        if has_mixed_gibbs_temps:
            g_rel = None
        elif recompute_rel:
            if (
                _is_eligible_for_basis(rec, EnergyBasis.GIBBS)
                and min_g_ha is not None
                and rec.g_hartree is not None
            ):
                g_rel = (rec.g_hartree - min_g_ha) * HARTREE_TO_KCAL_PER_MOL
            else:
                g_rel = None
        else:
            g_rel = rec.g_rel_kcal_mol
            if (
                g_rel is None
                and _is_eligible_for_basis(rec, EnergyBasis.GIBBS)
                and min_g_ha is not None
                and rec.g_hartree is not None
            ):
                g_rel = (rec.g_hartree - min_g_ha) * HARTREE_TO_KCAL_PER_MOL

        w_pair = weight_by_pos.get(pos)
        finalized.append(
            replace(
                rec,
                e_rel_kcal_mol=e_rel,
                g_rel_kcal_mol=g_rel,
                boltzmann_weight=w_pair[0] if w_pair is not None else None,
                cumulative_weight=w_pair[1] if w_pair is not None else None,
            )
        )

    rep = finalized[0]
    group = MoleculeGroup(
        mol_id=mol_id,
        formula=rep.formula,
        smiles=rep.smiles,
        formal_charge=rep.formal_charge,
        multiplicity=rep.multiplicity,
        basis=group_basis,
        temperature_k=eff_temp,
        n_eff=n_eff,
        energy_span_kcal_mol=energy_span_kcal_mol,
        min_energy_hartree=min_energy_hartree,
        records=tuple(finalized),
        warnings=tuple(warnings),
    )

    if compute_rmsd:
        rmsds = compute_group_rmsds(group)
        group = replace(
            group,
            records=tuple(
                replace(rec, rmsd_to_best=rmsd)
                for rec, rmsd in zip(group.records, rmsds, strict=True)
            ),
        )

    return group


def _normalize_load_basis(
    basis: Literal["auto", "electronic", "gibbs"] | EnergyBasis,
) -> Literal["auto"] | EnergyBasis:
    if isinstance(basis, EnergyBasis):
        return basis
    if isinstance(basis, str):
        norm = basis.strip().lower()
        if norm == "auto":
            return "auto"
        return resolve_energy_basis(norm)
    raise ValueError(
        f"Unsupported energy basis {basis!r}; expected 'auto', 'electronic', or 'gibbs'."
    )


def load_sdf_dataset(
    source: Path | Sequence[Chem.Mol],
    *,
    basis: Literal["auto", "electronic", "gibbs"] | EnergyBasis = "auto",
    temperature_k: float | None = None,
    compute_rmsd: bool = False,
) -> SdfDataset:
    """Load an SDF file or in-memory molecule sequence into an analyzed :class:`SdfDataset`.

    Opens file sources with :func:`Auto3D.io.sdf.open_sdf` (``remove_hs=False``),
    auto-selects :attr:`EnergyBasis.GIBBS` per group when all valid records carry finite
    ``g_hartree`` at uniform ``temperature_k`` (else :attr:`EnergyBasis.ELECTRONIC`),
    warns when ``temperature_k`` differs from a Gibbs dataset's temperature, and reads
    all SD properties exclusively via :class:`PropertyKey`.
    """
    requested_basis = _normalize_load_basis(basis)
    requested_temp = (
        _validate_positive_temperature(temperature_k) if temperature_k is not None else None
    )

    dataset_source: Path | str
    raw_mols: list[Chem.Mol | None]
    if isinstance(source, (str, Path)):
        sdf_path = Path(source)
        if not sdf_path.exists():
            raise InputValidationError(f"SDF file does not exist: {sdf_path}")
        if not sdf_path.is_file():
            raise InputValidationError(f"SDF path is not a file: {sdf_path}")
        with open_sdf(sdf_path, remove_hs=False) as supplier:
            raw_mols = list(supplier)
        dataset_source = sdf_path
    else:
        raw_mols = list(source)
        dataset_source = "<in-memory>"

    dataset_warnings: list[str] = []
    n_unparsed = 0
    grouped_records: dict[str, list[ConformerRecord]] = {}

    for idx, mol in enumerate(raw_mols):
        if mol is None:
            n_unparsed += 1
            continue
        rec = _record_from_mol(mol, idx)
        grouped_records.setdefault(rec.mol_id, []).append(rec)

    if n_unparsed:
        msg = f"Skipped {n_unparsed} unparseable record(s) while loading {dataset_source}."
        dataset_warnings.append(msg)
        logger.warning("%s", msg)

    groups: list[MoleculeGroup] = [
        _assemble_group(
            mol_id,
            recs,
            requested_basis=requested_basis,
            requested_temp_k=requested_temp,
            compute_rmsd=compute_rmsd,
            recompute_rel=False,
        )
        for mol_id, recs in grouped_records.items()
    ]

    if not isinstance(requested_basis, EnergyBasis):
        if groups and all(g.basis is EnergyBasis.GIBBS for g in groups):
            dataset_basis = EnergyBasis.GIBBS
        else:
            dataset_basis = EnergyBasis.ELECTRONIC
            if any(g.basis is EnergyBasis.GIBBS for g in groups):
                dataset_warnings.append(
                    "Mixed energy bases across molecules: some groups have complete Gibbs "
                    "free energies while others use electronic energies."
                )
    else:
        dataset_basis = requested_basis

    if requested_temp is not None:
        dataset_temp = requested_temp
    elif groups:
        unique_temps = {g.temperature_k for g in groups}
        dataset_temp = (
            next(iter(unique_temps)) if len(unique_temps) == 1 else STANDARD_TEMPERATURE_K
        )
    else:
        dataset_temp = STANDARD_TEMPERATURE_K

    seen_warnings = set(dataset_warnings)
    for group in groups:
        for w in group.warnings:
            if w not in seen_warnings:
                seen_warnings.add(w)
                dataset_warnings.append(w)

    return SdfDataset(
        source=dataset_source,
        groups=tuple(groups),
        n_molecules=len(groups),
        n_conformers=sum(len(g.records) for g in groups),
        basis=dataset_basis,
        temperature_k=dataset_temp,
        warnings=tuple(dataset_warnings),
    )


def filter_dataset(
    dataset: SdfDataset,
    *,
    mol_pattern: str | None = None,
    converged_only: bool = False,
    exclude_ts: bool = False,
    exclude_stereo_changed: bool = False,
    failed_only: bool = False,
    top_k: int | None = None,
    window_kcal_mol: float | None = None,
    boltzmann_cutoff: float | None = None,
) -> SdfDataset:
    """Return a filtered :class:`SdfDataset` with refreshed per-group Boltzmann statistics."""
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")
    if window_kcal_mol is not None:
        if (
            isinstance(window_kcal_mol, bool)
            or not isinstance(window_kcal_mol, (int, float))
            or not math.isfinite(window_kcal_mol)
            or window_kcal_mol < 0.0
        ):
            raise ValueError(
                f"window_kcal_mol must be a finite number >= 0, got {window_kcal_mol!r}"
            )
    if boltzmann_cutoff is not None:
        if (
            isinstance(boltzmann_cutoff, bool)
            or not isinstance(boltzmann_cutoff, (int, float))
            or not math.isfinite(boltzmann_cutoff)
            or not (0.0 < boltzmann_cutoff <= 1.0)
        ):
            raise ValueError(f"boltzmann_cutoff must be finite in (0, 1], got {boltzmann_cutoff!r}")

    filtered_groups: list[MoleculeGroup] = []
    for group in dataset.groups:
        if mol_pattern is not None and not fnmatch.fnmatchcase(group.mol_id, mol_pattern):
            continue

        has_rmsd = any(rec.rmsd_to_best is not None for rec in group.records)

        kept: list[ConformerRecord] = []
        for rec in group.records:
            if converged_only and (rec.converged is not True or rec.opt_failed is not None):
                continue
            if exclude_ts and (
                rec.is_transition_state is True or rec.thermo_failed == "transition_state"
            ):
                continue
            if exclude_stereo_changed and rec.stereo_changed is True:
                continue
            if failed_only and not rec.is_failed():
                continue
            kept.append(rec)

        if not kept:
            continue

        # Refresh ordering, relative energies, and Boltzmann weights before window/cutoff slicing.
        stage_group = _assemble_group(
            group.mol_id,
            kept,
            requested_basis=group.basis,
            requested_temp_k=group.temperature_k,
            compute_rmsd=False,
            recompute_rel=True,
            emit_warnings=False,
        )
        sliced = list(stage_group.records)

        if window_kcal_mol is not None:
            ref_ha = stage_group.min_energy_hartree
            if ref_ha is None:
                sliced = []
            else:
                tol = 2.0 * math.ulp(abs(ref_ha)) * HARTREE_TO_KCAL_PER_MOL
                sliced = [
                    rec
                    for rec in sliced
                    if _is_eligible_for_basis(rec, stage_group.basis)
                    and (rel := rec.rel_energy_kcal_mol(stage_group.basis)) is not None
                    and rel <= float(window_kcal_mol) + tol
                ]

        if boltzmann_cutoff is not None and sliced:
            cutoff_kept: list[ConformerRecord] = []
            running = 0.0
            for rec in sliced:
                if rec.boltzmann_weight is None:
                    continue
                cutoff_kept.append(rec)
                running += rec.boltzmann_weight
                if running >= float(boltzmann_cutoff):
                    break
            sliced = cutoff_kept

        if top_k is not None:
            sliced = sliced[:top_k]

        if not sliced:
            continue

        final_group = _assemble_group(
            group.mol_id,
            sliced,
            requested_basis=group.basis,
            requested_temp_k=group.temperature_k,
            compute_rmsd=has_rmsd,
            recompute_rel=True,
            emit_warnings=False,
        )
        filtered_groups.append(final_group)

    filtered_warnings: list[str] = []
    if filtered_groups:
        unique_bases = {g.basis for g in filtered_groups}
        if len(unique_bases) == 1:
            filtered_basis = next(iter(unique_bases))
        else:
            filtered_basis = EnergyBasis.ELECTRONIC
            filtered_warnings.append(
                "Mixed energy bases across molecules: some groups have complete Gibbs "
                "free energies while others use electronic energies."
            )
        unique_temps = {g.temperature_k for g in filtered_groups}
        filtered_temp = (
            next(iter(unique_temps)) if len(unique_temps) == 1 else STANDARD_TEMPERATURE_K
        )
    else:
        filtered_basis = dataset.basis
        filtered_temp = dataset.temperature_k

    seen_warnings = set(filtered_warnings)
    for group in filtered_groups:
        for w in group.warnings:
            if w not in seen_warnings:
                seen_warnings.add(w)
                filtered_warnings.append(w)

    return SdfDataset(
        source=dataset.source,
        groups=tuple(filtered_groups),
        n_molecules=len(filtered_groups),
        n_conformers=sum(len(g.records) for g in filtered_groups),
        basis=filtered_basis,
        temperature_k=filtered_temp,
        warnings=tuple(filtered_warnings),
    )


def export_dataset_sdf(
    dataset: SdfDataset,
    path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically write all molecules in ``dataset`` to ``path`` as an SDF file."""
    target = Path(path)
    if isinstance(dataset.source, Path):
        check_output_not_input(dataset.source, target)
    check_output_overwrite(target, overwrite=overwrite)
    return write_sdf_atomic(target, (rec.mol for rec in dataset.all_records()))


def export_dataset_csv(
    dataset: SdfDataset,
    path: Path,
    *,
    overwrite: bool = False,
    delimiter: str = ",",
) -> Path:
    """Atomically export ``dataset`` records to a delimited CSV/TSV file using stdlib ``csv``."""
    target = Path(path)
    if isinstance(dataset.source, Path):
        check_output_not_input(dataset.source, target)
    check_output_overwrite(target, overwrite=overwrite)

    rows = dataset.to_records()
    suffix = target.suffix or ".csv"
    with (
        atomic_write_path(target, suffix=suffix) as tmp_path,
        tmp_path.open("w", encoding="utf-8", newline="") as fh,
    ):
        writer = csv.DictWriter(
            fh,
            fieldnames=_CSV_COLUMNS,
            delimiter=delimiter,
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return target


__all__ = [
    "ConformerRecord",
    "MoleculeGroup",
    "SdfDataset",
    "boltzmann_weights_from_energies",
    "compute_group_rmsds",
    "effective_conformer_count",
    "export_dataset_csv",
    "export_dataset_sdf",
    "filter_dataset",
    "load_sdf_dataset",
]
