"""Tests for L2 domain cheminformatics primitives (properties, geometry, stereo, spin, embedding, analysis, validation)."""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import make_3d_mol, make_mol, make_mol_with_coords, read_sdf, write_sdf, write_smi
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Geometry import Point3D

from Auto3D.domain import embedding as embedding_mod
from Auto3D.domain.analysis import (
    boltzmann_weights_from_energies,
    compute_group_rmsds,
    effective_conformer_count,
    export_dataset_csv,
    export_dataset_sdf,
    filter_dataset,
    load_sdf_dataset,
)
from Auto3D.domain.embedding import (
    CONFORMER_RANDOM_SEED,
    EMBED_BATCH_SIZE,
    MAX_CONFORMERS_CAP,
    calculate_conformer_count,
    embed_molecules,
    embed_with_retry,
)
from Auto3D.domain.energy import (
    annotate_relative_energies,
    clear_relative_energies,
    distinct_temperatures,
    inspect_gibbs_temperatures,
)
from Auto3D.domain.geometry import (
    MIN_ATOM_DISTANCE,
    check_connectivity,
    min_pairwise_distance,
    relieve_clash,
)
from Auto3D.domain.multiplicity import (
    drawn_closed_shell_but_open_shell,
    electron_count,
    is_open_shell,
    resolve_multiplicity,
)
from Auto3D.domain.properties import (
    EnergyBasis,
    PropertyKey,
    converged_or_unfiltered,
    convert_energy,
    get_energy,
    get_enthalpy,
    get_entropy,
    get_fmax,
    get_gibbs,
    get_symmetry_number,
    get_temperature_k,
    get_zpe,
    is_converged,
    is_opt_failed,
    opt_succeeded_or_unfiltered,
    read_energy_hartree,
    set_converged,
    set_energy_from_ev,
    set_enthalpy,
    set_entropy,
    set_fmax,
    set_gibbs,
    set_opt_failed,
    set_symmetry_number,
    set_temperature_k,
    set_thermo_failed,
    set_zpe,
    thermo_succeeded_or_unfiltered,
    try_energy_ev,
    try_energy_hartree,
)
from Auto3D.domain.stereo import (
    apply_optimized_coords,
    assign_pnictogen_tags,
    deduplicate_enantiomers,
    enantiomer_key,
    enumerate_stereoisomers,
    formula_key,
    species_key,
    stereo_descriptors_from_3d,
    stereo_preserved,
)
from Auto3D.domain.tautomer_stereo import (
    _clear_stereo,
    _merge_same_constitution,
    apply_tautomer_stereo_policy,
)
from Auto3D.domain.validation import validate_input, validate_sdf_file, validate_smiles_file
from Auto3D.foundation.constants import (
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_PER_MOL,
    HARTREE_TO_KJ_PER_MOL,
    R_KCAL_PER_MOL_K,
)
from Auto3D.foundation.events import ItemProgressEvent, RunEvent, StageId
from Auto3D.foundation.exceptions import FileFormatError, InputValidationError, OutputExistsError

# ===========================================================================
# 1. Properties & relative energy annotation
# ===========================================================================


class TestPropertiesAndEnergy:
    def test_property_key_helpers_unit_conversions_and_isfinite_guards(self) -> None:
        mol = make_3d_mol("O", name="w")
        set_energy_from_ev(mol, -10.0 * HARTREE_TO_EV)
        assert math.isclose(read_energy_hartree(mol), -10.0, rel_tol=1e-12)
        assert math.isclose(float(mol.GetProp(PropertyKey.E_HARTREE)), -10.0, rel_tol=1e-12)
        assert try_energy_ev(mol) == pytest.approx(-10.0 * HARTREE_TO_EV)
        assert get_energy(mol, unit="hartree") == pytest.approx(-10.0)
        assert get_energy(mol, unit="ev") == pytest.approx(-10.0 * HARTREE_TO_EV)
        assert get_energy(mol, unit="kcal/mol") == pytest.approx(-10.0 * HARTREE_TO_KCAL_PER_MOL)
        assert get_energy(mol, unit="kj/mol") == pytest.approx(-10.0 * HARTREE_TO_KJ_PER_MOL)
        assert convert_energy(1.0, "ev") == pytest.approx(HARTREE_TO_EV)
        with pytest.raises(ValueError, match="Unsupported energy unit"):
            convert_energy(1.0, "joules")  # type: ignore[arg-type]

        # Thermo & metadata typed helpers.
        set_gibbs(mol, -10.05)
        set_enthalpy(mol, -10.02)
        set_entropy(mol, 0.0001)
        set_zpe(mol, 0.021)
        set_fmax(mol, 0.003)
        set_symmetry_number(mol, 2)
        set_temperature_k(mol, 298.15)
        assert get_gibbs(mol) == pytest.approx(-10.05)
        assert get_enthalpy(mol) == pytest.approx(-10.02)
        assert get_entropy(mol) == pytest.approx(0.0001)
        assert get_zpe(mol) == pytest.approx(0.021)
        assert get_fmax(mol) == pytest.approx(0.003)
        assert get_symmetry_number(mol) == 2
        assert get_temperature_k(mol) == pytest.approx(298.15)

        for bad in ("nan", "NaN", "inf", "-inf", "not_a_number"):
            mol.SetProp(PropertyKey.E_HARTREE, bad)
            with pytest.raises(ValueError):
                read_energy_hartree(mol)
            assert try_energy_hartree(mol) is None
            assert try_energy_ev(mol) is None

        mol.ClearProp(PropertyKey.E_HARTREE)
        with pytest.raises(KeyError):
            read_energy_hartree(mol)

        assert converged_or_unfiltered(mol) is True
        assert is_converged(mol) is False
        set_converged(mol, False)
        assert converged_or_unfiltered(mol) is False
        set_converged(mol, True)
        assert converged_or_unfiltered(mol) is True
        assert is_converged(mol) is True

        assert opt_succeeded_or_unfiltered(mol) is True
        set_opt_failed(mol, "non_finite_energy")
        assert is_opt_failed(mol) is True
        assert opt_succeeded_or_unfiltered(mol) is False

        assert thermo_succeeded_or_unfiltered(mol) is True
        set_thermo_failed(mol, "")
        assert thermo_succeeded_or_unfiltered(mol) is True
        set_thermo_failed(mol, "transition_state")
        assert thermo_succeeded_or_unfiltered(mol) is False

    def test_exact_hartree_subtraction_avoids_cancellation(self) -> None:
        # Large baseline -1e6 Ha with tiny 1e-6 Ha delta: subtracting in Hartree BEFORE
        # scaling avoids catastrophic cancellation vs scaling then subtracting.
        base_ha = -1_000_000.0
        delta_ha = 1e-6
        m1 = make_3d_mol("O", name="big", props={PropertyKey.E_HARTREE: repr(base_ha)})
        m2 = make_3d_mol("O", name="big", props={PropertyKey.E_HARTREE: repr(base_ha + delta_ha)})
        annotate_relative_energies([m1, m2], basis=EnergyBasis.ELECTRONIC)

        expected_kcal = ((base_ha + delta_ha) - base_ha) * HARTREE_TO_KCAL_PER_MOL
        assert float(m1.GetProp(PropertyKey.E_REL_KCAL_MOL)) == 0.0
        assert math.isclose(
            float(m2.GetProp(PropertyKey.E_REL_KCAL_MOL)), expected_kcal, rel_tol=1e-12
        )

    def test_gibbs_temperature_uniformity_and_identity_grouping(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Numerically equivalent temperature_k labels ("298.15" vs "298.150") agree.
        a1 = make_3d_mol(
            "O",
            name="w",
            props={PropertyKey.G_HARTREE: "-76.0", PropertyKey.TEMPERATURE_K: "298.15"},
        )
        a2 = make_3d_mol(
            "O",
            name="w",
            props={PropertyKey.G_HARTREE: "-75.99", PropertyKey.TEMPERATURE_K: "298.150"},
        )
        assert distinct_temperatures([a1, a2])[0] == 1
        annotate_relative_energies([a1, a2], basis=EnergyBasis.GIBBS)
        assert float(a1.GetProp(PropertyKey.G_REL_KCAL_MOL)) == 0.0
        assert math.isclose(
            float(a2.GetProp(PropertyKey.G_REL_KCAL_MOL)),
            0.01 * HARTREE_TO_KCAL_PER_MOL,
            rel_tol=1e-12,
        )

        # Mismatched temperature_k withholds and clears stale g_rel_kcal_mol.
        a2.SetProp(PropertyKey.TEMPERATURE_K, "310.0")
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.energy"):
            annotate_relative_energies([a1, a2], basis=EnergyBasis.GIBBS)
        assert not a1.HasProp(PropertyKey.G_REL_KCAL_MOL)
        assert not a2.HasProp(PropertyKey.G_REL_KCAL_MOL)
        assert any("temperatures" in rec.message for rec in caplog.records)

        # Untitled records have relative energy withheld & cleared.
        untitled = make_3d_mol(
            "O",
            name="",
            props={PropertyKey.E_HARTREE: "-76.0", PropertyKey.E_REL_KCAL_MOL: "1.0"},
        )
        annotate_relative_energies([untitled], basis=EnergyBasis.ELECTRONIC)
        assert not untitled.HasProp(PropertyKey.E_REL_KCAL_MOL)

        # Distinct compounds with the same name are referenced separately.
        c1 = make_3d_mol("O", name="same", props={PropertyKey.E_HARTREE: "-76.0"})
        c2 = make_3d_mol("C", name="same", props={PropertyKey.E_HARTREE: "-40.0"})
        annotate_relative_energies([c1, c2], basis=EnergyBasis.ELECTRONIC)
        assert float(c1.GetProp(PropertyKey.E_REL_KCAL_MOL)) == 0.0
        assert float(c2.GetProp(PropertyKey.E_REL_KCAL_MOL)) == 0.0

        clear_relative_energies([c1, c2])
        assert not c1.HasProp(PropertyKey.E_REL_KCAL_MOL)


# ===========================================================================
# 2. Geometry: fp64 distances, UFF connectivity, clash relief
# ===========================================================================


class TestGeometry:
    def test_min_pairwise_distance_fp64_exact_at_0_9(self) -> None:
        # In float32, np.float32(0.9) is 0.899999976 < 0.9; float64 must preserve >= 0.9.
        pts = np.array([[0.0, 0.0, 0.0], [MIN_ATOM_DISTANCE, 0.0, 0.0]], dtype=np.float64)
        dist = min_pairwise_distance(pts)
        assert dist >= MIN_ATOM_DISTANCE
        assert math.isclose(dist, 0.9, rel_tol=0.0, abs_tol=1e-15)

        assert math.isinf(min_pairwise_distance(pts, exclude={frozenset((0, 1))}))
        assert math.isinf(min_pairwise_distance(np.array([[0.0, 0.0, 0.0]])))

    def test_check_connectivity_bonds_clashes_nonfinite_and_conf_id(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # H2 reference length = 2 * 0.354 = 0.708 A.
        h2_ok = make_mol_with_coords("[H][H]", [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], add_hs=False)
        assert check_connectivity(h2_ok) is True

        # Collapsed bond (< 0.6 * 0.708 = 0.4248 A).
        h2_collapsed = make_mol_with_coords(
            "[H][H]", [[0.0, 0.0, 0.0], [0.35, 0.0, 0.0]], add_hs=False
        )
        assert check_connectivity(h2_collapsed) is False

        # Stretched bond (> 1.25 * 0.708 = 0.885 A).
        h2_stretched = make_mol_with_coords(
            "[H][H]", [[0.0, 0.0, 0.0], [1.10, 0.0, 0.0]], add_hs=False
        )
        assert check_connectivity(h2_stretched) is False

        # Non-bonded clash (< 1.1 * (0.354 + 0.354) = 0.7788 A) between two separate H atoms.
        two_h_clash = make_mol_with_coords(
            "[H].[H]", [[0.0, 0.0, 0.0], [0.60, 0.0, 0.0]], add_hs=False
        )
        assert check_connectivity(two_h_clash) is False
        two_h_ok = make_mol_with_coords(
            "[H].[H]", [[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]], add_hs=False
        )
        assert check_connectivity(two_h_ok) is True

        # Non-finite coordinate rejected.
        h2_nan = make_mol_with_coords(
            "[H][H]", [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]], add_hs=False
        )
        assert check_connectivity(h2_nan) is False

        # Specific conf_id tested independently of conf 0.
        multi = Chem.Mol(h2_ok)
        bad_conf = Chem.Conformer(2)
        bad_conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
        bad_conf.SetAtomPosition(1, Point3D(1.5, 0.0, 0.0))
        cid_bad = multi.AddConformer(bad_conf, assignId=True)
        assert check_connectivity(multi, conf_id=0) is True
        assert check_connectivity(multi, conf_id=cid_bad) is False

        # Untabulated element (Pd) skips pairs involving Pd and logs once.
        pd_cl2 = make_mol_with_coords(
            "Cl[Pd]Cl",
            [[0.0, 0.0, 0.0], [2.3, 0.0, 0.0], [4.6, 0.0, 0.0]],
            add_hs=False,
        )
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.geometry"):
            assert check_connectivity(pd_cl2) is True
            assert check_connectivity(pd_cl2) is True
        pd_warnings = [r for r in caplog.records if "Pd" in r.message]
        assert len(pd_warnings) == 1

        # NaN coords flagged even on 1-atom [Ar] and untabulated [Fe]CC (and conformerless mol).
        assert check_connectivity(make_mol("O")) is False
        ar_ok = make_mol_with_coords("[Ar]", [[0.0, 0.0, 0.0]], add_hs=False)
        assert check_connectivity(ar_ok) is True
        ar_nan = make_mol_with_coords("[Ar]", [[float("nan"), 0.0, 0.0]], add_hs=False)
        assert check_connectivity(ar_nan) is False
        fe_nan = make_mol_with_coords(
            "[Fe]CC",
            [[float("nan"), 0.0, 0.0], [2.0, 0.0, 0.0], [3.5, 0.0, 0.0]],
            add_hs=False,
        )
        assert check_connectivity(fe_nan) is False

    def test_relieve_clash_mmff_uff_fallback_and_stereo_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. MMFF relieves an artificial non-bonded clash in butane.
        butane = make_3d_mol("CCCC", name="butane")
        conf = butane.GetConformer()
        p0 = conf.GetAtomPosition(0)
        conf.SetAtomPosition(3, Point3D(p0.x + 0.5, p0.y, p0.z))
        assert relieve_clash(butane, 0) is True
        bonded = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in butane.GetBonds()}
        pts = np.asarray(butane.GetConformer().GetPositions(), dtype=np.float64)
        assert min_pairwise_distance(pts, exclude=bonded) >= MIN_ATOM_DISTANCE

        # 2. UFF fallback when MMFFHasAllMoleculeParams returns False.
        butane_uff = make_3d_mol("CCCC", name="butane_uff")
        c_uff = butane_uff.GetConformer()
        p0_u = c_uff.GetAtomPosition(0)
        c_uff.SetAtomPosition(3, Point3D(p0_u.x + 0.5, p0_u.y, p0_u.z))
        uff_called: list[int] = []
        orig_uff = rdForceFieldHelpers.UFFOptimizeMolecule

        def _spy_uff(mol: Chem.Mol, confId: int = -1) -> int:
            uff_called.append(confId)
            return int(orig_uff(mol, confId=confId))

        monkeypatch.setattr(rdForceFieldHelpers, "MMFFHasAllMoleculeParams", lambda _m: False)
        monkeypatch.setattr(rdForceFieldHelpers, "UFFOptimizeMolecule", _spy_uff)
        assert relieve_clash(butane_uff, 0) is True
        assert uff_called == [0]

        # 3. 3D stereo guard rejects a conformer whose chiral center inverts during relaxation.
        chiral = make_3d_mol("C[C@H](F)Cl", name="chiral")
        c_chiral = chiral.GetConformer()
        c_pos = c_chiral.GetAtomPosition(1)
        h_idx = next(
            a.GetIdx()
            for a in chiral.GetAtoms()
            if a.GetAtomicNum() == 1 and any(n.GetIdx() == 1 for n in a.GetNeighbors())
        )
        c_chiral.SetAtomPosition(h_idx, Point3D(c_pos.x + 0.2, c_pos.y, c_pos.z))

        def _invert_on_opt(mol: Chem.Mol, confId: int = -1) -> int:
            cf = mol.GetConformer(confId)
            for idx in range(mol.GetNumAtoms()):
                pt = cf.GetAtomPosition(idx)
                cf.SetAtomPosition(idx, Point3D(-pt.x, pt.y, pt.z))
            return 0

        monkeypatch.setattr(rdForceFieldHelpers, "MMFFHasAllMoleculeParams", lambda _m: True)
        monkeypatch.setattr(rdForceFieldHelpers, "MMFFOptimizeMolecule", _invert_on_opt)
        assert relieve_clash(chiral, 0) is False

    def test_relieve_clash_multi_fragment_complexes_and_salts(self) -> None:
        # Both multi-fragment CC.O and ionic salt [Na+].[Cl-] survive clash relief cleanly.
        for smi, label in (("CC.O", "ethane_water"), ("[Na+].[Cl-]", "nacl")):
            mol = make_mol(smi, name=label, add_hs=True)
            n_embedded = embed_with_retry(
                mol, n_conformers=4, n_threads=1, prune_rms_thresh=0.3, random_seed=42
            )
            assert n_embedded > 0
            # Force fragment overlap at the origin on conformer 0 to test deterministic offset.
            conf0 = mol.GetConformer(0)
            for idx in range(mol.GetNumAtoms()):
                conf0.SetAtomPosition(idx, Point3D(0.0, 0.0, 0.0))
            if smi == "CC.O":
                # Give CC.O valid internal geometry for each fragment centered at the same origin.
                frag_a = make_3d_mol("CC", seed=1)
                frag_b = make_3d_mol("O", seed=2)
                frags = Chem.GetMolFrags(mol)
                pts_a = np.asarray(frag_a.GetConformer().GetPositions(), dtype=np.float64)
                pts_a -= pts_a.mean(axis=0)
                pts_b = np.asarray(frag_b.GetConformer().GetPositions(), dtype=np.float64)
                pts_b -= pts_b.mean(axis=0)
                for atom_idx, xyz in zip(frags[0], pts_a, strict=True):
                    conf0.SetAtomPosition(atom_idx, Point3D(*map(float, xyz)))
                for atom_idx, xyz in zip(frags[1], pts_b, strict=True):
                    conf0.SetAtomPosition(atom_idx, Point3D(*map(float, xyz)))

            surviving = [
                conf.GetId() for conf in mol.GetConformers() if relieve_clash(mol, conf.GetId())
            ]
            assert len(surviving) > 0, f"Expected surviving conformers for {smi}"
            bonded = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}
            for cid in surviving:
                pts = np.asarray(mol.GetConformer(cid).GetPositions(), dtype=np.float64)
                assert min_pairwise_distance(pts, exclude=bonded) >= MIN_ATOM_DISTANCE


# ===========================================================================
# 3. Stereochemistry: 3D P(III)/As(III), inversion detection, enantiomers
# ===========================================================================


class TestStereochemistry:
    def test_pnictogen_3d_tagging_and_planar_phosphole_exclusion(self) -> None:
        # Pyramidal P(III) with 3 distinct substituents: CP(F)Cl.
        phos = make_3d_mol("CP(F)Cl", name="p3")
        Chem.AssignStereochemistryFrom3D(phos)
        p_idx = next(a.GetIdx() for a in phos.GetAtoms() if a.GetAtomicNum() == 15)
        # RDKit clears chiral tag on trivalent P; assign_pnictogen_tags restores it from 3D.
        assert phos.GetAtomWithIdx(p_idx).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
        assign_pnictogen_tags(phos)
        tag_a = phos.GetAtomWithIdx(p_idx).GetChiralTag()
        assert tag_a in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)

        # Mirror image gets the opposite pyramidal chiral tag.
        phos_mirror = Chem.Mol(phos)
        cf = phos_mirror.GetConformer()
        for idx in range(phos_mirror.GetNumAtoms()):
            pt = cf.GetAtomPosition(idx)
            cf.SetAtomPosition(idx, Point3D(-pt.x, pt.y, pt.z))
        Chem.AssignStereochemistryFrom3D(phos_mirror)
        assign_pnictogen_tags(phos_mirror)
        tag_b = phos_mirror.GetAtomWithIdx(p_idx).GetChiralTag()
        assert tag_b in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        assert tag_a != tag_b
        assert species_key(phos) != species_key(phos_mirror)

        # Pyramidal As(III): C[As](F)Cl.
        ars = make_3d_mol("C[As](F)Cl", name="as3")
        as_idx = next(a.GetIdx() for a in ars.GetAtoms() if a.GetAtomicNum() == 33)
        Chem.AssignStereochemistryFrom3D(ars)
        assign_pnictogen_tags(ars)
        assert ars.GetAtomWithIdx(as_idx).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED

        # Aromatic planar phosphole is excluded (SP2 / aromatic).
        phosphole = make_3d_mol("C[p]1cccc1", name="phosphole")
        ph_idx = next(a.GetIdx() for a in phosphole.GetAtoms() if a.GetAtomicNum() == 15)
        Chem.AssignStereochemistryFrom3D(phosphole)
        assign_pnictogen_tags(phosphole)
        assert phosphole.GetAtomWithIdx(ph_idx).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED

        # Symmetric PMe3 (3 equivalent methyl groups) is excluded.
        pme3 = make_3d_mol("CP(C)C", name="pme3")
        pme_idx = next(a.GetIdx() for a in pme3.GetAtoms() if a.GetAtomicNum() == 15)
        Chem.AssignStereochemistryFrom3D(pme3)
        assign_pnictogen_tags(pme3)
        assert pme3.GetAtomWithIdx(pme_idx).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED

        # Conformerless, 2D, planar, and NaN 3D P(III) molecules are skipped cleanly.
        phos_noconf = make_mol("CP(F)Cl", name="p3_noconf")
        p_nc = next(a.GetIdx() for a in phos_noconf.GetAtoms() if a.GetAtomicNum() == 15)
        assign_pnictogen_tags(phos_noconf)
        assert phos_noconf.GetAtomWithIdx(p_nc).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED

        phos_2d = make_3d_mol("CP(F)Cl", name="p3_2d")
        phos_2d.GetConformer().Set3D(False)
        Chem.AssignStereochemistryFrom3D(phos_2d)
        p_2d = next(a.GetIdx() for a in phos_2d.GetAtoms() if a.GetAtomicNum() == 15)
        phos_2d.GetAtomWithIdx(p_2d).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        assign_pnictogen_tags(phos_2d)
        assert phos_2d.GetAtomWithIdx(p_2d).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED

        phos_planar = make_3d_mol("CP(F)Cl", name="p3_planar")
        p_pl = next(a.GetIdx() for a in phos_planar.GetAtoms() if a.GetAtomicNum() == 15)
        conf_pl = phos_planar.GetConformer()
        for idx in range(phos_planar.GetNumAtoms()):
            pt = conf_pl.GetAtomPosition(idx)
            conf_pl.SetAtomPosition(idx, Point3D(pt.x, pt.y, 0.0))
        phos_planar.GetAtomWithIdx(p_pl).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        assign_pnictogen_tags(phos_planar)
        assert phos_planar.GetAtomWithIdx(p_pl).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED

        phos_nan = make_3d_mol("CP(F)Cl", name="p3_nan")
        p_nan = next(a.GetIdx() for a in phos_nan.GetAtoms() if a.GetAtomicNum() == 15)
        phos_nan.GetConformer().SetAtomPosition(p_nan, Point3D(float("nan"), 0.0, 0.0))
        phos_nan.GetAtomWithIdx(p_nan).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        assign_pnictogen_tags(phos_nan)
        assert phos_nan.GetAtomWithIdx(p_nan).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED

    def test_apply_optimized_coords_detects_inversion(self) -> None:
        mol = make_3d_mol("C[C@H](F)Cl", name="chiral")
        orig_coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)

        # Slight perturbation preserves stereochemistry.
        preserved = apply_optimized_coords(mol, (orig_coords + 0.001).tolist())
        assert preserved is True
        assert mol.GetProp(PropertyKey.STEREO_CHANGED) == "False"
        assert stereo_preserved(mol) is True

        # Reflection inverts chiral center -> flagged stereo_changed=True.
        mirrored = orig_coords.copy()
        mirrored[:, 0] *= -1.0
        preserved_mirror = apply_optimized_coords(mol, mirrored.tolist())
        assert preserved_mirror is False
        assert mol.GetProp(PropertyKey.STEREO_CHANGED) == "True"
        assert stereo_preserved(mol) is False
        assert stereo_descriptors_from_3d(mol)[0] != ()

    def test_deduplicate_enantiomers_chiral_meso_and_enumeration(self) -> None:
        # Tartaric acid: (R,R) and (S,S) are enantiomers; meso (R,S) is a distinct diastereomer.
        rr = make_mol("O=C(O)[C@H](O)[C@H](O)C(=O)O", name="RR")
        ss = make_mol("O=C(O)[C@@H](O)[C@@H](O)C(=O)O", name="SS")
        meso = make_mol("O=C(O)[C@H](O)[C@@H](O)C(=O)O", name="meso")
        assert enantiomer_key(rr) == enantiomer_key(ss)
        assert enantiomer_key(rr) != enantiomer_key(meso)

        kept = deduplicate_enantiomers([rr, ss, meso])
        assert [m.GetProp("_Name") for m in kept] == ["RR", "meso"]

        # E/Z geometric isomers remain distinct.
        trans_butene = make_mol("C/C=C/C", name="E")
        cis_butene = make_mol(r"C/C=C\C", name="Z")
        assert len(deduplicate_enantiomers([trans_butene, cis_butene])) == 2

        # Enumerate unspecified tartaric acid: 3 stereoisomers total -> 2 after enantiomer dedup.
        unspec_tartaric = make_mol("O=C(O)C(O)C(O)C(=O)O", name="tartaric")
        all_isos = enumerate_stereoisomers(unspec_tartaric, remove_enantiomers=False)
        dedup_isos = enumerate_stereoisomers(unspec_tartaric, remove_enantiomers=True)
        assert len(all_isos) == 3
        assert len(dedup_isos) == 2
        assert formula_key(unspec_tartaric) == "C4H6O6"


# ===========================================================================
# 4. Multiplicity & electron-count parity
# ===========================================================================


class TestMultiplicity:
    def test_explicit_bounds_parity_and_clearing(self, caplog: pytest.LogCaptureFixture) -> None:
        # Methane has 10 electrons -> valid multiplicities are odd in 1..11.
        ch4 = make_mol("C", name="ch4", add_hs=True)
        assert electron_count(ch4) == 10

        for bad_val in ("0", "-3", "13", "2", "not_int"):
            ch4.SetProp(PropertyKey.MULTIPLICITY, bad_val)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
                mult = resolve_multiplicity(ch4)
            assert mult == 1
            assert not ch4.HasProp(PropertyKey.MULTIPLICITY)
            assert len(caplog.records) >= 1

        # Valid explicit multiplicity=3 on O=O is honored without clearing.
        o2 = make_mol("O=O", name="o2", props={PropertyKey.MULTIPLICITY: "3"})
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
            assert resolve_multiplicity(o2) == 3
        assert o2.GetProp(PropertyKey.MULTIPLICITY) == "3"
        assert caplog.records == []

    def test_clo2_unconditional_parity_warning_and_closed_shell_triplets(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # ClO2 drawn as [O-][Cl+]=O has 33 electrons and 0 radical electrons -> derived mult=1
        # violates parity; warning MUST fire even when warn_open_shell=False.
        clo2 = make_mol("[O-][Cl+]=O", name="ClO2")
        assert electron_count(clo2) == 33
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
            mult = resolve_multiplicity(clo2, warn_open_shell=False)
        assert mult == 1
        assert any("parity inconsistent" in r.message for r in caplog.records)

        # Known closed-shell-drawn triplet diatomics: O=O, S=S, O=S.
        for smi in ("O=O", "S=S", "O=S"):
            mol = make_mol(smi, name=smi)
            assert drawn_closed_shell_but_open_shell(mol) is True
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
                assert resolve_multiplicity(mol, warn_open_shell=True) == 1
            assert any("open-shell ground-state" in r.message for r in caplog.records)

            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
                assert resolve_multiplicity(mol, warn_open_shell=False) == 1
            assert caplog.records == []

        # Odd-electron molecule without explicit M RAD flag (ClO2: [O-][Cl+]=O) is open-shell.
        clo2 = Chem.MolFromSmiles("[O-][Cl+]=O")
        assert clo2 is not None
        assert all(atom.GetNumRadicalElectrons() == 0 for atom in clo2.GetAtoms())
        assert electron_count(clo2) % 2 == 1
        assert is_open_shell(clo2) is True


# ===========================================================================
# 5. Embedding: conformer budget, retry/chunking, random_seed, events, parity
# ===========================================================================


class TestEmbedding:
    def test_conformer_budget_h_and_isotope_invariance(self) -> None:
        butane_smi = make_mol("CCCC", add_hs=False)
        butane_h = make_mol("CCCC", add_hs=True)
        butane_d = make_mol("[2H]CCCC", add_hs=True)
        b1 = calculate_conformer_count(butane_smi)
        b2 = calculate_conformer_count(butane_h)
        b3 = calculate_conformer_count(butane_d)
        assert b1 == b2 == b3
        assert b1 >= 16

        # Single heavy atom -> 1; huge flexible chain capped at MAX_CONFORMERS_CAP.
        assert calculate_conformer_count(make_mol("O", add_hs=True)) == 1
        assert calculate_conformer_count(make_mol("C" * 30, add_hs=False)) == MAX_CONFORMERS_CAP

    def test_embed_with_retry_timeout_sentinel_and_chunking(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Case A: First attempt returns RDKit's [-1] timeout sentinel (0 conformers added);
        # retry with useRandomCoords=True succeeds.
        calls: list[dict[str, Any]] = []

        def _fake_embed(
            mol: Chem.Mol, *, numConfs: int, params: rdDistGeom.EmbedParameters
        ) -> list[int]:
            calls.append(
                {
                    "numConfs": numConfs,
                    "useRandomCoords": bool(getattr(params, "useRandomCoords", False)),
                    "randomSeed": int(getattr(params, "randomSeed", -1)),
                    "clearConfs": bool(getattr(params, "clearConfs", True)),
                }
            )
            if not getattr(params, "useRandomCoords", False):
                return [-1]
            conf = Chem.Conformer(mol.GetNumAtoms())
            for idx in range(mol.GetNumAtoms()):
                conf.SetAtomPosition(idx, Point3D(float(idx), 0.0, 0.0))
            cid = mol.AddConformer(conf, assignId=True)
            return [cid]

        monkeypatch.setattr(rdDistGeom, "EmbedMultipleConfs", _fake_embed)
        mol = make_mol("O", add_hs=True)
        count = embed_with_retry(mol, n_conformers=5, n_threads=1, prune_rms_thresh=0.3)
        assert count == 1
        assert len(calls) == 2
        assert calls[0]["useRandomCoords"] is False
        assert calls[1]["useRandomCoords"] is True

        # Case B: Deterministic chunked embedding across > EMBED_BATCH_SIZE conformers.
        chunk_calls: list[dict[str, Any]] = []

        def _fake_chunked(
            mol: Chem.Mol, *, numConfs: int, params: rdDistGeom.EmbedParameters
        ) -> list[int]:
            chunk_calls.append(
                {
                    "numConfs": numConfs,
                    "randomSeed": int(getattr(params, "randomSeed", -1)),
                    "clearConfs": bool(getattr(params, "clearConfs", True)),
                }
            )
            if len(chunk_calls) == 2:
                # Simulate batch 1 timing out -> keep batch 0 conformers and stop cleanly.
                return [-1]
            conf = Chem.Conformer(mol.GetNumAtoms())
            cid = mol.AddConformer(conf, assignId=True)
            return [cid]

        monkeypatch.setattr(rdDistGeom, "EmbedMultipleConfs", _fake_chunked)
        mol2 = make_mol("CC", add_hs=True)
        n_got = embed_with_retry(
            mol2,
            n_conformers=EMBED_BATCH_SIZE + 25,
            n_threads=1,
            prune_rms_thresh=0.3,
        )
        assert n_got == 1
        assert len(chunk_calls) == 2
        assert chunk_calls[0]["numConfs"] == EMBED_BATCH_SIZE
        assert chunk_calls[0]["randomSeed"] == CONFORMER_RANDOM_SEED
        assert chunk_calls[0]["clearConfs"] is True
        assert chunk_calls[1]["numConfs"] == 25
        assert chunk_calls[1]["randomSeed"] == CONFORMER_RANDOM_SEED + 1
        assert chunk_calls[1]["clearConfs"] is False

    def test_serial_vs_spawn_parallel_parity_random_seed_and_item_progress_events(self) -> None:
        items = [
            (make_mol("CCO", name="eth"), "eth_0"),
            (make_mol("CCC", name="prop"), "prop_0"),
            (make_mol("CC(=O)O", name="acooh"), "acooh_0"),
            (make_mol("C1CCC1", name="cbu"), "cbu_0"),
        ]
        serial_events: list[RunEvent] = []
        serial = [
            (name, np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64))
            for mol_h, cid, name in embed_molecules(
                items,
                max_confs=3,
                rmsd_tol=0.3,
                threads=1,
                parallel=False,
                random_seed=42,
                on_event=serial_events.append,
            )
        ]
        parallel_events: list[RunEvent] = []
        parallel = [
            (name, np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64))
            for mol_h, cid, name in embed_molecules(
                items,
                max_confs=3,
                rmsd_tol=0.3,
                threads=1,
                parallel=True,
                parallel_threshold=2,
                parallel_workers=2,
                random_seed=42,
                on_event=parallel_events.append,
            )
        ]
        assert len(serial) == len(parallel) and len(serial) >= 4
        for (name_s, xyz_s), (name_p, xyz_p) in zip(serial, parallel, strict=True):
            assert name_s == name_p
            np.testing.assert_array_equal(xyz_s, xyz_p)
        # Ensure module uses explicit spawn context without mutating global start method.
        assert embedding_mod.EMBEDDING_MP_CONTEXT.get_start_method() == "spawn"

        # ItemProgressEvent delivery for both serial and parallel paths.
        for events in (serial_events, parallel_events):
            item_evs = [ev for ev in events if isinstance(ev, ItemProgressEvent)]
            assert len(item_evs) == 4
            assert all(ev.stage is StageId.ISOMERS for ev in item_evs)
            assert [ev.completed for ev in item_evs] == [1, 2, 3, 4]
            assert item_evs[-1].succeeded == 4 and item_evs[-1].total == 4

        # Changing random_seed changes generated 3D coordinates deterministically.
        alt_seed_a = [
            np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64)
            for mol_h, cid, _ in embed_molecules(
                [(make_mol("CCCCCC", name="hex"), "hex_0")],
                max_confs=2,
                rmsd_tol=0.3,
                threads=1,
                parallel=False,
                random_seed=1234,
            )
        ]
        alt_seed_b = [
            np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64)
            for mol_h, cid, _ in embed_molecules(
                [(make_mol("CCCCCC", name="hex"), "hex_0")],
                max_confs=2,
                rmsd_tol=0.3,
                threads=1,
                parallel=False,
                random_seed=1234,
            )
        ]
        alt_seed_c = [
            np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64)
            for mol_h, cid, _ in embed_molecules(
                [(make_mol("CCCCCC", name="hex"), "hex_0")],
                max_confs=2,
                rmsd_tol=0.3,
                threads=1,
                parallel=False,
                random_seed=9999,
            )
        ]
        np.testing.assert_array_equal(alt_seed_a[0], alt_seed_b[0])
        assert not np.allclose(alt_seed_a[0], alt_seed_c[0])

        # Dummy-atom skip increments skipped counter in ItemProgressEvent.
        skip_events: list[RunEvent] = []
        list(
            embed_molecules(
                [(make_mol("*C", name="dum"), "dum_0"), (make_mol("O", name="wat"), "wat_0")],
                max_confs=1,
                threads=1,
                parallel=False,
                on_event=skip_events.append,
            )
        )
        skip_items = [ev for ev in skip_events if isinstance(ev, ItemProgressEvent)]
        assert len(skip_items) == 2
        assert skip_items[0].skipped == 1 and skip_items[0].succeeded == 0
        assert skip_items[1].skipped == 1 and skip_items[1].succeeded == 1


# ===========================================================================
# 6. Tautomer stereochemistry policy
# ===========================================================================


class TestTautomerStereo:
    def test_cyclic_tetrahydroxycyclohexanone_transition_graph_clearing(self) -> None:
        ref = make_mol("O=C1[C@@H](O)[C@H](O)[C@@H](O)[C@H](O)C1", name="thc")
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetRemoveSp3Stereo(False)
        enumerator.SetRemoveBondStereo(False)
        res = enumerator.Enumerate(ref)
        core = {int(idx) for idx in res.modifiedAtoms}

        cleaned = apply_tautomer_stereo_policy(ref, list(res), core, name="thc")
        smiles_set = {Chem.MolToSmiles(m) for m in cleaned}

        # Direct 1-H enol on C2 preserves all three untouched ring stereocenters.
        assert "OC1=C(O)[C@H](O)[C@@H](O)[C@H](O)C1" in smiles_set
        # Far-migrated keto tautomer that must pass through intervening centers clears them.
        assert "O=C1C(O)CC(O)C(O)C1O" in smiles_set

    def test_conjugated_diene_preservation_during_adjacent_bond_clear(self) -> None:
        diene = make_mol("C/C=C/C=C/C", name="diene")
        stereo_bonds = [
            b.GetIdx() for b in diene.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE
        ]
        assert len(stereo_bonds) == 2

        cleared = _clear_stereo(diene, set(), {stereo_bonds[0]})
        remaining = [
            b.GetIdx() for b in cleared.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE
        ]
        assert remaining == [stereo_bonds[1]]
        assert Chem.MolToSmiles(cleared) == "CC=C/C=C/C"

    def test_symmetry_aware_cip_merge_and_keep_unspecified_masking(self) -> None:
        # 1. Coupled mirror pair of one constitution keeps one representative without wiping stereo.
        rr = make_mol("O=C(O)[C@H](O)[C@H](O)C(=O)O")
        ss = make_mol("O=C(O)[C@@H](O)[C@@H](O)C(=O)O")
        merged_mirror = _merge_same_constitution([rr, ss], "tartaric")
        assert len(merged_mirror) == 1
        assert "@" in Chem.MolToSmiles(merged_mirror[0])

        # 2. Disagreeing single stereocenter on same constitution clears that stereocenter.
        r_one = make_mol("C[C@H](F)Cl")
        s_one = make_mol("C[C@@H](F)Cl")
        merged_disagree = _merge_same_constitution([r_one, s_one], "chiral")
        assert len(merged_disagree) == 1
        assert "@" not in Chem.MolToSmiles(merged_disagree[0])

        # 3. Subset/superset keeps the more-specified record.
        unspec = make_mol("CC(F)Cl")
        merged_sub = _merge_same_constitution([unspec, r_one], "sub")
        assert len(merged_sub) == 1
        assert "@" in Chem.MolToSmiles(merged_sub[0])

        # 4. keep_unspecified expansion masking: user-unspecified CC(F) stays unspecified while
        # newly opened alpha-keto/enol stereo elements ARE expanded.
        ref = make_mol("CC(F)CC(=O)[C@H](C)O", name="masked")
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetRemoveSp3Stereo(False)
        enumerator.SetRemoveBondStereo(False)
        res = enumerator.Enumerate(ref)
        core = {int(idx) for idx in res.modifiedAtoms}

        expanded = apply_tautomer_stereo_policy(
            ref, list(res), core, name="masked", expand_cleared_stereo=True
        )
        assert len(expanded) > len(
            apply_tautomer_stereo_policy(
                ref, list(res), core, name="masked", expand_cleared_stereo=False
            )
        )
        # In every expanded tautomer, the F-bearing carbon (atom 1 in ref) must stay unspecified.
        for taut in expanded:
            f_carbon = next(
                a
                for a in taut.GetAtoms()
                if a.GetAtomicNum() == 6 and any(n.GetAtomicNum() == 9 for n in a.GetNeighbors())
            )
            assert f_carbon.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED


# ===========================================================================
# 7. Input validation (Path files, bare str SMILES + file-path hint, in-memory)
# ===========================================================================


class TestInputValidation:
    def test_validate_smiles_errors_and_valid(self, tmp_path: Path) -> None:
        good = write_smi(tmp_path / "good.smi", ["# comment\n", "\n", ("CCO", "m1"), ("O", "m2")])
        res_ok = validate_input(good)
        assert res_ok.valid is True
        assert bool(res_ok) is True
        assert res_ok.source == good
        assert res_ok.n_records == 2
        assert res_ok.issues == ()

        bad = write_smi(
            tmp_path / "bad.smi",
            [
                "CCO",  # missing ID
                "not_smiles m1",  # invalid SMILES
                "O m1",  # duplicate ID
            ],
        )
        res_bad = validate_smiles_file(bad)
        assert res_bad.valid is False
        assert res_bad.n_records == 3
        reasons = [issue.reason for issue in res_bad.issues]
        assert any("Missing molecule ID" in m for m in reasons)
        assert any("Invalid SMILES" in m for m in reasons)
        assert any("Duplicate molecule ID" in m for m in reasons)

        # Empty / comment-only 0-molecule rejection.
        comments_only = write_smi(tmp_path / "empty.smi", ["# just a comment\n", "   \n"])
        res_empty = validate_smiles_file(comments_only)
        assert res_empty.valid is False
        assert res_empty.n_records == 0
        assert res_empty.issues[0].reason == "File contains no molecules"

    def test_validate_sdf_errors_and_edge_cases(self, tmp_path: Path) -> None:
        good_sdf = write_sdf(
            tmp_path / "good.sdf", [make_3d_mol("O", name="a"), make_3d_mol("C", name="b")]
        )
        assert validate_input(good_sdf).valid is True

        # Blank _Name, duplicate _Name, and corrupt record.
        m_a = make_3d_mol("O", name="a")
        m_dup = make_3d_mol("C", name="a")
        m_blank = make_3d_mol("CC", name="")
        bad_sdf = tmp_path / "bad.sdf"
        bad_sdf.write_text(
            Chem.MolToMolBlock(m_a)
            + "$$$$\n"
            + Chem.MolToMolBlock(m_dup)
            + "$$$$\n"
            + Chem.MolToMolBlock(m_blank)
            + "$$$$\n"
            + "CORRUPT\n  BAD\n\n999999 999999  0  0  0  0\nM  END\n$$$$\n",
            encoding="utf-8",
        )
        res_bad = validate_sdf_file(bad_sdf)
        assert res_bad.valid is False
        assert res_bad.n_records == 4
        reasons = [i.reason for i in res_bad.issues]
        assert any("Duplicate molecule name" in m for m in reasons)
        assert any("Missing or blank" in m for m in reasons)
        assert any("Failed to parse" in m for m in reasons)

        # Zero-byte SDF rejected.
        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_text("", encoding="utf-8")
        res_empty = validate_sdf_file(empty_sdf)
        assert res_empty.valid is False
        assert res_empty.n_records == 0

        # Missing file, directory, and unsupported extension.
        with pytest.raises(InputValidationError):
            validate_input(tmp_path / "does_not_exist.smi")
        with pytest.raises(InputValidationError):
            validate_input(tmp_path)
        bad_ext = tmp_path / "mols.xyz"
        bad_ext.write_text("x", encoding="utf-8")
        with pytest.raises(FileFormatError):
            validate_input(bad_ext)

    def test_validate_input_in_memory_bare_smiles_and_file_path_hint(self) -> None:
        # Bare str is treated as SMILES, NOT a file path.
        ok_smi = validate_input("CCO")
        assert ok_smi.valid is True and ok_smi.n_records == 1

        # Bare str resembling a .smi/.sdf file path gives an actionable Path(...) hint.
        path_like = validate_input("ligands.smi")
        assert path_like.valid is False
        assert "Path(" in path_like.issues[0].reason
        assert "looks like a file path" in path_like.issues[0].reason

        sdf_like = validate_input("conformers.sdf")
        assert sdf_like.valid is False
        assert "Path(" in sdf_like.issues[0].reason

        assert validate_input("   ").valid is False

        # In-memory Chem.Mol and capability checks (3D, elements, charge, open-shell).
        mol_3d = make_3d_mol("CCO", name="eth")
        mol_2d = make_mol("CCO", name="eth2d")
        mol_br = make_3d_mol("CBr", name="bromo")
        mol_cat = make_3d_mol("[NH4+]", name="amm")
        mol_rad = make_3d_mol("[CH3]", name="rad")

        assert validate_input(mol_3d, require_3d=True).valid is True
        res_2d = validate_input(mol_2d, require_3d=True)
        assert res_2d.valid is False
        assert any("Missing 3D" in i.reason for i in res_2d.issues)

        res_seq = validate_input(
            [mol_3d, mol_br, mol_cat, mol_rad, None],
            supported_elements=frozenset({1, 6, 7, 8}),
            supports_charge=False,
            supports_open_shell=False,
        )
        assert res_seq.valid is False
        assert res_seq.n_records == 5
        joined = " | ".join(i.reason for i in res_seq.issues)
        assert "Br" in joined
        assert "formal charge" in joined
        assert "Open-shell" in joined
        assert "None molecule" in joined

        # Sequence[str] and Mapping[str, str].
        assert validate_input(["CCO", "O"]).valid is True
        assert validate_input({"eth": "CCO", "wat": "O"}).valid is True
        bad_map = validate_input({" ": "CCO", "dup": "O", "dup ": "C", "bad": "not_smiles"})
        assert bad_map.valid is False
        assert any("Duplicate" in i.reason for i in bad_map.issues)
        assert any("Invalid SMILES" in i.reason for i in bad_map.issues)

        # allow_duplicate_names=False enforced on Sequence[Chem.Mol].
        dup_a = make_3d_mol("O", name="dup_mol")
        dup_b = make_3d_mol("C", name="dup_mol")
        res_dup_mols = validate_input([dup_a, dup_b], allow_duplicate_names=False)
        assert res_dup_mols.valid is False
        assert any("Duplicate molecule name" in i.reason for i in res_dup_mols.issues)
        assert validate_input([dup_a, dup_b], allow_duplicate_names=True).valid is True

        # Mixed [Mol, str] and [str, Mol] sequences flagged cleanly.
        mixed_mol_str: Any = [mol_3d, "CCO"]
        res_mixed_1 = validate_input(mixed_mol_str)
        assert res_mixed_1.valid is False
        assert any("Mixed input types" in i.reason for i in res_mixed_1.issues)

        mixed_str_mol: Any = ["CCO", mol_3d]
        res_mixed_2 = validate_input(mixed_str_mol)
        assert res_mixed_2.valid is False
        assert any("Mixed input types" in i.reason for i in res_mixed_2.issues)

        # Non-finite 3D coordinates rejected under require_3d=True.
        nan_3d = make_mol_with_coords(
            "O",
            [[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0], [0.0, 0.96, 0.0]],
            add_hs=True,
        )
        res_nan = validate_input(nan_3d, require_3d=True)
        assert res_nan.valid is False
        assert any("non-finite" in i.reason for i in res_nan.issues)


# ===========================================================================
# 8. L2 chemical analysis engine (domain/analysis.py)
# ===========================================================================


class TestSdfAnalysis:
    def test_boltzmann_weights_stability_and_effective_conformer_count(self) -> None:
        # 1. Sum-to-1 and exact analytical ratio at 298.15 K.
        temp = 298.15
        delta_kcal = R_KCAL_PER_MOL_K * temp * math.log(2.0)  # exp(-dE/RT) = 0.5
        e0 = -100.0
        e1 = e0 + delta_kcal / HARTREE_TO_KCAL_PER_MOL
        weights = boltzmann_weights_from_energies([e0, e1], temperature_k=temp)
        assert math.isclose(sum(weights), 1.0, rel_tol=1e-12)
        assert weights[0] == pytest.approx(2.0 / 3.0, rel=1e-11)
        assert weights[1] == pytest.approx(1.0 / 3.0, rel=1e-11)

        # 2. Overflow / cancellation stability on massive negative baselines and huge gaps.
        huge_base = -1_000_000.0
        w_stable = boltzmann_weights_from_energies(
            [huge_base, huge_base + 1e-6, huge_base + 500.0], temperature_k=temp
        )
        assert all(math.isfinite(w) and w >= 0.0 for w in w_stable)
        assert math.isclose(sum(w_stable), 1.0, rel_tol=1e-12)
        assert w_stable[2] == 0.0

        assert boltzmann_weights_from_energies([]) == ()
        with pytest.raises(ValueError):
            boltzmann_weights_from_energies([float("nan")])
        with pytest.raises(ValueError):
            boltzmann_weights_from_energies([-1.0], temperature_k=0.0)

        # 3. Effective conformer count N_eff = exp(-sum p ln p).
        assert effective_conformer_count([]) == 0.0
        assert effective_conformer_count([1.0, 0.0, 0.0]) == pytest.approx(1.0, rel=1e-12)
        assert effective_conformer_count([0.25, 0.25, 0.25, 0.25]) == pytest.approx(4.0, rel=1e-12)
        n_eff_two = effective_conformer_count(weights)
        assert 1.0 < n_eff_two < 2.0

    def test_load_sdf_dataset_gibbs_auto_basis_temp_warning_rmsd_filter_and_export(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Build a two-molecule dataset with Gibbs free energies at 298.15 K.
        but_a = make_3d_mol(
            "CCCC",
            name="butane",
            seed=1,
            props={
                PropertyKey.ID: "butane_0_0",
                PropertyKey.E_HARTREE: "-158.010",
                PropertyKey.G_HARTREE: "-157.900",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
            },
        )
        but_b = make_3d_mol(
            "CCCC",
            name="butane",
            seed=99,
            props={
                PropertyKey.ID: "butane_0_1",
                PropertyKey.E_HARTREE: "-158.008",
                PropertyKey.G_HARTREE: "-157.899",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
            },
        )
        but_ts = make_3d_mol(
            "CCCC",
            name="butane",
            seed=7,
            props={
                PropertyKey.ID: "butane_0_2",
                PropertyKey.E_HARTREE: "-158.005",
                PropertyKey.G_HARTREE: "-157.895",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
                PropertyKey.IS_TRANSITION_STATE: "True",
                PropertyKey.THERMO_FAILED: "transition_state",
            },
        )
        wat = make_3d_mol(
            "O",
            name="water",
            seed=42,
            props={
                PropertyKey.ID: "water_0_0",
                PropertyKey.E_HARTREE: "-76.000",
                PropertyKey.G_HARTREE: "-75.980",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
            },
        )

        sdf_path = write_sdf(tmp_path / "dataset.sdf", [but_b, but_a, but_ts, wat])

        # Auto-basis selects GIBBS when all valid records have uniform g_hartree.
        ds = load_sdf_dataset(sdf_path, basis="auto", compute_rmsd=True)
        assert ds.basis is EnergyBasis.GIBBS
        assert ds.temperature_k == pytest.approx(298.15)
        assert ds.n_molecules == 2
        assert ds.n_conformers == 4

        but_group = ds.group_by_id("butane")
        assert but_group is not None
        assert but_group.basis is EnergyBasis.GIBBS
        assert but_group.records[0].name == "butane_0_0"
        assert but_group.records[0].rmsd_to_best == 0.0
        assert but_group.records[1].rmsd_to_best is not None
        assert but_group.records[1].rmsd_to_best >= 0.0
        assert but_group.n_eff is not None and 1.0 <= but_group.n_eff <= 2.0

        # Explicit compute_group_rmsds agrees and handles conformerless mol cleanly.
        rmsds = compute_group_rmsds(but_group)
        assert rmsds[0] == 0.0
        assert rmsds[1] == pytest.approx(but_group.records[1].rmsd_to_best)

        # Requesting a mismatched temperature_k against a Gibbs dataset emits a warning!
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.analysis"):
            ds_mismatch = load_sdf_dataset(sdf_path, basis="gibbs", temperature_k=350.0)
        assert ds_mismatch.temperature_k == pytest.approx(350.0)
        assert any("differs from Gibbs dataset temperature" in w for w in ds_mismatch.warnings)
        assert any("differs from Gibbs dataset temperature" in r.message for r in caplog.records)

        # filter_dataset: pattern, exclude_ts, top_k, and boltzmann_cutoff.
        filtered = filter_dataset(ds, mol_pattern="but*", exclude_ts=True, top_k=1)
        assert filtered.n_molecules == 1
        assert filtered.n_conformers == 1
        f_group = filtered.group_by_id("butane")
        assert f_group is not None
        assert f_group.records[0].name == "butane_0_0"
        assert f_group.records[0].boltzmann_weight == pytest.approx(1.0)
        assert f_group.n_eff == pytest.approx(1.0)

        only_failed = filter_dataset(ds, failed_only=True)
        assert only_failed.n_conformers == 1
        assert only_failed.all_records()[0].name == "butane_0_2"

        # export_dataset_sdf & export_dataset_csv with overwrite & source==target guards.
        with pytest.raises(InputValidationError):
            export_dataset_sdf(ds, sdf_path, overwrite=True)

        out_sdf = export_dataset_sdf(filtered, tmp_path / "filtered.sdf")
        assert len(read_sdf(out_sdf)) == 1
        with pytest.raises(OutputExistsError):
            export_dataset_sdf(filtered, out_sdf, overwrite=False)

        out_csv = export_dataset_csv(ds, tmp_path / "summary.csv")
        with out_csv.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 4
        assert PropertyKey.G_HARTREE.value in rows[0]
        assert "boltzmann_weight" in rows[0]
        assert "rmsd_to_best" in rows[0]
        with pytest.raises(OutputExistsError):
            export_dataset_csv(ds, out_csv, overwrite=False)

    def test_analysis_mixed_temp_partial_missing_stale_erel_warnings_and_empty_sdf(
        self, tmp_path: Path
    ) -> None:
        # 1. Zero-byte SDF loads cleanly as an empty dataset.
        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_bytes(b"")
        empty_ds = load_sdf_dataset(empty_sdf)
        assert empty_ds.n_molecules == 0
        assert empty_ds.n_conformers == 0
        assert empty_ds.groups == ()

        # 2. Mixed-T Gibbs withholds g_rel_kcal_mol under BOTH basis="auto" and basis="electronic".
        m_t1 = make_3d_mol(
            "O",
            name="mixed_mol",
            props={
                PropertyKey.ID: "mixed_mol_0_0",
                PropertyKey.E_HARTREE: "-76.010",
                PropertyKey.G_HARTREE: "-75.990",
                PropertyKey.G_REL_KCAL_MOL: "0.0",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
            },
        )
        m_t2 = make_3d_mol(
            "O",
            name="mixed_mol",
            props={
                PropertyKey.ID: "mixed_mol_0_1",
                PropertyKey.E_HARTREE: "-76.005",
                PropertyKey.G_HARTREE: "-75.985",
                PropertyKey.G_REL_KCAL_MOL: "3.14",
                PropertyKey.TEMPERATURE_K: "350.0",
                PropertyKey.CONVERGED: "True",
            },
        )
        m_clean = make_3d_mol(
            "C",
            name="clean_mol",
            props={
                PropertyKey.ID: "clean_mol_0_0",
                PropertyKey.E_HARTREE: "-40.000",
                PropertyKey.G_HARTREE: "-39.960",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
            },
        )
        mixed_sdf = write_sdf(tmp_path / "mixed_t.sdf", [m_t1, m_t2, m_clean])

        ds_auto = load_sdf_dataset(mixed_sdf, basis="auto")
        grp_mixed_auto = ds_auto.group_by_id("mixed_mol")
        assert grp_mixed_auto is not None
        assert grp_mixed_auto.basis is EnergyBasis.ELECTRONIC
        assert all(rec.g_rel_kcal_mol is None for rec in grp_mixed_auto.records)
        assert ds_auto.warnings  # Mixed temp & mixed basis warnings recorded.

        ds_elec = load_sdf_dataset(mixed_sdf, basis="electronic")
        grp_mixed_elec = ds_elec.group_by_id("mixed_mol")
        assert grp_mixed_elec is not None
        assert all(rec.g_rel_kcal_mol is None for rec in grp_mixed_elec.records)

        # filter_dataset recomputes dataset warnings when problematic group is filtered out.
        filtered_clean = filter_dataset(ds_auto, mol_pattern="clean_mol")
        assert filtered_clean.n_molecules == 1
        assert filtered_clean.basis is EnergyBasis.GIBBS
        assert filtered_clean.warnings == ()

        # 3. Partial-missing temperature_k and temperature_k="nan" rejected as non-uniform.
        m_has_t = make_3d_mol(
            "O",
            name="part",
            props={
                PropertyKey.E_HARTREE: "-76.01",
                PropertyKey.G_HARTREE: "-75.99",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.CONVERGED: "True",
            },
        )
        m_no_t = make_3d_mol(
            "O",
            name="part",
            props={
                PropertyKey.E_HARTREE: "-76.00",
                PropertyKey.G_HARTREE: "-75.98",
                PropertyKey.CONVERGED: "True",
            },
        )
        part_summary = inspect_gibbs_temperatures([m_has_t, m_no_t])
        assert part_summary.has_mixed_missing is True
        assert part_summary.is_uniform_valid is False
        part_sdf = write_sdf(tmp_path / "partial_t.sdf", [m_has_t, m_no_t])
        ds_part = load_sdf_dataset(part_sdf, basis="gibbs")
        grp_part = ds_part.group_by_id("part")
        assert grp_part is not None
        assert all(rec.g_rel_kcal_mol is None for rec in grp_part.records)
        assert all(rec.boltzmann_weight is None for rec in grp_part.records)

        m_nan_t = make_3d_mol(
            "O",
            name="nan_t",
            props={
                PropertyKey.E_HARTREE: "-76.01",
                PropertyKey.G_HARTREE: "-75.99",
                PropertyKey.TEMPERATURE_K: "nan",
                PropertyKey.CONVERGED: "True",
            },
        )
        nan_summary = inspect_gibbs_temperatures([m_nan_t])
        assert nan_summary.has_invalid is True
        assert nan_summary.is_uniform_valid is False
        nan_sdf = write_sdf(tmp_path / "nan_t.sdf", [m_nan_t])
        ds_nan = load_sdf_dataset(nan_sdf, basis="gibbs")
        grp_nan = ds_nan.group_by_id("nan_t")
        assert grp_nan is not None
        assert grp_nan.records[0].g_rel_kcal_mol is None
        assert grp_nan.records[0].boltzmann_weight is None

        # 4. filter_dataset(window_kcal_mol=...) rejects stale e_rel on unconverged records.
        conv_ok = make_3d_mol(
            "O",
            name="stale",
            props={
                PropertyKey.ID: "stale_0_0",
                PropertyKey.E_HARTREE: "-76.000",
                PropertyKey.E_REL_KCAL_MOL: "0.0",
                PropertyKey.CONVERGED: "True",
            },
        )
        unconv_stale = make_3d_mol(
            "O",
            name="stale",
            props={
                PropertyKey.ID: "stale_0_1",
                PropertyKey.E_HARTREE: "-76.005",
                PropertyKey.E_REL_KCAL_MOL: "0.0",
                PropertyKey.CONVERGED: "False",
            },
        )
        stale_sdf = write_sdf(tmp_path / "stale.sdf", [conv_ok, unconv_stale])
        ds_stale = load_sdf_dataset(stale_sdf, basis="electronic")
        ds_win = filter_dataset(ds_stale, window_kcal_mol=5.0)
        assert [rec.name for rec in ds_win.all_records()] == ["stale_0_0"]
