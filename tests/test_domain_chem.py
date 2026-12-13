"""Tests for L2 domain cheminformatics primitives (properties, geometry, stereo, spin, embedding, validation)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import make_3d_mol, make_mol, make_mol_with_coords, write_sdf, write_smi
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Geometry import Point3D

from Auto3D.domain import embedding as embedding_mod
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
    resolve_multiplicity,
)
from Auto3D.domain.properties import (
    E_HARTREE_PROP,
    E_REL_PROP,
    E_TOT_PROP,
    G_HARTREE_PROP,
    G_REL_PROP,
    STEREO_CHANGED_PROP,
    T_K_PROP,
    EnergyBasis,
    converged_or_unfiltered,
    read_energy_hartree,
    set_converged,
    set_e_hartree_from_ev,
    set_e_tot_from_ev,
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
from Auto3D.foundation.constants import HARTREE_TO_EV, HARTREE_TO_KCAL_PER_MOL
from Auto3D.foundation.exceptions import FileFormatError, InputValidationError

# ===========================================================================
# 1. Properties & relative energy annotation
# ===========================================================================


class TestPropertiesAndEnergy:
    def test_energy_read_isfinite_guard_and_setters(self) -> None:
        mol = make_3d_mol("O", name="w")
        set_e_tot_from_ev(mol, -10.0 * HARTREE_TO_EV)
        set_e_hartree_from_ev(mol, -10.0 * HARTREE_TO_EV)
        assert math.isclose(read_energy_hartree(mol), -10.0, rel_tol=1e-12)
        assert math.isclose(float(mol.GetProp(E_HARTREE_PROP)), -10.0, rel_tol=1e-12)
        assert try_energy_ev(mol) == pytest.approx(-10.0 * HARTREE_TO_EV)

        for bad in ("nan", "NaN", "inf", "-inf", "not_a_number"):
            mol.SetProp(E_TOT_PROP, bad)
            with pytest.raises(ValueError):
                read_energy_hartree(mol)
            assert try_energy_hartree(mol) is None
            assert try_energy_ev(mol) is None

        mol.ClearProp(E_TOT_PROP)
        with pytest.raises(KeyError):
            read_energy_hartree(mol)

        assert converged_or_unfiltered(mol) is True
        set_converged(mol, False)
        assert converged_or_unfiltered(mol) is False
        set_converged(mol, True)
        assert converged_or_unfiltered(mol) is True

        assert thermo_succeeded_or_unfiltered(mol) is True
        mol.SetProp("Thermo_failed", "")
        assert thermo_succeeded_or_unfiltered(mol) is True
        mol.SetProp("Thermo_failed", "transition_state")
        assert thermo_succeeded_or_unfiltered(mol) is False

    def test_exact_hartree_subtraction_avoids_cancellation(self) -> None:
        # Large baseline -1e6 Ha with tiny 1e-6 Ha delta: subtracting in Hartree BEFORE
        # scaling avoids catastrophic cancellation vs scaling then subtracting.
        base_ha = -1_000_000.0
        delta_ha = 1e-6
        m1 = make_3d_mol("O", name="big", props={E_TOT_PROP: repr(base_ha)})
        m2 = make_3d_mol("O", name="big", props={E_TOT_PROP: repr(base_ha + delta_ha)})
        annotate_relative_energies([m1, m2], basis=EnergyBasis.ELECTRONIC)

        expected_kcal = ((base_ha + delta_ha) - base_ha) * HARTREE_TO_KCAL_PER_MOL
        assert float(m1.GetProp(E_REL_PROP)) == 0.0
        assert math.isclose(float(m2.GetProp(E_REL_PROP)), expected_kcal, rel_tol=1e-12)

    def test_gibbs_temperature_uniformity_and_identity_grouping(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Numerically equivalent T_K labels ("298.15" vs "298.150") agree.
        a1 = make_3d_mol("O", name="w", props={G_HARTREE_PROP: "-76.0", T_K_PROP: "298.15"})
        a2 = make_3d_mol("O", name="w", props={G_HARTREE_PROP: "-75.99", T_K_PROP: "298.150"})
        assert distinct_temperatures([a1, a2])[0] == 1
        annotate_relative_energies([a1, a2], basis=EnergyBasis.GIBBS)
        assert float(a1.GetProp(G_REL_PROP)) == 0.0
        assert math.isclose(
            float(a2.GetProp(G_REL_PROP)), 0.01 * HARTREE_TO_KCAL_PER_MOL, rel_tol=1e-12
        )

        # Mismatched T_K withholds and clears stale G_rel.
        a2.SetProp(T_K_PROP, "310.0")
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.energy"):
            annotate_relative_energies([a1, a2], basis=EnergyBasis.GIBBS)
        assert not a1.HasProp(G_REL_PROP)
        assert not a2.HasProp(G_REL_PROP)
        assert any("temperatures" in rec.message for rec in caplog.records)

        # Untitled records have relative energy withheld & cleared.
        untitled = make_3d_mol("O", name="", props={E_TOT_PROP: "-76.0", E_REL_PROP: "1.0"})
        annotate_relative_energies([untitled], basis=EnergyBasis.ELECTRONIC)
        assert not untitled.HasProp(E_REL_PROP)

        # Distinct compounds with the same name are referenced separately.
        c1 = make_3d_mol("O", name="same", props={E_TOT_PROP: "-76.0"})
        c2 = make_3d_mol("C", name="same", props={E_TOT_PROP: "-40.0"})
        annotate_relative_energies([c1, c2], basis=EnergyBasis.ELECTRONIC)
        assert float(c1.GetProp(E_REL_PROP)) == 0.0
        assert float(c2.GetProp(E_REL_PROP)) == 0.0

        clear_relative_energies([c1, c2])
        assert not c1.HasProp(E_REL_PROP)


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

    def test_relieve_clash_mmff_uff_fallback_and_stereo_guard(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. MMFF relieves an artificial non-bonded clash in butane.
        butane = make_3d_mol("CCCC", name="butane")
        conf = butane.GetConformer()
        # Move terminal carbon close to atom 0 to induce a non-bonded clash.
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
        # Trigger clash on a bonded H (collapsed C-H bond) so relaxation runs.
        c_pos = c_chiral.GetAtomPosition(1)
        h_idx = next(
            a.GetIdx()
            for a in chiral.GetAtoms()
            if a.GetAtomicNum() == 1 and any(n.GetIdx() == 1 for n in a.GetNeighbors())
        )
        c_chiral.SetAtomPosition(h_idx, Point3D(c_pos.x + 0.2, c_pos.y, c_pos.z))

        def _invert_on_opt(mol: Chem.Mol, confId: int = -1) -> int:
            # Mirror all x-coordinates -> inverts chiral center while keeping bond lengths fine.
            cf = mol.GetConformer(confId)
            for idx in range(mol.GetNumAtoms()):
                pt = cf.GetAtomPosition(idx)
                cf.SetAtomPosition(idx, Point3D(-pt.x, pt.y, pt.z))
            return 0

        monkeypatch.setattr(rdForceFieldHelpers, "MMFFHasAllMoleculeParams", lambda _m: True)
        monkeypatch.setattr(rdForceFieldHelpers, "MMFFOptimizeMolecule", _invert_on_opt)
        assert relieve_clash(chiral, 0) is False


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

    def test_apply_optimized_coords_detects_inversion(self) -> None:
        mol = make_3d_mol("C[C@H](F)Cl", name="chiral")
        orig_coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)

        # Slight perturbation preserves stereochemistry.
        preserved = apply_optimized_coords(mol, (orig_coords + 0.001).tolist())
        assert preserved is True
        assert mol.GetProp(STEREO_CHANGED_PROP) == "False"
        assert stereo_preserved(mol) is True

        # Reflection inverts chiral center -> flagged Stereo_changed=True.
        mirrored = orig_coords.copy()
        mirrored[:, 0] *= -1.0
        preserved_mirror = apply_optimized_coords(mol, mirrored.tolist())
        assert preserved_mirror is False
        assert mol.GetProp(STEREO_CHANGED_PROP) == "True"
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
            ch4.SetProp("multiplicity", bad_val)
            caplog.clear()
            with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
                mult = resolve_multiplicity(ch4)
            assert mult == 1
            assert not ch4.HasProp("multiplicity")
            assert len(caplog.records) >= 1

        # Valid explicit multiplicity=3 on O=O is honored without clearing.
        o2 = make_mol("O=O", name="o2", props={"multiplicity": "3"})
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
            assert resolve_multiplicity(o2) == 3
        assert o2.GetProp("multiplicity") == "3"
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


# ===========================================================================
# 5. Embedding: conformer budget, retry/chunking, serial vs spawn parity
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

    def test_serial_vs_spawn_parallel_bit_exact_parity(self) -> None:
        items = [
            (make_mol("CCO", name="eth"), "eth_0"),
            (make_mol("CCC", name="prop"), "prop_0"),
            (make_mol("CC(=O)O", name="acooh"), "acooh_0"),
            (make_mol("C1CCC1", name="cbu"), "cbu_0"),
        ]
        serial = [
            (name, np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64))
            for mol_h, cid, name in embed_molecules(
                items, max_confs=3, rmsd_tol=0.3, n_threads=1, parallel=False
            )
        ]
        parallel = [
            (name, np.asarray(mol_h.GetConformer(cid).GetPositions(), dtype=np.float64))
            for mol_h, cid, name in embed_molecules(
                items,
                max_confs=3,
                rmsd_tol=0.3,
                n_threads=1,
                parallel=True,
                parallel_threshold=2,
                parallel_workers=2,
            )
        ]
        assert len(serial) == len(parallel) and len(serial) >= 4
        for (name_s, xyz_s), (name_p, xyz_p) in zip(serial, parallel, strict=True):
            assert name_s == name_p
            np.testing.assert_array_equal(xyz_s, xyz_p)
        # Ensure module uses explicit spawn context without mutating global start method.
        assert embedding_mod.EMBEDDING_MP_CONTEXT.get_start_method() == "spawn"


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
# 7. Input validation (SMILES & SDF)
# ===========================================================================


class TestInputValidation:
    def test_validate_smiles_errors_and_valid(self, tmp_path: Path) -> None:
        good = write_smi(tmp_path / "good.smi", ["# comment\n", "\n", ("CCO", "m1"), ("O", "m2")])
        res_ok = validate_input(good)
        assert res_ok.valid is True
        assert res_ok.file_format == "smi"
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
        messages = [issue.message for issue in res_bad.issues]
        assert any("Missing molecule ID" in m for m in messages)
        assert any("Invalid SMILES" in m for m in messages)
        assert any("Duplicate molecule ID" in m for m in messages)

        # Empty / comment-only 0-molecule rejection.
        comments_only = write_smi(tmp_path / "empty.smi", ["# just a comment\n", "   \n"])
        res_empty = validate_smiles_file(comments_only)
        assert res_empty.valid is False
        assert res_empty.n_records == 0
        assert res_empty.issues[0].message == "File contains no molecules"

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
        msgs = [i.message for i in res_bad.issues]
        assert any("Duplicate molecule name" in m for m in msgs)
        assert any("Missing or blank" in m for m in msgs)
        assert any("Failed to parse" in m for m in msgs)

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
