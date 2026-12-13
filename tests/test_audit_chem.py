"""Focused Wave 2 regression tests for CHEM-1..CHEM-9 and API-5."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Geometry import Point3D

import Auto3D.domain.embedding as emb_mod
import Auto3D.engines.isomers.omega as omega_mod
import Auto3D.engines.isomers.rdkit_sdf as rdkit_sdf_mod
import Auto3D.engines.isomers.tautomers as taut_mod
from Auto3D.domain.connectivity import UFF_BOND_RADII, check_connectivity
from Auto3D.domain.multiplicity import (
    drawn_closed_shell_but_open_shell,
    resolve_multiplicity,
)
from Auto3D.domain.stereo_check import _assign_pnictogen_tags
from Auto3D.domain.stereochemistry import enantiomer_key
from Auto3D.domain.stereochemistry_smiles import amend_configuration
from Auto3D.engines.isomers import IsomerEngineFactory
from Auto3D.engines.isomers.tautomers import (
    RDKitOrOEChemTautomerEngine,
    _clear_stereo,
    _expand_cleared,
)
from Auto3D.foundation.constants import CONFORMER_RANDOM_SEED, MIN_BONDED_FRACTION
from Auto3D.foundation.exceptions import FileFormatError

# ---------------------------------------------------------------------------
# CHEM-1: embed_with_retry timeout sentinel & deterministic chunked embedding
# ---------------------------------------------------------------------------


class TestChem1EmbedWithRetry:
    def test_timeout_sentinel_minus_one_returns_zero_not_one(self, monkeypatch):
        """RDKit returns [-1] on timeout while adding zero conformers."""
        calls: list[bool] = []

        def fake_embed(mol, numConfs, params):
            calls.append(bool(params.useRandomCoords))
            return [-1]

        monkeypatch.setattr(emb_mod.AllChem, "EmbedMultipleConfs", fake_embed)
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        n = emb_mod.embed_with_retry(
            mol, n_conformers=5, n_threads=1, prune_rms_thresh=0.3, timeout_s=5
        )
        assert n == 0
        assert mol.GetNumConformers() == 0
        # First attempt returned [-1] with 0 conformers, so retry was triggered.
        assert calls == [False, True]

    def test_large_conformer_budget_embeds_in_deterministic_batches(self, monkeypatch):
        """Requests above EMBED_BATCH_SIZE chunk with clearConfs=False and deterministic seeds."""
        recorded: list[tuple[int, int, bool]] = []

        def fake_embed(mol, numConfs, params):
            recorded.append((numConfs, int(params.randomSeed), bool(params.clearConfs)))
            if params.clearConfs:
                mol.RemoveAllConformers()
            cid = mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
            return [cid]

        monkeypatch.setattr(emb_mod.AllChem, "EmbedMultipleConfs", fake_embed)
        mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCC"))
        n = emb_mod.embed_with_retry(
            mol, n_conformers=250, n_threads=1, prune_rms_thresh=0.3, timeout_s=60
        )

        assert n == 3
        assert recorded == [
            (100, CONFORMER_RANDOM_SEED, True),
            (100, CONFORMER_RANDOM_SEED + 1, False),
            (50, CONFORMER_RANDOM_SEED + 2, False),
        ]

    def test_late_batch_timeout_preserves_conformers_from_earlier_batches(self, monkeypatch):
        """When batch 2 hits RDKit's [-1] timeout sentinel, batch 1's conformers survive."""
        batch_num = 0

        def fake_embed(mol, numConfs, params):
            nonlocal batch_num
            batch_num += 1
            if batch_num == 1:
                ids = [
                    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
                    for _ in range(7)
                ]
                return ids
            return [-1]

        monkeypatch.setattr(emb_mod.AllChem, "EmbedMultipleConfs", fake_embed)
        mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCC"))
        n = emb_mod.embed_with_retry(
            mol, n_conformers=250, n_threads=1, prune_rms_thresh=0.3, timeout_s=60
        )
        assert n == 7
        assert mol.GetNumConformers() == 7
        assert batch_num == 2  # stopped immediately on [-1], did not run batch 3

    def test_batched_embedding_is_bit_identical_between_serial_and_parallel(self):
        """Requests > EMBED_BATCH_SIZE remain bit-exact between serial and parallel paths."""
        smi = "CCCCCC"
        serial = {
            cid: mol.GetConformer(idx).GetPositions().tobytes()
            for mol, idx, cid in emb_mod._embed_single(smi, "hex", 120, 0.3, 1)
        }
        parallel = {
            cid: mol.GetConformer(idx).GetPositions().tobytes()
            for mol, idx, cid in emb_mod.embed_conformers_parallel(
                [(smi, "hex")], n_conformers=120, threshold=0.3, np_threads=1, n_workers=1
            )
        }
        assert serial
        assert sorted(serial) == sorted(parallel)
        for cid in serial:
            assert serial[cid] == parallel[cid]


# ---------------------------------------------------------------------------
# CHEM-2 & CHEM-4: Cyclic tautomer stereo, diene clearing, caps, expansion
# ---------------------------------------------------------------------------


class TestChem2AndChem4Tautomers:
    def test_cyclic_tautomer_core_clears_stereocenters_planarized_along_every_route(self, tmp_path):
        """CHEM-2: 2,3,4,5-tetrahydroxycyclohexanone cannot bypass planarization via C6."""
        smi = "O=C1[C@H](O)[C@H](O)[C@@H](O)[C@H](O)C1"
        in_smi = tmp_path / "in.smi"
        out_smi = tmp_path / "out.smi"
        in_smi.write_text(f"{smi} cyc\n")

        RDKitOrOEChemTautomerEngine("rdkit", str(in_smi), str(out_smi), False).run()
        outputs = [line.split()[0] for line in out_smi.read_text().splitlines() if line.strip()]
        by_const = {
            Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False): Chem.MolToSmiles(
                Chem.MolFromSmiles(s)
            )
            for s in outputs
        }

        # C3=O tautomer: C2 was planarized along the only chemically valid route,
        # so C1 and C2 must be unspecified while untouched C4 and C5 stay specified.
        c3_keto_const = Chem.MolToSmiles(
            Chem.MolFromSmiles("O=C1C(O)C(O)CC(O)C1O"), isomericSmiles=False
        )
        assert c3_keto_const in by_const
        c3_keto_mol = Chem.MolFromSmiles(by_const[c3_keto_const])
        specified_centers = [
            e
            for e in Chem.FindPotentialStereo(c3_keto_mol)
            if e.type == Chem.StereoType.Atom_Tetrahedral
            and e.specified == Chem.StereoSpecified.Specified
        ]
        assert len(specified_centers) == 2, (
            f"expected only C4 and C5 specified in C3=O tautomer, got {by_const[c3_keto_const]}"
        )

        # Direct 1-step enol at C1=C6 keeps all four untouched stereocenters.
        c1_c6_enol_const = Chem.MolToSmiles(
            Chem.MolFromSmiles("OC1=CC(O)C(O)C(O)C1O"), isomericSmiles=False
        )
        c1_c6_mol = Chem.MolFromSmiles(by_const[c1_c6_enol_const])
        assert (
            sum(
                1
                for e in Chem.FindPotentialStereo(c1_c6_mol)
                if e.type == Chem.StereoType.Atom_Tetrahedral
                and e.specified == Chem.StereoSpecified.Specified
            )
            == 4
        )

        # No two emitted records are mirror images of each other.
        keys = [enantiomer_key(s) for s in outputs]
        assert len(set(keys)) == len(keys)

    @pytest.mark.parametrize(
        "smiles,clear_pos,expected_remaining_cip",
        [
            ("C/C=C/C=C/C", 0, "E"),
            ("C/C=C/C=C/C", 1, "E"),
            ("C/C=C/C=C\\C", 0, "Z"),
            ("C/C=C/C=C\\C", 1, "E"),
            ("C/C=C\\C=C/C", 0, "Z"),
            ("C/C=C\\C=C/C", 1, "Z"),
        ],
    )
    def test_clear_stereo_preserves_adjacent_double_bond_in_conjugated_diene(
        self, smiles, clear_pos, expected_remaining_cip
    ):
        """CHEM-2: clearing one double bond in a conjugated diene must not wipe its neighbor."""
        from rdkit.Chem import rdCIPLabeler

        mol = Chem.MolFromSmiles(smiles)
        dbl_bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
        assert len(dbl_bonds) == 2
        clear_idx = dbl_bonds[clear_pos]
        keep_idx = dbl_bonds[1 - clear_pos]

        cleaned = _clear_stereo(mol, set(), {clear_idx})
        assert cleaned.GetBondWithIdx(clear_idx).GetStereo() == Chem.BondStereo.STEREONONE
        assert cleaned.GetBondWithIdx(keep_idx).GetStereo() != Chem.BondStereo.STEREONONE

        rdCIPLabeler.AssignCIPLabels(cleaned)
        assert not cleaned.GetBondWithIdx(clear_idx).HasProp("_CIPCode")
        assert cleaned.GetBondWithIdx(keep_idx).GetProp("_CIPCode") == expected_remaining_cip

        # Also survives SMILES round-trip with exactly 1 specified double bond.
        rt = Chem.MolFromSmiles(Chem.MolToSmiles(cleaned))
        rt_spec = [
            e
            for e in Chem.FindPotentialStereo(rt)
            if e.type == Chem.StereoType.Bond_Double
            and e.specified == Chem.StereoSpecified.Specified
        ]
        assert len(rt_spec) == 1

    def test_rd_taut_warns_when_enumeration_status_is_not_completed(
        self, tmp_path, monkeypatch, caplog
    ):
        """CHEM-4: warn loudly if RDKit TautomerEnumerator truncates before Completed."""
        real_ctor = rdMolStandardize.TautomerEnumerator

        def capped_enumerator():
            enum = real_ctor()
            enum.SetMaxTautomers(2)
            return enum

        monkeypatch.setattr(taut_mod.rdMolStandardize, "TautomerEnumerator", capped_enumerator)

        in_smi = tmp_path / "in.smi"
        out_smi = tmp_path / "out.smi"
        in_smi.write_text("O=C[C@H](O)[C@H](O)CO erythrose\n")

        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.isomers.tautomers"):
            RDKitOrOEChemTautomerEngine("rdkit", str(in_smi), str(out_smi), False).run()

        assert any("did not complete" in r.message for r in caplog.records), caplog.text

    def test_expand_cleared_honors_max_stereoisomers_cap_and_warns(self, monkeypatch, caplog):
        """CHEM-4: _expand_cleared uses MAX_STEREOISOMERS and warns when capped."""
        monkeypatch.setattr(taut_mod, "MAX_STEREOISOMERS", 4)
        # 4 unspecified stereocenters -> 16 raw stereoisomers, capped at 4.
        mol = Chem.MolFromSmiles("CC(O)C(F)C(Cl)C(Br)I")
        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.isomers.tautomers"):
            isomers = _expand_cleared(mol, name="poly")

        assert 1 <= len(isomers) <= 4
        assert any("hit the cap of 4" in r.message for r in caplog.records), caplog.text

    def test_expand_opened_records_preserves_user_unspecified_centers(self, tmp_path):
        """CHEM-4: with expand_cleared_stereo=True, do NOT expand centers the user left open."""
        smi = "CC(F)CC(=O)[C@H](C)C(=O)C"
        in_smi = tmp_path / "in.smi"
        out_smi = tmp_path / "out.smi"
        in_smi.write_text(f"{smi} user_open\n")

        RDKitOrOEChemTautomerEngine(
            "rdkit", str(in_smi), str(out_smi), False, expand_cleared_stereo=True
        ).run()
        outputs = [line.split()[0] for line in out_smi.read_text().splitlines() if line.strip()]
        assert outputs

        # Every output record must keep the remote C(F)(C) center unspecified!
        cf_pattern = Chem.MolFromSmarts("[CH1](F)(C)C")
        for out_s in outputs:
            m = Chem.MolFromSmiles(out_s)
            matches = m.GetSubstructMatches(cf_pattern)
            assert matches, f"missing C(F)(C) motif in {out_s}"
            cf_atom_idx = matches[0][0]
            assert (
                m.GetAtomWithIdx(cf_atom_idx).GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED
            ), f"user-unspecified C(F) center was falsely expanded in {out_s}"


# ---------------------------------------------------------------------------
# CHEM-5: RDKitSdfIsomer clash relief & 3D pnictogen stereocenter preservation
# ---------------------------------------------------------------------------


class TestChem5RDKitSdfIsomer:
    def test_sdf_isomer_calls_relieve_clash_and_warns_when_all_fail(
        self, tmp_path, monkeypatch, caplog
    ):
        """CHEM-5: RDKitSdfIsomer must run relieve_clash and warn if none survive."""
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=1)
        mol.SetProp("_Name", "eth")
        in_sdf = tmp_path / "in.sdf"
        out_sdf = tmp_path / "out.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mol)

        seen_calls: list[int] = []

        def reject_all(_mol, conf_id):
            seen_calls.append(conf_id)
            return False

        monkeypatch.setattr(rdkit_sdf_mod, "relieve_clash", reject_all)

        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.isomers.rdkit_sdf"):
            IsomerEngineFactory.create(
                "rdkit_sdf",
                input_path=str(in_sdf),
                output_path=str(out_sdf),
                max_confs=3,
                threshold=0.3,
                n_threads=1,
            ).run()

        assert seen_calls, "relieve_clash was never called by RDKitSdfIsomer"
        assert not out_sdf.exists() or out_sdf.read_text().strip() == ""
        assert any("after clash relief" in r.message for r in caplog.records), caplog.text

    def test_3d_sdf_preserves_specified_pyramidal_phosphine_stereocenter(self, tmp_path):
        """CHEM-5: 3D SDF with CC[P@@](C)C[C@H](C)F stays 1 species with exact [P@@] stereo."""
        smi = "CC[P@@](C)C[C@H](C)F"
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
        mol.SetProp("_Name", "phosphine")

        in_sdf = tmp_path / "phos_in.sdf"
        out_sdf = tmp_path / "phos_out.sdf"
        with Chem.SDWriter(str(in_sdf)) as w:
            w.write(mol)

        IsomerEngineFactory.create(
            "rdkit_sdf",
            input_path=str(in_sdf),
            output_path=str(out_sdf),
            max_confs=5,
            threshold=0.3,
            n_threads=1,
            enumerate_isomers=True,
        ).run()

        written = [m for m in Chem.SDMolSupplier(str(out_sdf), removeHs=False) if m is not None]
        assert written, "no conformers written for 3D phosphine SDF"
        isomer_ids = {m.GetProp("_Name").rsplit("_", 1)[0] for m in written}
        assert len(isomer_ids) == 1, f"specified 3D P(III) center was re-enumerated: {isomer_ids}"

        expected_smi = Chem.MolToSmiles(Chem.MolFromSmiles(smi))
        for m in written:
            probe = Chem.Mol(m)
            Chem.AssignStereochemistryFrom3D(probe)
            _assign_pnictogen_tags(probe)
            assert Chem.MolToSmiles(Chem.RemoveHs(probe)) == expected_smi


# ---------------------------------------------------------------------------
# CHEM-6: amend_configuration rollback safety & MolFromSmiles None guard
# ---------------------------------------------------------------------------


class TestChem6StereochemistrySmiles:
    def test_amend_configuration_does_not_mutate_in_place_on_failed_validation(
        self, tmp_path, caplog
    ):
        """CHEM-6: a failed power-of-2 validation must leave original entries untouched."""
        # 2 stereocenters (4 total configs). Input has 3 isomers: (R,R), (R,S), (S,R)
        # Missing enantiomer of (R,R) is (S,S)? No, (R,S) and (S,R) are enantiomers,
        # so only (R,R) lacks its partner -> adding (S,S) yields 4 (valid).
        # To trigger a failed power-of-2 check AFTER creating enantiomers:
        # 3 stereocenters (8 total configs), supply 3 diastereomers where 2 are
        # enantiomers of each other and 1 has no enantiomer -> 3 + 1 = 4 (power of 2).
        # Supply 3 diastereomers ALL without enantiomers -> 3 + 3 = 6 (NOT a power of 2!).
        smi_file = tmp_path / "incomplete.smi"
        originals = [
            "C[C@H](O)[C@H](F)[C@H](Cl)Br",
            "C[C@H](O)[C@H](F)[C@@H](Cl)Br",
            "C[C@H](O)[C@@H](F)[C@H](Cl)Br",
        ]
        smi_file.write_text("\n".join(f"{s} mol_{i + 1}" for i, s in enumerate(originals)) + "\n")

        with caplog.at_level(logging.WARNING):
            result = amend_configuration(str(smi_file))

        assert result["mol"] == originals, (
            f"failed validation mutated dct['mol'] in place: {result['mol']}"
        )
        assert any("not fully enumerated" in r.message for r in caplog.records)

    def test_amend_configuration_skips_unparseable_smiles_without_crashing(self, tmp_path, caplog):
        """CHEM-6: MolFromSmiles returning None must skip cleanly instead of crashing."""
        smi_file = tmp_path / "bad.smi"
        smi_file.write_text("C(C bad_1\nC[C@H](O)F good_1\nC[C@@H](O)F good_2\n")

        with caplog.at_level(logging.WARNING):
            result = amend_configuration(str(smi_file))

        assert result["good"] == ["C[C@H](O)F", "C[C@@H](O)F"]
        assert any("failed to parse" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# CHEM-7: OpenEye Omega RMS/SDF/casefold/nitrogen & oe_taut close/pKaNorm
# ---------------------------------------------------------------------------


class TestChem7OpenEye:
    @staticmethod
    def _mock_openeye(monkeypatch):
        fake_oeomega = MagicMock()
        fake_opts = MagicMock()
        fake_oeomega.OEOmegaOptions.return_value = fake_opts
        fake_oeomega.OEMacrocycleOmegaOptions.return_value = fake_opts
        fake_flipper_opts = MagicMock()
        fake_oeomega.OEFlipperOptions.return_value = fake_flipper_opts
        fake_omega = MagicMock()
        fake_omega.Build.return_value = fake_oeomega.OEOmegaReturnCode_Success
        fake_oeomega.OEOmega.return_value = fake_omega
        fake_oeomega.OEMacrocycleOmega.return_value = fake_omega

        fake_oechem = MagicMock()
        fake_ifs = MagicMock()
        fake_ifs.GetOEMols.return_value = []
        fake_oechem.oemolistream.return_value = fake_ifs
        fake_ofs = MagicMock()
        fake_oechem.oemolostream.return_value = fake_ofs

        monkeypatch.setattr(omega_mod, "oeomega", fake_oeomega, raising=False)
        monkeypatch.setattr(omega_mod, "oechem", fake_oechem, raising=False)
        return fake_oeomega, fake_oechem, fake_opts, fake_flipper_opts, fake_ifs, fake_ofs

    def test_omega_classic_uses_set_rms_threshold_not_fix_rms_or_rms_range(
        self, tmp_path, monkeypatch
    ):
        _, _, fake_opts, _, _, _ = self._mock_openeye(monkeypatch)
        src = tmp_path / "in.sdf"
        src.write_text("")
        rc = omega_mod.oe_isomer(
            "classic",
            str(src),
            str(tmp_path / "enum.smi"),
            str(tmp_path / "red.smi"),
            str(tmp_path / "hash.smi"),
            str(tmp_path / "out.sdf"),
            max_confs=50,
            threshold=0.25,
            enumerate_isomers=False,
        )
        assert rc == 0
        fake_opts.SetRMSThreshold.assert_called_once_with(0.25)
        fake_opts.SetFixRMS.assert_not_called()
        fake_opts.SetRMSRange.assert_not_called()

    @pytest.mark.parametrize("mode", ["dense", "pose", "rocs", "fast_rocs"])
    def test_omega_sampling_presets_do_not_clobber_rms(self, tmp_path, monkeypatch, mode):
        _, _, fake_opts, _, _, _ = self._mock_openeye(monkeypatch)
        src = tmp_path / "in.sdf"
        src.write_text("")
        rc = omega_mod.oe_isomer(
            mode,
            str(src),
            str(tmp_path / "enum.smi"),
            str(tmp_path / "red.smi"),
            str(tmp_path / "hash.smi"),
            str(tmp_path / "out.sdf"),
            max_confs=50,
            threshold=0.3,
            enumerate_isomers=False,
        )
        assert rc == 0
        fake_opts.SetRMSThreshold.assert_not_called()
        fake_opts.SetFixRMS.assert_not_called()
        fake_opts.SetRMSRange.assert_not_called()

    def test_omega_sdf_with_enumerate_isomers_invokes_oe_flipper_and_disables_enum_nitrogen(
        self, tmp_path, monkeypatch
    ):
        _, _, _, fake_flipper_opts, fake_ifs, fake_ofs = self._mock_openeye(monkeypatch)
        src = tmp_path / "UPPER.SDF"
        src.write_text("")
        rc = omega_mod.oe_isomer(
            "classic",
            str(src),
            str(tmp_path / "enum.smi"),
            str(tmp_path / "red.smi"),
            str(tmp_path / "hash.smi"),
            str(tmp_path / "out.sdf"),
            max_confs=10,
            threshold=0.3,
            enumerate_isomers=True,
        )
        assert rc == 0
        fake_flipper_opts.SetEnumNitrogen.assert_called_once_with(False)
        # Flipped SDF path was written by oe_flipper and opened for Omega.
        expected_flipped = str((tmp_path / "out_flipped.sdf").resolve())
        opened_in = [call.args[0] for call in fake_ifs.open.call_args_list]
        assert expected_flipped in opened_in
        assert fake_ofs.close.call_count >= 2
        assert fake_ifs.close.call_count >= 2

    def test_omega_rejects_unsupported_extension_with_file_format_error(
        self, tmp_path, monkeypatch
    ):
        self._mock_openeye(monkeypatch)
        src = tmp_path / "bad.xyz"
        src.write_text("")
        with pytest.raises(FileFormatError, match="Unsupported input format"):
            omega_mod.oe_isomer(
                "classic",
                str(src),
                str(tmp_path / "enum.smi"),
                str(tmp_path / "red.smi"),
                str(tmp_path / "hash.smi"),
                str(tmp_path / "out.sdf"),
                max_confs=10,
                threshold=0.3,
                enumerate_isomers=False,
            )

    def test_oe_taut_closes_streams_before_combine_and_skips_reappend_when_pka_norm_true(
        self, tmp_path, monkeypatch
    ):
        events: list[str] = []

        class _FakeIFS:
            def open(self, path):
                events.append(f"ifs.open:{Path(path).name}")

            def GetOEGraphMols(self):
                return ["mol_obj"]

            def close(self):
                events.append("ifs.close")

        class _FakeOFS:
            def open(self, path):
                self.path = path
                events.append(f"ofs.open:{Path(path).name}")

            def close(self):
                events.append("ofs.close")

        fake_oechem = MagicMock()
        fake_oechem.oemolistream.side_effect = _FakeIFS
        fake_oechem.oemolostream.side_effect = _FakeOFS

        def _fake_write(ofs, taut):
            with open(ofs.path, "a") as f:
                f.write(f"{taut}\n")

        fake_oechem.OEWriteMolecule.side_effect = _fake_write

        fake_oequacpac = MagicMock()
        fake_oequacpac.OEGetReasonableTautomers.return_value = ["CC(=O)[O-] acid"]

        monkeypatch.setattr(taut_mod, "oechem", fake_oechem, raising=False)
        monkeypatch.setattr(taut_mod, "oequacpac", fake_oequacpac, raising=False)

        combine_calls: list[list[str]] = []
        real_combine = taut_mod.combine_smi

        def spy_combine(smies, out):
            events.append("combine_smi")
            combine_calls.append(list(smies))
            real_combine(smies, out)

        monkeypatch.setattr(taut_mod, "combine_smi", spy_combine)

        in_smi = tmp_path / "in.smi"
        in_smi.write_text("CC(=O)O acid\n")

        # Case 1: pKaNorm=False -> close happens BEFORE combine_smi, input retained
        out_no_pka = tmp_path / "out_no_pka.smi"
        RDKitOrOEChemTautomerEngine("oechem", str(in_smi), str(out_no_pka), pKaNorm=False).run()
        assert events.index("ofs.close") < events.index("combine_smi")
        assert events.index("ifs.close") < events.index("combine_smi")
        assert "CC(=O)O acid" in out_no_pka.read_text()
        assert "CC(=O)[O-] acid" in out_no_pka.read_text()

        # Case 2: pKaNorm=True -> streams closed and un-normalized input NOT re-appended
        events.clear()
        combine_calls.clear()
        out_pka = tmp_path / "out_pka.smi"
        RDKitOrOEChemTautomerEngine("oechem", str(in_smi), str(out_pka), pKaNorm=True).run()
        assert "ofs.close" in events
        assert "ifs.close" in events
        assert combine_calls == []
        assert out_pka.read_text().strip() == "CC(=O)[O-] acid"


# ---------------------------------------------------------------------------
# CHEM-8: check_connectivity collapsed-bond lower bound & conf_id vectorization
# ---------------------------------------------------------------------------


class TestChem8Connectivity:
    @staticmethod
    def _diatomic(z1: int, z2: int, dist: float, bonded: bool = True) -> Chem.Mol:
        rw = Chem.RWMol()
        a1 = rw.AddAtom(Chem.Atom(z1))
        a2 = rw.AddAtom(Chem.Atom(z2))
        if bonded:
            rw.AddBond(a1, a2, Chem.BondType.SINGLE)
        rw.UpdatePropertyCache(strict=False)
        conf = Chem.Conformer(2)
        conf.SetAtomPosition(0, Point3D(0.0, 0.0, 0.0))
        conf.SetAtomPosition(1, Point3D(dist, 0.0, 0.0))
        rw.AddConformer(conf, assignId=True)
        return rw.GetMol()

    def test_collapsed_covalent_bonds_are_rejected(self):
        """CHEM-8: bonded length < reference_length * MIN_BONDED_FRACTION returns False."""
        # C-C reference = 2 * 0.757 = 1.514; floor = 0.9084 A
        cc_floor = (UFF_BOND_RADII[6] + UFF_BOND_RADII[6]) * MIN_BONDED_FRACTION
        assert check_connectivity(self._diatomic(6, 6, cc_floor - 0.05)) is False
        assert check_connectivity(self._diatomic(6, 6, cc_floor + 0.05)) is True

        # H-H reference = 2 * 0.354 = 0.708; floor = 0.4248 A; equilibrium H2 = 0.741 A passes!
        assert check_connectivity(self._diatomic(1, 1, 0.30)) is False
        assert check_connectivity(self._diatomic(1, 1, 0.741)) is True

    def test_check_connectivity_respects_conf_id(self):
        """CHEM-8: conf_id selects which conformer is checked."""
        mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
        assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
        # Add a second conformer with a collapsed C-C bond.
        bad_conf = Chem.Conformer(mol.GetConformer(0))
        p0 = bad_conf.GetAtomPosition(0)
        bad_conf.SetAtomPosition(1, Point3D(p0.x + 0.2, p0.y, p0.z))
        bad_id = mol.AddConformer(bad_conf, assignId=True)

        assert check_connectivity(mol, conf_id=0) is True
        assert check_connectivity(mol, conf_id=bad_id) is False

    def test_check_connectivity_rejects_nan_coordinates(self):
        mol = self._diatomic(6, 6, 1.5)
        mol.GetConformer().SetAtomPosition(1, Point3D(float(np.nan), 0.0, 0.0))
        assert check_connectivity(mol) is False


# ---------------------------------------------------------------------------
# CHEM-9: Multiplicity parity check unconditional & expanded open-shell set
# ---------------------------------------------------------------------------


class TestChem9Multiplicity:
    def test_clo2_emits_parity_warning_even_when_warn_open_shell_is_false(self, caplog):
        """CHEM-9: odd-electron ClO2 drawn closed-shell MUST warn regardless of warn_open_shell."""
        clo2 = Chem.MolFromSmiles("[O-][Cl+]=O")
        assert clo2 is not None
        clo2.SetProp("_Name", "ClO2")

        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
            mult = resolve_multiplicity(clo2, warn_open_shell=False)

        assert mult == 1
        assert any("parity" in r.message and "33-electron" in r.message for r in caplog.records), (
            f"expected unconditional parity warning for ClO2, got {[r.message for r in caplog.records]}"
        )

    @pytest.mark.parametrize("smiles", ["O=O", "S=S", "O=S"])
    def test_triplet_diatomics_drawn_closed_shell_are_flagged(self, smiles, caplog):
        """CHEM-9: O2, S2, and SO are recognized as closed-shell-drawn open-shell species."""
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert drawn_closed_shell_but_open_shell(mol) is True
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.multiplicity"):
            assert resolve_multiplicity(mol) == 1
        assert any("open-shell" in r.message for r in caplog.records), caplog.text
