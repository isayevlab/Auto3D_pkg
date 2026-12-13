"""Focused regression tests for Wave 2 audit fixes (THERMO-1..9, ARCH-7).

Covers:
- THERMO-1 & THERMO-7: ConformerRanker upfront selector/bound validation,
  window=0.0 support, bool rejection, skipping Thermo_failed records before
  requiring G_hartree, guarding E_tot(Hartree), clearing stale opposite rel prop.
- THERMO-3: strip_suffixes=False, uniform T_K validation under RANK_BY_GIBBS,
  and k=1 vs k>1 prefix consistency under RANK_BY_GIBBS.
- THERMO-4 & THERMO-9: O(1) energy guard before GetBestRMS + reverse early
  break on sorted finite clusters; energy_prop forwarding; NaN/±inf fallback.
- THERMO-2: Post-relaxation stereo_changed & connectivity validation in thermo
  and Converged synchronization on BFGS success/failure.
- THERMO-5 & ARCH-7: classify_engine in _load_hessian_model (CWD hijacking
  defense), reusing fp64 hessian_adapter for Calculator on ANI/custom models,
  BFGS(logfile=None), set_charge sync in do_mol_thermo, finite T validation,
  skipping vib_hessian on monatomic species, detach().cpu().numpy(), reshape().
- THERMO-6: Unfloored ZPE_hartree and H_hartree with floored S_hartree_per_K
  (Truhlar entropy-only quasi-harmonic treatment) and exact G = H - T*S.
- THERMO-8: Atomic staging + input-order preservation in _write_thermo_output,
  mol_info_func inside _thermo_one_record try/except, upfront opt_geometry
  parameter validation, and preserving Optimization_failed records in
  geometry._annotate_and_rewrite.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pytest
import torch
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from torch import nn

import Auto3D.entry.ASE.geometry as geometry_mod
import Auto3D.entry.ASE.thermo.calculator as calc_mod
import Auto3D.entry.ASE.thermo.driver as thermo_mod
import Auto3D.entry.ASE.thermo.vibrations as vib_mod
from Auto3D.domain.convergence import (
    CONVERGED_PROP,
    OPTIMIZATION_FAILED_PROP,
    THERMO_FAILED_PROP,
)
from Auto3D.domain.energy import (
    E_REL_KCAL_PROP,
    E_TOT_HARTREE_PROP,
    E_TOT_PROP,
    G_HARTREE_PROP,
    G_REL_KCAL_PROP,
    T_K_PROP,
    set_e_tot_from_ev,
)
from Auto3D.domain.filtering import _filter_within_cluster, filter_conformers
from Auto3D.domain.ranking import RANK_BY_ELECTRONIC, RANK_BY_GIBBS, ConformerRanker
from Auto3D.domain.stereo_check import STEREO_CHANGED_PROP
from Auto3D.foundation.constants import (
    EV_PER_WAVENUMBER,
    EV_TO_HARTREE,
    EV_TO_KCAL_PER_MOL,
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_PER_MOL,
    LOW_FREQUENCY_CUTOFF_CM,
)
from Auto3D.foundation.exceptions import ConfigurationError, InputValidationError
from tests.helpers_adapter import AdapterModuleMixin
from tests.helpers_vibrations import atoms_for, fake_vib_for, probe_mol


def _embed_mol(smiles: str, name: str, *, seed: int = 42, e_ev: float | None = -10.0) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    AllChem.MMFFOptimizeMolecule(mol)
    mol.SetProp("_Name", name)
    mol.SetProp(CONVERGED_PROP, "True")
    if e_ev is not None:
        set_e_tot_from_ev(mol, e_ev)
    return mol


def _write_sdf(mols: list[Chem.Mol], path) -> str:
    with Chem.SDWriter(str(path)) as writer:
        for mol in mols:
            writer.write(mol)
    return str(path)


# ---------------------------------------------------------------------------
# THERMO-1 & THERMO-7: ConformerRanker bounds, thermo_failed skip, _write_results
# ---------------------------------------------------------------------------


class TestThermo1And7ConformerRankerHardening:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"threshold": 0.3, "k": True},
            {"threshold": 0.3, "k": False, "window": 1.0},
            {"threshold": 0.3, "window": True},
            {"threshold": 0.3, "window": False, "k": 1},
            {"threshold": True, "k": 1},
            {"threshold": False, "k": 1},
            {"threshold": 0.3, "k": 0},
            {"threshold": 0.3, "k": -3},
            {"threshold": 0.3, "window": -0.01},
            {"threshold": 0.3, "window": float("nan")},
            {"threshold": 0.3, "window": float("inf")},
            {"threshold": 0.0, "k": 1},
            {"threshold": -0.2, "k": 1},
            {"threshold": float("nan"), "k": 1},
            {"threshold": float("inf"), "k": 1},
            {"threshold": 0.3, "k": 1, "window": 0.0},
            {"threshold": 0.3, "k": None, "window": None},
        ],
    )
    def test_invalid_selector_or_bounds_rejected_upfront_even_on_empty_input(
        self, tmp_path, kwargs
    ):
        empty = tmp_path / "empty.sdf"
        empty.write_text("")
        out = tmp_path / "out.sdf"
        ranker = ConformerRanker(input_path=str(empty), out_path=str(out), **kwargs)
        with pytest.raises(ConfigurationError):
            ranker.run()
        assert not out.exists(), "invalid configuration must fail before writing output"

    def test_window_zero_is_allowed_and_keeps_only_minimum_and_ties(self, tmp_path):
        m_min = _embed_mol("CCO", "mol_0_0", seed=1, e_ev=-10.0)
        m_tie = _embed_mol("CCCO", "mol_0_1", seed=2, e_ev=-10.0)
        m_hi = _embed_mol("CCCCO", "mol_0_2", seed=3, e_ev=-9.5)
        inp = _write_sdf([m_hi, m_min, m_tie], tmp_path / "in.sdf")
        out = tmp_path / "out.sdf"

        kept = ConformerRanker(input_path=inp, out_path=str(out), threshold=0.3, window=0.0).run()

        assert len(kept) == 2
        assert all(float(m.GetProp(E_REL_KCAL_PROP)) == pytest.approx(0.0) for m in kept)

    def test_gibbs_ranking_skips_thermo_failed_records_lacking_g_hartree(self, tmp_path, caplog):
        good = _embed_mol("CCO", "mol_0_0", seed=1, e_ev=-10.0)
        good.SetProp(THERMO_FAILED_PROP, "")
        good.SetProp(G_HARTREE_PROP, "-154.123")
        good.SetProp(T_K_PROP, "298.15")

        failed = _embed_mol("CCO", "mol_0_1", seed=2, e_ev=-10.5)
        failed.SetProp(THERMO_FAILED_PROP, "not_converged")
        assert not failed.HasProp(G_HARTREE_PROP)

        inp = _write_sdf([failed, good], tmp_path / "in.sdf")
        out = tmp_path / "out.sdf"

        kept = ConformerRanker(
            input_path=inp,
            out_path=str(out),
            threshold=0.3,
            k=2,
            rank_by=RANK_BY_GIBBS,
        ).run()

        assert len(kept) == 1
        assert float(kept[0].GetProp(G_HARTREE_PROP)) == pytest.approx(-154.123)

        # When ALL records failed thermo, the empty-selection warning names thermo_failed.
        all_failed = _write_sdf([failed], tmp_path / "all_failed.sdf")
        out_empty = tmp_path / "out_empty.sdf"
        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.ranking"):
            res = ConformerRanker(
                input_path=all_failed,
                out_path=str(out_empty),
                threshold=0.3,
                k=1,
                rank_by=RANK_BY_GIBBS,
            ).run()
        assert res == []
        assert any("Thermo_failed" in r.getMessage() for r in caplog.records)

    def test_write_results_guards_missing_e_tot_and_clears_opposite_relative_prop(self, tmp_path):
        # Gibbs-only input (no E_tot, carries stale E_rel(kcal/mol))
        g_only = _embed_mol("CCO", "mol_0_0", seed=1, e_ev=None)
        g_only.SetProp(G_HARTREE_PROP, "-154.5")
        g_only.SetProp(T_K_PROP, "298.15")
        g_only.SetProp(E_REL_KCAL_PROP, "9.99")
        assert not g_only.HasProp(E_TOT_PROP)

        inp_g = _write_sdf([g_only], tmp_path / "g_only.sdf")
        out_g = tmp_path / "out_g.sdf"
        res_g = ConformerRanker(
            input_path=inp_g,
            out_path=str(out_g),
            threshold=0.3,
            k=1,
            rank_by=RANK_BY_GIBBS,
        ).run()
        assert len(res_g) == 1
        assert res_g[0].HasProp(G_REL_KCAL_PROP)
        assert not res_g[0].HasProp(E_REL_KCAL_PROP), "stale E_rel must be cleared in Gibbs mode"
        assert not res_g[0].HasProp(E_TOT_HARTREE_PROP)

        # Electronic ranking on a file with stale G_rel(kcal/mol)
        e_mol = _embed_mol("CCO", "mol_0_0", seed=1, e_ev=-10.0)
        e_mol.SetProp(G_REL_KCAL_PROP, "7.77")
        inp_e = _write_sdf([e_mol], tmp_path / "e_stale_g.sdf")
        out_e = tmp_path / "out_e.sdf"
        res_e = ConformerRanker(
            input_path=inp_e,
            out_path=str(out_e),
            threshold=0.3,
            k=1,
            rank_by=RANK_BY_ELECTRONIC,
        ).run()
        assert len(res_e) == 1
        assert res_e[0].HasProp(E_REL_KCAL_PROP)
        assert not res_e[0].HasProp(G_REL_KCAL_PROP), "stale G_rel must be cleared in E mode"


# ---------------------------------------------------------------------------
# THERMO-3: strip_suffixes, uniform T_K, k=1 vs k>1 Gibbs prefix consistency
# ---------------------------------------------------------------------------


class TestThermo3RankingConsistency:
    def test_strip_suffixes_false_keeps_mol_1_2_and_mol_1_3_separate(self, tmp_path):
        m1 = _embed_mol("CCO", "mol_1_2", seed=1, e_ev=-10.0)
        m2 = _embed_mol("CCCO", "mol_1_3", seed=2, e_ev=-12.0)
        inp = _write_sdf([m1, m2], tmp_path / "decoded.sdf")

        # Default strip_suffixes=True merges them under "mol" -> k=1 returns 1
        res_stripped = ConformerRanker(
            input_path=inp,
            out_path=str(tmp_path / "stripped.sdf"),
            threshold=0.3,
            k=1,
        ).run()
        assert [m.GetProp("_Name") for m in res_stripped] == ["mol"]

        # strip_suffixes=False keeps both distinct molecules intact
        res_kept = ConformerRanker(
            input_path=inp,
            out_path=str(tmp_path / "kept.sdf"),
            threshold=0.3,
            k=1,
            strip_suffixes=False,
        ).run()
        assert {m.GetProp("_Name") for m in res_kept} == {"mol_1_2", "mol_1_3"}

    @pytest.mark.parametrize("selector", [{"k": 1}, {"k": 2}, {"window": 5.0}])
    def test_gibbs_ranking_rejects_mixed_temperatures_in_one_group(self, tmp_path, selector):
        m1 = _embed_mol("CCO", "mol_0_0", seed=1, e_ev=-10.0)
        m1.SetProp(G_HARTREE_PROP, "-100.0")
        m1.SetProp(T_K_PROP, "298.15")
        m2 = _embed_mol("CCO", "mol_0_1", seed=2, e_ev=-9.8)
        m2.SetProp(G_HARTREE_PROP, "-99.9")
        m2.SetProp(T_K_PROP, "350.0")

        inp = _write_sdf([m1, m2], tmp_path / "mixed_t.sdf")
        ranker = ConformerRanker(
            input_path=inp,
            out_path=str(tmp_path / "out.sdf"),
            threshold=0.3,
            rank_by=RANK_BY_GIBBS,
            **selector,
        )
        with pytest.raises(InputValidationError, match="multiple temperatures"):
            ranker.run()

    def test_gibbs_k1_and_k2_prefix_consistency_when_duplicate_pair_swaps_e_and_g(self, tmp_path):
        """A & B are geometric duplicates within duplicate_energy_tol:
        E_A < E_B, but G_B < G_A. C is a distinct conformer with higher G.
        Both k=1 and k=2[0] must pick B (the lowest-G conformer)."""
        # Identical geometry for A and B (same seed), different for C
        a = _embed_mol("CCCCO", "mol_0_0", seed=42, e_ev=-10.004)
        a.SetProp("tag", "A")
        a.SetProp(G_HARTREE_PROP, str(-100.0000))
        a.SetProp(T_K_PROP, "298.15")

        b = _embed_mol("CCCCO", "mol_0_1", seed=42, e_ev=-10.000)
        b.SetProp("tag", "B")
        # B is 0.005 eV (~0.00018 Ha) lower in G than A (inside 0.01 eV duplicate tol)
        b.SetProp(G_HARTREE_PROP, str(-100.0000 - 0.005 / HARTREE_TO_EV))
        b.SetProp(T_K_PROP, "298.15")

        c = _embed_mol("CCCCO", "mol_0_2", seed=99, e_ev=-9.5)
        c.SetProp("tag", "C")
        c.SetProp(G_HARTREE_PROP, str(-99.5))
        c.SetProp(T_K_PROP, "298.15")

        inp = _write_sdf([a, b, c], tmp_path / "swap.sdf")
        k1 = ConformerRanker(
            input_path=inp,
            out_path=str(tmp_path / "k1.sdf"),
            threshold=0.3,
            k=1,
            rank_by=RANK_BY_GIBBS,
        ).run()
        k2 = ConformerRanker(
            input_path=inp,
            out_path=str(tmp_path / "k2.sdf"),
            threshold=0.3,
            k=2,
            rank_by=RANK_BY_GIBBS,
        ).run()

        assert [m.GetProp("tag") for m in k1] == ["B"]
        assert [m.GetProp("tag") for m in k2] == ["B", "C"]
        assert k1[0].GetProp("tag") == k2[0].GetProp("tag")


# ---------------------------------------------------------------------------
# THERMO-4 & THERMO-9: O(1) energy guard before GetBestRMS + energy_prop
# ---------------------------------------------------------------------------


class TestThermo4And9FilteringPerformanceAndEnergyProp:
    def test_sorted_cluster_breaks_early_without_calling_getbestrms(self, monkeypatch):
        """10 conformers in one wide cluster separated by 0.05 eV (> 0.01 eV tol)
        must incur ZERO GetBestRMS calls thanks to the O(1) energy guard + reverse break."""
        mols = [_embed_mol("CCO", f"m_{i}", seed=42, e_ev=-10.0 + 0.05 * i) for i in range(10)]
        calls = {"n": 0}
        real_rms = rdMolAlign.GetBestRMS

        def spy_rms(*args, **kwargs):
            calls["n"] += 1
            return real_rms(*args, **kwargs)

        monkeypatch.setattr(rdMolAlign, "GetBestRMS", spy_rms)

        res = filter_conformers(
            mols,
            rmsd_threshold=0.5,
            energy_cluster_window=1.0,  # forces all 10 into a single cluster
            energy_tol=0.01,
        )
        assert len(res.kept) == 10
        assert calls["n"] == 0, f"expected 0 GetBestRMS calls, saw {calls['n']}"

    def test_unsorted_cluster_also_skips_getbestrms_when_energy_differs(self, monkeypatch):
        m1 = _embed_mol("CCO", "m1", seed=42, e_ev=-9.0)
        m2 = _embed_mol("CCO", "m2", seed=42, e_ev=-10.0)  # unsorted descending
        calls = {"n": 0}
        real_rms = rdMolAlign.GetBestRMS

        def spy_rms(*args, **kwargs):
            calls["n"] += 1
            return real_rms(*args, **kwargs)

        monkeypatch.setattr(rdMolAlign, "GetBestRMS", spy_rms)
        kept = _filter_within_cluster([m1, m2], rmsd_threshold=0.5, energy_tol=0.01)
        assert len(kept) == 2
        assert calls["n"] == 0

    def test_filter_conformers_supports_gibbs_energy_prop(self):
        a = _embed_mol("CCO", "a", seed=42, e_ev=-10.0)
        a.SetProp(G_HARTREE_PROP, "-99.0")
        b = _embed_mol("CCCO", "b", seed=1, e_ev=-5.0)
        b.SetProp(G_HARTREE_PROP, "-100.0")

        res = filter_conformers([a, b], rmsd_threshold=0.3, energy_prop=G_HARTREE_PROP)
        assert [m.GetProp("_Name") for m in res.kept] == ["b", "a"]


# ---------------------------------------------------------------------------
# THERMO-2: Post-relaxation stereo_changed, connectivity, Converged sync
# ---------------------------------------------------------------------------


class TestThermo2PostRelaxationValidationAndConvergedSync:
    def test_do_mol_thermo_flags_stereo_changed_and_withholds_gibbs(self, monkeypatch):
        mol = _embed_mol("F[C@](Cl)(Br)I", "chiral", seed=42)
        orig_coords = mol.GetConformer().GetPositions().copy()
        # Mirror coordinates across z=0 to invert the tetrahedral center
        mirrored = orig_coords.copy()
        mirrored[:, 2] *= -1.0
        atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], mirrored)
        atoms.get_potential_energy = lambda: -10.0

        def _never_hessian(*a, **k):
            raise AssertionError("vib_hessian must not run after stereo_changed")

        monkeypatch.setattr(thermo_mod, "vib_hessian", _never_hessian)

        out = thermo_mod.do_mol_thermo(mol, atoms, adapter=None)
        assert out.GetProp(THERMO_FAILED_PROP) == "stereo_changed"
        assert out.GetProp(STEREO_CHANGED_PROP) == "True"
        assert not out.HasProp(G_HARTREE_PROP)
        np.testing.assert_allclose(out.GetConformer().GetPositions(), orig_coords)

    def test_do_mol_thermo_flags_broken_connectivity_and_withholds_gibbs(self, monkeypatch):
        mol = _embed_mol("CC", "ethane", seed=42)
        orig_coords = mol.GetConformer().GetPositions().copy()
        broken = orig_coords.copy()
        broken[0, 0] += 5.0  # dissociate C-C bond
        atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], broken)
        atoms.get_potential_energy = lambda: -10.0

        def _never_hessian(*a, **k):
            raise AssertionError("vib_hessian must not run after connectivity failure")

        monkeypatch.setattr(thermo_mod, "vib_hessian", _never_hessian)

        out = thermo_mod.do_mol_thermo(mol, atoms, adapter=None)
        assert out.GetProp(THERMO_FAILED_PROP) == "connectivity"
        assert not out.HasProp(G_HARTREE_PROP)
        np.testing.assert_allclose(out.GetConformer().GetPositions(), orig_coords)

    def test_thermo_one_record_synchronizes_converged_flag(self, monkeypatch):
        class _DummyCalc:
            def __init__(self, fmax_val):
                self._fmax = fmax_val

            def set_charge(self, q):
                pass

            def set_mult(self, m):
                pass

            def get_forces(self, atoms=None):
                f = np.zeros((len(atoms), 3))
                f[0, 0] = self._fmax
                return f

            def get_potential_energy(self, atoms=None):
                return -10.0

        # Case 1: Input had Converged=True, BFGS fails -> Converged=False + not_converged
        mol_fail = _embed_mol("O", "water_fail", seed=1)
        mol_fail.SetProp(CONVERGED_PROP, "True")
        monkeypatch.setattr(thermo_mod, "relax_to_stationary_point", lambda *a, **k: False)
        out_fail = thermo_mod._thermo_one_record(
            mol_fail,
            hessian_adapter=object(),
            calculator=_DummyCalc(fmax_val=1.0),
            device=torch.device("cpu"),
            mol_info_func=None,
            opt_tol=2e-4,
            opt_steps=10,
            low_freq_cutoff_cm=LOW_FREQUENCY_CUTOFF_CM,
        )
        assert out_fail.GetProp(THERMO_FAILED_PROP) == "not_converged"
        assert out_fail.GetProp(CONVERGED_PROP) == "False"

        # Case 2: Input had Converged=False, BFGS succeeds -> Converged=True
        mol_ok = _embed_mol("O", "water_ok", seed=1)
        mol_ok.SetProp(CONVERGED_PROP, "False")
        monkeypatch.setattr(thermo_mod, "relax_to_stationary_point", lambda *a, **k: True)
        vib = fake_vib_for(
            atoms_for(mol_ok, potential_energy=-10.0),
            [1595.0, 3657.0, 3756.0],
            (1.6, -3.2, 3.4, -3.5, 3.7, -4.1),
            "nonlinear",
        )
        monkeypatch.setattr(thermo_mod, "vib_hessian", lambda *a, **k: vib)
        out_ok = thermo_mod._thermo_one_record(
            mol_ok,
            hessian_adapter=object(),
            calculator=_DummyCalc(fmax_val=1.0),
            device=torch.device("cpu"),
            mol_info_func=None,
            opt_tol=2e-4,
            opt_steps=10,
            low_freq_cutoff_cm=LOW_FREQUENCY_CUTOFF_CM,
        )
        assert out_ok.GetProp(THERMO_FAILED_PROP) == ""
        assert out_ok.GetProp(CONVERGED_PROP) == "True"
        assert out_ok.HasProp(G_HARTREE_PROP)


# ---------------------------------------------------------------------------
# THERMO-5 & ARCH-7: CWD hijacking, fp64 reuse, set_charge, monatomic, detach, reshape
# ---------------------------------------------------------------------------


class TestThermo5AndArch7Fixes:
    def test_cwd_file_named_aimnet_does_not_pass_double_to_aimnet(self, tmp_path, monkeypatch):
        (tmp_path / "AIMNET").write_text("decoy file")
        monkeypatch.chdir(tmp_path)
        seen = {}

        def fake_create(name, device, compile_model=None, use_cache=True, double=False):
            seen["args"] = (name, compile_model, double)
            return object()

        monkeypatch.setattr(thermo_mod, "create_model", fake_create)
        thermo_mod._load_hessian_model("AIMNET", torch.device("cpu"))
        assert seen["args"] == ("AIMNET", False, False)

    def test_calc_thermo_reuses_fp64_hessian_adapter_for_ani_calculator(
        self, tmp_path, monkeypatch
    ):
        class _Fp64StubAdapter(AdapterModuleMixin, nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.zeros(1, dtype=torch.float64))
                self.forward_dtypes: list[torch.dtype] = []

            def forward(self, coords, species, charges, atom_mask=None):
                self.forward_dtypes.append(coords.dtype)
                return torch.zeros(coords.shape[0], dtype=coords.dtype), torch.zeros_like(coords)

            def analytic_hessian(self, coords, species, charges):
                n = coords.shape[1] * 3
                return torch.eye(n, dtype=torch.float64) * 2.0

        stub = _Fp64StubAdapter()
        monkeypatch.setattr(thermo_mod, "_load_hessian_model", lambda *a, **k: stub)

        def _never_second_model(*a, **k):
            raise AssertionError("ANI2xt must reuse hessian_adapter, not load a second fp32 model")

        monkeypatch.setattr(thermo_mod, "model_name2model_calculator", _never_second_model)

        inp = _write_sdf([_embed_mol("O", "water", seed=1)], tmp_path / "in.sdf")
        out = tmp_path / "out.sdf"
        thermo_mod.calc_thermo(inp, "ANI2xt", use_gpu=False, out_path=str(out))

        assert stub.forward_dtypes, "reused adapter was never called through Calculator"
        assert set(stub.forward_dtypes) == {torch.float64}

    def test_do_mol_thermo_syncs_charge_on_calculator(self, monkeypatch):
        mol = _embed_mol("[NH4+]", "ammonium", seed=42)
        atoms = atoms_for(mol, potential_energy=-5.0)
        seen = {}

        class _ChargeRecorder:
            def set_charge(self, q):
                seen["charge"] = q

            def set_mult(self, m):
                seen["mult"] = m

        atoms.calc = _ChargeRecorder()
        n_vib = 3 * mol.GetNumAtoms() - 6
        vib = fake_vib_for(
            atoms,
            [500.0 + 100.0 * i for i in range(n_vib)],
            (1.6, -3.2, 3.4, -3.5, 3.7, -4.1),
            "nonlinear",
        )
        monkeypatch.setattr(thermo_mod, "vib_hessian", lambda *a, **k: vib)

        thermo_mod.do_mol_thermo(mol, atoms, adapter=None)
        assert seen == {"charge": 1, "mult": 1}

    def test_monatomic_skips_vib_hessian(self, monkeypatch):
        mol = Chem.AddHs(Chem.MolFromSmiles("[Ar]"))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        mol.SetProp("_Name", "argon")
        atoms = atoms_for(mol, potential_energy=-1.0)

        def _never_hessian(*a, **k):
            raise AssertionError("vib_hessian must be skipped for monatomic species")

        monkeypatch.setattr(thermo_mod, "vib_hessian", _never_hessian)

        out = thermo_mod.do_mol_thermo(mol, atoms, adapter=None)
        assert out.GetProp("Thermo_linearity") == "monatomic"
        assert out.GetProp("Thermo_vib_modes") == "0"
        assert float(out.GetProp("ZPE_hartree")) == pytest.approx(0.0)
        assert out.HasProp(G_HARTREE_PROP)

    def test_calculator_detaches_forces_requiring_grad(self):
        class _GradForcesAdapter(AdapterModuleMixin, nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, coords, species, charges, atom_mask=None):
                energy = coords.pow(2).sum(dim=(1, 2))
                # Forces STILL attached to autograd graph (requires_grad=True)
                forces = -2.0 * coords
                assert forces.requires_grad
                return energy, forces

        calc = calc_mod.Calculator(_GradForcesAdapter(), device=torch.device("cpu"))
        atoms = Atoms("H2", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.74)])
        atoms.calc = calc
        forces = atoms.get_forces()
        assert forces.shape == (2, 3)

    def test_vib_hessian_handles_non_contiguous_hessian_tensor(self):
        class _NonContiguousHessianAdapter(AdapterModuleMixin):
            def analytic_hessian(self, coords, species, charges):
                n = coords.shape[1] * 3
                base = torch.eye(n, dtype=torch.double) * 2.0
                # Transpose of a non-square view / strided tensor -> non-contiguous!
                non_contig = base.reshape(coords.shape[1], 3, coords.shape[1], 3).permute(
                    2, 3, 0, 1
                )
                assert not non_contig.is_contiguous()
                return non_contig

        mol = _embed_mol("O", "water", seed=42)
        vib = vib_mod.vib_hessian(
            mol, object(), _NonContiguousHessianAdapter(), torch.device("cpu")
        )
        assert vib.get_hessian_2d().shape == (9, 9)

    def test_relax_to_stationary_point_emits_no_stdout(self, capsys):
        class _HarmonicCalc(calc_mod.Calculator):
            pass

        class _HarmonicAdapter(AdapterModuleMixin, nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1, dtype=torch.float64))

            def forward(self, coords, species, charges, atom_mask=None):
                target = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]]], dtype=coords.dtype)
                diff = coords - target
                energy = 0.5 * (diff**2).sum(dim=(1, 2))
                forces = -diff
                return energy, forces

        atoms = Atoms("H2", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.85)])
        atoms.calc = _HarmonicCalc(_HarmonicAdapter(), device=torch.device("cpu"))
        ok = thermo_mod.relax_to_stationary_point(atoms, fmax=1e-4, steps=50, name="h2")
        assert ok is True
        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# THERMO-6: Unfloored ZPE_hartree & H_hartree, floored S_hartree_per_K
# ---------------------------------------------------------------------------


def test_thermo6_unfloored_zpe_and_enthalpy_with_floored_entropy(monkeypatch):
    """A 20 cm-1 mode must NOT inflate ZPE_hartree (+0.114 kcal/mol) or low-T
    H_hartree, while STILL raising S_vib to 100 cm-1 and preserving G = H - T*S."""
    mol = probe_mol("O", "water_soft")
    atoms = atoms_for(mol, potential_energy=-10.0)
    modes = [20.0, 1595.0, 3657.0]
    vib = fake_vib_for(atoms, modes, (1.6, -3.2, 3.4, -3.5, 3.7, -4.1), "nonlinear")
    monkeypatch.setattr(thermo_mod, "vib_hessian", lambda *a, **k: vib)

    for temp_k in (50.0, 298.15):
        m_qha = Chem.Mol(mol)
        m_rrho = Chem.Mol(mol)
        thermo_mod.do_mol_thermo(m_qha, atoms, adapter=None, T=temp_k, low_freq_cutoff_cm=100.0)
        thermo_mod.do_mol_thermo(m_rrho, atoms, adapter=None, T=temp_k, low_freq_cutoff_cm=0.0)

        expected_zpe_ha = 0.5 * sum(modes) * EV_PER_WAVENUMBER * EV_TO_HARTREE
        assert float(m_qha.GetProp("ZPE_hartree")) == pytest.approx(expected_zpe_ha, rel=1e-12)
        assert float(m_qha.GetProp("H_hartree")) == pytest.approx(
            float(m_rrho.GetProp("H_hartree")), abs=1e-12
        )

        # Entropy IS lowered by raising 20 cm-1 -> 100 cm-1
        s_qha = float(m_qha.GetProp("S_hartree_per_K"))
        s_rrho = float(m_rrho.GetProp("S_hartree_per_K"))
        assert s_qha < s_rrho

        # Exact thermodynamic identity G = H - T*S
        h_qha = float(m_qha.GetProp("H_hartree"))
        g_qha = float(m_qha.GetProp(G_HARTREE_PROP))
        assert g_qha == pytest.approx(h_qha - temp_k * s_qha, abs=1e-12)
        assert m_qha.GetProp("N_raised_modes") == "1"

        # Confirm the old floored ZPE would have been higher by 0.5 * 80 cm-1
        inflated_zpe_ha = 0.5 * (100.0 + 1595.0 + 3657.0) * EV_PER_WAVENUMBER * EV_TO_HARTREE
        assert (
            inflated_zpe_ha - float(m_qha.GetProp("ZPE_hartree"))
        ) * HARTREE_TO_KCAL_PER_MOL == (
            pytest.approx(0.5 * 80.0 * EV_PER_WAVENUMBER * EV_TO_KCAL_PER_MOL, rel=1e-6)
        )


# ---------------------------------------------------------------------------
# THERMO-8: Atomic write, input order preservation, mol_info_func isolation,
#           geometry.py upfront validation & Optimization_failed preservation
# ---------------------------------------------------------------------------


class TestThermo8DurabilityOrderingAndGeometry:
    def test_write_thermo_output_is_atomic_on_mid_write_failure(self, tmp_path, monkeypatch):
        outpath = tmp_path / "thermo_out.sdf"
        mols = [_embed_mol("O", f"m{i}", seed=i + 1) for i in range(3)]
        real_write = Chem.SDWriter.write
        calls = {"n": 0}

        def failing_write(self, mol, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("disk full")
            return real_write(self, mol, *args, **kwargs)

        monkeypatch.setattr(Chem.SDWriter, "write", failing_write)
        with pytest.raises(RuntimeError, match="disk full"):
            thermo_mod._write_thermo_output(outpath, out_mols=mols, mols_failed=[])

        assert not outpath.exists()
        assert list(tmp_path.iterdir()) == [], "temp sibling leaked after failed atomic write"

    def test_calc_thermo_preserves_input_order_and_isolates_mol_info_func_errors(
        self, tmp_path, monkeypatch
    ):
        class _ZeroForceAdapter(AdapterModuleMixin, nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1, dtype=torch.float64))

            def forward(self, coords, species, charges, atom_mask=None):
                return torch.zeros(coords.shape[0], dtype=coords.dtype), torch.zeros_like(coords)

            def analytic_hessian(self, coords, species, charges):
                n = coords.shape[1] * 3
                return torch.eye(n, dtype=torch.float64) * 2.0

        # Order: [ok_0, skeleton_1 (implicit H), boom_2 (mol_info_func raises), ok_3]
        ok_0 = _embed_mol("O", "ok_0", seed=1)
        skeleton_1 = Chem.MolFromSmiles("CCO")
        AllChem.EmbedMolecule(skeleton_1, randomSeed=2)
        skeleton_1.SetProp("_Name", "skeleton_1")
        boom_2 = _embed_mol("O", "boom_2", seed=3)
        ok_3 = _embed_mol("O", "ok_3", seed=4)

        inp = _write_sdf([ok_0, skeleton_1, boom_2, ok_3], tmp_path / "mixed_order.sdf")
        out = tmp_path / "out.sdf"

        stub = _ZeroForceAdapter()
        monkeypatch.setattr(thermo_mod, "_load_hessian_model", lambda *a, **k: stub)

        def flaky_info(mol):
            name = mol.GetProp("_Name")
            if name == "boom_2":
                raise KeyError("missing custom metadata")
            return name, 298.15

        thermo_mod.calc_thermo(
            inp, "ANI2xt", mol_info_func=flaky_info, use_gpu=False, out_path=str(out)
        )

        records = [m for m in Chem.SDMolSupplier(str(out), removeHs=False) if m is not None]
        assert [m.GetProp("_Name") for m in records] == [
            "ok_0",
            "skeleton_1",
            "boom_2",
            "ok_3",
        ]
        assert records[0].GetProp(THERMO_FAILED_PROP) == ""
        assert records[0].HasProp(G_HARTREE_PROP)
        assert records[1].GetProp(THERMO_FAILED_PROP) == "implicit_hydrogens"
        assert records[2].GetProp(THERMO_FAILED_PROP) == "KeyError"
        assert not records[2].HasProp(G_HARTREE_PROP)
        assert records[3].GetProp(THERMO_FAILED_PROP) == ""
        assert records[3].HasProp(G_HARTREE_PROP)

    @pytest.mark.parametrize(
        "kwargs, expected_field",
        [
            ({"opt_steps": 0, "patience": None}, "opt_steps"),
            ({"opt_steps": -5, "patience": None}, "opt_steps"),
            ({"opt_steps": True}, "opt_steps"),
            ({"opt_tol": 0.0}, "opt_tol"),
            ({"opt_tol": -1e-3}, "opt_tol"),
            ({"opt_tol": float("nan")}, "opt_tol"),
            ({"opt_tol": float("inf")}, "opt_tol"),
            ({"opt_tol": False}, "opt_tol"),
            ({"batchsize_atoms": 0}, "batchsize_atoms"),
            ({"batchsize_atoms": True}, "batchsize_atoms"),
            ({"patience": 0}, "patience"),
            ({"patience": False}, "patience"),
        ],
    )
    def test_opt_geometry_validates_bounds_upfront_naming_the_right_field(
        self, tmp_path, kwargs, expected_field
    ):
        # Notice: path does not even need to exist because bounds are checked up front!
        missing = str(tmp_path / "does_not_exist.sdf")
        with pytest.raises(ConfigurationError, match=expected_field):
            geometry_mod.opt_geometry(missing, "ANI2xt", use_gpu=False, **kwargs)

    def test_annotate_and_rewrite_preserves_optimization_failed_records(
        self, tmp_path, monkeypatch, caplog
    ):
        good = _embed_mol("CCO", "good", seed=1, e_ev=-10.0)
        failed = _embed_mol("CCO", "nonfinite", seed=2, e_ev=None)
        failed.SetProp(CONVERGED_PROP, "False")
        failed.SetProp(OPTIMIZATION_FAILED_PROP, "non_finite_energy")
        unexplained = _embed_mol("CCO", "mystery", seed=3, e_ev=None)

        outpath = tmp_path / "opt.sdf"
        _write_sdf([good, failed, unexplained], outpath)

        with caplog.at_level(logging.WARNING, logger="Auto3D.entry.ASE.geometry"):
            geometry_mod._annotate_and_rewrite(str(outpath))

        written = [m for m in Chem.SDMolSupplier(str(outpath), removeHs=False) if m is not None]
        assert [m.GetProp("_Name") for m in written] == ["good", "nonfinite"]
        assert written[0].HasProp(E_TOT_HARTREE_PROP)
        assert written[1].GetProp(OPTIMIZATION_FAILED_PROP) == "non_finite_energy"
        assert written[1].GetProp(CONVERGED_PROP) == "False"
        assert any("Dropped 1 record(s)" in r.getMessage() for r in caplog.records)
        assert os.path.exists(outpath)
