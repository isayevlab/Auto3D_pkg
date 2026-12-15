"""Tests for L2 conformer filtering, zero-pandas conformer ranking, and tautomer selection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from helpers import make_3d_mol, make_mol_with_coords, read_sdf, write_sdf
from rdkit import Chem
from rdkit.Chem import rdMolAlign

from Auto3D.domain.filtering import (
    DropReason,
    FilterResult,
    RMSDConformerFilter,
    filter_conformers,
    validity_drop_reason,
)
from Auto3D.domain.properties import EnergyBasis, PropertyKey
from Auto3D.domain.ranking import (
    EnergyWindow,
    TopK,
    rank_conformers,
    rank_sdf,
    select_tautomers_mols,
)
from Auto3D.foundation.config import SelectionConfig
from Auto3D.foundation.constants import EV_TO_HARTREE, HARTREE_TO_KCAL_PER_MOL
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    InputValidationError,
    OutputExistsError,
)


def _clone_with(mol: Chem.Mol, *, name: str | None = None, **props: str) -> Chem.Mol:
    copy = Chem.Mol(mol)
    if name is not None:
        copy.SetProp("_Name", name)
    for k, v in props.items():
        copy.SetProp(k, v)
    return copy


# ===========================================================================
# 1. RMSDConformerFilter & ConformerFilter protocol
# ===========================================================================


class TestRMSDConformerFilter:
    def test_validity_gating_short_circuit_and_summary(self) -> None:
        ok = make_3d_mol(
            "O",
            name="ok",
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-76.0"},
        )
        unconv = _clone_with(
            ok,
            **{PropertyKey.CONVERGED: "False", PropertyKey.THERMO_FAILED: "bad"},
        )
        opt_failed = _clone_with(
            ok,
            **{PropertyKey.CONVERGED: "True", PropertyKey.OPT_FAILED: "non_finite_energy"},
        )
        thermo_bad = _clone_with(ok, **{PropertyKey.THERMO_FAILED: "transition_state"})
        stereo_bad = _clone_with(ok, **{PropertyKey.STEREO_CHANGED: "True"})
        conn_bad = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
            add_hs=False,
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-1.0"},
        )

        assert validity_drop_reason(unconv) == DropReason.UNCONVERGED
        assert validity_drop_reason(opt_failed) == DropReason.UNCONVERGED
        assert validity_drop_reason(thermo_bad) == DropReason.THERMO_FAILED
        assert validity_drop_reason(stereo_bad) == DropReason.STEREOCHEMISTRY
        assert validity_drop_reason(conn_bad) == DropReason.CONNECTIVITY

        res = filter_conformers([None, ok, unconv, opt_failed, thermo_bad, stereo_bad, conn_bad])
        assert len(res.kept) == 1
        assert res.dropped == {
            DropReason.UNPARSED: 1,
            DropReason.UNCONVERGED: 2,
            DropReason.THERMO_FAILED: 1,
            DropReason.STEREOCHEMISTRY: 1,
            DropReason.CONNECTIVITY: 1,
        }
        assert "1 unparseable" in res.summary()
        assert DropReason.UNPARSED in res.reasons

    def test_o1_energy_guard_and_reverse_early_break_skip_getbestrms(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base = make_3d_mol("CCO", name="eth", props={PropertyKey.CONVERGED: "True"})
        # Three identical geometries separated by 0.02 eV each (>= energy_tol=0.01 eV,
        # yet inside energy_cluster_window=0.1 eV so all three land in ONE cluster).
        m0 = _clone_with(base, **{PropertyKey.E_HARTREE: str(-150.0)})
        m1 = _clone_with(base, **{PropertyKey.E_HARTREE: str(-150.0 + 0.02 * EV_TO_HARTREE)})
        m2 = _clone_with(base, **{PropertyKey.E_HARTREE: str(-150.0 + 0.04 * EV_TO_HARTREE)})

        rms_calls: list[int] = []
        orig_rms = rdMolAlign.GetBestRMS

        def _spy_rms(a: Chem.Mol, b: Chem.Mol) -> float:
            rms_calls.append(1)
            return float(orig_rms(a, b))

        monkeypatch.setattr(rdMolAlign, "GetBestRMS", _spy_rms)
        flt = RMSDConformerFilter(rmsd_tol=0.3, energy_tol=0.01, energy_cluster_window=0.1)
        res = flt.filter([m0, m1, m2])
        assert len(res.kept) == 3
        assert rms_calls == []

        # Reverse early break: m_dup matches m1 (delta 0.001 eV) and triggers 1 RMS call against
        # m1, breaking immediately without ever comparing against m0 (delta 0.021 eV >= 0.01).
        m_dup = _clone_with(base, **{PropertyKey.E_HARTREE: str(-150.0 + 0.021 * EV_TO_HARTREE)})
        res2 = flt.filter([m0, m1, m_dup])
        assert len(res2.kept) == 2
        assert res2.dropped[DropReason.DUPLICATE] == 1
        assert len(rms_calls) == 1

    def test_species_key_protects_cis_trans_14_dimethylcyclohexane(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cis = make_3d_mol(
            "C[C@H]1CC[C@@H](C)CC1",
            name="dmch_0_0",
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-310.0"},
        )
        trans = make_3d_mol(
            "C[C@H]1CC[C@H](C)CC1",
            name="dmch_1_0",
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-310.0"},
        )

        rms_calls: list[int] = []

        def _spy_rms(_a: Chem.Mol, _b: Chem.Mol) -> float:
            rms_calls.append(1)
            return 0.0

        monkeypatch.setattr(rdMolAlign, "GetBestRMS", _spy_rms)
        # Even with huge rmsd_tol=100.0 and identical energies, distinct 3D species_key
        # protects cis and trans from colliding (and avoids calling GetBestRMS).
        res = RMSDConformerFilter(rmsd_tol=100.0, energy_tol=0.5).filter([cis, trans])
        assert len(res.kept) == 2
        assert rms_calls == []

    def test_non_finite_energy_falls_back_to_rmsd_only_dedup(self) -> None:
        base = make_3d_mol("CCC", name="p", props={PropertyKey.CONVERGED: "True"})
        m_nan = _clone_with(base, **{PropertyKey.E_HARTREE: "nan"})
        m_inf = _clone_with(base, **{PropertyKey.E_HARTREE: "inf"})
        m_ninf = _clone_with(base, **{PropertyKey.E_HARTREE: "-inf"})
        m_fin = _clone_with(base, **{PropertyKey.E_HARTREE: "-118.0"})

        res = filter_conformers([m_nan, m_inf, m_ninf, m_fin], rmsd_tol=0.3)
        assert len(res.kept) == 1
        assert res.dropped[DropReason.DUPLICATE] == 3

    def test_custom_conformer_filter_plugin(self) -> None:
        class _KeepEvenIndexFilter:
            def filter(
                self,
                mols: Sequence[Chem.Mol | None],
                *,
                basis: EnergyBasis = EnergyBasis.ELECTRONIC,
            ) -> FilterResult:
                del basis
                kept = [m for i, m in enumerate(mols) if m is not None and i % 2 == 0]
                dropped_n = len(mols) - len(kept)
                return FilterResult(
                    kept=kept,
                    dropped={DropReason.DUPLICATE: dropped_n} if dropped_n else {},
                )

        base = make_3d_mol("O", name="w_0_0", props={PropertyKey.CONVERGED: "True"})
        mols = [
            _clone_with(base, name="w_0_0", **{PropertyKey.E_HARTREE: "-76.03"}),
            _clone_with(base, name="w_0_1", **{PropertyKey.E_HARTREE: "-76.02"}),
            _clone_with(base, name="w_0_2", **{PropertyKey.E_HARTREE: "-76.01"}),
        ]
        res = rank_conformers(mols, TopK(3), conformer_filter=_KeepEvenIndexFilter())
        assert [float(m.GetProp(PropertyKey.E_HARTREE)) for m in res.selected] == [-76.03, -76.01]
        assert res.dropped[DropReason.DUPLICATE] == 1

        # Regression: custom ConformerFilter MUST still run under TopK(1) (never bypassed).
        calls: list[int] = []

        class _DropFirstFilter:
            def filter(
                self,
                mols: Sequence[Chem.Mol | None],
                *,
                basis: EnergyBasis = EnergyBasis.ELECTRONIC,
            ) -> FilterResult:
                del basis
                calls.append(len(mols))
                kept = [m for i, m in enumerate(mols) if m is not None and i > 0]
                return FilterResult(kept=kept, dropped={DropReason.DUPLICATE: 1})

        res_k1 = rank_conformers(
            [Chem.Mol(m) for m in mols],
            TopK(1),
            conformer_filter=_DropFirstFilter(),
        )
        assert calls == [3]
        assert len(res_k1.selected) == 1
        assert float(res_k1.selected[0].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-76.02)
        assert res_k1.dropped[DropReason.DUPLICATE] == 1


# ===========================================================================
# 2. Zero-pandas rank_conformers & rank_sdf
# ===========================================================================


class TestRanking:
    def test_selector_validation_selection_config_and_zero_window_with_2ulp_tolerance(
        self,
    ) -> None:
        for bad_k in (True, False, 0, -2, 1.5):
            bad_k_any: Any = bad_k
            with pytest.raises(ConfigurationError):
                TopK(bad_k_any)

        for bad_w in (True, -0.1, float("nan"), float("inf")):
            bad_w_any: Any = bad_w
            with pytest.raises(ConfigurationError):
                EnergyWindow(bad_w_any)

        base = make_3d_mol("CCO", name="m_0_0", props={PropertyKey.CONVERGED: "True"})
        ref_ha = -150.0
        # EnergyWindow(0.0) keeps ties at minimum (and within 2-ULP tolerance), drops higher.
        one_ulp_above = ref_ha + math.ulp(abs(ref_ha))
        clearly_above = ref_ha + 0.5 / HARTREE_TO_KCAL_PER_MOL
        m0 = _clone_with(base, name="m_0_0", **{PropertyKey.E_HARTREE: repr(ref_ha)})
        m1 = _clone_with(base, name="m_0_1", **{PropertyKey.E_HARTREE: repr(one_ulp_above)})
        m2 = _clone_with(base, name="m_0_2", **{PropertyKey.E_HARTREE: repr(clearly_above)})

        # Use pass-through filter so identical geometries test window boundary directly.
        class _PassThrough:
            def filter(
                self,
                mols: Sequence[Chem.Mol | None],
                *,
                basis: EnergyBasis = EnergyBasis.ELECTRONIC,
            ) -> FilterResult:
                del basis
                return FilterResult(kept=[m for m in mols if m is not None], dropped={})

        res0 = rank_conformers([m0, m1, m2], EnergyWindow(0.0), conformer_filter=_PassThrough())
        assert len(res0.selected) == 2
        assert res0.dropped[DropReason.ENERGY_WINDOW] == 1

        # SelectionConfig accepted directly as selector.
        res_cfg = rank_conformers(
            [Chem.Mol(m0), Chem.Mol(m1), Chem.Mol(m2)],
            SelectionConfig(window_kcal_mol=0.0),
            conformer_filter=_PassThrough(),
        )
        assert len(res_cfg.selected) == 2

        # Test exact 2-ULP tolerance at nonzero window boundary.
        win_kcal = 2.0
        at_boundary = ref_ha + win_kcal / HARTREE_TO_KCAL_PER_MOL + math.ulp(abs(ref_ha))
        over_boundary = ref_ha + (win_kcal + 0.05) / HARTREE_TO_KCAL_PER_MOL
        m_b0 = _clone_with(base, name="m_0_0", **{PropertyKey.E_HARTREE: repr(ref_ha)})
        m_b1 = _clone_with(base, name="m_0_1", **{PropertyKey.E_HARTREE: repr(at_boundary)})
        m_b2 = _clone_with(base, name="m_0_2", **{PropertyKey.E_HARTREE: repr(over_boundary)})
        res_w = rank_conformers(
            [m_b0, m_b1, m_b2], EnergyWindow(win_kcal), conformer_filter=_PassThrough()
        )
        assert len(res_w.selected) == 2
        assert res_w.dropped[DropReason.ENERGY_WINDOW] == 1

    def test_gibbs_thermo_failed_preskip_temp_mismatch_k1_prefix_and_rel_clearing(self) -> None:
        base = make_3d_mol("O", name="mol_0_0", props={PropertyKey.CONVERGED: "True"})
        # Failed thermo record has NO g_hartree -> pre-skipped cleanly without raising!
        failed = _clone_with(
            base,
            name="mol_0_0",
            **{PropertyKey.THERMO_FAILED: "not_converged", PropertyKey.E_HARTREE: "-76.0"},
        )
        # Lowest g_hartree has stereo_changed=True -> skipped by both k=1 and k>1!
        stereo_bad = _clone_with(
            base,
            name="mol_0_1",
            **{
                PropertyKey.G_HARTREE: "-76.50",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.STEREO_CHANGED: "True",
                PropertyKey.E_REL_KCAL_MOL: "9.9",
            },
        )
        best_valid = _clone_with(
            base,
            name="mol_0_2",
            **{
                PropertyKey.G_HARTREE: "-76.40",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.E_REL_KCAL_MOL: "1.23",
            },
        )
        second_valid = _clone_with(
            base,
            name="mol_0_3",
            **{
                PropertyKey.G_HARTREE: "-76.30",
                PropertyKey.TEMPERATURE_K: "298.15",
                PropertyKey.E_REL_KCAL_MOL: "5.67",
            },
        )

        res_k1 = rank_conformers(
            [
                Chem.Mol(failed),
                Chem.Mol(stereo_bad),
                Chem.Mol(best_valid),
                Chem.Mol(second_valid),
            ],
            TopK(1),
            basis=EnergyBasis.GIBBS,
        )
        res_k2 = rank_conformers(
            [
                Chem.Mol(failed),
                Chem.Mol(stereo_bad),
                Chem.Mol(best_valid),
                Chem.Mol(second_valid),
            ],
            TopK(2),
            basis=EnergyBasis.GIBBS,
        )
        assert len(res_k1.selected) == 1
        assert len(res_k2.selected) == 2
        assert res_k1.selected[0].GetProp(PropertyKey.G_HARTREE) == "-76.40"
        assert res_k2.selected[0].GetProp(PropertyKey.G_HARTREE) == res_k1.selected[0].GetProp(
            PropertyKey.G_HARTREE
        )
        assert res_k1.dropped[DropReason.THERMO_FAILED] == 1
        assert res_k1.dropped[DropReason.STEREOCHEMISTRY] == 1

        # Opposite relative-energy prop (e_rel_kcal_mol) is cleared under GIBBS; g_rel_kcal_mol is stamped.
        assert res_k1.selected[0].HasProp(PropertyKey.G_REL_KCAL_MOL)
        assert not res_k1.selected[0].HasProp(PropertyKey.E_REL_KCAL_MOL)
        assert res_k1.selected[0].GetProp("_Name") == "mol"

        # Gibbs temperature_k mismatch raises InputValidationError.
        t_mismatch = _clone_with(second_valid, **{PropertyKey.TEMPERATURE_K: "350.0"})
        with pytest.raises(InputValidationError, match="multiple temperatures"):
            rank_conformers([Chem.Mol(best_valid), t_mismatch], TopK(2), basis=EnergyBasis.GIBBS)

    def test_strip_suffixes_false_and_rank_sdf_atomic(self, tmp_path: Path) -> None:
        base = make_3d_mol("O", name="mol_1_2", props={PropertyKey.CONVERGED: "True"})
        m1 = _clone_with(
            base,
            name="mol_1_2",
            **{PropertyKey.E_HARTREE: "-76.1", PropertyKey.G_REL_KCAL_MOL: "0.5"},
        )
        m2 = _clone_with(
            base,
            name="mol_1_3",
            **{PropertyKey.E_HARTREE: "-76.2", PropertyKey.G_REL_KCAL_MOL: "0.5"},
        )

        # strip_suffixes=False keeps mol_1_2 and mol_1_3 as distinct groups.
        res_no_strip = rank_conformers([Chem.Mol(m1), Chem.Mol(m2)], TopK(1), strip_suffixes=False)
        assert [m.GetProp("_Name") for m in res_no_strip.selected] == ["mol_1_2", "mol_1_3"]
        # Opposite g_rel_kcal_mol prop cleared under ELECTRONIC.
        assert all(not m.HasProp(PropertyKey.G_REL_KCAL_MOL) for m in res_no_strip.selected)
        assert all(m.HasProp(PropertyKey.E_REL_KCAL_MOL) for m in res_no_strip.selected)

        # rank_sdf atomic write + overwrite & input guards.
        in_sdf = write_sdf(tmp_path / "in.sdf", [m1, m2])
        out_sdf = tmp_path / "out.sdf"
        with pytest.raises(InputValidationError):
            rank_sdf(in_sdf, in_sdf, TopK(1))

        sdf_res = rank_sdf(in_sdf, out_sdf, TopK(1), strip_suffixes=True)
        assert len(sdf_res.selected) == 1
        written = read_sdf(out_sdf)
        assert len(written) == 1
        assert written[0].GetProp("_Name") == "mol"
        assert float(written[0].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-76.2)

        with pytest.raises(OutputExistsError):
            rank_sdf(in_sdf, out_sdf, TopK(1), overwrite=False)
        rank_sdf(in_sdf, out_sdf, TopK(1), overwrite=True)

        # Decoded user IDs ending in _<int>_<int> (with distinct PropertyKey.ID) stay distinct.
        c12 = make_3d_mol(
            "O",
            name="cmpd_1_2",
            props={
                PropertyKey.ID: "cmpd_1_2_0_0",
                PropertyKey.E_HARTREE: "-76.1",
                PropertyKey.CONVERGED: "True",
            },
        )
        c34 = make_3d_mol(
            "C",
            name="cmpd_3_4",
            props={
                PropertyKey.ID: "cmpd_3_4_0_0",
                PropertyKey.E_HARTREE: "-40.2",
                PropertyKey.CONVERGED: "True",
            },
        )
        res_distinct = rank_conformers([c12, c34], TopK(1), strip_suffixes=True)
        assert [m.GetProp("_Name") for m in res_distinct.selected] == ["cmpd_1_2", "cmpd_3_4"]


# ===========================================================================
# 3. Zero-pandas select_tautomers_mols (electronic & Gibbs)
# ===========================================================================


class TestTautomerSelection:
    def test_distinct_tautomer_collapse_2pyridone_and_2hydroxypyridine(self) -> None:
        pyridone = make_3d_mol(
            "O=c1cccc[nH]1", name="pyr@taut1", props={PropertyKey.CONVERGED: "True"}
        )
        hydroxy = make_3d_mol("Oc1ccccn1", name="pyr@taut2", props={PropertyKey.CONVERGED: "True"})

        # 3 conformers of 2-pyridone all lower in energy than 3 conformers of 2-hydroxypyridine.
        # TopK(2) MUST keep 1 best conformer of EACH distinct tautomer (not 2 of 2-pyridone)!
        mols = [
            _clone_with(
                pyridone, **{PropertyKey.E_HARTREE: "-320.10", PropertyKey.E_REL_KCAL_MOL: "0.0"}
            ),
            _clone_with(
                pyridone, **{PropertyKey.E_HARTREE: "-320.09", PropertyKey.E_REL_KCAL_MOL: "6.2"}
            ),
            _clone_with(
                pyridone, **{PropertyKey.E_HARTREE: "-320.08", PropertyKey.E_REL_KCAL_MOL: "12.5"}
            ),
            _clone_with(
                hydroxy, **{PropertyKey.E_HARTREE: "-320.05", PropertyKey.E_REL_KCAL_MOL: "0.0"}
            ),
            _clone_with(
                hydroxy, **{PropertyKey.E_HARTREE: "-320.04", PropertyKey.E_REL_KCAL_MOL: "6.2"}
            ),
            _clone_with(
                hydroxy, **{PropertyKey.E_HARTREE: "-320.03", PropertyKey.E_REL_KCAL_MOL: "12.5"}
            ),
        ]
        selected = select_tautomers_mols(mols, TopK(2))
        assert len(selected) == 2
        assert [float(m.GetProp(PropertyKey.E_HARTREE)) for m in selected] == [-320.10, -320.05]
        # Distinct canonical SMILES confirm both tautomers survived.
        smiles = [Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=False) for m in selected]
        assert len(set(smiles)) == 2
        assert all(m.GetProp("_Name") == "pyr" for m in selected)
        assert all(not m.HasProp(PropertyKey.E_REL_KCAL_MOL) for m in selected)
        assert float(selected[0].GetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL)) == 0.0
        assert math.isclose(
            float(selected[1].GetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL)),
            0.05 * HARTREE_TO_KCAL_PER_MOL,
            rel_tol=1e-12,
        )

    def test_select_tautomers_with_gibbs_basis_and_temperature_guard(self) -> None:
        pyridone = make_3d_mol(
            "O=c1cccc[nH]1",
            name="pyr@taut1",
            props={
                PropertyKey.CONVERGED: "True",
                PropertyKey.E_HARTREE: "-320.10",
                PropertyKey.G_HARTREE: "-320.02",
                PropertyKey.TEMPERATURE_K: "298.15",
            },
        )
        hydroxy = make_3d_mol(
            "Oc1ccccn1",
            name="pyr@taut2",
            props={
                PropertyKey.CONVERGED: "True",
                PropertyKey.E_HARTREE: "-320.05",
                PropertyKey.G_HARTREE: "-320.04",  # Lower Gibbs than pyridone!
                PropertyKey.TEMPERATURE_K: "298.15",
            },
        )
        failed_taut = _clone_with(
            hydroxy,
            name="pyr@taut3",
            **{PropertyKey.THERMO_FAILED: "transition_state", PropertyKey.G_HARTREE: "-320.99"},
        )

        selected = select_tautomers_mols(
            [Chem.Mol(pyridone), Chem.Mol(hydroxy), failed_taut],
            SelectionConfig(top_k=2),
            basis=EnergyBasis.GIBBS,
        )
        assert len(selected) == 2
        # Ranked by g_hartree: hydroxy (-320.04) first, pyridone (-320.02) second; failed skipped.
        assert [float(m.GetProp(PropertyKey.G_HARTREE)) for m in selected] == [-320.04, -320.02]
        assert float(selected[0].GetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL)) == 0.0
        assert math.isclose(
            float(selected[1].GetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL)),
            (-320.02 - (-320.04)) * HARTREE_TO_KCAL_PER_MOL,
            rel_tol=1e-12,
        )

        # Mismatched temperature_k under GIBBS raises InputValidationError.
        bad_temp = _clone_with(hydroxy, **{PropertyKey.TEMPERATURE_K: "350.0"})
        with pytest.raises(InputValidationError, match="multiple temperatures"):
            select_tautomers_mols([Chem.Mol(pyridone), bad_temp], TopK(2), basis=EnergyBasis.GIBBS)

    def test_partitioning_by_formula_charge_mult_and_input_order_preservation(self) -> None:
        # Two separate base IDs ("second", "first") to verify input order preservation,
        # plus records under "second" with different charge and multiplicity.
        s_neutral = make_3d_mol(
            "O=c1cccc[nH]1",
            name="second@taut1",
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-320.0"},
        )
        s_cation = make_3d_mol(
            "O=c1cccc[nH2+]1",
            name="second@taut2",
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-320.5"},
        )
        s_triplet = make_3d_mol(
            "O=c1cccc[nH]1",
            name="second@taut3",
            props={
                PropertyKey.CONVERGED: "True",
                PropertyKey.E_HARTREE: "-319.8",
                PropertyKey.MULTIPLICITY: "3",
            },
        )
        first_mol = make_3d_mol(
            "CCO",
            name="first@taut1",
            props={PropertyKey.CONVERGED: "True", PropertyKey.E_HARTREE: "-155.0"},
        )
        unconv = _clone_with(first_mol, **{PropertyKey.CONVERGED: "False"})

        selected = select_tautomers_mols(
            [s_neutral, s_cation, s_triplet, first_mol, unconv, None], TopK(1)
        )
        # All 3 distinct (formula, charge, mult) partitions of "second" kept, followed by "first".
        assert [m.GetProp("_Name") for m in selected] == ["second", "second", "second", "first"]
        assert all(float(m.GetProp(PropertyKey.TAUTOMER_REL_KCAL_MOL)) == 0.0 for m in selected)

    def test_select_tautomers_rejects_stereo_changed_and_broken_connectivity_without_mutating(
        self,
    ) -> None:
        pyridone = make_3d_mol(
            "O=c1cccc[nH]1",
            name="pyr@taut1",
            props={
                PropertyKey.CONVERGED: "True",
                PropertyKey.E_HARTREE: "-320.10",
                PropertyKey.E_REL_KCAL_MOL: "1.0",
            },
        )
        hydroxy = make_3d_mol(
            "Oc1ccccn1",
            name="pyr@taut2",
            props={
                PropertyKey.CONVERGED: "True",
                PropertyKey.E_HARTREE: "-320.05",
                PropertyKey.E_REL_KCAL_MOL: "2.5",
            },
        )
        stereo_bad = _clone_with(
            pyridone,
            name="pyr@taut3",
            **{
                PropertyKey.E_HARTREE: "-320.50",
                PropertyKey.E_REL_KCAL_MOL: "0.0",
                PropertyKey.STEREO_CHANGED: "True",
            },
        )
        # Broken connectivity: stretch H2 bond well beyond 1.25x covalent length.
        broken = make_mol_with_coords(
            "[H][H]",
            [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            add_hs=False,
            name="pyr@taut4",
            props={
                PropertyKey.CONVERGED: "True",
                PropertyKey.E_HARTREE: "-320.40",
                PropertyKey.E_REL_KCAL_MOL: "0.5",
            },
        )

        selected = select_tautomers_mols([stereo_bad, broken, pyridone, hydroxy], TopK(1))
        assert len(selected) == 1
        assert float(selected[0].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-320.10)
        assert selected[0].GetProp("_Name") == "pyr"
        assert not selected[0].HasProp(PropertyKey.E_REL_KCAL_MOL)

        # Unselected valid & rejected input molecules must NOT be mutated!
        assert hydroxy.GetProp("_Name") == "pyr@taut2"
        assert hydroxy.GetProp(PropertyKey.E_REL_KCAL_MOL) == "2.5"
        assert not hydroxy.HasProp(PropertyKey.TAUTOMER_REL_KCAL_MOL)
        assert stereo_bad.GetProp(PropertyKey.E_REL_KCAL_MOL) == "0.0"
        assert broken.GetProp(PropertyKey.E_REL_KCAL_MOL) == "0.5"
