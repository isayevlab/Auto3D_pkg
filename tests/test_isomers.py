"""Tests for L3 isomer and tautomer backends: registries, RDKit backends, and mocked OpenEye."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import make_3d_mol, make_mol, read_sdf, write_sdf, write_smi
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Geometry import Point3D

from Auto3D.domain.geometry import MIN_ATOM_DISTANCE, min_pairwise_distance
from Auto3D.domain.stereo import assign_pnictogen_tags, species_key
from Auto3D.engines.isomers import omega as omega_mod
from Auto3D.engines.isomers import registry as iso_registry_mod
from Auto3D.engines.isomers import tautomer_oechem as oechem_mod
from Auto3D.engines.isomers.omega import OmegaIsomerBackend
from Auto3D.engines.isomers.protocols import IsomerBackend, TautomerBackend
from Auto3D.engines.isomers.rdkit import RDKitIsomerBackend
from Auto3D.engines.isomers.registry import (
    create_isomer_backend,
    create_tautomer_backend,
    list_isomer_backends,
    list_tautomer_backends,
    register_isomer_backend,
    register_tautomer_backend,
    unregister_isomer_backend,
    unregister_tautomer_backend,
)
from Auto3D.engines.isomers.tautomer_oechem import OEChemTautomerBackend
from Auto3D.engines.isomers.tautomer_rdkit import RDKitTautomerBackend
from Auto3D.foundation.config import IsomerConfig, TautomerConfig
from Auto3D.foundation.constants import DEFAULT_RMSD_TOL
from Auto3D.foundation.events import EventSink, ItemProgressEvent, RunEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError, DependencyError
from Auto3D.foundation.properties import PropertyKey
from Auto3D.foundation.registry import Registry
from Auto3D.io.records import MolRecord
from Auto3D.io.smi import iter_smi_records

# ===========================================================================
# 1. ISOMER_BACKENDS & TAUTOMER_BACKENDS plugin registration & dispatch
# ===========================================================================


class _DummyIsomerBackend:
    name: str = "dummy_iso"

    def preflight(self, config: IsomerConfig) -> None:
        del config

    def generate(
        self,
        records: Sequence[MolRecord],
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
        on_event: EventSink | None = None,
    ) -> Iterator[MolRecord]:
        del config, rmsd_tol, on_event
        for idx, rec in enumerate(records):
            copy = Chem.Mol(rec.mol)
            conf_name = f"{rec.name}_0_0"
            copy.SetProp("_Name", conf_name)
            copy.SetProp(PropertyKey.ID, conf_name)
            yield MolRecord(mol=copy, name=conf_name, index=idx)

    def run_file(
        self,
        input_path: Path,
        output_path: Path,
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
        on_event: EventSink | None = None,
    ) -> Path:
        del input_path, config, rmsd_tol, on_event
        output_path.write_text("", encoding="utf-8")
        return output_path


class _DummyTautomerBackend:
    name: str = "dummy_taut"

    def preflight(self, config: TautomerConfig) -> None:
        del config

    def enumerate(
        self,
        mol: Chem.Mol,
        config: TautomerConfig,
        *,
        name: str = "",
        expand_cleared_stereo: bool = False,
        on_event: EventSink | None = None,
    ) -> list[Chem.Mol]:
        del config, name, expand_cleared_stereo, on_event
        return [Chem.Mol(mol)]

    def run_file(
        self,
        input_path: Path,
        output_path: Path,
        config: TautomerConfig,
        *,
        expand_cleared_stereo: bool = False,
        on_event: EventSink | None = None,
    ) -> Path:
        del input_path, config, expand_cleared_stereo, on_event
        output_path.write_text("", encoding="utf-8")
        return output_path


class TestBackendRegistries:
    def test_builtin_and_custom_plugin_dispatch_replace_and_unregister(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert "rdkit" in list_isomer_backends()
        assert "omega" in list_isomer_backends()
        assert "rdkit" in list_tautomer_backends()
        assert "oechem" in list_tautomer_backends()

        assert isinstance(create_isomer_backend("RDKIT"), RDKitIsomerBackend)
        assert isinstance(create_isomer_backend("omega"), OmegaIsomerBackend)
        assert isinstance(create_tautomer_backend("RDKIT"), RDKitTautomerBackend)
        assert isinstance(create_tautomer_backend("oechem"), OEChemTautomerBackend)

        with pytest.raises(ConfigurationError):
            create_isomer_backend("nonexistent")
        with pytest.raises(ConfigurationError):
            create_tautomer_backend("nonexistent")

        # Register, replace, and unregister custom plugins on isolated registries.
        iso_reg: Registry[Any, str | None] = Registry("isomer backend", case_insensitive=True)
        taut_reg: Registry[Any, str | None] = Registry("tautomer backend", case_insensitive=True)
        monkeypatch.setattr(iso_registry_mod, "ISOMER_BACKENDS", iso_reg)
        monkeypatch.setattr(iso_registry_mod, "TAUTOMER_BACKENDS", taut_reg)

        register_isomer_backend("custom_iso", _DummyIsomerBackend, aliases=("ciso",))
        register_tautomer_backend("custom_taut", _DummyTautomerBackend, aliases=("ctaut",))

        iso_be = create_isomer_backend("CISO")
        taut_be = create_tautomer_backend("CTAUT")
        assert isinstance(iso_be, IsomerBackend)
        assert isinstance(taut_be, TautomerBackend)

        out = list(iso_be.generate([MolRecord(mol=make_mol("O"), name="w")], IsomerConfig()))
        assert [r.name for r in out] == ["w_0_0"]
        assert len(taut_be.enumerate(make_mol("O"), TautomerConfig())) == 1

        # replace=True and unregister cleanly update registries.
        register_isomer_backend("custom_iso", _DummyIsomerBackend, aliases=("ciso2",), replace=True)
        assert isinstance(create_isomer_backend("ciso2"), _DummyIsomerBackend)
        assert unregister_isomer_backend("ciso2") is True
        assert unregister_isomer_backend("custom_iso") is False

        register_tautomer_backend(
            "custom_taut", _DummyTautomerBackend, aliases=("ctaut2",), replace=True
        )
        assert isinstance(create_tautomer_backend("ctaut2"), _DummyTautomerBackend)
        assert unregister_tautomer_backend("ctaut2") is True
        assert unregister_tautomer_backend("custom_taut") is False

        # Reject bare string aliases ("bar") and non-string names with ConfigurationError.
        bad_alias: Any = "bar"
        bad_name: Any = 42
        with pytest.raises(ConfigurationError, match="sequence of strings"):
            register_isomer_backend("iso_bad_alias", _DummyIsomerBackend, aliases=bad_alias)
        with pytest.raises(ConfigurationError, match="sequence of strings"):
            register_tautomer_backend("taut_bad_alias", _DummyTautomerBackend, aliases=bad_alias)
        with pytest.raises(ConfigurationError, match="must be a string"):
            register_isomer_backend(bad_name, _DummyIsomerBackend)
        with pytest.raises(ConfigurationError, match="must be a string"):
            register_tautomer_backend(bad_name, _DummyTautomerBackend)
        with pytest.raises(ConfigurationError, match="must be a string"):
            create_isomer_backend(bad_name)
        with pytest.raises(ConfigurationError, match="must be a string"):
            create_tautomer_backend(bad_name)
        with pytest.raises(ConfigurationError, match="must be a string"):
            unregister_isomer_backend(bad_name)
        with pytest.raises(ConfigurationError, match="must be a string"):
            unregister_tautomer_backend(bad_name)


# ===========================================================================
# 2. RDKitIsomerBackend (in-memory, .smi, .sdf, 3D P(III), clash relief, zero temps)
# ===========================================================================


class TestRDKitIsomerBackend:
    def test_in_memory_generate_naming_clash_relief_options_and_events(self) -> None:
        backend = RDKitIsomerBackend()
        cfg = IsomerConfig(enumerate_stereo=True, max_conformers=3, threads=1, parallel=False)
        backend.preflight(cfg)

        # Unknown backend options are rejected.
        with pytest.raises(ConfigurationError, match="unknown option"):
            backend.preflight(IsomerConfig(backend="rdkit", options={"unsupported": True}))

        # Tartaric acid (2 enantiomer-deduped diastereomers) + dummy atom (skipped).
        records = [
            MolRecord(mol=make_mol("O=C(O)C(O)C(O)C(=O)O", name="tart"), name="tart", index=0),
            MolRecord(mol=make_mol("*C", name="dummy"), name="dummy", index=1),
        ]
        events: list[RunEvent] = []
        results = list(backend.generate(records, cfg, rmsd_tol=0.3, on_event=events.append))
        assert len(results) >= 2

        item_evs = [ev for ev in events if isinstance(ev, ItemProgressEvent)]
        assert len(item_evs) == 2  # 2 surviving diastereomers of tartaric acid
        assert all(ev.stage is StageId.ISOMERS for ev in item_evs)
        assert item_evs[-1].completed == 2 and item_evs[-1].succeeded == 2

        isomer_indices: set[str] = set()
        name_re = re.compile(r"^tart_(\d+)_(\d+)$")
        for rec in results:
            match = name_re.fullmatch(rec.name)
            assert match is not None
            isomer_indices.add(match.group(1))
            assert rec.mol.GetProp("_Name") == rec.name
            assert rec.mol.GetProp(PropertyKey.ID) == rec.name
            assert rec.mol.GetNumConformers() == 1
            assert rec.mol.GetConformer().GetId() == 0

            # Every surviving conformer passed clash relief (non-bonded >= 0.9 A).
            bonded = {
                frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in rec.mol.GetBonds()
            }
            pts = np.asarray(rec.mol.GetConformer().GetPositions(), dtype=np.float64)
            assert min_pairwise_distance(pts, exclude=bonded) >= MIN_ATOM_DISTANCE

        # Both diastereomers (chiral pair collapsed + meso) are enumerated.
        assert isomer_indices == {"0", "1"}

    def test_smi_and_sdf_run_file_3d_pnictogen_preservation_and_zero_temp_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        backend = RDKitIsomerBackend()
        cfg = IsomerConfig(enumerate_stereo=True, max_conformers=2, threads=1, parallel=False)

        # 1. .smi path: uniform <species>_<isomer>_<conformer> naming, zero temp files/rdk_tmp.
        smi_in = write_smi(tmp_path / "ligs.smi", [("C[C@H](F)Cl", "chiral"), ("CCO", "eth")])
        out_dir = tmp_path / "out_smi"
        smi_out = backend.run_file(smi_in, out_dir / "confs.sdf", cfg)
        mols_smi = read_sdf(smi_out)
        assert len(mols_smi) >= 2
        for m in mols_smi:
            assert re.fullmatch(r"^(chiral|eth)_\d+_\d+$", m.GetProp("_Name"))
            assert m.GetProp(PropertyKey.ID) == m.GetProp("_Name")
        assert sorted(p.name for p in out_dir.iterdir()) == ["confs.sdf"]
        assert not (tmp_path / "rdk_tmp").exists()
        assert not (out_dir / "rdk_tmp").exists()

        # 2. .sdf path with 3D pyramidal P(III): stereo configuration preserved!
        phos_a = make_3d_mol("CP(F)Cl", name="phos_a", seed=42)
        Chem.AssignStereochemistryFrom3D(phos_a)
        assign_pnictogen_tags(phos_a)
        key_a = species_key(phos_a)

        phos_b = Chem.Mol(phos_a)
        phos_b.SetProp("_Name", "phos_b")
        cf = phos_b.GetConformer()
        for idx in range(phos_b.GetNumAtoms()):
            pt = cf.GetAtomPosition(idx)
            cf.SetAtomPosition(idx, Point3D(-pt.x, pt.y, pt.z))
        Chem.AssignStereochemistryFrom3D(phos_b)
        assign_pnictogen_tags(phos_b)
        key_b = species_key(phos_b)
        assert key_a != key_b

        sdf_in = write_sdf(tmp_path / "p3.sdf", [phos_a, phos_b])
        sdf_out_dir = tmp_path / "out_sdf"
        cfg_no_enum = IsomerConfig(
            enumerate_stereo=False, max_conformers=2, threads=1, parallel=False
        )
        sdf_out = backend.run_file(sdf_in, sdf_out_dir / "p3_confs.sdf", cfg_no_enum)
        mols_sdf = read_sdf(sdf_out)
        keys_a = {species_key(m) for m in mols_sdf if m.GetProp("_Name").startswith("phos_a_0_")}
        keys_b = {species_key(m) for m in mols_sdf if m.GetProp("_Name").startswith("phos_b_0_")}
        assert keys_a == {key_a}
        assert keys_b == {key_b}
        assert sorted(p.name for p in sdf_out_dir.iterdir()) == ["p3_confs.sdf"]


# ===========================================================================
# 3. RDKitTautomerBackend (cyclic + conjugated stereo, atomic @tautN .smi)
# ===========================================================================


class TestRDKitTautomerBackend:
    def test_cyclic_and_conjugated_stereo_atomic_taut_smi_and_events(self, tmp_path: Path) -> None:
        backend = RDKitTautomerBackend()
        cfg = TautomerConfig(enabled=True, backend="rdkit")
        backend.preflight(cfg)

        with pytest.raises(ConfigurationError, match="unknown option"):
            backend.preflight(TautomerConfig(enabled=True, backend="rdkit", options={"bad": 1}))

        # Cyclic 2,3,4,5-tetrahydroxycyclohexanone preserves 1-H reachable stereo and clears
        # unreachable ring-migrated stereo.
        thc = make_mol("O=C1[C@@H](O)[C@H](O)[C@@H](O)[C@H](O)C1", name="thc")
        tauts_thc = backend.enumerate(thc, cfg, name="thc")
        thc_smiles = {Chem.MolToSmiles(m) for m in tauts_thc}
        assert "OC1=C(O)[C@H](O)[C@@H](O)[C@H](O)C1" in thc_smiles
        assert "O=C1C(O)CC(O)C(O)C1O" in thc_smiles

        # Conjugated ketone-diene preserves untouched remote E,E double-bond stereochemistry.
        conj = make_mol("CC(=O)/C=C/C=C/C", name="conj")
        tauts_conj = backend.enumerate(conj, cfg, name="conj")
        assert len(tauts_conj) >= 2
        # Enol on terminal methyl (C=C(O)/C=C/C=C/C) keeps both E double bonds intact.
        conj_smiles = {Chem.MolToSmiles(m) for m in tauts_conj}
        assert "C=C(O)/C=C/C=C/C" in conj_smiles

        # run_file writes atomic @tautN .smi output, skips unparseable SMILES lines, and emits events.
        smi_in = write_smi(
            tmp_path / "taut_in.smi",
            [("O=c1cccc[nH]1", "pyr"), ("not_valid_smiles", "bad"), ("CC(=O)/C=C/C=C/C", "conj")],
        )
        events: list[RunEvent] = []
        smi_out = backend.run_file(
            smi_in, tmp_path / "sub" / "taut_out.smi", cfg, on_event=events.append
        )
        assert smi_out.exists()
        recs = list(iter_smi_records(smi_out))
        pyr_recs = [r for r in recs if r.name.startswith("pyr@taut")]
        conj_recs = [r for r in recs if r.name.startswith("conj@taut")]
        assert len(pyr_recs) >= 2
        assert len(conj_recs) >= 2
        # All @tautN IDs are unique.
        assert len({r.name for r in recs}) == len(recs)

        item_evs = [ev for ev in events if isinstance(ev, ItemProgressEvent)]
        assert len(item_evs) == 3
        assert all(ev.stage is StageId.TAUTOMERS for ev in item_evs)
        assert item_evs[-1].completed == 3
        assert item_evs[-1].succeeded == 2
        assert item_evs[-1].skipped == 1

    def test_rdkit_tautomer_explicit_h_valence_formula_and_stereo_preservation(self) -> None:
        backend = RDKitTautomerBackend()
        cfg = TautomerConfig(backend="rdkit", enabled=True)

        # 1. Explicit-H acetone: zero pentavalent carbons, exact C3H6O formula.
        acetone_base = Chem.MolFromSmiles("CC(=O)C")
        assert acetone_base is not None
        acetone_h = Chem.AddHs(acetone_base)
        expected_acetone_formula = rdMolDescriptors.CalcMolFormula(acetone_base)
        acetone_tauts = backend.enumerate(acetone_h, cfg, name="acetone")
        assert len(acetone_tauts) >= 2
        for taut in acetone_tauts:
            Chem.SanitizeMol(Chem.Mol(taut))
            assert all(
                atom.GetTotalValence() <= 4 for atom in taut.GetAtoms() if atom.GetAtomicNum() == 6
            )
            assert rdMolDescriptors.CalcMolFormula(taut) == expected_acetone_formula

        # 2. Explicit-H chiral 3-methylpentan-2-one: exact C6H12O formula, zero pentavalent C,
        # and untouched chiral center preserved on ketone and terminal enol.
        chiral_base = Chem.MolFromSmiles("CC[C@@H](C)C(=O)C")
        assert chiral_base is not None
        chiral_h = Chem.AddHs(chiral_base)
        expected_chiral_formula = rdMolDescriptors.CalcMolFormula(chiral_base)
        chiral_tauts = backend.enumerate(chiral_h, cfg, name="chiral_ketone")
        assert len(chiral_tauts) >= 2
        chiral_smiles: set[str] = set()
        for taut in chiral_tauts:
            Chem.SanitizeMol(Chem.Mol(taut))
            assert all(
                atom.GetTotalValence() <= 4 for atom in taut.GetAtoms() if atom.GetAtomicNum() == 6
            )
            assert rdMolDescriptors.CalcMolFormula(taut) == expected_chiral_formula
            chiral_smiles.add(Chem.MolToSmiles(Chem.RemoveHs(taut), isomericSmiles=True))
        # Input ketone and terminal methyl enol both retain the [C@@H] stereocenter.
        assert Chem.MolToSmiles(chiral_base, isomericSmiles=True) in chiral_smiles
        terminal_enol = Chem.MolFromSmiles("CC[C@@H](C)C(=C)O")
        assert terminal_enol is not None
        assert Chem.MolToSmiles(terminal_enol, isomericSmiles=True) in chiral_smiles


# ===========================================================================
# 4. Mocked OmegaIsomerBackend & OEChemTautomerBackend
# ===========================================================================


class _FakeOEMol:
    def __init__(self, rd_mol: Chem.Mol | None = None, smiles: str = "", title: str = "") -> None:
        self.rd_mol = rd_mol
        self.smiles = smiles
        self._title = title
        self._confs: list[_FakeOEMol] = [self]

    def GetTitle(self) -> str:  # noqa: N802
        return self._title

    def SetTitle(self, title: str) -> None:  # noqa: N802
        self._title = title
        if self.rd_mol is not None:
            self.rd_mol.SetProp("_Name", title)

    def GetActive(self) -> _FakeOEMol:  # noqa: N802
        return self

    def GetConfs(self) -> list[_FakeOEMol]:  # noqa: N802
        return self._confs


class _FakeOEStream:
    def __init__(self, *, is_output: bool, close_log: list[str]) -> None:
        self._is_output = is_output
        self._close_log = close_log
        self.path: Path | None = None
        self.closed = False
        self.written: list[_FakeOEMol] = []

    def open(self, path: str) -> bool:
        self.path = Path(path)
        return True

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._close_log.append("ofs" if self._is_output else "ifs")
        if self._is_output and self.path is not None:
            if self.path.suffix.lower() == ".sdf":
                mols = [m.rd_mol for m in self.written if m.rd_mol is not None]
                write_sdf(self.path, mols)
            else:
                lines = [f"{m.smiles} {m.GetTitle()}\n" for m in self.written]
                self.path.write_text("".join(lines), encoding="utf-8")

    def GetOEMols(self) -> list[_FakeOEMol]:  # noqa: N802
        assert self.path is not None
        if self.path.suffix.lower() == ".sdf":
            return [_FakeOEMol(rd_mol=m, title=m.GetProp("_Name")) for m in read_sdf(self.path)]
        return [
            _FakeOEMol(smiles=rec.smiles, title=rec.name)
            for rec in iter_smi_records(self.path, on_malformed="skip")
        ]

    def GetOEGraphMols(self) -> list[_FakeOEMol]:  # noqa: N802
        return self.GetOEMols()


def _build_fake_omega_stack(
    *,
    observed: dict[str, Any],
    flipper_mols: list[Chem.Mol] | None = None,
) -> tuple[Any, Any]:
    close_log: list[str] = []
    observed["closes"] = close_log
    observed["rms_thresholds"] = []
    observed["sampling_modes"] = []
    observed["build_cwds"] = []

    def _oe_mol(mol: _FakeOEMol) -> _FakeOEMol:
        copy_rd = Chem.Mol(mol.rd_mol) if mol.rd_mol is not None else None
        return _FakeOEMol(rd_mol=copy_rd, smiles=mol.smiles, title=mol.GetTitle())

    def _write_mol(ofs: _FakeOEStream, mol: _FakeOEMol) -> None:
        for conf in mol.GetConfs():
            ofs.written.append(conf)

    fake_oechem = SimpleNamespace(
        OEParamVisibility_Hidden=0,
        OEParamVisibility_Simple=1,
        OEFileStringType_Mol=1,
        OEFileStringType_Mol3D=2,
        OEThrow=SimpleNamespace(
            Warning=lambda msg: observed.setdefault("warnings", []).append(msg),
        ),
        oemolistream=lambda: _FakeOEStream(is_output=False, close_log=close_log),
        oemolostream=lambda: _FakeOEStream(is_output=True, close_log=close_log),
        OEMol=_oe_mol,
        OESimpleAppOptions=lambda *_args: object(),
        OEWriteMolecule=_write_mol,
    )

    class _FakeOEOmegaOptions:
        def __init__(self, sampling: str = "default") -> None:
            observed["sampling_modes"].append(sampling)

        def SetParameterVisibility(self, *_args: Any) -> None:  # noqa: N802
            pass

        def SetRMSThreshold(self, val: float) -> None:  # noqa: N802
            observed["rms_thresholds"].append(val)

        def SetStrictStereo(self, _val: bool) -> None:  # noqa: N802
            pass

        def SetWarts(self, _val: bool) -> None:  # noqa: N802
            pass

        def SetMaxConfs(self, _val: int) -> None:  # noqa: N802
            pass

        def SetEnergyWindow(self, _val: float) -> None:  # noqa: N802
            pass

        def SetIterCycleSize(self, _val: int) -> None:  # noqa: N802
            pass

        def SetMaxIter(self, _val: int) -> None:  # noqa: N802
            pass

        def UpdateValues(self, _app: Any) -> None:  # noqa: N802
            pass

    class _FakeOEOmega:
        def __init__(self, _opts: Any) -> None:
            pass

        def Build(self, mol: _FakeOEMol) -> int:  # noqa: N802
            observed["build_cwds"].append(os.getcwd())
            if mol.rd_mol is None:
                mol.rd_mol = make_3d_mol(mol.smiles or "O", name=mol.GetTitle())
            mol._confs = [_FakeOEMol(rd_mol=Chem.Mol(mol.rd_mol), title=mol.GetTitle())]
            return 0

    class _FakeFlipperOptions:
        def SetWarts(self, _v: bool) -> None:  # noqa: N802
            pass

        def SetMaxCenters(self, _v: int) -> None:  # noqa: N802
            pass

        def SetEnumNitrogen(self, _v: bool) -> None:  # noqa: N802
            pass

        def SetEnumBridgehead(self, _v: bool) -> None:  # noqa: N802
            pass

        def SetEnumEZ(self, _v: bool) -> None:  # noqa: N802
            pass

        def SetEnumRS(self, _v: bool) -> None:  # noqa: N802
            pass

    def _oe_flipper(mol: _FakeOEMol, _opts: Any) -> list[_FakeOEMol]:
        if flipper_mols is not None:
            return [_FakeOEMol(rd_mol=Chem.Mol(m), title=mol.GetTitle()) for m in flipper_mols]
        return [_FakeOEMol(rd_mol=mol.rd_mol, smiles=mol.smiles, title=mol.GetTitle())]

    fake_oeomega = SimpleNamespace(
        OEOmegaSampling_Dense="dense",
        OEOmegaSampling_Pose="pose",
        OEOmegaSampling_ROCS="rocs",
        OEOmegaSampling_FastROCS="fast_rocs",
        OEOmegaReturnCode_Success=0,
        OEOmegaOptions=_FakeOEOmegaOptions,
        OEMacrocycleOmegaOptions=_FakeOEOmegaOptions,
        OEOmega=_FakeOEOmega,
        OEMacrocycleOmega=_FakeOEOmega,
        OEFlipperOptions=_FakeFlipperOptions,
        OEFlipper=_oe_flipper,
        OEGetOmegaError=lambda code: f"err_{code}",
    )
    return fake_oechem, fake_oeomega


class TestMockedOpenEyeBackends:
    def test_omega_dependency_errors_and_invalid_options(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = OmegaIsomerBackend()

        # Invalid omega_mode and unknown option keys rejected before OpenEye import.
        with pytest.raises(ConfigurationError, match="omega_mode"):
            backend.preflight(IsomerConfig(backend="omega", options={"omega_mode": "turbo"}))
        with pytest.raises(ConfigurationError, match="unknown option"):
            backend.preflight(IsomerConfig(backend="omega", options={"bad_key": 1}))

        # Missing OpenEye raises DependencyError.
        def _missing_oe() -> tuple[Any, Any]:
            raise DependencyError("missing", package="openeye")

        monkeypatch.setattr(omega_mod, "_import_openeye", _missing_oe)
        with pytest.raises(DependencyError):
            backend.preflight(IsomerConfig(backend="omega"))

        # Missing OE_LICENSE raises DependencyError even when OpenEye imports cleanly.
        fake_oechem, fake_oeomega = _build_fake_omega_stack(observed={})
        monkeypatch.setattr(omega_mod, "_import_openeye", lambda: (fake_oechem, fake_oeomega))
        monkeypatch.delenv("OE_LICENSE", raising=False)
        with pytest.raises(DependencyError, match="OE_LICENSE"):
            backend.preflight(IsomerConfig(backend="omega"))

    def test_omega_cwd_isolation_rms_vs_presets_and_sdf_enantiomer_dedup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        caller_cwd = tmp_path / "caller_cwd"
        caller_cwd.mkdir()
        work_dir = tmp_path / "omega_out"
        monkeypatch.chdir(caller_cwd)
        monkeypatch.setenv("OE_LICENSE", str(tmp_path / "oe_license.txt"))

        # Flipper emits tartaric (R,R), (S,S) enantiomers + meso (R,S) -> SDF dedup keeps 2!
        rr = make_3d_mol("O=C(O)[C@H](O)[C@H](O)C(=O)O", name="tart")
        ss = make_3d_mol("O=C(O)[C@@H](O)[C@@H](O)C(=O)O", name="tart")
        meso = make_3d_mol("O=C(O)[C@H](O)[C@@H](O)C(=O)O", name="tart")
        sdf_in = write_sdf(
            tmp_path / "tart.sdf", [make_3d_mol("O=C(O)C(O)C(O)C(=O)O", name="tart")]
        )

        observed_classic: dict[str, Any] = {}
        fake_oechem, fake_oeomega = _build_fake_omega_stack(
            observed=observed_classic, flipper_mols=[rr, ss, meso]
        )
        monkeypatch.setattr(omega_mod, "_import_openeye", lambda: (fake_oechem, fake_oeomega))

        backend = OmegaIsomerBackend()
        events: list[RunEvent] = []
        out_classic = backend.run_file(
            sdf_in,
            work_dir / "classic.sdf",
            IsomerConfig(
                backend="omega",
                enumerate_stereo=True,
                max_conformers=10,
                options={"omega_mode": "classic"},
            ),
            rmsd_tol=0.45,
            on_event=events.append,
        )
        # CWD restored cleanly, Omega ran inside work_dir, caller_cwd untouched.
        assert Path(os.getcwd()) == caller_cwd
        assert all(Path(d) == work_dir for d in observed_classic["build_cwds"])
        assert list(caller_cwd.iterdir()) == []
        # Classic mode explicitly sets RMS threshold.
        assert observed_classic["rms_thresholds"] == [0.45]
        # Enantiomeric pair collapsed from 3 -> 2 surviving diastereomers!
        mols = read_sdf(out_classic)
        assert [m.GetProp("_Name") for m in mols] == ["tart_0_0", "tart_1_0"]

        item_evs = [ev for ev in events if isinstance(ev, ItemProgressEvent)]
        assert len(item_evs) == 2
        assert all(ev.stage is StageId.ISOMERS for ev in item_evs)

        # Preset mode ("dense") selects preset sampling and does NOT call SetRMSThreshold.
        observed_dense: dict[str, Any] = {}
        fake_oechem_d, fake_oeomega_d = _build_fake_omega_stack(observed=observed_dense)
        monkeypatch.setattr(omega_mod, "_import_openeye", lambda: (fake_oechem_d, fake_oeomega_d))

        backend.run_file(
            sdf_in,
            work_dir / "dense.sdf",
            IsomerConfig(
                backend="omega",
                enumerate_stereo=False,
                max_conformers=10,
                options={"omega_mode": "dense"},
            ),
            rmsd_tol=0.45,
        )
        assert observed_dense["sampling_modes"] == ["dense"]
        assert observed_dense["rms_thresholds"] == []

    def test_oechem_tautomer_stream_closing_and_pka_norm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = OEChemTautomerBackend()

        # Unknown option key rejected before OpenEye import.
        with pytest.raises(ConfigurationError, match="unknown option"):
            backend.preflight(TautomerConfig(backend="oechem", options={"bad_opt": True}))

        # Missing OpenEye or OE_LICENSE raises DependencyError.
        monkeypatch.setattr(
            oechem_mod,
            "_import_openeye_tautomer",
            lambda: (_ for _ in ()).throw(DependencyError("missing", package="openeye")),
        )
        with pytest.raises(DependencyError):
            backend.preflight(TautomerConfig(backend="oechem"))

        close_log: list[str] = []
        pka_args: list[bool] = []
        should_fail = {"boom": False}

        def _smiles_to_mol(oe_mol: _FakeOEMol, smi: str) -> bool:
            oe_mol.smiles = smi
            return True

        def _write_taut(ofs: _FakeOEStream, mol: _FakeOEMol) -> None:
            ofs.written.append(mol)

        def _get_reasonable_tautomers(
            mol: _FakeOEMol, _opts: Any, pka_norm: bool
        ) -> list[_FakeOEMol]:
            pka_args.append(bool(pka_norm))
            if should_fail["boom"]:
                raise RuntimeError("quacpac failure")
            # Emit only the alternate tautomer (2-hydroxypyridine) to prove pka_norm=False
            # merges the input tautomer (2-pyridone) back in while pka_norm=True does not.
            return [_FakeOEMol(smiles="Oc1ccccn1", title=mol.GetTitle())]

        fake_oechem_taut = SimpleNamespace(
            oemolistream=lambda: _FakeOEStream(is_output=False, close_log=close_log),
            oemolostream=lambda: _FakeOEStream(is_output=True, close_log=close_log),
            OEGraphMol=lambda: _FakeOEMol(),
            OESmilesToMol=_smiles_to_mol,
            OEMolToSmiles=lambda oe_mol: oe_mol.smiles,
            OEWriteMolecule=_write_taut,
        )
        fake_oequacpac = SimpleNamespace(
            OETautomerOptions=lambda: object(),
            OEGetReasonableTautomers=_get_reasonable_tautomers,
        )

        monkeypatch.setattr(
            oechem_mod, "_import_openeye_tautomer", lambda: (fake_oechem_taut, fake_oequacpac)
        )
        monkeypatch.delenv("OE_LICENSE", raising=False)
        with pytest.raises(DependencyError, match="OE_LICENSE"):
            backend.preflight(TautomerConfig(backend="oechem"))

        monkeypatch.setenv("OE_LICENSE", str(tmp_path / "oe_license.txt"))
        smi_in = write_smi(tmp_path / "pyr.smi", [("O=c1cccc[nH]1", "pyr")])

        # 1. pka_norm=True: writes only OEQuacPac output; closes both streams; emits progress.
        taut_events: list[RunEvent] = []
        out_true = backend.run_file(
            smi_in,
            tmp_path / "out_true.smi",
            TautomerConfig(backend="oechem", options={"pka_norm": True}),
            on_event=taut_events.append,
        )
        assert pka_args[-1] is True
        assert close_log[-2:] == ["ofs", "ifs"]
        assert [r.smiles for r in iter_smi_records(out_true)] == ["Oc1ccccn1"]
        assert any(
            isinstance(ev, ItemProgressEvent) and ev.stage is StageId.TAUTOMERS
            for ev in taut_events
        )

        # 2. pka_norm=False: merges original input SMILES + OEQuacPac output into @tautN.
        out_false = backend.run_file(
            smi_in,
            tmp_path / "out_false.smi",
            TautomerConfig(backend="oechem", options={"pka_norm": False}),
        )
        assert pka_args[-1] is False
        assert close_log[-2:] == ["ofs", "ifs"]
        recs_false = list(iter_smi_records(out_false))
        assert {r.smiles for r in recs_false} == {"O=c1cccc[nH]1", "Oc1ccccn1"}
        assert [r.name for r in recs_false] == ["pyr@taut1", "pyr@taut2"]

        # 3. In-memory enumerate also respects pka_norm=False vs True.
        mol_in = make_mol("O=c1cccc[nH]1", name="pyr")
        assert (
            len(
                backend.enumerate(
                    mol_in, TautomerConfig(backend="oechem", options={"pka_norm": True})
                )
            )
            == 1
        )
        assert (
            len(
                backend.enumerate(
                    mol_in, TautomerConfig(backend="oechem", options={"pka_norm": False})
                )
            )
            == 2
        )

        # 4. Streams are STILL explicitly closed even if OEGetReasonableTautomers raises!
        close_log.clear()
        should_fail["boom"] = True
        with pytest.raises(RuntimeError, match="quacpac failure"):
            backend.run_file(
                smi_in,
                tmp_path / "out_fail.smi",
                TautomerConfig(backend="oechem", options={"pka_norm": True}),
            )
        assert close_log == ["ofs", "ifs"]

    def test_openeye_stream_open_false_raises_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OE_LICENSE", str(tmp_path / "oe_license.txt"))

        class _FailingOpenStream(_FakeOEStream):
            def __init__(self, *, is_output: bool, close_log: list[str], fail_open: bool) -> None:
                super().__init__(is_output=is_output, close_log=close_log)
                self._fail_open = fail_open

            def open(self, path: str) -> bool:
                if self._fail_open:
                    return False
                return super().open(path)

        # 1. OmegaIsomerBackend: ifs.open() == False and ofs.open() == False raise OSError.
        sdf_in = write_sdf(tmp_path / "in.sdf", [make_3d_mol("O", name="w")])
        omega_backend = OmegaIsomerBackend()
        for fail_in, fail_out in ((True, False), (False, True)):
            obs: dict[str, Any] = {}
            fake_oe, fake_om = _build_fake_omega_stack(observed=obs)
            closes: list[str] = obs["closes"]
            fake_oe.oemolistream = lambda _fi=fail_in, _c=closes: _FailingOpenStream(
                is_output=False, close_log=_c, fail_open=_fi
            )
            fake_oe.oemolostream = lambda _fo=fail_out, _c=closes: _FailingOpenStream(
                is_output=True, close_log=_c, fail_open=_fo
            )
            monkeypatch.setattr(
                omega_mod, "_import_openeye", lambda _a=fake_oe, _b=fake_om: (_a, _b)
            )
            with pytest.raises(OSError, match="OpenEye failed to open"):
                omega_backend.run_file(
                    sdf_in,
                    tmp_path / f"omega_fail_{int(fail_in)}_{int(fail_out)}.sdf",
                    IsomerConfig(backend="omega", enumerate_stereo=False),
                )

        # 2. OEChemTautomerBackend: ifs.open() == False and ofs.open() == False raise OSError.
        smi_in = write_smi(tmp_path / "in.smi", [("O=c1cccc[nH]1", "pyr")])
        taut_backend = OEChemTautomerBackend()
        for fail_in, fail_out in ((True, False), (False, True)):
            t_closes: list[str] = []
            fake_oe_t = SimpleNamespace(
                oemolistream=lambda _fi=fail_in, _c=t_closes: _FailingOpenStream(
                    is_output=False, close_log=_c, fail_open=_fi
                ),
                oemolostream=lambda _fo=fail_out, _c=t_closes: _FailingOpenStream(
                    is_output=True, close_log=_c, fail_open=_fo
                ),
            )
            fake_qp = SimpleNamespace(OETautomerOptions=lambda: object())
            monkeypatch.setattr(
                oechem_mod,
                "_import_openeye_tautomer",
                lambda _a=fake_oe_t, _b=fake_qp: (_a, _b),
            )
            with pytest.raises(OSError, match="OpenEye failed to open"):
                taut_backend.run_file(
                    smi_in,
                    tmp_path / f"taut_fail_{int(fail_in)}_{int(fail_out)}.smi",
                    TautomerConfig(backend="oechem"),
                )
            if fail_out and not fail_in:
                assert t_closes == ["ifs"]
