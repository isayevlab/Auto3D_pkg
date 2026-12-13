"""Focused regression tests for Wave 1-B foundation & domain audit fixes.

Covers:
- ARCH-3: symlink/.. parent resolution and lock-free Linux umask in ``atomic_io``,
  plus atomic staging in ``decode_ids``.
- ARCH-7: built-in / ``aimnet2*`` names and directory checks in ``output_names``
  without upward imports.
- ARCH-4 & ARCH-8: O(N) reconciliation, ``.strip()`` before ``strip_taut_suffix``,
  ``strip_tautomers=False``, streaming ``iter_smi_records``, context-managed
  ``SDMolSupplier``, casefolded extensions, ``decode_ids`` stem/missing-ID
  hardening, and THERMO-8 dense SDF encoding.
- THERMO-4 / NNP-3: finiteness checks in ``domain.energy``.
- API-5 / ARCH-5 / API-7 / API-9: positional-only ``self``, ``gpu_idx`` and
  ``job_name`` validation, and ``OptimizationConfig.__post_init__`` validation.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from Auto3D.domain.energy import (
    E_REL_KCAL_PROP,
    E_TOT_PROP,
    G_HARTREE_PROP,
    G_REL_KCAL_PROP,
    T_K_PROP,
    _try_float_prop,
    set_relative_energies,
    set_relative_gibbs_energies,
    try_e_tot_ev,
)
from Auto3D.domain.id_mapping import decode_ids, encode_ids
from Auto3D.foundation.config import Auto3DOptions, OptimizationConfig
from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.utils.atomic_io import atomic_write_path
from Auto3D.foundation.utils.output_names import default_output_path
from Auto3D.foundation.utils.reconciliation import find_ids_not_in_sdf, find_smiles_not_in_sdf
from Auto3D.foundation.utils.sdf_io import guess_file_type, reorder_sdf
from Auto3D.foundation.utils.smi_io import iter_smi_records


def _embedded_ethanol(name: str) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    mol.SetProp("_Name", name)
    return mol


def test_arch3_symlink_dotdot_stages_beside_real_parent(tmp_path):
    other_dir = tmp_path / "other_dir"
    sub = other_dir / "sub"
    sub.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "link").symlink_to(sub, target_is_directory=True)

    target = scratch / "link" / ".." / "out.sdf"
    with atomic_write_path(target) as tmp_path_str:
        assert Path(tmp_path_str).parent == Path(os.path.realpath(str(other_dir)))
        Path(tmp_path_str).write_text("payload\n")

    assert (other_dir / "out.sdf").read_text() == "payload\n"
    assert not (scratch / "out.sdf").exists()


def test_arch7_builtin_names_and_explicit_custom_flag(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AIMNET").write_text("decoy")
    (tmp_path / "aimnet2-2025").write_text("decoy")
    (tmp_path / "ANI2x").mkdir()
    (tmp_path / "dir_named_model").mkdir()

    assert default_output_path("x.sdf", "AIMNET", "opt") == "x_AIMNET_opt.sdf"
    assert default_output_path("x.sdf", "aimnet2-2025", "G") == "x_aimnet2-2025_G.sdf"
    assert default_output_path("x.sdf", "ANI2x", "E") == "x_ANI2x_E.sdf"
    assert default_output_path("x.sdf", "dir_named_model", "E") == "x_dir_named_model_E.sdf"
    assert default_output_path("x.sdf", "AIMNET", "opt", is_custom_path=True) == "x_userNNP_opt.sdf"


def test_arch4_reconciliation_strip_and_strip_tautomers_flag(tmp_path):
    smi = tmp_path / "in.smi"
    smi.write_text("CCO ligand@taut1\n")

    sdf = tmp_path / "out.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        w.write(_embedded_ethanol("ligand@taut1"))

    assert find_smiles_not_in_sdf(str(smi), str(sdf), strip_tautomers=False) == []
    assert find_ids_not_in_sdf(str(sdf), str(sdf), strip_tautomers=False) == []


def test_arch8_uppercase_extensions_streaming_and_decode_resilience(tmp_path):
    assert guess_file_type("INPUT.SDF") == "sdf"
    assert guess_file_type("INPUT.SMI") == "smi"

    smi = tmp_path / "ORDER.SMI"
    smi.write_text("CCO mol_b\nCCO mol_a\n")
    assert list(iter_smi_records(str(smi))) == [(1, "CCO", "mol_b"), (2, "CCO", "mol_a")]

    sdf = tmp_path / "encoded_3d.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        m = _embedded_ethanol("0")
        # Deliberately omit ID property.
        w.write(m)

    decoded = decode_ids(str(sdf), {"mol_a": 0})
    assert Path(decoded).name == "encoded_out.sdf"
    reordered = reorder_sdf(decoded, str(smi))
    assert [m.GetProp("_Name") for m in reordered] == ["mol_a"]


def test_thermo8_encode_sdf_dense_indices_skip_unparseable(tmp_path):
    good1 = Chem.MolToMolBlock(_embedded_ethanol("alpha"))
    good2 = Chem.MolToMolBlock(_embedded_ethanol("beta"))
    bad_lines = Chem.MolToMolBlock(_embedded_ethanol("broken")).splitlines()
    bad_lines[3] = "!! corrupted counts !!"
    bad_block = "\n".join(bad_lines)

    src = tmp_path / "mixed.sdf"
    src.write_text(f"{good1}$$$$\n{bad_block}\n$$$$\n{good2}$$$$\n")

    encoded_path, mapping = encode_ids(str(src))
    assert mapping == {"alpha": 0, "beta": 1}
    with Chem.SDMolSupplier(encoded_path, removeHs=False) as suppl:
        names = [m.GetProp("_Name") for m in suppl if m is not None]
    assert names == ["0", "1"]


def test_thermo4_nnp3_energy_finiteness_end_to_end():
    nan_mol = _embedded_ethanol("eth")
    nan_mol.SetProp(E_TOT_PROP, "nan")
    nan_mol.SetProp(G_HARTREE_PROP, "-inf")
    nan_mol.SetProp(T_K_PROP, "298.15")
    nan_mol.SetProp(E_REL_KCAL_PROP, "stale")
    nan_mol.SetProp(G_REL_KCAL_PROP, "stale")

    assert try_e_tot_ev(nan_mol) is None
    assert _try_float_prop(nan_mol, E_TOT_PROP) is None
    assert _try_float_prop(nan_mol, G_HARTREE_PROP) is None

    ok1 = _embedded_ethanol("eth")
    ok1.SetProp(E_TOT_PROP, "-155.0")
    ok1.SetProp(G_HARTREE_PROP, "-154.9")
    ok1.SetProp(T_K_PROP, "298.15")

    ok2 = _embedded_ethanol("eth")
    ok2.SetProp(E_TOT_PROP, repr(-155.0 + 1.0 / HARTREE_TO_KCAL_PER_MOL))
    ok2.SetProp(G_HARTREE_PROP, repr(-154.9 + 2.0 / HARTREE_TO_KCAL_PER_MOL))
    ok2.SetProp(T_K_PROP, "298.15")

    set_relative_energies([nan_mol, ok1, ok2])
    set_relative_gibbs_energies([nan_mol, ok1, ok2])

    assert not nan_mol.HasProp(E_REL_KCAL_PROP)
    assert not nan_mol.HasProp(G_REL_KCAL_PROP)
    assert math.isfinite(float(ok2.GetProp(E_REL_KCAL_PROP)))
    assert float(ok2.GetProp(E_REL_KCAL_PROP)) == pytest.approx(1.0, abs=1e-6)
    assert float(ok2.GetProp(G_REL_KCAL_PROP)) == pytest.approx(2.0, abs=1e-6)


def test_api5_arch5_api7_api9_config_validation():
    with pytest.raises(ConfigurationError):
        Auto3DOptions(**{"self": 1})
    with pytest.raises(ConfigurationError):
        Auto3DOptions(gpu_idx=True)
    with pytest.raises(ConfigurationError):
        Auto3DOptions(gpu_idx=[])
    with pytest.raises(ConfigurationError):
        Auto3DOptions(gpu_idx=-1)
    with pytest.raises(ConfigurationError):
        Auto3DOptions(job_name="../escape")
    with pytest.raises(ConfigurationError):
        Auto3DOptions(job_name="bad\x00job")
    assert Auto3DOptions(job_name="").job_name == ""

    assert OptimizationConfig(opt_steps=1).opt_steps == 1
    with pytest.raises(ConfigurationError):
        OptimizationConfig(opt_steps=0)
    with pytest.raises(ConfigurationError):
        OptimizationConfig(convergence_threshold=float("nan"))
    with pytest.raises(ConfigurationError):
        OptimizationConfig(batchsize_atoms=True)
