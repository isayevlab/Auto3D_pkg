"""Tests for L3 potentials: security, device resolution, batches, custom modules, plugins, and live NNPs."""

from __future__ import annotations

import hashlib
import logging
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from helpers import (
    DummyPotential,
    LegacyTransposedModule,
    LinearCustomModule,
    MissingPadAttrsModule,
    PaddedPoisonCustomModule,
    WrongArityModule,
    make_3d_mol,
    make_dummy_spec,
    make_mol,
    make_mol_with_coords,
)

from Auto3D.engines import torch_config
from Auto3D.engines.potentials import registry as pot_registry
from Auto3D.engines.potentials.backends import aimnet2 as aimnet2_mod
from Auto3D.engines.potentials.backends.ani import ANI2X_SPEC, ANI2XT_SPEC
from Auto3D.engines.potentials.backends.custom import CustomModule
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.policy import (
    check_molecule_compatibility,
    is_open_shell,
    is_zwitterion,
    validate_molecules,
)
from Auto3D.engines.potentials.protocol import Potential
from Auto3D.engines.potentials.registry import (
    PotentialRegistry,
    create_potential,
    get_potential_info,
    list_potentials,
    potential_cache_status,
    preflight_potential,
    register_potential,
    register_potential_family,
    resolve_potential,
    unregister_potential,
)
from Auto3D.engines.potentials.spec import CacheStatus, PotentialFamily, PotentialSpec
from Auto3D.engines.thermo.hessian import compute_hessian
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    GPUError,
    PotentialError,
    PotentialLoadError,
)
from Auto3D.foundation.properties import PropertyKey

# ===========================================================================
# 1. CWD-hijack immunity & explicit filesystem path guards
# ===========================================================================


class TestResolutionSecurity:
    def test_cwd_hijack_immunity_canonical_lowercase_and_directory_guards(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Plant hostile files & directories matching built-in names in CWD.
        for hostile in ("aimnet2", "aimnet2-2025", "ani2x", "ANI2x", "ani2xt", "ANI2xt"):
            (tmp_path / hostile).write_text("malicious payload", encoding="utf-8")
        hostile_dir = tmp_path / "model_dir"
        hostile_dir.mkdir()
        real_custom = tmp_path / "my_custom.pt"
        real_custom.write_bytes(b"placeholder")

        monkeypatch.chdir(tmp_path)

        expected = {
            "aimnet2": "aimnet2",
            "AIMNet2": "aimnet2",
            "aimnet2-2025": "aimnet2-2025",
            "ani2x": "ani2x",
            "ANI2x": "ani2x",
            "ani2xt": "ani2xt",
            "ANI2xt": "ani2xt",
        }
        for name, canonical in expected.items():
            resolved = resolve_potential(name)
            assert resolved.is_custom_path is False
            assert resolved.canonical == canonical

        # Bare directory in CWD is refused.
        with pytest.raises(ConfigurationError, match="directory"):
            resolve_potential("model_dir")

        # Explicit path to directory is refused.
        with pytest.raises(ConfigurationError, match="directory"):
            resolve_potential(f"./{hostile_dir.name}")
        with pytest.raises(ConfigurationError, match="directory"):
            resolve_potential(str(hostile_dir))

        # Explicit path to nonexistent file is refused.
        with pytest.raises(ConfigurationError, match="does not exist"):
            resolve_potential("./nonexistent.pt")

        # Explicit or bare regular custom file (not colliding with built-in) resolves as custom.
        assert resolve_potential("./my_custom.pt").is_custom_path is True
        assert resolve_potential("my_custom.pt").is_custom_path is True

        # Empty potential name rejected.
        with pytest.raises(ConfigurationError):
            resolve_potential("   ")


# ===========================================================================
# 2. Offline mode, CacheStatus, supports_fp64 pre-load guard, & checksums
# ===========================================================================


class TestOfflineCacheAndChecksumDiagnostics:
    def test_offline_true_raises_immediate_potential_load_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("aimnet")
        empty_cache = tmp_path / "empty_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

        with pytest.raises(PotentialLoadError) as exc_info:
            preflight_potential("aimnet2", offline=True)
        assert isinstance(exc_info.value, PotentialError)
        assert exc_info.value.potential_name == "aimnet2"
        assert exc_info.value.cache_dir == str(empty_cache)
        assert "Offline mode" in str(exc_info.value)

        with pytest.raises(PotentialLoadError) as exc_create:
            create_potential("aimnet2", device="cpu", offline=True, use_cache=False)
        assert exc_create.value.potential_name == "aimnet2"
        assert exc_create.value.cache_dir == str(empty_cache)

    def test_warm_cache_sha256_passes_offline_and_cache_status(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Bundled ani2xt weights report cached=True even when aimnet is not installed.
        ani2xt_status = potential_cache_status("ani2xt")
        assert ani2xt_status.cached is True
        assert ani2xt_status.path is not None and ani2xt_status.path.is_file()

        pytest.importorskip("aimnet")

        payload = b"verified-model-bytes"
        digest = hashlib.sha256(payload).hexdigest()
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        artifact = cache_dir / "fake_model.pt"
        artifact.write_bytes(payload)

        fake_registry = {
            "models": {"aimnet2_wb97m_d3": {"file": "fake_model.pt", "sha256": digest}},
            "aliases": {"aimnet2": "aimnet2_wb97m_d3"},
        }
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(cache_dir))
        monkeypatch.setattr(aimnet2_mod, "_load_aimnet_registry", lambda path=None: fake_registry)

        aimnet2_mod.preflight_aimnet2("aimnet2_wb97m_d3", offline=True)

        status_ok = potential_cache_status("aimnet2")
        assert isinstance(status_ok, CacheStatus)
        assert status_ok.cached is True
        assert status_ok.path == artifact
        assert status_ok.to_dict()["cached"] is True

        # Corrupt artifact -> CacheStatus(cached=False).
        artifact.write_bytes(b"corrupted")
        status_bad = potential_cache_status("aimnet2")
        assert status_bad.cached is False
        assert "SHA-256" in status_bad.detail

    def test_supports_fp64_preload_configuration_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # AIMNet2 does not support fp64; create_potential MUST raise ConfigurationError
        # BEFORE preflight / network / weight loading.
        empty_cache = tmp_path / "empty_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

        info = get_potential_info("aimnet2")
        assert info.capabilities.supports_fp64 is False

        with pytest.raises(ConfigurationError, match="float64"):
            create_potential("aimnet2", device="cpu", double=True, offline=True)

        with pytest.raises(ConfigurationError, match="float64"):
            create_potential("aimnet2", device="cpu", dtype="float64", offline=True)

        with pytest.raises(ConfigurationError, match="Conflicting"):
            create_potential("ani2xt", device="cpu", dtype="float32", double=True)

    def test_remote_url_vs_local_cache_checksum_diagnostics(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        aimnet_reg = pytest.importorskip("aimnet.calculators.model_registry")

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(cache_dir))
        monkeypatch.setattr(aimnet2_mod, "_load_aimnet_registry", lambda path=None: None)

        # Remote URL checksum mismatch -> "Downloaded artifact".
        def _fail_remote(_canonical: str) -> str:
            raise ValueError("Checksum mismatch downloading https://example.org/model.pt")

        monkeypatch.setattr(aimnet_reg, "get_registry_model_path", _fail_remote)
        with pytest.raises(PotentialLoadError) as exc_remote:
            aimnet2_mod.preflight_aimnet2("aimnet2_wb97m_d3", offline=False)
        assert "Downloaded artifact" in str(exc_remote.value)
        assert exc_remote.value.cache_dir == str(cache_dir)

        # Local cache checksum mismatch (no URL) -> "Cached artifact" + removal guidance.
        def _fail_local(_canonical: str) -> str:
            raise ValueError("Checksum mismatch for /tmp/cache/model.pt")

        monkeypatch.setattr(aimnet_reg, "get_registry_model_path", _fail_local)
        with pytest.raises(PotentialLoadError) as exc_local:
            aimnet2_mod.preflight_aimnet2("aimnet2_wb97m_d3", offline=False)
        assert "Cached artifact" in str(exc_local.value)
        assert "Remove the corrupted file" in str(exc_local.value)


# ===========================================================================
# 3. Device resolution
# ===========================================================================


class TestDeviceResolution:
    def test_resolve_devices_auto_vs_fatal_cuda_and_bounds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # When CUDA is unavailable: "auto" falls back to CPU; explicit "cuda"/"cuda:0" is fatal.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert torch_config.resolve_devices("auto") == [torch.device("cpu")]
        assert torch_config.resolve_devices("cpu") == [torch.device("cpu")]

        with pytest.raises(GPUError) as exc_cuda:
            torch_config.resolve_devices("cuda")
        assert exc_cuda.value.reason == "gpu_unavailable"

        with pytest.raises(GPUError) as exc_idx:
            torch_config.resolve_devices("cuda:0")
        assert exc_idx.value.reason == "gpu_unavailable"

        # When 1 CUDA device is visible: "auto"/"cuda" -> cuda:0; "cuda:99" -> out of range.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        assert torch_config.resolve_devices("auto") == [torch.device("cuda:0")]
        assert torch_config.resolve_devices("cuda") == [torch.device("cuda:0")]
        assert torch_config.resolve_devices(["cuda:0"]) == [torch.device("cuda:0")]

        with pytest.raises(GPUError) as exc_oob:
            torch_config.resolve_devices("cuda:99")
        assert exc_oob.value.reason == "gpu_index_out_of_range"

        # Invalid specifications raise ConfigurationError.
        with pytest.raises(ConfigurationError):
            torch_config.resolve_devices("tpu:0")
        with pytest.raises(ConfigurationError):
            torch_config.resolve_devices([])


# ===========================================================================
# 4. MolecularBatch & capability-driven validate_molecules
# ===========================================================================


class TestMolecularBatchAndPolicy:
    def test_molecular_batch_to_ragged_and_scatter_forces(self) -> None:
        water = make_3d_mol("O", name="w")  # 3 atoms
        methane = make_3d_mol("C", name="m")  # 5 atoms
        pot = DummyPotential(device="cpu")
        batch = MolecularBatch.from_mols([water, methane], pot, torch.device("cpu"))

        assert batch.batch_size == 2
        assert batch.max_atoms == 5
        assert batch.mults is None
        assert int(batch.atom_mask[0].sum().item()) == 3
        assert int(batch.atom_mask[1].sum().item()) == 5

        ragged = batch.to_ragged()
        assert ragged.coords.shape == (8, 3)
        assert ragged.species.shape == (8,)
        assert ragged.mol_idx.tolist() == [0, 0, 0, 1, 1, 1, 1, 1]

        flat_forces = torch.arange(24, dtype=torch.float32).reshape(8, 3) + 1.0
        scattered = batch.scatter_forces(flat_forces, flat_indices=ragged.flat_indices)
        scattered_via_ragged = ragged.scatter_forces(flat_forces)
        assert torch.equal(scattered, scattered_via_ragged)
        assert scattered.shape == (2, 5, 3)
        # Real atom slots match; padded slots [0, 3:] are strictly zero.
        assert torch.equal(scattered[0, :3], flat_forces[:3])
        assert torch.equal(scattered[0, 3:], torch.zeros((2, 3)))
        assert torch.equal(scattered[1, :5], flat_forces[3:])

    def test_validate_molecules_and_check_compatibility_ani_rxn_pd_zwitterion_spin(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # ANI: accepts neutral closed-shell CHNOFSCl; rejects Br, charge, radical, and explicit mult>1.
        validate_molecules([make_mol("CCO", name="ok")], ANI2X_SPEC)

        with pytest.raises(ConfigurationError, match="Br"):
            validate_molecules([make_mol("CBr", name="bromo")], ANI2X_SPEC)

        with pytest.raises(ConfigurationError, match="formal charge"):
            validate_molecules([make_mol("[NH4+]", name="amm")], ANI2X_SPEC)

        with pytest.raises(ConfigurationError, match="open-shell"):
            validate_molecules([make_mol("[CH3]", name="methyl_rad")], ANI2XT_SPEC)

        # Explicit SDF multiplicity > 1 (closed-shell-drawn triplet O2) rejected on ANI!
        triplet_o2 = make_mol("O=O", name="o2_triplet", props={PropertyKey.MULTIPLICITY: "3"})
        assert is_open_shell(triplet_o2) is True
        with pytest.raises(ConfigurationError, match="open-shell"):
            validate_molecules([triplet_o2], ANI2X_SPEC)

        # Zwitterion advisory warning on neutral-only ANI, NOT on adjacent-dipole nitro.
        glycine_zwit = make_mol("[NH3+]CC(=O)[O-]", name="gly_zwit")
        nitromethane = make_mol("C[N+](=O)[O-]", name="nitro")
        assert is_zwitterion(glycine_zwit) is True
        assert is_zwitterion(nitromethane) is False

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.potentials.policy"):
            validate_molecules([nitromethane], ANI2X_SPEC)
        assert caplog.records == []

        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.potentials.policy"):
            validate_molecules([glycine_zwit], ANI2X_SPEC)
        assert any("zwitterion" in r.message.lower() for r in caplog.records)

        # Non-raising check_molecule_compatibility reports structured errors and warnings.
        compat_issues = check_molecule_compatibility(
            [make_mol("CBr", name="br"), glycine_zwit], ANI2X_SPEC
        )
        assert any(i.severity == "error" and "Br" in i.reason for i in compat_issues)
        assert any(i.severity == "warning" and "zwitterion" in i.reason for i in compat_issues)

        # aimnet2-rxn: neutral CHNO only.
        rxn_spec = aimnet2_mod._make_aimnet_spec("aimnet2-rxn", "rxn")
        validate_molecules([make_mol("CC(=O)N", name="amide")], rxn_spec)
        with pytest.raises(ConfigurationError, match="formal charge"):
            validate_molecules([make_mol("[NH4+]", name="cat")], rxn_spec)
        with pytest.raises(ConfigurationError, match="F"):
            validate_molecules([make_mol("CF", name="fluoro")], rxn_spec)

        # aimnet2-pd: accepts Pd, rejects As; standard aimnet2 accepts As, rejects Pd.
        pd_spec = aimnet2_mod._make_aimnet_spec("aimnet2-pd", "pd")
        std_spec = aimnet2_mod._make_aimnet_spec("aimnet2", "wb97m-d3")
        nse_spec = aimnet2_mod._make_aimnet_spec("aimnet2-nse", "nse")

        validate_molecules([make_mol("Cl[Pd]Cl", name="pdcl2")], pd_spec)
        with pytest.raises(ConfigurationError, match="As"):
            validate_molecules([make_mol("[AsH3]", name="arsine")], pd_spec)

        validate_molecules([make_mol("[AsH3]", name="arsine")], std_spec)
        with pytest.raises(ConfigurationError, match="Pd"):
            validate_molecules([make_mol("Cl[Pd]Cl", name="pdcl2")], std_spec)

        # Open-shell advisory fires on single-channel aimnet2, NOT on spin-aware aimnet2-nse.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.potentials.policy"):
            validate_molecules([triplet_o2], std_spec)
        assert any("aimnet2-nse" in r.message for r in caplog.records)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="Auto3D.engines.potentials.policy"):
            validate_molecules([triplet_o2], nse_spec)
        assert caplog.records == []


# ===========================================================================
# 5. CustomModule contract, warnings, cache eviction, padding, and fp64
# ===========================================================================


class _RequiredKwOnlyModule(nn.Module):
    coord_pad: float = 0.0
    species_pad: int = -1

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
        *,
        required_flag: bool,
    ) -> torch.Tensor:
        del species, required_flag
        return coords.sum(dim=(1, 2)) + 0.0 * charges


class _VarArgsTransposedModule(nn.Module):
    coord_pad: float = 0.0
    species_pad: int = -1

    def forward(self, species: torch.Tensor, coords: torch.Tensor, *args: Any) -> torch.Tensor:
        del species, args
        return coords.sum(dim=(1, 2))


class _NanCoordPadModule(nn.Module):
    coord_pad: float = float("nan")
    species_pad: int = -1

    def forward(
        self, coords: torch.Tensor, species: torch.Tensor, charges: torch.Tensor
    ) -> torch.Tensor:
        del species
        return coords.sum(dim=(1, 2)) + 0.0 * charges


class _BoolSpeciesPadModule(nn.Module):
    coord_pad: float = 0.0
    species_pad: Any = True

    def forward(
        self, coords: torch.Tensor, species: torch.Tensor, charges: torch.Tensor
    ) -> torch.Tensor:
        del species
        return coords.sum(dim=(1, 2)) + 0.0 * charges


class _NonTensorOutputModule(nn.Module):
    coord_pad: float = 0.0
    species_pad: int = -1

    def forward(self, coords: torch.Tensor, species: torch.Tensor, charges: torch.Tensor) -> Any:
        del coords, species, charges
        return [1.0, 2.0]


class TestCustomModule:
    def test_custom_v4_contract_torchscript_and_eager_warning(self, tmp_path: Path) -> None:
        mod = LinearCustomModule(scale=1.5, charge_weight=0.5)
        assert isinstance(mod, CustomModule)
        assert not isinstance(MissingPadAttrsModule(), CustomModule)

        # TorchScript archive loads cleanly with zero UserWarning.
        ts_path = tmp_path / "linear_ts.pt"
        scripted = torch.jit.script(mod)
        scripted.save(str(ts_path))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pot_ts = create_potential(str(ts_path), device="cpu")
        assert not [w for w in caught if issubclass(w.category, UserWarning)]
        assert isinstance(pot_ts, Potential)

        mols = [make_3d_mol("O", name="w"), make_3d_mol("C", name="m")]
        batch = MolecularBatch.from_mols(mols, pot_ts, torch.device("cpu"))
        e, f = pot_ts.energy_and_forces(batch)
        assert e.shape == (2,)
        assert f.shape == batch.coords.shape
        # Analytic force F = -2 * scale * r on real atoms, 0 on padded slots.
        expected_f0 = -3.0 * batch.coords[0, :3]
        assert torch.allclose(f[0, :3], expected_f0, atol=1e-5)
        assert torch.equal(f[0, 3:], torch.zeros((2, 3)))

        # energy_and_forces() succeeds even when invoked inside torch.no_grad().
        with torch.no_grad():
            e_ng, f_ng = pot_ts.energy_and_forces(batch)
        assert torch.allclose(e_ng, e, atol=1e-6)
        assert torch.allclose(f_ng, f, atol=1e-6)

        # Pickled eager nn.Module is refused by default (closes pickle RCE).
        eager_path = tmp_path / "linear_eager.pt"
        torch.save(LinearCustomModule(scale=2.0), eager_path)
        with pytest.raises(PotentialLoadError, match="allow_unsafe_pickle=True"):
            create_potential(str(eager_path), device="cpu")

        # Explicit opt-in allow_unsafe_pickle=True emits UserWarning and loads cleanly.
        with pytest.warns(UserWarning, match="weights_only=False"):
            pot_eager = create_potential(str(eager_path), device="cpu", allow_unsafe_pickle=True)
        e2, _ = pot_eager.energy_and_forces(batch)
        assert torch.isfinite(e2).all()

    def test_legacy_3x_signature_and_invalid_modules_rejected(self, tmp_path: Path) -> None:
        legacy_path = tmp_path / "legacy_3x.pt"
        torch.save(LegacyTransposedModule(), legacy_path)
        with pytest.raises(PotentialLoadError, match="allow_unsafe_pickle=True"):
            create_potential(str(legacy_path), device="cpu")
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="coords first"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(legacy_path), device="cpu", allow_unsafe_pickle=True)

        # TorchScript archive does not expose Python inspect.signature at load time, but calling
        # it with (coords, species, charges) fails cleanly due to transposed tensor inputs.
        legacy_ts = tmp_path / "legacy_3x_ts.pt"
        torch.jit.script(LegacyTransposedModule()).save(str(legacy_ts))
        pot_legacy_ts = create_potential(str(legacy_ts), device="cpu")
        bad_batch = MolecularBatch.from_mols(
            [make_3d_mol("O", name="w")], pot_legacy_ts, torch.device("cpu")
        )
        with pytest.raises(RuntimeError):
            pot_legacy_ts.energy_and_forces(bad_batch)

        missing_pad = tmp_path / "missing_pad.pt"
        torch.save(MissingPadAttrsModule(), missing_pad)
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="coord_pad"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(missing_pad), device="cpu", allow_unsafe_pickle=True)

        wrong_arity = tmp_path / "wrong_arity.pt"
        torch.save(WrongArityModule(), wrong_arity)
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="three positional arguments"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(wrong_arity), device="cpu", allow_unsafe_pickle=True)

        # Required keyword-only arg, *args transposed bypass, coord_pad=nan, species_pad=True,
        # and non-Tensor output are all rejected cleanly even with allow_unsafe_pickle=True.
        kwonly_path = tmp_path / "kwonly.pt"
        torch.save(_RequiredKwOnlyModule(), kwonly_path)
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="required keyword-only"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(kwonly_path), device="cpu", allow_unsafe_pickle=True)

        varargs_path = tmp_path / "varargs_transposed.pt"
        torch.save(_VarArgsTransposedModule(), varargs_path)
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="coords first"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(varargs_path), device="cpu", allow_unsafe_pickle=True)

        nan_pad_path = tmp_path / "nan_pad.pt"
        torch.save(_NanCoordPadModule(), nan_pad_path)
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="coord_pad"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(nan_pad_path), device="cpu", allow_unsafe_pickle=True)

        bool_pad_path = tmp_path / "bool_pad.pt"
        torch.save(_BoolSpeciesPadModule(), bool_pad_path)
        with (
            warnings.catch_warnings(),
            pytest.raises(PotentialLoadError, match="species_pad"),
        ):
            warnings.simplefilter("ignore", UserWarning)
            create_potential(str(bool_pad_path), device="cpu", allow_unsafe_pickle=True)

        non_tensor_path = tmp_path / "non_tensor.pt"
        torch.save(_NonTensorOutputModule(), non_tensor_path)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pot_non_tensor = create_potential(
                str(non_tensor_path), device="cpu", allow_unsafe_pickle=True
            )
        batch_one = MolecularBatch.from_mols(
            [make_3d_mol("O", name="w")], pot_non_tensor, torch.device("cpu")
        )
        with pytest.raises(PotentialLoadError, match="floating-point torch.Tensor"):
            pot_non_tensor.energy_and_forces(batch_one)

    def test_custom_cache_stamp_eviction_on_file_replace(self, tmp_path: Path) -> None:
        model_path = tmp_path / "evolving.pt"
        torch.jit.script(LinearCustomModule(scale=1.0)).save(str(model_path))
        pot_v1 = create_potential(str(model_path), device="cpu", use_cache=True)
        pot_v1_cached = create_potential(str(model_path), device="cpu", use_cache=True)
        assert pot_v1 is pot_v1_cached

        # Overwrite file with different scale and bump mtime so stamp changes cleanly.
        torch.jit.script(LinearCustomModule(scale=5.0)).save(str(model_path))
        st = model_path.stat()
        os.utime(model_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))

        pot_v2 = create_potential(str(model_path), device="cpu", use_cache=True)
        assert pot_v2 is not pot_v1

        mol = make_3d_mol("O", name="w")
        batch = MolecularBatch.from_mols([mol], pot_v2, torch.device("cpu"))
        e1 = pot_v1.energy(batch)
        e2 = pot_v2.energy(batch)
        assert torch.allclose(e2, 5.0 * e1, rtol=1e-5)

    def test_masked_padded_force_finiteness_and_to_double_autograd_hessian(
        self, tmp_path: Path
    ) -> None:
        # PaddedPoisonCustomModule yields finite energy and NaN gradient on (0,0,0) padded slots;
        # BaseAutogradPotential masks padded slots to 0.0 BEFORE finiteness validation.
        poison_path = tmp_path / "poison_pad.pt"
        torch.jit.script(PaddedPoisonCustomModule()).save(str(poison_path))
        pot_poison = create_potential(str(poison_path), device="cpu")

        batch = MolecularBatch.from_mols(
            [make_3d_mol("O", name="w"), make_3d_mol("C", name="m")],
            pot_poison,
            torch.device("cpu"),
        )
        e, f = pot_poison.energy_and_forces(batch)
        assert torch.isfinite(e).all()
        assert torch.isfinite(f).all()
        assert torch.equal(f[0, 3:], torch.zeros((2, 3)))

        # dtype="float64" promotes forward to float64 and autograd Hessian matches exact 2*scale*I.
        lin_path = tmp_path / "lin_fp64.pt"
        scale = 1.75
        torch.jit.script(LinearCustomModule(scale=scale)).save(str(lin_path))
        pot_fp64 = create_potential(str(lin_path), device="cpu", dtype="float64")
        assert pot_fp64.dtype == torch.float64

        coords = np.array(
            [[0.0, 0.0, 0.1], [0.0, 0.75, -0.45], [0.0, -0.75, -0.45]], dtype=np.float64
        )
        batch_64 = MolecularBatch.unpadded(
            torch.tensor(coords, dtype=torch.float64).unsqueeze(0),
            torch.tensor([[8, 1, 1]], dtype=torch.long),
            torch.tensor([0.0], dtype=torch.float64),
        )
        e64 = pot_fp64.energy(batch_64)
        assert e64.dtype == torch.float64
        hess = compute_hessian(coords, (8, 1, 1), 0, 1, pot_fp64)
        np.testing.assert_allclose(hess, (2.0 * scale) * np.eye(9), rtol=1e-12, atol=1e-12)

        # MolecularBatch.from_mols honors potential.dtype == torch.float64 without fp32 truncation.
        batch_from_mols_64 = MolecularBatch.from_mols(
            [make_3d_mol("O", name="w"), make_3d_mol("C", name="m")],
            pot_fp64,
            torch.device("cpu"),
        )
        assert batch_from_mols_64.coords.dtype == torch.float64
        assert batch_from_mols_64.charges.dtype == torch.float64
        e_from_mols, f_from_mols = pot_fp64.energy_and_forces(batch_from_mols_64)
        assert e_from_mols.dtype == torch.float64
        assert f_from_mols.dtype == torch.float64

        # MolecularBatch.select rejects boolean mask tensors with ValueError.
        with pytest.raises(ValueError, match="integer index"):
            batch_from_mols_64.select(torch.tensor([True, False]))


# ===========================================================================
# 6. Custom plugin registration (PotentialSpec, PotentialFamily, replace, unregister)
# ===========================================================================


class _PluginFamily:
    prefix: str = "acme"

    def __init__(self, featured_name: str = "acme-fast") -> None:
        self._featured_name = featured_name

    def featured_specs(self) -> Sequence[PotentialSpec]:
        return (make_dummy_spec(self._featured_name),)

    def resolve(self, name: str) -> PotentialSpec | None:
        low = name.strip().casefold()
        if low.startswith("acme-"):
            return make_dummy_spec(low)
        return None


class TestPluginRegistration:
    def test_register_replace_unregister_potential_and_family_end_to_end(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        isolated = PotentialRegistry(load_builtins=True, load_plugins=False)
        monkeypatch.setattr(pot_registry, "POTENTIALS", isolated)

        family = _PluginFamily()
        assert isinstance(family, PotentialFamily)

        preflight_seen: list[tuple[str, bool]] = []
        plugin_spec = make_dummy_spec(
            "my-custom-nnp",
            aliases=("mcnnp",),
            preflight=lambda canonical, offline: preflight_seen.append((canonical, offline)),
            cache_checker=lambda _name: CacheStatus(cached=True, detail="in-memory test double"),
        )
        register_potential(plugin_spec)
        register_potential_family(family)

        names = [s.name for s in list_potentials()]
        assert "my-custom-nnp" in names
        assert "acme-fast" in names
        assert potential_cache_status("mcnnp").cached is True

        # Alias resolution & preflight.
        res = preflight_potential("MCNNP", offline=True)
        assert res.canonical == "my-custom-nnp"
        assert preflight_seen == [("my-custom-nnp", True)]

        pot_v1 = create_potential("mcnnp", device="cpu", use_cache=True)
        assert isinstance(pot_v1, DummyPotential)

        # replace=True swaps entry, drops old alias, and evicts cached instance.
        replaced_spec = make_dummy_spec("my-custom-nnp", aliases=("mcnnp2",))
        register_potential(replaced_spec, replace=True)
        with pytest.raises(ConfigurationError):
            resolve_potential("mcnnp")
        pot_v2 = create_potential("mcnnp2", device="cpu", use_cache=True)
        assert pot_v2 is not pot_v1

        # unregister_potential removes entry & aliases and returns True/False cleanly.
        assert unregister_potential("MCNNP2") is True
        assert unregister_potential("my-custom-nnp") is False
        with pytest.raises(ConfigurationError):
            resolve_potential("my-custom-nnp")

        # Dynamic family member resolution, replace=True, and unregister_family.
        fam_res = resolve_potential("ACME-2026")
        assert fam_res.canonical == "acme-2026"
        assert fam_res.is_custom_path is False
        fam_pot = create_potential("acme-2026", device="cpu")
        assert isinstance(fam_pot, DummyPotential)

        with pytest.raises(ConfigurationError):
            register_potential_family(_PluginFamily())

        register_potential_family(_PluginFamily("acme-pro"), replace=True)
        assert "acme-pro" in [s.name for s in list_potentials()]
        assert isolated.unregister_family("acme") is True
        assert isolated.unregister_family("acme") is False

    def test_registry_thread_safety_family_cache_eviction_and_to_double_cache_hit_safety(
        self,
    ) -> None:
        # 1. Concurrent first-call initialization on a fresh PotentialRegistry is thread-safe.
        fresh = PotentialRegistry(load_builtins=True, load_plugins=False)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(lambda: fresh.resolve("aimnet2").canonical) for _ in range(16)]
            results = [f.result() for f in futs]
        assert results == ["aimnet2"] * 16

        # 2. register() shadowing a dynamic family member evicts stale family cache entry.
        reg = PotentialRegistry(load_builtins=False, load_plugins=False)
        reg.register_family(_PluginFamily("acme-fast"))
        pot_fam = reg.create("acme-fast", device="cpu", use_cache=True)
        reg.register(make_dummy_spec("acme-fast"))
        pot_shadow = reg.create("acme-fast", device="cpu", use_cache=True)
        assert pot_shadow is not pot_fam

        # 3. Mutating a cached fp32 potential via to_double() never poisons future fp32 lookups.
        reg.register(make_dummy_spec("dtype-pot"))
        pot_f32 = reg.create("dtype-pot", device="cpu", use_cache=True, dtype="float32")
        assert pot_f32.dtype == torch.float32
        pot_f32.to_double()
        assert pot_f32.dtype == torch.float64

        pot_f32_next = reg.create("dtype-pot", device="cpu", use_cache=True, dtype="float32")
        assert pot_f32_next is not pot_f32
        assert pot_f32_next.dtype == torch.float32


# ===========================================================================
# 7. Live real-NNP tests (@pytest.mark.slow)
# ===========================================================================


@pytest.mark.slow
class TestLiveNNPPotentials:
    def test_aimnet2_padding_invariance_and_differentiable_energy(self) -> None:
        pot = create_potential("aimnet2", device="cpu")
        water = make_3d_mol("O", name="w", seed=1)
        ethanol = make_3d_mol("CCO", name="eth", seed=2)

        b_solo = MolecularBatch.from_mols([water], pot, pot.device)
        b_pad = MolecularBatch.from_mols([water, ethanol], pot, pot.device)

        e_solo, f_solo = pot.energy_and_forces(b_solo)
        e_pad, f_pad = pot.energy_and_forces(b_pad)
        assert abs(float(e_solo[0].item()) - float(e_pad[0].item())) < 1e-5
        assert float((f_solo[0] - f_pad[0, :3]).abs().max().item()) < 1e-4

        # Differentiable forces=False energy() reproduces -forces via autograd.
        coords_grad = b_solo.coords.detach().clone().requires_grad_(True)
        e_diff = pot.energy(b_solo.with_coords(coords_grad))
        grad = torch.autograd.grad(e_diff.sum(), coords_grad)[0]
        assert float((-grad - f_solo).abs().max().item()) < 1e-4

    def test_aimnet2_nse_triplet_o2_and_superoxide_radical(self) -> None:
        pot = create_potential("aimnet2-nse", device="cpu")
        o2_trip = make_mol_with_coords(
            "O=O",
            [[0.0, 0.0, 0.0], [1.21, 0.0, 0.0]],
            name="o2_3",
            add_hs=False,
            props={PropertyKey.MULTIPLICITY: "3"},
        )
        o2_sing = make_mol_with_coords(
            "O=O",
            [[0.0, 0.0, 0.0], [1.21, 0.0, 0.0]],
            name="o2_1",
            add_hs=False,
            props={PropertyKey.MULTIPLICITY: "1"},
        )
        superoxide = make_mol_with_coords(
            "[O][O-]",
            [[0.0, 0.0, 0.0], [1.34, 0.0, 0.0]],
            name="o2_rad",
            add_hs=False,
            props={PropertyKey.MULTIPLICITY: "2"},
        )

        batch = MolecularBatch.from_mols([o2_trip, o2_sing, superoxide], pot, pot.device)
        assert batch.mults is not None
        assert batch.mults.tolist() == [3.0, 1.0, 2.0]
        e, f = pot.energy_and_forces(batch)
        assert torch.isfinite(e).all() and torch.isfinite(f).all()
        # Triplet ground state of O2 lies below singlet O2 at 1.21 A.
        assert float(e[0].item()) < float(e[1].item())

    def test_aimnet2_pd_complex_evaluation(self) -> None:
        pot = create_potential("aimnet2-pd", device="cpu")
        pdcl2 = make_mol_with_coords(
            "Cl[Pd]Cl",
            [[0.0, 0.0, 0.0], [2.28, 0.0, 0.0], [4.56, 0.0, 0.0]],
            name="pdcl2",
            add_hs=False,
        )
        batch = MolecularBatch.from_mols([pdcl2], pot, pot.device)
        e, f = pot.energy_and_forces(batch)
        assert torch.isfinite(e).all() and torch.isfinite(f).all()

    def test_ani2xt_and_ani2x_to_double_and_fp64_sae(self) -> None:
        water = make_3d_mol("O", name="w", seed=7)
        for potential_name in ("ani2xt", "ani2x"):
            pot: Any = create_potential(potential_name, device="cpu", double=True)
            assert pot.dtype == torch.float64
            batch = MolecularBatch.from_mols([water], pot, pot.device)
            batch_64 = MolecularBatch(
                coords=batch.coords.to(torch.float64),
                species=batch.species,
                charges=batch.charges.to(torch.float64),
                atom_mask=batch.atom_mask,
                mults=batch.mults,
            )
            e, f = pot.energy_and_forces(batch_64)
            assert e.dtype == torch.float64 and f.dtype == torch.float64
            assert torch.isfinite(e).all() and torch.isfinite(f).all()
            if potential_name == "ani2xt":
                assert pot._ani_model.energy_shifts.dtype == torch.float64
