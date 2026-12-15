"""Fast CLI tests (Typer CliRunner) and docs/notebook hygiene guardrails for Auto3D 4.0."""

from __future__ import annotations

import ast
import csv
import importlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from rdkit import Chem
from rdkit.Chem import rdDistGeom
from typer.testing import CliRunner

import Auto3D
import Auto3D.api.conformers as conformers_api
import Auto3D.api.energy as energy_api
import Auto3D.api.optimize as optimize_api
import Auto3D.api.potentials as potentials_api
import Auto3D.api.tautomers as tautomers_api
import Auto3D.api.thermo as thermo_api
import Auto3D.engines.potentials.registry as pot_registry
import Auto3D.plugins as auto3d_plugins
from Auto3D.cli.app import app
from Auto3D.cli.errors import (
    EXIT_CONFIG,
    EXIT_DEPENDENCY,
    EXIT_GPU,
    EXIT_INTERRUPTED,
    EXIT_MODEL,
    EXIT_OPTIMIZATION,
    EXIT_PARTIAL,
    EXIT_TERMINATED,
    handle_termination,
)
from Auto3D.domain.properties import (
    set_converged,
    set_energy,
    set_fmax,
    set_gibbs,
    set_is_transition_state,
    set_thermo_model,
    set_zpe,
)
from Auto3D.engines.potentials.spec import (
    CacheStatus,
    Capabilities,
    PotentialDisplay,
    PotentialSpec,
)
from Auto3D.engines.thermo.relaxer import NoOpRelaxer
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    NumericalError,
    OptimizationError,
    OutputExistsError,
    PotentialLoadError,
)
from Auto3D.foundation.properties import EnergyBasis, PropertyKey
from Auto3D.io.results import (
    ConformerResult,
    EnergyResult,
    FailedRecord,
    OptimizeResult,
    TautomerResult,
    ThermoResult,
)
from Auto3D.io.sdf import open_sdf, write_sdf_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_SOURCE = REPO_ROOT / "docs" / "source"
EXAMPLES_DIR = REPO_ROOT / "example"

EXPECTED_NOTEBOOKS: frozenset[str] = frozenset(
    {
        "boltzmann_populations.ipynb",
        "custom_potentials_and_plugins.ipynb",
        "drug_discovery_and_descriptors.ipynb",
        "geometry_optimization.ipynb",
        "open_shell_and_organometallics.ipynb",
        "performance_and_integrations.ipynb",
        "quickstart.ipynb",
        "reaction_thermodynamics.ipynb",
        "single_point_energy.ipynb",
        "stereochemistry_and_strain.ipynb",
        "tautomer_analysis.ipynb",
        "thermodynamic_calculation.ipynb",
    }
)

LEGACY_3X_TOKENS: tuple[str, ...] = (
    "Auto3DOptions",
    "smiles2mols",
    "calc_thermo",
    "opt_geometry",
    "calc_spe",
    "use_gpu",
    "optimizing_engine",
    "E_tot",
    "E_rel(kcal/mol)",
)

ALL_CLI_HELP_PATHS: tuple[tuple[str, ...], ...] = (
    ("--help",),
    ("run", "--help"),
    ("energy", "--help"),
    ("optimize", "--help"),
    ("thermo", "--help"),
    ("tautomers", "--help"),
    ("tautomers", "generate", "--help"),
    ("tautomers", "select", "--help"),
    ("tautomers", "enumerate", "--help"),
    ("inspect", "--help"),
    ("validate", "--help"),
    ("tui", "--help"),
    ("doctor", "--help"),
    ("potentials", "--help"),
    ("potentials", "list", "--help"),
    ("potentials", "info", "--help"),
    ("potentials", "fetch", "--help"),
    ("potentials", "test", "--help"),
    ("plugins", "--help"),
    ("plugins", "list", "--help"),
    ("config", "--help"),
    ("config", "init", "--help"),
    ("config", "show", "--help"),
    ("config", "validate", "--help"),
    ("config", "schema", "--help"),
)

runner = CliRunner()


def _make_3d_mol(smiles: str, name: str, *, seed: int = 42) -> Chem.Mol:
    base = Chem.MolFromSmiles(smiles)
    assert base is not None
    mol = Chem.AddHs(base)
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=seed) == 0
    mol.SetProp("_Name", name)
    return mol


def _extract_parenthesized_call(text: str, open_paren_idx: int) -> str:
    """Extract balanced ``(...)`` call slice starting at ``open_paren_idx``."""
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(open_paren_idx, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if in_quote is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren_idx : idx + 1]
    return text[open_paren_idx:]


def _build_inspect_sdf(path: Path) -> Path:
    """Write a multi-molecule SDF with E/G/thermo/TS properties and a markup-bearing ID."""
    m1a = _make_3d_mol("CCCC", "mol_[evil]", seed=11)
    m1a.SetProp(PropertyKey.ID, "mol_[evil]_0_0")
    set_energy(m1a, -158.500, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(m1a, -158.390)
    set_zpe(m1a, 0.130)
    set_thermo_model(m1a, "truhlar")
    set_fmax(m1a, 0.004)
    set_converged(m1a, True)

    m1b = _make_3d_mol("CCCC", "mol_[evil]", seed=22)
    m1b.SetProp(PropertyKey.ID, "mol_[evil]_0_1")
    set_energy(m1b, -158.498, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(m1b, -158.405)  # lower Gibbs than m1a
    set_zpe(m1b, 0.129)
    set_thermo_model(m1b, "truhlar")
    set_fmax(m1b, 0.001)
    set_converged(m1b, True)
    set_is_transition_state(m1b, True)

    m2 = _make_3d_mol("CCO", "ethanol_ok", seed=33)
    m2.SetProp(PropertyKey.ID, "ethanol_ok_0_0")
    set_energy(m2, -154.900, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(m2, -154.820)
    set_fmax(m2, 0.002)
    set_converged(m2, True)

    write_sdf_atomic(path, [m1a, m1b, m2])
    return path


# ---------------------------------------------------------------------------
# 1. --version, --help across all subcommands, zero-torch/zero-RDKit invariant
# ---------------------------------------------------------------------------


class TestCliHelpAndZeroHeavyImports:
    """Tests for --version, every subcommand --help, and zero-torch/zero-RDKit commands."""

    def test_version_and_root_help(self) -> None:
        res_ver = runner.invoke(app, ["--version"])
        assert res_ver.exit_code == 0
        assert res_ver.stdout.strip() == f"Auto3D {Auto3D.__version__}"
        assert res_ver.stderr == ""

        res_help = runner.invoke(app, ["--help"])
        assert res_help.exit_code == 0
        for sub in (
            "run",
            "energy",
            "optimize",
            "thermo",
            "tautomers",
            "inspect",
            "validate",
            "tui",
            "doctor",
            "potentials",
            "plugins",
            "config",
        ):
            assert sub in res_help.stdout

    @pytest.mark.parametrize("args", ALL_CLI_HELP_PATHS)
    def test_every_subcommand_help_exits_zero_with_no_rst_backticks(
        self, args: tuple[str, ...]
    ) -> None:
        res = runner.invoke(app, list(args))
        assert res.exit_code == 0, f"{args} failed: {res.stdout}\n{res.stderr}"
        assert "``" not in res.stdout, f"Raw RST backticks in stdout for {args}"
        assert "``" not in res.stderr, f"Raw RST backticks in stderr for {args}"

    def test_zero_torch_zero_rdkit_cli_commands_in_clean_subprocess(self, tmp_path: Path) -> None:
        """Commands for discovery, config, and doctor must never import torch or rdkit."""
        cfg_file = tmp_path / "zero_heavy.yaml"
        script = (
            "import sys\n"
            "from typer.testing import CliRunner\n"
            "from Auto3D.cli.app import app\n"
            "r = CliRunner()\n"
            "invocations = [\n"
            "    ['potentials', 'list', '--json'],\n"
            "    ['potentials', 'info', 'aimnet2', '--periodic-table'],\n"
            "    ['plugins', '--kind', 'optimizers', '--json'],\n"
            f"    ['config', 'init', {str(cfg_file)!r}, '--preset', 'quick'],\n"
            f"    ['config', 'show', {str(cfg_file)!r}, '--resolved', '--json'],\n"
            f"    ['config', 'validate', {str(cfg_file)!r}, '--json'],\n"
            "    ['config', 'schema'],\n"
            "    ['doctor', '--json'],\n"
            "]\n"
            "for args in invocations:\n"
            "    res = r.invoke(app, args)\n"
            "    assert res.exit_code == 0, (args, res.exit_code, res.stdout, res.stderr)\n"
            "assert 'torch' not in sys.modules, 'torch was imported!'\n"
            "assert 'rdkit' not in sys.modules, 'rdkit was imported!'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. potentials, plugins, config, and doctor commands
# ---------------------------------------------------------------------------


class TestCliDiscoveryConfigAndDoctor:
    """Tests for potentials, plugins, config init/show/validate/schema, and doctor."""

    def test_potentials_list_and_info_with_periodic_table(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        isolated = pot_registry.PotentialRegistry(load_builtins=True, load_plugins=False)
        isolated.register(
            PotentialSpec(
                name="plugindemo",
                loader=lambda _name, _dev, *, compile_model=False: None,
                capabilities=Capabilities(
                    elements=frozenset({1, 6, 7, 8}),
                    supports_charge=True,
                    supports_spin=True,
                ),
                display=PotentialDisplay(
                    title="Plugin Demo",
                    description="Dynamically registered test plugin.",
                    networks_per_step="1",
                ),
            )
        )
        monkeypatch.setattr(pot_registry, "POTENTIALS", isolated)

        res = runner.invoke(app, ["potentials", "list", "--json"])
        assert res.exit_code == 0
        payload = json.loads(res.stdout)
        assert payload["command"] == "potentials list"
        assert payload["success"] is True
        names = {row["name"] for row in payload["potentials"]}
        assert {"aimnet2", "aimnet2-nse", "ani2x", "ani2xt", "plugindemo"} <= names

        res_human = runner.invoke(app, ["potentials", "list"])
        assert res_human.exit_code == 0
        assert "plugindemo" in res_human.stdout

        # potentials info aimnet2 --periodic-table & --json
        res_pt = runner.invoke(app, ["potentials", "info", "aimnet2", "--periodic-table"])
        assert res_pt.exit_code == 0
        assert "Element Coverage" in res_pt.stdout
        assert "Supported" in res_pt.stdout

        res_nse_json = runner.invoke(app, ["potentials", "info", "aimnet2-nse", "--json"])
        assert res_nse_json.exit_code == 0
        pot_info = json.loads(res_nse_json.stdout)["potential"]
        assert pot_info["name"].startswith("aimnet2-nse")
        assert pot_info["supports_spin"] is True
        assert pot_info["supports_charge"] is True
        assert pot_info["has_analytic_hessian"] is True

    def test_potentials_test_missing_custom_file_and_offline_cache_miss(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        res_missing = runner.invoke(app, ["potentials", "test", "./missing.pt", "--json"])
        assert res_missing.exit_code == EXIT_CONFIG
        err = json.loads(res_missing.stdout)
        assert err["command"] == "potentials test"
        assert err["success"] is False
        assert err["exit_code"] == EXIT_CONFIG

        pytest.importorskip("aimnet")
        empty_cache = tmp_path / "empty_aimnet_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

        res_offline = runner.invoke(app, ["potentials", "test", "aimnet2", "--offline", "--json"])
        assert res_offline.exit_code == EXIT_MODEL
        err_payload = json.loads(res_offline.stdout)
        assert err_payload["success"] is False
        assert err_payload["error_type"] == "PotentialLoadError"
        assert err_payload["exit_code"] == EXIT_MODEL

        # AUTO3D_OFFLINE=1 is respected even without --offline flag.
        monkeypatch.setenv("AUTO3D_OFFLINE", "1")
        res_env_offline = runner.invoke(app, ["potentials", "test", "aimnet2", "--json"])
        assert res_env_offline.exit_code == EXIT_MODEL
        env_payload = json.loads(res_env_offline.stdout)
        assert env_payload["error_type"] == "PotentialLoadError"

    def test_potentials_fetch_single_multi_uncached_and_all_featured_missing_dep(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. No targets and no --all-featured -> exit 2 (EXIT_CONFIG).
        r_empty = runner.invoke(app, ["potentials", "fetch", "--json"])
        assert r_empty.exit_code == EXIT_CONFIG

        # 2. --all-featured when zero featured backends have dependencies installed -> exit 3.
        monkeypatch.setattr(
            potentials_api,
            "list_potentials",
            lambda *, include_unavailable=True: () if not include_unavailable else (),
        )
        r_all_missing = runner.invoke(app, ["potentials", "fetch", "--all-featured", "--json"])
        assert r_all_missing.exit_code == EXIT_DEPENDENCY
        assert json.loads(r_all_missing.stdout)["error_type"] == "DependencyError"

        # 3. Single target cached (exit 0) vs uncached (exit 5).
        monkeypatch.setattr(
            potentials_api,
            "fetch_potential",
            lambda name: CacheStatus(cached=True, detail=f"ok:{name}"),
        )
        r_single_ok = runner.invoke(app, ["potentials", "fetch", "aimnet2", "--json"])
        assert r_single_ok.exit_code == 0
        assert json.loads(r_single_ok.stdout)["success"] is True

        monkeypatch.setattr(
            potentials_api,
            "fetch_potential",
            lambda name: CacheStatus(cached=False, detail=f"missing:{name}"),
        )
        r_single_uncached = runner.invoke(app, ["potentials", "fetch", "aimnet2", "--json"])
        assert r_single_uncached.exit_code == EXIT_MODEL
        assert json.loads(r_single_uncached.stdout)["success"] is False

        # 4. Multi-target: partial (exit 6), all uncached (exit 5), all DependencyError (exit 3),
        #    and all ConfigurationError (exit 2).
        def _mixed_fetch(name: str) -> CacheStatus:
            if name == "aimnet2":
                return CacheStatus(cached=True, detail="ready")
            return CacheStatus(cached=False, detail="not cached")

        monkeypatch.setattr(potentials_api, "fetch_potential", _mixed_fetch)
        r_multi_part = runner.invoke(app, ["potentials", "fetch", "aimnet2", "ani2x", "--json"])
        assert r_multi_part.exit_code == EXIT_PARTIAL

        monkeypatch.setattr(
            potentials_api,
            "fetch_potential",
            lambda _name: CacheStatus(cached=False, detail="not cached"),
        )
        r_multi_uncached = runner.invoke(app, ["potentials", "fetch", "aimnet2", "ani2x", "--json"])
        assert r_multi_uncached.exit_code == EXIT_MODEL

        def _dep_fail(name: str) -> CacheStatus:
            raise DependencyError(f"missing dep for {name}", package="aimnet")

        monkeypatch.setattr(potentials_api, "fetch_potential", _dep_fail)
        r_multi_dep = runner.invoke(app, ["potentials", "fetch", "aimnet2", "ani2x", "--json"])
        assert r_multi_dep.exit_code == EXIT_DEPENDENCY

        def _cfg_fail(name: str) -> CacheStatus:
            raise ConfigurationError(f"unknown potential {name}")

        monkeypatch.setattr(potentials_api, "fetch_potential", _cfg_fail)
        r_multi_cfg = runner.invoke(app, ["potentials", "fetch", "bad1", "bad2", "--json"])
        assert r_multi_cfg.exit_code == EXIT_CONFIG

    def test_plugins_command_all_and_filtered_by_kind(self) -> None:
        res_all = runner.invoke(app, ["plugins", "--json"])
        assert res_all.exit_code == 0
        data = json.loads(res_all.stdout)
        assert data["command"] == "plugins"
        assert data["success"] is True
        kinds = {row["kind"] for row in data["plugins"]}
        assert kinds == {"potentials", "optimizers", "isomers", "tautomers", "thermo"}

        res_opt = runner.invoke(app, ["plugins", "--kind", "optimizers", "--json"])
        assert res_opt.exit_code == 0
        opt_data = json.loads(res_opt.stdout)
        assert opt_data["kind"] == "optimizers"
        assert all(row["kind"] == "optimizers" for row in opt_data["plugins"])
        assert any(row["name"] == "fire" for row in opt_data["plugins"])

        res_human = runner.invoke(app, ["plugins", "list", "--kind", "thermo"])
        assert res_human.exit_code == 0
        assert "truhlar" in res_human.stdout
        assert "grimme" in res_human.stdout

        # Parent-group --json flag placed before `list` subcommand must still emit JSON.
        res_parent_json = runner.invoke(app, ["plugins", "--json", "list"])
        assert res_parent_json.exit_code == 0
        parent_payload = json.loads(res_parent_json.stdout)
        assert parent_payload["command"] == "plugins"
        assert parent_payload["success"] is True

    @pytest.mark.parametrize(
        ("preset", "expected_top_k", "expected_window", "expected_steps"),
        [
            ("quick", 1, None, 1000),
            ("balanced", 5, None, 2000),
            ("thorough", None, 5.0, 5000),
        ],
    )
    def test_config_init_presets_and_overwrite_guards(
        self,
        tmp_path: Path,
        preset: str,
        expected_top_k: int | None,
        expected_window: float | None,
        expected_steps: int,
    ) -> None:
        out_yaml = tmp_path / f"{preset}.yaml"
        res = runner.invoke(app, ["config", "init", "-o", str(out_yaml), "--preset", preset])
        assert res.exit_code == 0
        assert out_yaml.is_file()
        cfg = Auto3DConfig.from_yaml(out_yaml)
        assert cfg.selection.top_k == expected_top_k
        assert cfg.selection.window_kcal_mol == expected_window
        assert cfg.optimization.max_steps == expected_steps

        # Existing file refused without --force
        assert runner.invoke(app, ["config", "init", "-o", str(out_yaml)]).exit_code == EXIT_CONFIG
        # Overwrite succeeds with --force
        assert runner.invoke(app, ["config", "init", "-o", str(out_yaml), "--force"]).exit_code == 0

    def test_config_init_dangling_symlink_show_validate_and_schema(self, tmp_path: Path) -> None:
        dangling = tmp_path / "dangling.yaml"
        dangling.symlink_to(tmp_path / "nonexistent_target.yaml")
        assert runner.invoke(app, ["config", "init", "-o", str(dangling)]).exit_code == EXIT_CONFIG
        assert runner.invoke(app, ["config", "init", "-o", str(dangling), "--force"]).exit_code == 0
        assert dangling.is_file()

        # config show (file, --preset, --resolved --json)
        res_show = runner.invoke(app, ["config", "show", str(dangling)])
        assert res_show.exit_code == 0
        assert "aimnet2" in res_show.stdout

        res_preset_json = runner.invoke(app, ["config", "show", "--preset", "quick", "--json"])
        assert res_preset_json.exit_code == 0
        assert json.loads(res_preset_json.stdout)["config"]["selection"]["top_k"] == 1

        # config validate (full, partial, unsafe YAML, non-string keys)
        full_cfg = tmp_path / "full.yaml"
        full_cfg.write_text("potential: ani2xt\nselection:\n  top_k: 2\n", encoding="utf-8")
        res_full = runner.invoke(app, ["config", "validate", str(full_cfg), "--json"])
        assert res_full.exit_code == 0
        data = json.loads(res_full.stdout)
        assert data["success"] is True
        assert data["partial"] is False
        assert data["potential"] == "ani2xt"

        partial_cfg = tmp_path / "partial.yaml"
        partial_cfg.write_text("optimization:\n  max_steps: 250\n", encoding="utf-8")
        res_partial = runner.invoke(
            app, ["config", "validate", str(partial_cfg), "--partial", "--json"]
        )
        assert res_partial.exit_code == 0
        assert json.loads(res_partial.stdout)["partial"] is True

        conflict_cfg = tmp_path / "conflict.yaml"
        conflict_cfg.write_text(
            "selection:\n  top_k: 1\n  window_kcal_mol: 2.0\n", encoding="utf-8"
        )
        assert runner.invoke(app, ["config", "validate", str(conflict_cfg)]).exit_code == 2

        unsafe_yaml = tmp_path / "unsafe.yaml"
        unsafe_yaml.write_text(
            'potential: !!python/object/apply:os.system ["echo pwned"]\n',
            encoding="utf-8",
        )
        assert runner.invoke(app, ["config", "validate", str(unsafe_yaml)]).exit_code == 2

        non_str_yaml = tmp_path / "nonstr.yaml"
        non_str_yaml.write_text("123: bad_key\n", encoding="utf-8")
        assert runner.invoke(app, ["config", "validate", str(non_str_yaml)]).exit_code == 2

        # config schema stdout & file
        res_schema = runner.invoke(app, ["config", "schema"])
        assert res_schema.exit_code == 0
        schema_obj = json.loads(res_schema.stdout)
        assert schema_obj["title"] == "Auto3DConfig"
        assert "potential" in schema_obj["properties"]

        schema_out = tmp_path / "schema.json"
        res_schema_file = runner.invoke(app, ["config", "schema", "-o", str(schema_out)])
        assert res_schema_file.exit_code == 0
        assert json.loads(schema_out.read_text(encoding="utf-8"))["title"] == "Auto3DConfig"

        # config schema -o - writes JSON Schema to stdout and never creates a literal '-' file.
        empty_cwd = tmp_path / "empty_cfg_cwd"
        empty_cwd.mkdir()
        saved_cwd = Path.cwd()
        try:
            import os

            os.chdir(empty_cwd)
            res_schema_dash = runner.invoke(app, ["config", "schema", "-o", "-"])
            assert res_schema_dash.exit_code == 0
            assert json.loads(res_schema_dash.stdout)["title"] == "Auto3DConfig"
            assert not (empty_cwd / "-").exists()

            # config show consistency: without auto3d.yaml and without --resolved, BOTH human and
            # --json fail with EXIT_CONFIG; with --resolved --json it returns defaults.
            assert runner.invoke(app, ["config", "show"]).exit_code == EXIT_CONFIG
            res_show_json_missing = runner.invoke(app, ["config", "show", "--json"])
            assert res_show_json_missing.exit_code == EXIT_CONFIG
            assert json.loads(res_show_json_missing.stdout)["success"] is False

            res_show_resolved = runner.invoke(app, ["config", "show", "--resolved", "--json"])
            assert res_show_resolved.exit_code == 0
            assert json.loads(res_show_resolved.stdout)["config"]["potential"] == "aimnet2"
        finally:
            os.chdir(saved_cwd)

    def test_doctor_human_and_json(self) -> None:
        res_json = runner.invoke(app, ["doctor", "--json"])
        assert res_json.exit_code == 0
        payload = json.loads(res_json.stdout)
        assert payload["command"] == "doctor"
        assert payload["success"] is True
        assert payload["auto3d_version"] == Auto3D.__version__
        assert isinstance(payload["memory_gb"], int) and payload["memory_gb"] >= 1
        assert isinstance(payload["packages"], list) and len(payload["packages"]) >= 5
        assert isinstance(payload["potentials"], list) and len(payload["potentials"]) >= 4
        assert set(payload["plugin_counts"].keys()) == {
            "potentials",
            "optimizers",
            "isomers",
            "tautomers",
            "thermo",
        }

        res_human = runner.invoke(app, ["doctor"])
        assert res_human.exit_code == 0
        assert "Auto3D Environment" in res_human.stdout


# ---------------------------------------------------------------------------
# 3. Missing file + --json envelope regression (NO Click exists=True)
# ---------------------------------------------------------------------------


class TestMissingFileJsonEnvelope:
    """Regression tests ensuring missing input/config files return valid JSON envelopes."""

    def test_missing_input_or_config_returns_rfc8259_json_envelope(self, tmp_path: Path) -> None:
        valid_smi = tmp_path / "valid.smi"
        valid_smi.write_text("CCO eth\n", encoding="utf-8")
        missing_smi = str(tmp_path / "missing.smi")
        missing_sdf = str(tmp_path / "missing.sdf")
        missing_yaml = str(tmp_path / "missing.yaml")

        cases: list[tuple[list[str], str]] = [
            (["run", missing_smi, "--json"], "run"),
            (["run", str(valid_smi), "-c", missing_yaml, "--json"], "run"),
            (["energy", missing_sdf, "--json"], "energy"),
            (["optimize", missing_sdf, "--json"], "optimize"),
            (["thermo", missing_sdf, "--json"], "thermo"),
            (["tautomers", "generate", missing_smi, "--json"], "tautomers generate"),
            (["tautomers", "select", missing_sdf, "--json"], "tautomers select"),
            (["tautomers", "enumerate", missing_smi, "--json"], "tautomers enumerate"),
            (["validate", missing_smi, "--json"], "validate"),
            (["inspect", missing_sdf, "--json"], "inspect"),
            (["config", "show", missing_yaml, "--json"], "config show"),
            (["config", "validate", missing_yaml, "--json"], "config validate"),
        ]
        for args, expected_cmd in cases:
            res = runner.invoke(app, args)
            assert res.exit_code == EXIT_CONFIG, f"{args}: exit={res.exit_code} out={res.stdout}"
            payload = json.loads(res.stdout)
            assert payload["command"] == expected_cmd
            assert payload["success"] is False
            assert payload["exit_code"] == EXIT_CONFIG
            assert payload["error"]


# ---------------------------------------------------------------------------
# 4. run, energy, optimize, thermo, tautomers, validate, inspect, tui
# ---------------------------------------------------------------------------


class TestCliWorkflowCommands:
    """Mocked and pure-RDKit CLI tests for all workflow and inspection commands."""

    def test_run_inline_stdin_stdout_preset_set_patience_parallel_and_exit_codes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_calls: list[tuple[Any, Auto3DConfig, Any]] = []
        sample_mol = _make_3d_mol("CCO", "eth")
        set_energy(sample_mol, -154.9)

        def _fake_generate(inputs: Any, **kwargs: Any) -> ConformerResult:
            captured_calls.append((inputs, kwargs["config"], kwargs.get("output")))
            return ConformerResult(
                output_path=kwargs.get("output"),
                molecules=(sample_mol,),
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.1,
                potential=kwargs["config"].potential,
            )

        monkeypatch.setattr(conformers_api, "generate_conformers", _fake_generate)

        # Inline -s/--smiles + --preset + --set + --patience 0 + --parallel-embedding off
        r1 = runner.invoke(
            app,
            [
                "run",
                "-s",
                "CCO",
                "-s",
                "CCC",
                "--preset",
                "quick",
                "--set",
                "optimization.max_steps=123",
                "--set",
                "selection.rmsd_tol=0.45",
                "--patience",
                "0",
                "--parallel-embedding",
                "off",
                "--json",
            ],
        )
        assert r1.exit_code == 0, r1.stdout + r1.stderr
        assert json.loads(r1.stdout)["success"] is True
        inp1, cfg1, _ = captured_calls[-1]
        assert inp1 == ["CCO", "CCC"]
        assert cfg1.optimization.max_steps == 123
        assert cfg1.selection.rmsd_tol == pytest.approx(0.45)
        assert cfg1.optimization.patience is None
        assert cfg1.isomers.parallel is False

        # --patience none and --parallel-embedding on / auto
        r2 = runner.invoke(
            app,
            [
                "run",
                "-s",
                "CCO",
                "--patience",
                "none",
                "--parallel-embedding",
                "on",
                "--json",
            ],
        )
        assert r2.exit_code == 0
        assert captured_calls[-1][1].optimization.patience is None
        assert captured_calls[-1][1].isomers.parallel is True

        r3 = runner.invoke(
            app,
            ["run", "-s", "CCO", "--parallel-embedding", "auto", "--json"],
        )
        assert r3.exit_code == 0
        assert captured_calls[-1][1].isomers.parallel == "auto"

        # Stdin '-' and stdout '-o -'
        r_stdio = runner.invoke(
            app,
            ["run", "-", "-o", "-"],
            input="CCO eth\n",
        )
        assert r_stdio.exit_code == 0, r_stdio.stderr
        assert "M  END" in r_stdio.stdout
        assert "$$$$" in r_stdio.stdout

        # Cannot combine '-o -' with '--json'
        r_conflict = runner.invoke(app, ["run", "-s", "CCO", "-o", "-", "--json"])
        assert r_conflict.exit_code == EXIT_CONFIG
        assert json.loads(r_conflict.stdout)["success"] is False

        # Exit 6 (partial failure) and Exit 7 (total failure)
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")

        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=tmp_path / "out.sdf",
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(FailedRecord(id="bad", reason="no_conformers_produced", stage="rank"),),
                elapsed_seconds=0.2,
            ),
        )
        r_partial = runner.invoke(app, ["run", str(smi), "--json"])
        assert r_partial.exit_code == EXIT_PARTIAL
        assert json.loads(r_partial.stdout)["exit_code"] == EXIT_PARTIAL

        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=None,
                molecules=(),
                n_molecules=0,
                n_conformers=0,
                failures=(FailedRecord(id="eth", reason="embedding_failed", stage="isomers"),),
                elapsed_seconds=0.2,
            ),
        )
        r_total = runner.invoke(app, ["run", str(smi), "--json"])
        assert r_total.exit_code == EXIT_OPTIMIZATION
        assert json.loads(r_total.stdout)["exit_code"] == EXIT_OPTIMIZATION

    def test_run_and_tautomers_stdio_multiplicity_edge_cases_offline_click_json_and_sigterm(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        sample_mol = _make_3d_mol("CCO", "eth")
        set_energy(sample_mol, -154.9)
        taut_mol = _make_3d_mol("O=c1cccc[nH]1", "pyr@taut1")
        set_energy(taut_mol, -323.5)

        empty_smi = tmp_path / "empty.smi"
        empty_smi.write_text("# comment only\n\n", encoding="utf-8")
        dummy_only_smi = tmp_path / "dummy_only.smi"
        dummy_only_smi.write_text("*C dum\n", encoding="utf-8")
        mixed_smi = tmp_path / "mixed.smi"
        mixed_smi.write_text("*C dum\nCCO eth\n", encoding="utf-8")
        mixed_taut_smi = tmp_path / "mixed_taut.smi"
        mixed_taut_smi.write_text("*C dum\nO=c1cccc[nH]1 pyr\n", encoding="utf-8")

        # 1. Empty / all-bad inputs with -o - and --multiplicity exit 2 (EXIT_CONFIG).
        for bad_file in (empty_smi, dummy_only_smi):
            assert runner.invoke(app, ["run", str(bad_file), "-o", "-"]).exit_code == EXIT_CONFIG
            assert (
                runner.invoke(
                    app, ["run", str(bad_file), "--multiplicity", "1", "--json"]
                ).exit_code
                == EXIT_CONFIG
            )
            assert (
                runner.invoke(app, ["tautomers", "generate", str(bad_file), "-o", "-"]).exit_code
                == EXIT_CONFIG
            )
            assert (
                runner.invoke(
                    app, ["tautomers", "generate", str(bad_file), "--multiplicity", "1", "--json"]
                ).exit_code
                == EXIT_CONFIG
            )

        # 2. --multiplicity -o <input> -f rejected by check_output_not_input (exit 2).
        r_run_self = runner.invoke(
            app,
            ["run", str(mixed_smi), "--multiplicity", "1", "-o", str(mixed_smi), "-f", "--json"],
        )
        assert r_run_self.exit_code == EXIT_CONFIG
        assert "eth" in mixed_smi.read_text(encoding="utf-8")

        r_taut_self = runner.invoke(
            app,
            [
                "tautomers",
                "generate",
                str(mixed_taut_smi),
                "--multiplicity",
                "1",
                "-o",
                str(mixed_taut_smi),
                "-f",
                "--json",
            ],
        )
        assert r_taut_self.exit_code == EXIT_CONFIG
        assert "pyr" in mixed_taut_smi.read_text(encoding="utf-8")

        # 3. Mixed input with --multiplicity / -o - merges skipped into failures -> exit 6 / 7.
        seen_cfgs: list[Auto3DConfig] = []

        def _ok_conf(*_a: Any, **kw: Any) -> ConformerResult:
            seen_cfgs.append(kw["config"])
            return ConformerResult(
                output_path=kw.get("output"),
                molecules=(sample_mol,),
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.1,
            )

        monkeypatch.setattr(conformers_api, "generate_conformers", _ok_conf)
        monkeypatch.setenv("AUTO3D_OFFLINE", "1")
        r_run_mixed_m = runner.invoke(
            app,
            [
                "run",
                str(mixed_smi),
                "--multiplicity",
                "1",
                "-o",
                str(tmp_path / "run_mixed_out.sdf"),
                "--json",
            ],
        )
        assert r_run_mixed_m.exit_code == EXIT_PARTIAL
        payload_rm = json.loads(r_run_mixed_m.stdout)
        assert any(f["id"] == "dum" and f["stage"] == "preflight" for f in payload_rm["failures"])
        assert seen_cfgs[-1].compute.offline is True

        r_run_mixed_stdout = runner.invoke(app, ["run", str(mixed_smi), "-o", "-"])
        assert r_run_mixed_stdout.exit_code == EXIT_PARTIAL
        assert "M  END" in r_run_mixed_stdout.stdout

        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=None,
                molecules=(),
                n_molecules=0,
                n_conformers=0,
                failures=(FailedRecord(id="eth", reason="failed", stage="optimize"),),
                elapsed_seconds=0.1,
            ),
        )
        r_run_mixed_total = runner.invoke(
            app,
            [
                "run",
                str(mixed_smi),
                "--multiplicity",
                "1",
                "-o",
                str(tmp_path / "run_total_out.sdf"),
                "--json",
            ],
        )
        assert r_run_mixed_total.exit_code == EXIT_OPTIMIZATION
        assert len(json.loads(r_run_mixed_total.stdout)["failures"]) == 2

        # Same mixed-input skipped-merging checks for `tautomers generate`.
        monkeypatch.setattr(
            tautomers_api,
            "generate_tautomers",
            lambda *_a, **kw: TautomerResult(
                output_path=kw.get("output"),
                molecules=(taut_mol,),
                n_molecules=1,
                n_tautomers=1,
                failures=(),
                elapsed_seconds=0.1,
            ),
        )
        r_taut_mixed_m = runner.invoke(
            app,
            [
                "tautomers",
                "generate",
                str(mixed_taut_smi),
                "--multiplicity",
                "1",
                "-o",
                str(tmp_path / "taut_mixed_out.sdf"),
                "--json",
            ],
        )
        assert r_taut_mixed_m.exit_code == EXIT_PARTIAL
        payload_tm = json.loads(r_taut_mixed_m.stdout)
        assert any(f["id"] == "dum" and f["stage"] == "preflight" for f in payload_tm["failures"])

        r_taut_mixed_stdout = runner.invoke(
            app, ["tautomers", "generate", str(mixed_taut_smi), "-o", "-"]
        )
        assert r_taut_mixed_stdout.exit_code == EXIT_PARTIAL
        assert "M  END" in r_taut_mixed_stdout.stdout

        monkeypatch.setattr(
            tautomers_api,
            "generate_tautomers",
            lambda *_a, **_kw: TautomerResult(
                output_path=None,
                molecules=(),
                n_molecules=0,
                n_tautomers=0,
                failures=(FailedRecord(id="pyr", reason="failed", stage="rank"),),
                elapsed_seconds=0.1,
            ),
        )
        r_taut_total = runner.invoke(
            app,
            [
                "tautomers",
                "generate",
                str(mixed_taut_smi),
                "--multiplicity",
                "1",
                "-o",
                str(tmp_path / "taut_total_out.sdf"),
                "--json",
            ],
        )
        assert r_taut_total.exit_code == EXIT_OPTIMIZATION
        assert len(json.loads(r_taut_total.stdout)["failures"]) == 2

        # 4. Bad Click option with --json emits a valid RFC-8259 JSON error envelope (exit 2).
        r_bad_opt = runner.invoke(app, ["run", "--definitely-not-a-real-option", "--json"])
        assert r_bad_opt.exit_code == EXIT_CONFIG
        bad_opt_payload = json.loads(r_bad_opt.stdout)
        assert bad_opt_payload["success"] is False
        assert bad_opt_payload["exit_code"] == EXIT_CONFIG
        assert bad_opt_payload["command"] == "run"

        # 5. handle_termination (SIGTERM -> exit 143 structured JSON).
        with pytest.raises(SystemExit) as term_exc:
            handle_termination(
                command="run",
                stats={"step": 5, "converged": 1, "active": 2, "dropped": 0},
                job_dir=tmp_path / "job_dir",
                elapsed_seconds=3.5,
                json_output=True,
            )
        assert term_exc.value.code == EXIT_TERMINATED
        term_payload = json.loads(capsys.readouterr().out)
        assert term_payload["success"] is False
        assert term_payload["exit_code"] == EXIT_TERMINATED
        assert term_payload["terminated"] is True
        assert term_payload["error_type"] == "Terminated"

    def test_run_domain_exception_exit_codes_json_isolation_and_escaping(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        out_sdf = tmp_path / "out.sdf"

        error_cases: list[tuple[Exception, int]] = [
            (ConfigurationError("bad config"), EXIT_CONFIG),
            (InputValidationError("bad input"), EXIT_CONFIG),
            (FileFormatError("bad format"), EXIT_CONFIG),
            (OutputExistsError(out_sdf), EXIT_CONFIG),
            (DependencyError("missing aimnet", package="aimnet"), EXIT_DEPENDENCY),
            (GPUError("no cuda", reason="gpu_unavailable"), EXIT_GPU),
            (PotentialLoadError("cache miss", potential_name="aimnet2"), EXIT_MODEL),
            (NumericalError("NaN energy"), EXIT_MODEL),
            (OptimizationError("no converged structures"), EXIT_OPTIMIZATION),
        ]
        for exc, expected_code in error_cases:

            def _raise(*_a: Any, _exc: Exception = exc, **_kw: Any) -> Any:
                raise _exc

            monkeypatch.setattr(conformers_api, "generate_conformers", _raise)
            res = runner.invoke(app, ["run", str(smi), "--json"])
            assert res.exit_code == expected_code, f"Wrong exit code for {type(exc).__name__}"
            payload = json.loads(res.stdout)
            assert payload["success"] is False
            assert payload["exit_code"] == expected_code

        # KeyboardInterrupt -> exit 130
        def _interrupt(*_a: Any, **_kw: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(conformers_api, "generate_conformers", _interrupt)
        res130 = runner.invoke(app, ["run", str(smi), "--json"])
        assert res130.exit_code == EXIT_INTERRUPTED
        ctrlc_payload = json.loads(res130.stdout)
        assert ctrlc_payload["interrupted"] is True
        assert ctrlc_payload["exit_code"] == EXIT_INTERRUPTED

        # Foreign stdout banner isolated from --json stdout
        def _noisy(*_a: Any, **_kw: Any) -> ConformerResult:
            print("FOREIGN STDOUT BANNER")
            return ConformerResult(
                output_path=out_sdf,
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.1,
            )

        monkeypatch.setattr(conformers_api, "generate_conformers", _noisy)
        res_iso = runner.invoke(app, ["run", str(smi), "--json"])
        assert res_iso.exit_code == 0
        assert json.loads(res_iso.stdout)["success"] is True
        assert "FOREIGN STDOUT BANNER" not in res_iso.stdout
        assert "FOREIGN STDOUT BANNER" in res_iso.stderr

        # Rich markup escaping on bracketed paths
        bracket_dir = tmp_path / "[bar]"
        bracket_dir.mkdir()
        b_smi = bracket_dir / "mols.smi"
        b_smi.write_text("CCO eth\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=Path("[bar]") / "out.sdf",
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.1,
            ),
        )
        res_br = runner.invoke(app, ["run", "[bar]/mols.smi"])
        assert res_br.exit_code == 0
        assert "[bar]/out.sdf" in res_br.stdout

    def test_energy_optimize_thermo_options_and_exit_6_vs_7(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sdf = tmp_path / "in.sdf"
        mol = _make_3d_mol("CCO", "eth")
        write_sdf_atomic(sdf, [mol])

        # --- energy: exit 0 and exit 6 on partial ---
        monkeypatch.setattr(
            energy_api,
            "compute_energy",
            lambda *_a, **_kw: EnergyResult(
                output_path=tmp_path / "in_aimnet2_E.sdf",
                molecules=(mol,),
                energies_hartree=(-154.9,),
                failures=(),
                elapsed_seconds=0.1,
                potential="aimnet2",
            ),
        )
        r_e0 = runner.invoke(app, ["energy", str(sdf), "--json"])
        assert r_e0.exit_code == 0
        assert json.loads(r_e0.stdout)["command"] == "energy"

        monkeypatch.setattr(
            energy_api,
            "compute_energy",
            lambda *_a, **_kw: EnergyResult(
                output_path=tmp_path / "in_aimnet2_E.sdf",
                molecules=(mol,),
                energies_hartree=(-154.9,),
                failures=(FailedRecord(id="bad", reason="no_conformer", stage="preflight"),),
                elapsed_seconds=0.1,
            ),
        )
        assert runner.invoke(app, ["energy", str(sdf), "--json"]).exit_code == EXIT_PARTIAL

        # --- optimize: exit 0, exit 6 (partial), exit 7 (total failure) ---
        monkeypatch.setattr(
            optimize_api,
            "optimize_geometry",
            lambda *_a, **_kw: OptimizeResult(
                output_path=tmp_path / "in_aimnet2_opt.sdf",
                molecules=(mol,),
                n_converged=1,
                n_failed=0,
                failures=(),
                elapsed_seconds=0.1,
            ),
        )
        assert runner.invoke(app, ["optimize", str(sdf), "--json"]).exit_code == 0

        monkeypatch.setattr(
            optimize_api,
            "optimize_geometry",
            lambda *_a, **_kw: OptimizeResult(
                output_path=tmp_path / "in_aimnet2_opt.sdf",
                molecules=(mol,),
                n_converged=1,
                n_failed=1,
                failures=(FailedRecord(id="bad", reason="not_converged", stage="optimize"),),
                elapsed_seconds=0.1,
            ),
        )
        assert runner.invoke(app, ["optimize", str(sdf), "--json"]).exit_code == EXIT_PARTIAL

        monkeypatch.setattr(
            optimize_api,
            "optimize_geometry",
            lambda *_a, **_kw: OptimizeResult(
                output_path=tmp_path / "in_aimnet2_opt.sdf",
                molecules=(mol,),
                n_converged=0,
                n_failed=1,
                failures=(FailedRecord(id="eth", reason="not_converged", stage="optimize"),),
                elapsed_seconds=0.1,
            ),
        )
        r_opt_fail = runner.invoke(app, ["optimize", str(sdf), "--json"])
        assert r_opt_fail.exit_code == EXIT_OPTIMIZATION
        assert json.loads(r_opt_fail.stdout)["exit_code"] == EXIT_OPTIMIZATION

        # --- thermo: --no-relax, --model grimme, --pressure, --imag-cutoff-cm, exit 6 & 7 ---
        seen_thermo_kwargs: dict[str, Any] = {}

        def _fake_thermo(*_a: Any, **kwargs: Any) -> ThermoResult:
            seen_thermo_kwargs.clear()
            seen_thermo_kwargs.update(kwargs)
            return ThermoResult(
                output_path=tmp_path / "in_aimnet2_G.sdf",
                molecules=(mol,),
                records=(),
                n_succeeded=1,
                n_failed=0,
                failures=(),
                elapsed_seconds=0.2,
                model=kwargs["model"],
            )

        monkeypatch.setattr(thermo_api, "compute_thermo", _fake_thermo)
        r_th0 = runner.invoke(
            app,
            [
                "thermo",
                str(sdf),
                "--no-relax",
                "--model",
                "grimme",
                "--pressure",
                "50000",
                "--imag-cutoff-cm",
                "50",
                "--json",
            ],
        )
        assert r_th0.exit_code == 0, r_th0.stdout + r_th0.stderr
        assert seen_thermo_kwargs["model"] == "grimme"
        assert seen_thermo_kwargs["pressure_pa"] == pytest.approx(50000.0)
        assert seen_thermo_kwargs["imag_cutoff_cm"] == pytest.approx(50.0)
        assert seen_thermo_kwargs["max_steps"] == 0
        assert isinstance(seen_thermo_kwargs["relaxer"], NoOpRelaxer)

        # Partial thermo failure -> exit 6
        monkeypatch.setattr(
            thermo_api,
            "compute_thermo",
            lambda *_a, **_kw: ThermoResult(
                output_path=tmp_path / "in_aimnet2_G.sdf",
                molecules=(mol,),
                records=(),
                n_succeeded=1,
                n_failed=1,
                n_transition_states=1,
                failures=(FailedRecord(id="ts1", reason="transition_state", stage="thermo"),),
                elapsed_seconds=0.2,
            ),
        )
        assert runner.invoke(app, ["thermo", str(sdf), "--json"]).exit_code == EXIT_PARTIAL

        # Total thermo failure -> exit 7
        monkeypatch.setattr(
            thermo_api,
            "compute_thermo",
            lambda *_a, **_kw: ThermoResult(
                output_path=tmp_path / "in_aimnet2_G.sdf",
                molecules=(mol,),
                records=(),
                n_succeeded=0,
                n_failed=1,
                failures=(FailedRecord(id="eth", reason="hessian_failed", stage="thermo"),),
                elapsed_seconds=0.2,
            ),
        )
        r_th_fail = runner.invoke(app, ["thermo", str(sdf), "--json"])
        assert r_th_fail.exit_code == EXIT_OPTIMIZATION
        assert json.loads(r_th_fail.stdout)["exit_code"] == EXIT_OPTIMIZATION

    def test_tautomers_generate_select_and_enumerate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        smi = tmp_path / "taut.smi"
        smi.write_text("O=c1cccc[nH]1 pyr\n", encoding="utf-8")

        # 1. tautomers enumerate (pure 2D RDKit, real execution)
        r_enum_json = runner.invoke(
            app, ["tautomers", "enumerate", "-s", "O=c1cccc[nH]1", "--json"]
        )
        assert r_enum_json.exit_code == 0
        enum_payload = json.loads(r_enum_json.stdout)
        assert enum_payload["command"] == "tautomers enumerate"
        assert enum_payload["n_tautomers"] >= 2

        enum_out = tmp_path / "tauts.smi"
        r_enum_file = runner.invoke(app, ["tautomers", "enumerate", str(smi), "-o", str(enum_out)])
        assert r_enum_file.exit_code == 0
        assert enum_out.is_file()
        assert "@taut1" in enum_out.read_text(encoding="utf-8")

        # 2. tautomers select (real RDKit SDF selection with --basis gibbs)
        t1 = _make_3d_mol("O=c1cccc[nH]1", "pyr@taut1")
        set_energy(t1, -323.5)
        set_gibbs(t1, -323.40)
        t2 = _make_3d_mol("Oc1ccccn1", "pyr@taut2")
        set_energy(t2, -323.4)
        set_gibbs(t2, -323.45)
        taut_sdf = tmp_path / "taut_3d.sdf"
        write_sdf_atomic(taut_sdf, [t1, t2])
        sel_out = tmp_path / "selected.sdf"

        r_sel = runner.invoke(
            app,
            [
                "tautomers",
                "select",
                str(taut_sdf),
                "-k",
                "1",
                "--basis",
                "gibbs",
                "-o",
                str(sel_out),
                "--json",
            ],
        )
        assert r_sel.exit_code == 0
        sel_payload = json.loads(r_sel.stdout)
        assert sel_payload["command"] == "tautomers select"
        assert sel_payload["n_tautomers"] == 1
        assert sel_out.is_file()

        # 3. tautomers generate (mocked API: exit 0 & exit 6)
        monkeypatch.setattr(
            tautomers_api,
            "generate_tautomers",
            lambda *_a, **_kw: TautomerResult(
                output_path=tmp_path / "taut_out.sdf",
                molecules=(t1, t2),
                n_molecules=1,
                n_tautomers=2,
                failures=(),
                elapsed_seconds=0.3,
            ),
        )
        r_gen0 = runner.invoke(app, ["tautomers", "generate", str(smi), "-k", "2", "--json"])
        assert r_gen0.exit_code == 0
        assert json.loads(r_gen0.stdout)["command"] == "tautomers generate"

        monkeypatch.setattr(
            tautomers_api,
            "generate_tautomers",
            lambda *_a, **_kw: TautomerResult(
                output_path=tmp_path / "taut_out.sdf",
                molecules=(t1,),
                n_molecules=1,
                n_tautomers=1,
                failures=(FailedRecord(id="other", reason="no_valid_tautomers", stage="rank"),),
                elapsed_seconds=0.3,
            ),
        )
        assert (
            runner.invoke(app, ["tautomers", "generate", str(smi), "-k", "2", "--json"]).exit_code
            == EXIT_PARTIAL
        )

    def test_validate_single_panel_markup_escaping_and_potential_check(
        self, tmp_path: Path
    ) -> None:
        valid_smi = tmp_path / "valid.smi"
        valid_smi.write_text("CCO eth\nCCC prop\n", encoding="utf-8")

        res_ok = runner.invoke(app, ["validate", str(valid_smi), "--json"])
        assert res_ok.exit_code == 0
        payload = json.loads(res_ok.stdout)
        assert payload["success"] is True
        assert payload["valid"] is True
        assert payload["n_records"] == 2
        assert payload["issues"] == []

        # Invalid SMILES with Rich markup brackets, duplicate ID, missing ID -> ONE clean panel
        invalid_smi = tmp_path / "invalid.smi"
        invalid_smi.write_text("C[/C]=C/C mol1\nCCO mol1\nCCC\n", encoding="utf-8")

        res_bad_human = runner.invoke(app, ["validate", str(invalid_smi)])
        assert res_bad_human.exit_code == EXIT_CONFIG
        assert "C[/C]=C/C" in res_bad_human.stdout
        assert res_bad_human.stdout.count("Validation Failed") == 1
        assert "Input Validation Error" not in res_bad_human.stderr

        res_bad_json = runner.invoke(app, ["validate", str(invalid_smi), "--json"])
        assert res_bad_json.exit_code == EXIT_CONFIG
        bad_data = json.loads(res_bad_json.stdout)
        assert bad_data["success"] is False
        assert bad_data["valid"] is False
        assert any("C[/C]=C/C" in issue["reason"] for issue in bad_data["issues"])
        assert any("Duplicate" in issue["reason"] for issue in bad_data["issues"])

        # --potential compatibility check (ani2xt rejects charged species)
        charged_smi = tmp_path / "charged.smi"
        charged_smi.write_text("[NH4+] ammonium\n", encoding="utf-8")
        res_pot = runner.invoke(
            app, ["validate", str(charged_smi), "--potential", "ani2xt", "--json"]
        )
        assert res_pot.exit_code == EXIT_CONFIG
        pot_data = json.loads(res_pot.stdout)
        assert pot_data["valid"] is False
        assert any("charge" in issue["reason"].lower() for issue in pot_data["issues"])

        # validate - (stdin) reports ALL multi-line issues rather than aborting on first error.
        res_stdin = runner.invoke(
            app,
            ["validate", "-", "--json"],
            input="NOT_A_SMILES m1\nCCO m1\nCCC\n",
        )
        assert res_stdin.exit_code == EXIT_CONFIG
        stdin_data = json.loads(res_stdin.stdout)
        assert stdin_data["source"] == "<stdin>"
        assert stdin_data["n_records"] == 3
        assert len(stdin_data["issues"]) >= 3
        reasons = [issue["reason"] for issue in stdin_data["issues"]]
        assert any("Invalid SMILES" in r for r in reasons)
        assert any("Duplicate" in r for r in reasons)
        assert any("Missing molecule ID" in r for r in reasons)

    def test_inspect_overview_mol_basis_sort_export_json_and_escaping(self, tmp_path: Path) -> None:
        sdf = _build_inspect_sdf(tmp_path / "ensemble.sdf")

        # Multi-molecule overview with markup-bearing ID "[evil]"
        r_over = runner.invoke(app, ["inspect", str(sdf)])
        assert r_over.exit_code == 0, r_over.stderr
        assert "SDF Ensemble Overview" in r_over.stdout
        assert "mol_[evil]" in r_over.stdout
        assert "ethanol_ok" in r_over.stdout

        # Single-molecule view with --mol, --basis gibbs, --sort fmax
        r_single = runner.invoke(
            app,
            ["inspect", str(sdf), "--mol", "mol_*", "--basis", "gibbs", "--sort", "fmax"],
        )
        assert r_single.exit_code == 0, r_single.stderr
        assert "mol_[evil]" in r_single.stdout
        assert "Gibbs (G)" in r_single.stdout
        assert "Thermochemistry" in r_single.stdout

        # Export .sdf and .csv + --json
        exp_sdf = tmp_path / "filtered.sdf"
        exp_csv = tmp_path / "filtered.csv"

        r_exp_sdf = runner.invoke(
            app,
            ["inspect", str(sdf), "--exclude-ts", "--export", str(exp_sdf), "--json"],
        )
        assert r_exp_sdf.exit_code == 0, r_exp_sdf.stderr
        sdf_json = json.loads(r_exp_sdf.stdout)
        assert sdf_json["command"] == "inspect"
        assert sdf_json["success"] is True
        assert sdf_json["n_conformers"] == 2
        assert exp_sdf.is_file()
        with open_sdf(exp_sdf, remove_hs=False) as sup:
            exported_mols = [m for m in sup if m is not None]
        assert len(exported_mols) == 2

        r_exp_csv = runner.invoke(
            app,
            ["inspect", str(sdf), "--basis", "electronic", "--export", str(exp_csv)],
        )
        assert r_exp_csv.exit_code == 0, r_exp_csv.stderr
        assert exp_csv.is_file()
        with exp_csv.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 3

        # inspect --sort index still displays Thermochemistry for the BEST conformer, not index 0.
        hi_first = _make_3d_mol("CCCC", "sortmol", seed=11)
        hi_first.SetProp(PropertyKey.ID, "sortmol_0_0")
        set_energy(hi_first, -158.400, basis=EnergyBasis.ELECTRONIC)
        set_gibbs(hi_first, -158.300)
        set_zpe(hi_first, 0.111)
        set_thermo_model(hi_first, "truhlar")
        set_converged(hi_first, True)

        best_second = _make_3d_mol("CCCC", "sortmol", seed=22)
        best_second.SetProp(PropertyKey.ID, "sortmol_0_1")
        set_energy(best_second, -158.500, basis=EnergyBasis.ELECTRONIC)
        set_gibbs(best_second, -158.450)
        set_zpe(best_second, 0.130)
        set_thermo_model(best_second, "truhlar")
        set_converged(best_second, True)

        sort_sdf = tmp_path / "sort_idx.sdf"
        write_sdf_atomic(sort_sdf, [hi_first, best_second])
        r_sort_idx = runner.invoke(
            app, ["inspect", str(sort_sdf), "--mol", "sortmol", "--sort", "index"]
        )
        assert r_sort_idx.exit_code == 0, r_sort_idx.stderr
        assert "Thermochemistry (sortmol_0_1)" in r_sort_idx.stdout

        # inspect -i --json fails with exit 2 when textual is installed.
        if importlib.util.find_spec("textual") is not None:
            r_i_json = runner.invoke(app, ["inspect", str(sdf), "-i", "--json"])
            assert r_i_json.exit_code == EXIT_CONFIG
            i_json_payload = json.loads(r_i_json.stdout)
            assert i_json_payload["success"] is False
            assert i_json_payload["exit_code"] == EXIT_CONFIG

        # Zero-byte SDF handled cleanly by inspect.
        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_bytes(b"")
        r_empty_sdf = runner.invoke(app, ["inspect", str(empty_sdf), "--json"])
        assert r_empty_sdf.exit_code == 0
        empty_payload = json.loads(r_empty_sdf.stdout)
        assert empty_payload["n_molecules"] == 0
        assert empty_payload["n_conformers"] == 0

    def test_tui_and_inspect_interactive_missing_textual_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sdf = _build_inspect_sdf(tmp_path / "tui_fallback.sdf")
        real_find_spec = importlib.util.find_spec

        def _fake_find_spec(name: str, package: str | None = None) -> Any:
            if name == "textual":
                return None
            return real_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)

        r_tui = runner.invoke(app, ["tui"])
        assert r_tui.exit_code == EXIT_DEPENDENCY
        assert "Auto3D[tui]" in r_tui.stderr

        r_insp_i = runner.invoke(app, ["inspect", str(sdf), "-i"])
        assert r_insp_i.exit_code == EXIT_DEPENDENCY
        assert "Auto3D[tui]" in r_insp_i.stderr

        r_insp_json = runner.invoke(app, ["inspect", str(sdf), "-i", "--json"])
        assert r_insp_json.exit_code == EXIT_DEPENDENCY
        payload = json.loads(r_insp_json.stdout)
        assert payload["exit_code"] == EXIT_DEPENDENCY
        assert "Auto3D[tui]" in (payload["hint"] or "")


# ---------------------------------------------------------------------------
# 5. Documentation & example hygiene guardrails
# ---------------------------------------------------------------------------


class TestDocsAndNotebookHygiene:
    """Guardrails for the 12 example notebooks, Sphinx docs, and API reference completeness."""

    def test_exact_12_notebooks_valid_json_empty_outputs_zero_pandas_zero_legacy(self) -> None:
        found = {p.name for p in EXAMPLES_DIR.glob("*.ipynb")}
        assert found == EXPECTED_NOTEBOOKS, (
            f"Expected exact 12 notebooks.\n"
            f"Missing: {sorted(EXPECTED_NOTEBOOKS - found)}\n"
            f"Unexpected: {sorted(found - EXPECTED_NOTEBOOKS)}"
        )

        syntax_errors: list[str] = []
        import_errors: list[str] = []
        non_empty_outputs: list[str] = []
        pandas_violations: list[str] = []
        legacy_violations: list[str] = []
        missing_remove_hs: list[str] = []

        for nb_name in sorted(EXPECTED_NOTEBOOKS):
            nb_path = EXAMPLES_DIR / nb_name
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            assert nb.get("nbformat") == 4, f"{nb_name}: expected nbformat == 4"

            for idx, cell in enumerate(nb.get("cells", [])):
                src = "".join(cell.get("source", []))
                label = f"{nb_name}:cell[{idx}]"

                for tok in LEGACY_3X_TOKENS:
                    if tok in src:
                        legacy_violations.append(f"{label}: legacy token {tok!r}")

                if cell.get("cell_type") != "code":
                    continue

                if cell.get("outputs"):
                    non_empty_outputs.append(label)

                for match in re.finditer(r"SDMolSupplier\(", src):
                    call_args = _extract_parenthesized_call(src, match.end() - 1)
                    if not re.search(r"removeHs\s*=\s*False", call_args):
                        missing_remove_hs.append(f"{label}: SDMolSupplier{call_args}")

                if not src.strip():
                    continue
                try:
                    compile(src, label, "exec")
                    tree = ast.parse(src, filename=label)
                except SyntaxError as exc:
                    syntax_errors.append(f"{label}: {exc}")
                    continue

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "pandas" or alias.name.startswith("pandas."):
                                pandas_violations.append(f"{label}: import {alias.name}")
                            if alias.name == "Auto3D" or alias.name.startswith("Auto3D."):
                                try:
                                    importlib.import_module(alias.name)
                                except Exception as exc:
                                    import_errors.append(f"{label}: import {alias.name} -> {exc}")
                    elif isinstance(node, ast.ImportFrom) and node.module is not None:
                        if node.module == "pandas" or node.module.startswith("pandas."):
                            pandas_violations.append(f"{label}: from {node.module} import ...")
                        if node.module == "Auto3D" or node.module.startswith("Auto3D."):
                            try:
                                mod = importlib.import_module(node.module)
                            except Exception as exc:
                                import_errors.append(f"{label}: from {node.module} -> {exc}")
                                continue
                            for alias in node.names:
                                if alias.name == "*":
                                    continue
                                try:
                                    getattr(mod, alias.name)
                                except AttributeError:
                                    try:
                                        importlib.import_module(f"{node.module}.{alias.name}")
                                    except Exception as exc:
                                        import_errors.append(
                                            f"{label}: from {node.module} import {alias.name} -> {exc}"
                                        )

        assert not syntax_errors, "Notebook SyntaxErrors:\n" + "\n".join(syntax_errors)
        assert not import_errors, "Unresolved Auto3D imports:\n" + "\n".join(import_errors)
        assert not non_empty_outputs, "Notebooks have non-empty outputs:\n" + "\n".join(
            non_empty_outputs
        )
        assert not pandas_violations, "Notebooks must not import pandas:\n" + "\n".join(
            pandas_violations
        )
        assert not legacy_violations, "Legacy 3.x tokens in notebooks:\n" + "\n".join(
            legacy_violations
        )
        assert not missing_remove_hs, "SDMolSupplier without removeHs=False:\n" + "\n".join(
            missing_remove_hs
        )

        # Conda recipe & example/files hygiene checks.
        conda_meta = (REPO_ROOT / "conda-recipe" / "meta.yaml").read_text(encoding="utf-8")
        assert "auto3d models" not in conda_meta, (
            "Legacy 'auto3d models' found in conda-recipe/meta.yaml"
        )

        conda_readme = (REPO_ROOT / "conda-recipe" / "README.md").read_text(encoding="utf-8")
        assert "howto/" not in conda_readme, (
            "Broken 'howto/' doc link found in conda-recipe/README.md"
        )

        example_files_dir = EXAMPLES_DIR / "files"
        if example_files_dir.is_dir():
            legacy_example_hits: list[str] = []
            for item in sorted(example_files_dir.rglob("*")):
                rel_str = str(item.relative_to(REPO_ROOT))
                if "RDKIT_AIMNET" in rel_str or "RDKIT_ANI2x" in rel_str:
                    legacy_example_hits.append(f"legacy path: {rel_str}")
                elif item.is_file() and item.suffix.lower() in {".sdf", ".smi", ".txt", ".md"}:
                    content = item.read_text(encoding="utf-8", errors="replace")
                    if "E_tot" in content:
                        legacy_example_hits.append(f"legacy E_tot artifact: {rel_str}")
            assert not legacy_example_hits, "Legacy example/files artifacts found:\n" + "\n".join(
                legacy_example_hits
            )

    def test_docs_and_repo_files_have_zero_legacy_3x_apis_and_safe_sdmolsupplier(self) -> None:
        targets: list[Path] = [
            REPO_ROOT / "README.md",
            REPO_ROOT / "CONTRIBUTING.md",
            REPO_ROOT / "SECURITY.md",
            EXAMPLES_DIR / "README.md",
            EXAMPLES_DIR / "userNNP.py",
        ]
        for doc_file in sorted(DOCS_SOURCE.rglob("*")):
            if not doc_file.is_file():
                continue
            if "generated" in doc_file.parts:
                continue
            if doc_file.suffix.lower() in {".rst", ".md", ".py", ".txt"}:
                targets.append(doc_file)

        legacy_hits: list[str] = []
        stale_hits: list[str] = []
        missing_remove_hs: list[str] = []
        stale_patterns = (
            re.compile(r"cu118", re.IGNORECASE),
            re.compile(r"cuda/11\.8", re.IGNORECASE),
            re.compile(r"~1\.5x\s+faster", re.IGNORECASE),
        )

        for path in targets:
            assert path.is_file(), f"Expected documentation file missing: {path}"
            text = path.read_text(encoding="utf-8", errors="replace")
            rel = path.relative_to(REPO_ROOT)

            for line_no, line in enumerate(text.splitlines(), start=1):
                for tok in LEGACY_3X_TOKENS:
                    if tok in line:
                        legacy_hits.append(f"{rel}:{line_no} [{tok}]: {line.strip()}")
                for pat in stale_patterns:
                    if pat.search(line):
                        stale_hits.append(f"{rel}:{line_no}: {line.strip()}")

            if path != REPO_ROOT / "CONTRIBUTING.md":
                for match in re.finditer(r"SDMolSupplier\(", text):
                    call_args = _extract_parenthesized_call(text, match.end() - 1)
                    if not re.search(r"removeHs\s*=\s*False", call_args):
                        line_no = text.count("\n", 0, match.start()) + 1
                        missing_remove_hs.append(f"{rel}:{line_no}: SDMolSupplier{call_args}")

        assert not legacy_hits, "Legacy 3.x API references found:\n" + "\n".join(legacy_hits)
        assert not stale_hits, "Stale CUDA 11.8 / unmeasured claims found:\n" + "\n".join(
            stale_hits
        )
        assert not missing_remove_hs, "SDMolSupplier without removeHs=False:\n" + "\n".join(
            missing_remove_hs
        )

        # Conda recipe & example/files hygiene checks.
        conda_meta = (REPO_ROOT / "conda-recipe" / "meta.yaml").read_text(encoding="utf-8")
        assert "auto3d models" not in conda_meta, (
            "Legacy 'auto3d models' found in conda-recipe/meta.yaml"
        )

        conda_readme = (REPO_ROOT / "conda-recipe" / "README.md").read_text(encoding="utf-8")
        assert "howto/" not in conda_readme, (
            "Broken 'howto/' doc link found in conda-recipe/README.md"
        )

        example_files_dir = EXAMPLES_DIR / "files"
        if example_files_dir.is_dir():
            legacy_example_hits: list[str] = []
            for item in sorted(example_files_dir.rglob("*")):
                rel_str = str(item.relative_to(REPO_ROOT))
                if "RDKIT_AIMNET" in rel_str or "RDKIT_ANI2x" in rel_str:
                    legacy_example_hits.append(f"legacy path: {rel_str}")
                elif item.is_file() and item.suffix.lower() in {".sdf", ".smi", ".txt", ".md"}:
                    content = item.read_text(encoding="utf-8", errors="replace")
                    if "E_tot" in content:
                        legacy_example_hits.append(f"legacy E_tot artifact: {rel_str}")
            assert not legacy_example_hits, "Legacy example/files artifacts found:\n" + "\n".join(
                legacy_example_hits
            )

    def test_api_rst_references_every_public_export_in_auto3d_and_plugins(self) -> None:
        api_rst = DOCS_SOURCE / "reference" / "api.rst"
        assert api_rst.is_file()
        text = api_rst.read_text(encoding="utf-8")

        cur_mod: str | None = None
        in_autosummary = False
        by_module: dict[str, set[str]] = {}

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(".. currentmodule::"):
                cur_mod = stripped.split("::", 1)[1].strip()
                in_autosummary = False
                continue
            if stripped.startswith(".. autosummary::"):
                in_autosummary = True
                continue
            py_dir = re.match(r"^\.\.\s+py:(?:data|function|class|attribute)::\s+(\w+)", stripped)
            if py_dir and cur_mod is not None:
                by_module.setdefault(cur_mod, set()).add(py_dir.group(1))
                in_autosummary = False
                continue
            if in_autosummary:
                if not stripped or stripped.startswith(":"):
                    continue
                if line.startswith((" ", "\t")) and cur_mod is not None:
                    by_module.setdefault(cur_mod, set()).add(stripped.rsplit(".", 1)[-1])
                else:
                    in_autosummary = False

        assert "Auto3D" in by_module
        assert "Auto3D.plugins" in by_module
        assert "__version__" in text

        expected_top = set(Auto3D.__all__) - {"__version__"}
        missing_top = sorted(expected_top - by_module["Auto3D"])
        assert not missing_top, f"Auto3D.__all__ symbols missing from api.rst: {missing_top}"

        expected_plugins = set(auto3d_plugins.__all__)
        missing_plugins = sorted(expected_plugins - by_module["Auto3D.plugins"])
        assert not missing_plugins, (
            f"Auto3D.plugins.__all__ symbols missing from api.rst: {missing_plugins}"
        )

        # Verify every documented symbol resolves cleanly
        unresolved: list[str] = []
        for mod_name, names in by_module.items():
            try:
                mod = importlib.import_module(mod_name)
            except Exception as exc:
                unresolved.append(f"{mod_name} -> {exc}")
                continue
            for attr_name in sorted(names):
                if not hasattr(mod, attr_name):
                    unresolved.append(f"{mod_name}.{attr_name}")
        assert not unresolved, "Unresolved symbols in reference/api.rst:\n" + "\n".join(unresolved)
