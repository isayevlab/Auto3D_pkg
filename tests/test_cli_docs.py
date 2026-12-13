"""Fast CLI tests (Typer CliRunner) and docs/notebook hygiene guardrails for Auto3D 4.0."""

from __future__ import annotations

import ast
import importlib
import json
import re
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
import Auto3D.api.tautomers as tautomers_api
import Auto3D.api.thermo as thermo_api
import Auto3D.cli.commands.run as run_cmd_mod
import Auto3D.engines.potentials.registry as pot_registry
from Auto3D.cli.app import app
from Auto3D.cli.progress import OptimizationDisplay
from Auto3D.engines.potentials.spec import BackendDisplay, BackendSpec, Capabilities
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    ModelLoadError,
    OptimizationError,
    OutputExistsError,
)
from Auto3D.io.results import (
    ConformerResult,
    EnergyResult,
    FailedRecord,
    OptimizeResult,
    ProgressEvent,
    TautomerResult,
    ThermoResult,
)
from Auto3D.io.sdf import write_sdf_atomic

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_SOURCE = REPO_ROOT / "docs" / "source"
EXAMPLES_DIR = REPO_ROOT / "example"

runner = CliRunner()


def _make_3d_mol(smiles: str, name: str) -> Chem.Mol:
    base = Chem.MolFromSmiles(smiles)
    assert base is not None
    mol = Chem.AddHs(base)
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=42) == 0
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


# ---------------------------------------------------------------------------
# 1. --help, --version, and validate
# ---------------------------------------------------------------------------


class TestCliRootAndValidate:
    """Tests for top-level --help, --version, and `auto3d validate`."""

    def test_help_and_version(self) -> None:
        res_help = runner.invoke(app, ["--help"])
        assert res_help.exit_code == 0
        for sub in (
            "run",
            "energy",
            "optimize",
            "thermo",
            "tautomers",
            "validate",
            "models",
            "config",
        ):
            assert sub in res_help.stdout

        res_ver = runner.invoke(app, ["--version"])
        assert res_ver.exit_code == 0
        assert res_ver.stdout.strip() == f"Auto3D {Auto3D.__version__}"
        assert res_ver.stderr == ""

    def test_validate_valid_and_invalid_smi_including_rich_markup_escaping(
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

        # Invalid SMILES with Rich closing-tag brackets `C[/C]=C/C`, duplicate ID, missing ID
        invalid_smi = tmp_path / "invalid.smi"
        invalid_smi.write_text(
            "C[/C]=C/C mol1\nCCO mol1\nCCC\n",
            encoding="utf-8",
        )
        res_bad_human = runner.invoke(app, ["validate", str(invalid_smi)])
        assert res_bad_human.exit_code == 2
        # Rich must not interpret [/C] as a closing markup tag or raise MarkupError
        assert "C[/C]=C/C" in res_bad_human.stdout

        res_bad_json = runner.invoke(app, ["validate", str(invalid_smi), "--json"])
        assert res_bad_json.exit_code == 2
        bad_payload = json.loads(res_bad_json.stdout)
        assert bad_payload["success"] is False
        assert bad_payload["valid"] is False
        assert any("C[/C]=C/C" in issue["content"] for issue in bad_payload["issues"])
        assert any("Duplicate" in issue["message"] for issue in bad_payload["issues"])

    def test_validate_sdf_blank_name_duplicate_and_empty_files(self, tmp_path: Path) -> None:
        valid_sdf = tmp_path / "valid.sdf"
        write_sdf_atomic(valid_sdf, [_make_3d_mol("CCO", "eth"), _make_3d_mol("CCC", "prop")])
        res_ok = runner.invoke(app, ["validate", str(valid_sdf)])
        assert res_ok.exit_code == 0

        bad_sdf = tmp_path / "bad.sdf"
        write_sdf_atomic(
            bad_sdf,
            [_make_3d_mol("CCO", ""), _make_3d_mol("CCC", "dup"), _make_3d_mol("O", "dup")],
        )
        res_bad = runner.invoke(app, ["validate", str(bad_sdf), "--json"])
        assert res_bad.exit_code == 2
        data = json.loads(res_bad.stdout)
        assert data["valid"] is False
        assert any("blank" in issue["message"].lower() for issue in data["issues"])
        assert any("duplicate" in issue["message"].lower() for issue in data["issues"])

        empty_smi = tmp_path / "empty.smi"
        empty_smi.write_text("# comment\n\n", encoding="utf-8")
        res_empty_smi = runner.invoke(app, ["validate", str(empty_smi), "--json"])
        assert res_empty_smi.exit_code == 2
        assert json.loads(res_empty_smi.stdout)["n_records"] == 0

        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_text("", encoding="utf-8")
        res_empty_sdf = runner.invoke(app, ["validate", str(empty_sdf), "--json"])
        assert res_empty_sdf.exit_code == 2
        assert json.loads(res_empty_sdf.stdout)["n_records"] == 0


# ---------------------------------------------------------------------------
# 2. config init / show / validate
# ---------------------------------------------------------------------------


class TestCliConfig:
    """Tests for `auto3d config init`, `config show`, and `config validate`."""

    @pytest.mark.parametrize(
        ("preset", "expected_k", "expected_steps"),
        [("quick", 1, 500), ("balanced", 5, 2000), ("thorough", 10, 5000)],
    )
    def test_config_init_presets_and_atomic_write(
        self, tmp_path: Path, preset: str, expected_k: int, expected_steps: int
    ) -> None:
        out_yaml = tmp_path / f"{preset}.yaml"
        res = runner.invoke(app, ["config", "init", "-o", str(out_yaml), "--preset", preset])
        assert res.exit_code == 0
        assert out_yaml.is_file()
        cfg = Auto3DConfig.from_yaml(out_yaml)
        assert cfg.selection.k == expected_k
        assert cfg.optimization.max_steps == expected_steps

        # Existing file refused without --force
        res_refuse = runner.invoke(app, ["config", "init", "-o", str(out_yaml)])
        assert res_refuse.exit_code == 2

        # Overwrite succeeds with --force
        res_force = runner.invoke(app, ["config", "init", "-o", str(out_yaml), "--force"])
        assert res_force.exit_code == 0

    def test_config_init_refuses_dangling_symlink_without_force(self, tmp_path: Path) -> None:
        dangling = tmp_path / "dangling.yaml"
        dangling.symlink_to(tmp_path / "nonexistent_target.yaml")
        assert dangling.is_symlink() and not dangling.exists()

        res_refuse = runner.invoke(app, ["config", "init", "-o", str(dangling)])
        assert res_refuse.exit_code == 2
        assert dangling.is_symlink() and not dangling.exists()

        res_force = runner.invoke(app, ["config", "init", "-o", str(dangling), "--force"])
        assert res_force.exit_code == 0
        assert dangling.is_file()

    def test_config_show_existing_and_missing(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "show.yaml"
        cfg_file.write_text(Auto3DConfig.preset("quick").to_yaml(), encoding="utf-8")

        res_ok = runner.invoke(app, ["config", "show", str(cfg_file)])
        assert res_ok.exit_code == 0
        assert "aimnet2" in res_ok.stdout

        res_missing = runner.invoke(app, ["config", "show", str(tmp_path / "missing.yaml")])
        assert res_missing.exit_code == 2

    def test_config_validate_full_partial_unsafe_yaml_and_non_string_keys(
        self, tmp_path: Path
    ) -> None:
        full_cfg = tmp_path / "full.yaml"
        full_cfg.write_text("engine: ANI2xt\nselection:\n  k: 2\n", encoding="utf-8")
        res_full = runner.invoke(app, ["config", "validate", str(full_cfg), "--json"])
        assert res_full.exit_code == 0
        data = json.loads(res_full.stdout)
        assert data["success"] is True
        assert data["partial"] is False
        assert data["engine"] == "ANI2xt"

        partial_cfg = tmp_path / "partial.yaml"
        partial_cfg.write_text("optimization:\n  max_steps: 250\n", encoding="utf-8")
        # Full mode rejects missing selection.k/window
        res_full_fail = runner.invoke(app, ["config", "validate", str(partial_cfg)])
        assert res_full_fail.exit_code == 2
        # Partial mode accepts missing selection and skips default engine resolution
        res_partial_ok = runner.invoke(
            app, ["config", "validate", str(partial_cfg), "--partial", "--json"]
        )
        assert res_partial_ok.exit_code == 0
        assert json.loads(res_partial_ok.stdout)["partial"] is True

        # Unsafe YAML tag must be rejected safely with exit 2
        unsafe_yaml = tmp_path / "unsafe.yaml"
        unsafe_yaml.write_text(
            'engine: !!python/object/apply:os.system ["echo pwned"]\n',
            encoding="utf-8",
        )
        res_unsafe = runner.invoke(app, ["config", "validate", str(unsafe_yaml)])
        assert res_unsafe.exit_code == 2

        # Non-string YAML keys must be rejected with exit 2
        non_str_yaml = tmp_path / "nonstr.yaml"
        non_str_yaml.write_text("123: bad_key\n", encoding="utf-8")
        res_nonstr = runner.invoke(app, ["config", "validate", str(non_str_yaml)])
        assert res_nonstr.exit_code == 2


# ---------------------------------------------------------------------------
# 3. models list / info / test
# ---------------------------------------------------------------------------


class TestCliModels:
    """Tests for `auto3d models list`, `models info`, and `models test`."""

    def test_models_list_reflects_registry_dynamically(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        isolated = pot_registry.PotentialRegistry(load_builtins=True, load_plugins=False)
        isolated.register(
            BackendSpec(
                name="plugindemo",
                loader=lambda _name, _dev, *, compile_model=False: None,
                capabilities=Capabilities(supports_charge=True, supports_spin=True),
                display=BackendDisplay(
                    title="Plugin Demo",
                    description="Dynamically registered test plugin.",
                    networks_per_step="1",
                ),
            )
        )
        monkeypatch.setattr(pot_registry, "_DEFAULT_REGISTRY", isolated)

        res = runner.invoke(app, ["models", "list", "--json"])
        assert res.exit_code == 0
        payload = json.loads(res.stdout)
        names = {row["name"] for row in payload["models"]}
        assert {"aimnet2", "aimnet2-nse", "ANI2x", "ANI2xt", "plugindemo"} <= names

        res_human = runner.invoke(app, ["models", "list"])
        assert res_human.exit_code == 0
        assert "plugindemo" in res_human.stdout

    def test_models_info_aimnet2_nse_reports_spin_support(self) -> None:
        res_json = runner.invoke(app, ["models", "info", "aimnet2-nse", "--json"])
        assert res_json.exit_code == 0
        model_info = json.loads(res_json.stdout)["model"]
        assert model_info["name"].startswith("aimnet2-nse")
        assert model_info["supports_spin"] is True
        assert model_info["supports_charge"] is True
        assert model_info["has_analytic_hessian"] is True

        res_human = runner.invoke(app, ["models", "info", "aimnet2-nse"])
        assert res_human.exit_code == 0
        assert "Spin: yes" in res_human.stdout

    def test_models_test_missing_custom_file_and_offline_cache_miss(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        res_missing = runner.invoke(app, ["models", "test", "./missing.pt", "--json"])
        assert res_missing.exit_code == 2
        assert json.loads(res_missing.stdout)["exit_code"] == 2

        pytest.importorskip("aimnet")
        empty_cache = tmp_path / "empty_aimnet_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

        res_offline = runner.invoke(app, ["models", "test", "aimnet2", "--offline", "--json"])
        assert res_offline.exit_code == 5
        err_payload = json.loads(res_offline.stdout)
        assert err_payload["success"] is False
        assert err_payload["error_type"] == "ModelLoadError"
        assert err_payload["exit_code"] == 5


# ---------------------------------------------------------------------------
# 4. run / energy / optimize / thermo / tautomers + exit codes + JSON + progress
# ---------------------------------------------------------------------------


class TestCliWorkflowCommands:
    """Mocked API CLI tests covering exit codes, JSON isolation, TTY gating, and escaping."""

    def test_run_success_partial_and_all_error_exit_codes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        out_sdf = tmp_path / "out.sdf"

        # Exit 0
        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=out_sdf,
                molecules=None,
                n_molecules=1,
                n_conformers=2,
                failures=(),
                elapsed_seconds=0.5,
                job_dir=tmp_path / "job",
            ),
        )
        res0 = runner.invoke(app, ["run", str(smi), "--k", "1", "--json"])
        assert res0.exit_code == 0
        assert json.loads(res0.stdout)["success"] is True

        # Exit 6 (partial failure)
        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=out_sdf,
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(FailedRecord(id="bad_mol", reason="no_conformers_produced"),),
                elapsed_seconds=0.5,
                job_dir=tmp_path / "job",
            ),
        )
        res6 = runner.invoke(app, ["run", str(smi), "--k", "1", "--json"])
        assert res6.exit_code == 6
        assert json.loads(res6.stdout)["success"] is False

        # Exit codes 2, 3, 4, 5, 7
        error_cases: list[tuple[Exception, int]] = [
            (ConfigurationError("bad config"), 2),
            (InputValidationError("bad input"), 2),
            (FileFormatError("bad format"), 2),
            (OutputExistsError(out_sdf), 2),
            (DependencyError("missing aimnet", package="aimnet"), 3),
            (GPUError("no cuda", reason="gpu_unavailable"), 4),
            (ModelLoadError("cache miss", model_name="aimnet2"), 5),
            (OptimizationError("no converged structures"), 7),
        ]
        for exc, expected_code in error_cases:

            def _raise(*_a: Any, _exc: Exception = exc, **_kw: Any) -> Any:
                raise _exc

            monkeypatch.setattr(conformers_api, "generate_conformers", _raise)
            res = runner.invoke(app, ["run", str(smi), "--k", "1", "--json"])
            assert res.exit_code == expected_code, f"Wrong exit code for {type(exc).__name__}"
            payload = json.loads(res.stdout)
            assert payload["success"] is False
            assert payload["exit_code"] == expected_code

        # Exit 130 (KeyboardInterrupt) with JSON Ctrl-C payload
        def _interrupt(*_a: Any, **_kw: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(conformers_api, "generate_conformers", _interrupt)
        res130 = runner.invoke(app, ["run", str(smi), "--k", "1", "--json"])
        assert res130.exit_code == 130
        ctrlc_payload = json.loads(res130.stdout)
        assert ctrlc_payload["success"] is False
        assert ctrlc_payload["interrupted"] is True
        assert ctrlc_payload["exit_code"] == 130

    def test_property_commands_energy_optimize_thermo_grimme_and_tautomers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sdf = tmp_path / "in.sdf"
        write_sdf_atomic(sdf, [_make_3d_mol("CCO", "eth")])
        smi = tmp_path / "taut.smi"
        smi.write_text("O=c1cccc[nH]1 pyr\n", encoding="utf-8")

        # energy
        monkeypatch.setattr(
            energy_api,
            "compute_energy",
            lambda *_a, **_kw: EnergyResult(
                output_path=tmp_path / "in_aimnet2_E.sdf",
                molecules=(),
                energies_hartree=(-154.9,),
                skipped=(),
                elapsed_seconds=0.1,
            ),
        )
        r_energy = runner.invoke(app, ["energy", str(sdf), "--json"])
        assert r_energy.exit_code == 0
        assert json.loads(r_energy.stdout)["command"] == "energy"

        # optimize
        monkeypatch.setattr(
            optimize_api,
            "optimize_geometry",
            lambda *_a, **_kw: OptimizeResult(
                output_path=tmp_path / "in_aimnet2_opt.sdf",
                molecules=(),
                n_converged=1,
                n_failed=0,
                skipped=(),
                elapsed_seconds=0.2,
            ),
        )
        r_opt = runner.invoke(app, ["optimize", str(sdf), "--json"])
        assert r_opt.exit_code == 0
        assert json.loads(r_opt.stdout)["command"] == "optimize"

        # thermo --thermo-model grimme
        seen_thermo_kwargs: dict[str, Any] = {}

        def _fake_thermo(*_a: Any, **kwargs: Any) -> ThermoResult:
            seen_thermo_kwargs.update(kwargs)
            return ThermoResult(
                output_path=tmp_path / "in_aimnet2_G.sdf",
                molecules=(),
                n_succeeded=1,
                n_failed=0,
                skipped=(),
                elapsed_seconds=0.3,
            )

        monkeypatch.setattr(thermo_api, "compute_thermo", _fake_thermo)
        r_thermo = runner.invoke(app, ["thermo", str(sdf), "--thermo-model", "grimme", "--json"])
        assert r_thermo.exit_code == 0
        assert seen_thermo_kwargs["thermo_model"] == "grimme"
        assert json.loads(r_thermo.stdout)["command"] == "thermo"

        # tautomers (exit 0 and exit 6 on partial failure)
        monkeypatch.setattr(
            tautomers_api,
            "generate_tautomers",
            lambda *_a, **_kw: TautomerResult(
                output_path=tmp_path / "taut_out.sdf",
                molecules=(),
                n_molecules=1,
                n_tautomers=2,
                failures=(),
                elapsed_seconds=0.4,
            ),
        )
        r_taut_ok = runner.invoke(app, ["tautomers", str(smi), "--k", "2", "--json"])
        assert r_taut_ok.exit_code == 0
        assert json.loads(r_taut_ok.stdout)["command"] == "tautomers"

        monkeypatch.setattr(
            tautomers_api,
            "generate_tautomers",
            lambda *_a, **_kw: TautomerResult(
                output_path=tmp_path / "taut_out.sdf",
                molecules=(),
                n_molecules=0,
                n_tautomers=0,
                failures=(FailedRecord(id="pyr", reason="no_valid_tautomers"),),
                elapsed_seconds=0.4,
            ),
        )
        r_taut_partial = runner.invoke(app, ["tautomers", str(smi), "--k", "2", "--json"])
        assert r_taut_partial.exit_code == 6

    def test_json_stdout_isolated_against_foreign_stdout_chatter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        smi = tmp_path / "chatter.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")

        def _noisy_generate(*_a: Any, **_kw: Any) -> ConformerResult:
            print("Warp 1.6.0 initialized — FOREIGN STDOUT BANNER")
            return ConformerResult(
                output_path=tmp_path / "out.sdf",
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.1,
            )

        monkeypatch.setattr(conformers_api, "generate_conformers", _noisy_generate)
        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--json"])
        assert res.exit_code == 0
        parsed = json.loads(res.stdout)
        assert parsed["success"] is True
        assert "FOREIGN STDOUT BANNER" not in res.stdout
        assert "FOREIGN STDOUT BANNER" in res.stderr

    def test_non_tty_progress_gating_and_optimization_display_chunk_eviction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        smi = tmp_path / "prog.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        observed_progress_args: list[Any] = []

        def _capture_progress(*_a: Any, **kwargs: Any) -> ConformerResult:
            observed_progress_args.append(kwargs.get("progress"))
            return ConformerResult(
                output_path=tmp_path / "out.sdf",
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.1,
            )

        monkeypatch.setattr(conformers_api, "generate_conformers", _capture_progress)

        # Under CliRunner, error_console.is_terminal is False -> progress callback MUST be None
        assert run_cmd_mod.error_console.is_terminal is False
        res = runner.invoke(app, ["run", str(smi), "--k", "1"])
        assert res.exit_code == 0
        assert observed_progress_args == [None]

        # OptimizationDisplay chunk eviction: finished chunk's high step must not pin new chunk
        display = OptimizationDisplay()
        display.update(ProgressEvent(job=1, step=250, total=10, converged=10, dropped=0, active=0))
        assert display.step == 250
        assert display.active == 0

        display.update(ProgressEvent(job=2, step=4, total=8, converged=2, dropped=0, active=6))
        assert display.step == 4
        assert display.total == 8
        assert display.active == 6
        assert display.converged == 2
        assert display.as_stats() == {
            "total": 8,
            "converged": 2,
            "active": 6,
            "dropped": 0,
            "step": 4,
        }
        panel = display.make_panel()
        assert panel.title is not None

    def test_rich_markup_escaping_on_bracketed_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bracket_dir = tmp_path / "[bar]"
        bracket_dir.mkdir()
        smi = bracket_dir / "mols.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        rel_smi = Path("[bar]") / "mols.smi"
        rel_out = Path("[bar]") / "out.sdf"
        monkeypatch.chdir(tmp_path)

        monkeypatch.setattr(
            conformers_api,
            "generate_conformers",
            lambda *_a, **_kw: ConformerResult(
                output_path=rel_out,
                molecules=None,
                n_molecules=1,
                n_conformers=1,
                failures=(),
                elapsed_seconds=0.2,
                job_dir=Path("[bar]") / "mols_job",
            ),
        )
        res_ok = runner.invoke(app, ["run", str(rel_smi), "--k", "1"])
        assert res_ok.exit_code == 0
        assert "[bar]/mols.smi" in res_ok.stdout
        assert "[bar]/out.sdf" in res_ok.stdout

        def _fail_with_brackets(*_a: Any, **_kw: Any) -> Any:
            raise ConfigurationError(f"Failed reading {rel_smi} with [/red] tag")

        monkeypatch.setattr(conformers_api, "generate_conformers", _fail_with_brackets)
        res_err = runner.invoke(app, ["run", str(rel_smi), "--k", "1"])
        assert res_err.exit_code == 2
        assert "[bar]/mols.smi" in res_err.stderr
        assert "[/red]" in res_err.stderr


# ---------------------------------------------------------------------------
# 5. Docs & notebook hygiene
# ---------------------------------------------------------------------------


class TestDocsAndNotebookHygiene:
    """Guardrails for example notebooks, Sphinx RST docs, and API reference completeness."""

    def test_all_example_notebooks_compile_and_auto3d_imports_resolve(self) -> None:
        notebooks = sorted(EXAMPLES_DIR.glob("*.ipynb"))
        assert notebooks, f"No example notebooks found under {EXAMPLES_DIR}"

        syntax_errors: list[str] = []
        import_errors: list[str] = []

        for nb_path in notebooks:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                src = "".join(cell.get("source", []))
                if not src.strip():
                    continue
                label = f"{nb_path.name}:cell[{idx}]"
                try:
                    compile(src, label, "exec")
                    tree = ast.parse(src, filename=label)
                except SyntaxError as exc:
                    syntax_errors.append(f"{label}: {exc}")
                    continue

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "Auto3D" or alias.name.startswith("Auto3D."):
                                try:
                                    importlib.import_module(alias.name)
                                except Exception as exc:
                                    import_errors.append(f"{label}: import {alias.name} -> {exc}")
                    elif isinstance(node, ast.ImportFrom) and node.module is not None:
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
                                    # Could be a submodule import (`from Auto3D.api import conformers`)
                                    try:
                                        importlib.import_module(f"{node.module}.{alias.name}")
                                    except Exception as exc:
                                        import_errors.append(
                                            f"{label}: from {node.module} import {alias.name} -> {exc}"
                                        )

        assert not syntax_errors, "Notebook SyntaxErrors:\n" + "\n".join(syntax_errors)
        assert not import_errors, "Unresolved Auto3D imports in notebooks:\n" + "\n".join(
            import_errors
        )

    def test_every_sdmolsupplier_in_docs_passes_removehs_false(self) -> None:
        rst_files = sorted(DOCS_SOURCE.rglob("*.rst"))
        assert rst_files, f"No .rst files found under {DOCS_SOURCE}"

        missing_remove_hs: list[str] = []
        pattern = re.compile(r"SDMolSupplier\(")
        for rst in rst_files:
            text = rst.read_text(encoding="utf-8")
            for match in pattern.finditer(text):
                call_args = _extract_parenthesized_call(text, match.end() - 1)
                if not re.search(r"removeHs\s*=\s*False", call_args):
                    line_no = text.count("\n", 0, match.start()) + 1
                    missing_remove_hs.append(
                        f"{rst.relative_to(REPO_ROOT)}:{line_no}: SDMolSupplier{call_args}"
                    )

        assert not missing_remove_hs, (
            "SDMolSupplier calls in docs/source must pass removeHs=False:\n"
            + "\n".join(missing_remove_hs)
        )

    def test_no_stale_cuda118_or_unmeasured_speedup_claims_in_docs(self) -> None:
        forbidden_patterns = (
            re.compile(r"cu118", re.IGNORECASE),
            re.compile(r"cuda/11\.8", re.IGNORECASE),
            re.compile(r"~1\.5x\s+faster", re.IGNORECASE),
        )
        violations: list[str] = []

        for doc_file in sorted(DOCS_SOURCE.rglob("*")):
            if not doc_file.is_file():
                continue
            if doc_file.suffix.lower() not in {".rst", ".md", ".py", ".txt"}:
                continue
            text = doc_file.read_text(encoding="utf-8", errors="replace")
            for line_no, line in enumerate(text.splitlines(), start=1):
                for pat in forbidden_patterns:
                    if pat.search(line):
                        violations.append(
                            f"{doc_file.relative_to(REPO_ROOT)}:{line_no}: {line.strip()}"
                        )

        assert not violations, (
            "Stale CUDA 11.8 or unmeasured speedup claims in docs/source:\n" + "\n".join(violations)
        )

    def test_api_rst_documents_every_public_export_and_resolves(self) -> None:
        api_rst = DOCS_SOURCE / "api.rst"
        assert api_rst.is_file()
        text = api_rst.read_text(encoding="utf-8")

        documented_paths: list[str] = []
        in_autosummary = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(".. autosummary::"):
                in_autosummary = True
                continue
            if in_autosummary:
                if not stripped:
                    continue
                if stripped.startswith(":"):
                    continue
                if line.startswith((" ", "\t")) and stripped.startswith("Auto3D."):
                    documented_paths.append(stripped)
                else:
                    in_autosummary = False

        assert documented_paths, "No autosummary entries parsed from docs/source/api.rst"

        documented_names = {path.rsplit(".", 1)[-1] for path in documented_paths}
        expected_exports = {name for name in Auto3D.__all__ if name != "__version__"}
        missing = sorted(expected_exports - documented_names)
        assert not missing, f"Names in Auto3D.__all__ missing from docs/source/api.rst: {missing}"

        unresolved: list[str] = []
        for dotted in documented_paths:
            mod_name, attr_name = dotted.rsplit(".", 1)
            try:
                mod = importlib.import_module(mod_name)
                getattr(mod, attr_name)
            except Exception as exc:
                unresolved.append(f"{dotted} -> {exc}")

        assert not unresolved, "Unresolved symbols in docs/source/api.rst:\n" + "\n".join(
            unresolved
        )
