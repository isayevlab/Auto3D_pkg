"""Focused regression tests for Wave 2 (W2-D) CLI, typing, preflight, and doc fixes.

Covers:
- QUAL-1: PEP 561 ``py.typed`` preservation on top-level ``Auto3D`` imports.
- API-2: Rich markup escaping across CLI error panels, console helpers, results,
  validation tables, and config panels.
- API-3: ``auto3d validate`` / runner parity (duplicate IDs, empty files, blank SDF
  names) and ``auto3d config validate --partial`` / ``--template``.
- API-4: ``classify_engine`` + ``is_custom_path`` + ``preflight_model`` wiring in
  ``entry._run_setup.prepare_single_file_run`` and ``auto3d models test``.
- API-5: Pre-run parameter validation on ``tautomers``, ``thermo``, and ``optimize``.
- API-6: ``OptimizationDisplay`` / ``execute_run`` chunk eviction and non-TTY /
  ``AUTO3D_PROGRESS=off`` gating.
- API-7 & API-9: ``config init`` atomic writes + dangling-symlink refusal,
  non-string YAML keys exiting 2, and legacy YAML missing selector failing before
  printing the banner.
- API-10: ``models info aimnet2-nse`` open-shell accuracy, ``models list``
  aimnet availability detection, stderr-only spinners, and structured JSON on
  ``run --json`` Ctrl-C interruption.
- QUAL-4 / QUAL-5 / QUAL-6: Notebook AST/import resolution and compilation,
  ``removeHs=False`` on all ``SDMolSupplier`` calls across ``docs/source/``,
  and documentation accuracy spot-checks.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from rich.console import Console
from typer.testing import CliRunner

import Auto3D
import Auto3D.engines.model_factory as model_factory_mod
import Auto3D.entry._run_setup as run_setup_mod
import Auto3D.entry.ASE.geometry as ase_geometry_mod
import Auto3D.entry.ASE.thermo as ase_thermo_mod
import Auto3D.entry.auto3D as entry_auto3d_mod
import Auto3D.entry.tautomer as entry_tautomer_mod
import Auto3D.presentation.auto3Dcli as legacy_cli_mod
import Auto3D.presentation.cli.commands.models as models_cmd_mod
import Auto3D.presentation.cli.commands.validate as validate_cmd_mod
import Auto3D.presentation.cli.console as console_mod
import Auto3D.presentation.cli.errors as errors_mod
import Auto3D.presentation.cli.results as results_mod
from Auto3D.foundation.exceptions import ConfigurationError, ModelLoadError
from Auto3D.presentation.cli.app import app
from Auto3D.presentation.cli.config_schema import load_yaml_config
from tests.helpers_adapter import FakeAdapter
from tests.helpers_no_aimnet import hide_aimnet

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs" / "source"
EXAMPLE_DIR = REPO_ROOT / "example"

runner = CliRunner()


def _write_minimal_sdf(path: Path, mol_name: str = "mol1") -> Path:
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    mol.SetProp("_Name", mol_name)
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    return path


def _write_minimal_smi(path: Path, content: str = "CCO mol1\n") -> Path:
    path.write_text(content, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# QUAL-1: PEP 561 py.typed on top-level Auto3D imports
# ---------------------------------------------------------------------------


class TestPublicInitTyping:
    def test_top_level_init_does_not_leak_typing_symbols(self):
        exported = set(dir(Auto3D))
        assert "TYPE_CHECKING" not in exported
        assert "Any" not in exported
        assert set(Auto3D.__all__) <= exported

    def test_mypy_strict_resolves_top_level_imports_and_rejects_unknown(self, tmp_path):
        if importlib.util.find_spec("mypy") is None:
            pytest.skip("mypy not installed")

        ok_file = tmp_path / "ok_imports.py"
        ok_file.write_text(
            "from Auto3D import Auto3DOptions, calc_thermo, main\n"
            "\n"
            "reveal_type(main)\n"
            "reveal_type(Auto3DOptions)\n"
            "reveal_type(calc_thermo)\n",
            encoding="utf-8",
        )
        bad_file = tmp_path / "bad_import.py"
        bad_file.write_text(
            "from Auto3D import does_not_exist\n\n_ = does_not_exist\n",
            encoding="utf-8",
        )

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "--strict",
                "--no-incremental",
                "--cache-dir=/dev/null",
                "--follow-imports=silent",
                str(ok_file),
                str(bad_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

        combined = proc.stdout + "\n" + proc.stderr
        assert proc.returncode != 0, f"expected bad_import.py to fail mypy:\n{combined}"

        ok_lines = [line for line in combined.splitlines() if ok_file.name in line]
        ok_errors = [line for line in ok_lines if ": error:" in line]
        assert not ok_errors, f"unexpected mypy errors on valid top-level imports:\n{ok_lines}"

        revealed = [line for line in ok_lines if "Revealed type is" in line]
        assert len(revealed) == 3, f"expected 3 reveal_type notes, got:\n{ok_lines}"
        for line in revealed:
            assert 'Revealed type is "Any"' not in line, f"top-level import degraded to Any: {line}"

        assert any(
            bad_file.name in line and "does_not_exist" in line and ": error:" in line
            for line in combined.splitlines()
        ), f"expected mypy error for unknown symbol does_not_exist:\n{combined}"


# ---------------------------------------------------------------------------
# API-2: Rich markup escaping across CLI presentation helpers & commands
# ---------------------------------------------------------------------------


class TestRichMarkupEscaping:
    def test_validate_smiles_with_brackets_does_not_crash(self, tmp_path):
        smi_file = tmp_path / "tricky.smi"
        smi_file.write_text("C[/C]=C/C mol_[red]1[/red]\n", encoding="utf-8")

        result = runner.invoke(app, ["validate", str(smi_file)])

        assert result.exit_code == 2
        assert "MarkupError" not in result.output
        assert "C[/C]=C/C" in result.output

    def test_rich_helpers_preserve_literal_brackets(self, monkeypatch):
        buf = io.StringIO()
        cap_console = Console(file=buf, force_terminal=False, width=200, emoji=False)

        monkeypatch.setattr(console_mod, "console", cap_console)
        monkeypatch.setattr(console_mod, "error_console", cap_console)
        monkeypatch.setattr(errors_mod, "error_console", cap_console)
        monkeypatch.setattr(results_mod, "console", cap_console)

        bracket_path = "/tmp/[bar]/mols.smi"
        console_mod.print_banner(bracket_path, "AIMNET[/red]", "CUDA:[0]", "k=1")
        console_mod.print_success(f"Saved {bracket_path}")
        console_mod.print_warning(f"Check [/bold] {bracket_path}")
        console_mod.print_error(f"Failed at {bracket_path}", hint="See [/red] path")

        results_mod.print_results_summary(
            results_mod.RunSummary(
                success_count=1,
                failed_count=1,
                total_conformers=2,
                output_path="/tmp/[bar]/out.sdf",
                elapsed_seconds=3.0,
            )
        )
        results_mod.print_failures(
            [results_mod.FailedMolecule(name="mol[/red]", error="bad [/bold] C[/C]=C/C")],
            verbose=True,
        )

        with pytest.raises(SystemExit) as exc1:
            errors_mod.handle_error(
                ConfigurationError(f"Bad path {bracket_path}", hint="Fix [/red] path")
            )
        assert exc1.value.code == 2

        with pytest.raises(SystemExit) as exc2:
            errors_mod.handle_error(RuntimeError("boom [/red]"))
        assert exc2.value.code == 1

        with pytest.raises(SystemExit) as exc3:
            errors_mod.handle_interrupt(job_hint="/tmp/[bar]/mols_job")
        assert exc3.value.code == 130

        rendered = buf.getvalue()
        assert "MarkupError" not in rendered
        assert bracket_path in rendered
        assert "/tmp/[bar]/out.sdf" in rendered
        assert "mol[/red]" in rendered
        assert "C[/C]=C/C" in rendered
        assert "/tmp/[bar]/mols_job" in rendered

    def test_config_commands_handle_bracketed_directory_paths(self, tmp_path):
        bracket_dir = tmp_path / "[bar]"
        bracket_dir.mkdir()
        cfg = bracket_dir / "cfg.yaml"

        res_init = runner.invoke(app, ["config", "init", "-o", str(cfg)])
        assert res_init.exit_code == 0, res_init.output
        assert "[bar]" in res_init.output

        res_show = runner.invoke(app, ["config", "show", str(cfg)])
        assert res_show.exit_code == 0, res_show.output
        assert "[bar]" in res_show.output

        res_val = runner.invoke(app, ["config", "validate", "--partial", str(cfg)])
        assert res_val.exit_code == 0, res_val.output


# ---------------------------------------------------------------------------
# API-3: validate/run parity via CLI & config validate --partial / --template
# ---------------------------------------------------------------------------


class TestValidateAndConfigPartial:
    def test_cli_validate_rejects_duplicate_ids_empty_files_and_blank_sdf_name(self, tmp_path):
        dup_smi = _write_minimal_smi(tmp_path / "dup.smi", "CCO mol1\nCCC mol1\n")
        res_dup = runner.invoke(app, ["validate", str(dup_smi), "--json"])
        assert res_dup.exit_code == 2
        doc_dup = json.loads(res_dup.stdout)
        assert doc_dup["success"] is False
        assert any("Duplicate" in err["error"] for err in doc_dup["errors"])

        empty_smi = _write_minimal_smi(tmp_path / "empty.smi", "# comment only\n")
        res_empty_smi = runner.invoke(app, ["validate", str(empty_smi), "--json"])
        assert res_empty_smi.exit_code == 2
        doc_empty_smi = json.loads(res_empty_smi.stdout)
        assert doc_empty_smi["success"] is False
        assert doc_empty_smi["molecules"] == 0

        blank_sdf = _write_minimal_sdf(tmp_path / "blank.sdf", mol_name="   ")
        res_blank_sdf = runner.invoke(app, ["validate", str(blank_sdf)])
        assert res_blank_sdf.exit_code == 2

        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_text("", encoding="utf-8")
        res_empty_sdf = runner.invoke(app, ["validate", str(empty_sdf), "--json"])
        assert res_empty_sdf.exit_code == 2
        doc_empty_sdf = json.loads(res_empty_sdf.stdout)
        assert doc_empty_sdf["success"] is False
        assert doc_empty_sdf["molecules"] == 0

    def test_config_validate_partial_and_template_flags(self, tmp_path, monkeypatch):
        settings_only = tmp_path / "template.yaml"
        settings_only.write_text("opt_steps: 1000\nuse_gpu: false\n", encoding="utf-8")

        # Without aimnet installed, partial/template mode must NOT trigger default AIMNET resolution.
        hide_aimnet(monkeypatch)
        assert (
            runner.invoke(app, ["config", "validate", "--partial", str(settings_only)]).exit_code
            == 0
        )
        assert (
            runner.invoke(app, ["config", "validate", "--template", str(settings_only)]).exit_code
            == 0
        )

        # Non-partial validation on a selector-less ANI2xt config still fails with exit 2.
        no_selector = tmp_path / "no_selector.yaml"
        no_selector.write_text("optimizing_engine: ANI2xt\nuse_gpu: false\n", encoding="utf-8")
        assert runner.invoke(app, ["config", "validate", str(no_selector)]).exit_code == 2
        assert (
            runner.invoke(app, ["config", "validate", "--partial", str(no_selector)]).exit_code == 0
        )

        # Invalid bounds or conflicting selectors must still fail even with --partial.
        bad_bounds = tmp_path / "bad_bounds.yaml"
        bad_bounds.write_text("opt_steps: -5\n", encoding="utf-8")
        assert (
            runner.invoke(app, ["config", "validate", "--partial", str(bad_bounds)]).exit_code == 2
        )

        both_selectors = tmp_path / "both.yaml"
        both_selectors.write_text("k: 1\nwindow: 3.0\n", encoding="utf-8")
        assert (
            runner.invoke(app, ["config", "validate", "--partial", str(both_selectors)]).exit_code
            == 2
        )


# ---------------------------------------------------------------------------
# API-4: Preflight & classify_engine wiring
# ---------------------------------------------------------------------------


class TestPreflightWiring:
    def test_prepare_single_file_run_passes_is_custom_path_and_calls_preflight_before_device(
        self, tmp_path, monkeypatch
    ):
        sdf = _write_minimal_sdf(tmp_path / "in.sdf")
        custom_pt = tmp_path / "my_custom_nnp.pt"
        custom_pt.write_bytes(b"stub")

        events: list[tuple[str, object]] = []
        orig_default_output_path = run_setup_mod.default_output_path

        def spy_default_output_path(path, model_name, suffix, *, is_custom_path=False):
            events.append(("default_output_path", is_custom_path))
            return orig_default_output_path(path, model_name, suffix, is_custom_path=is_custom_path)

        def spy_preflight(name):
            events.append(("preflight_model", name))

        def spy_get_device(gpu_idx, *, use_gpu=True):
            events.append(("get_device", gpu_idx))
            return torch.device("cpu")

        monkeypatch.setattr(run_setup_mod, "default_output_path", spy_default_output_path)
        monkeypatch.setattr(run_setup_mod, "preflight_model", spy_preflight)
        monkeypatch.setattr(run_setup_mod, "get_device", spy_get_device)

        run_setup_mod.prepare_single_file_run(
            str(sdf),
            str(custom_pt),
            gpu_idx=0,
            use_gpu=False,
            allow_tf32=False,
            out_path=None,
            overwrite=True,
            tag="E",
        )
        assert ("default_output_path", True) in events
        preflight_idx = next(i for i, (k, _) in enumerate(events) if k == "preflight_model")
        device_idx = next(i for i, (k, _) in enumerate(events) if k == "get_device")
        assert preflight_idx < device_idx

        events.clear()
        run_setup_mod.prepare_single_file_run(
            str(sdf),
            "ANI2xt",
            gpu_idx=0,
            use_gpu=False,
            allow_tf32=False,
            out_path=None,
            overwrite=True,
            tag="E",
        )
        assert ("default_output_path", False) in events

    def test_prepare_single_file_run_offline_empty_cache_raises_model_load_error_before_device(
        self, tmp_path, monkeypatch
    ):
        if importlib.util.find_spec("aimnet") is None:
            pytest.skip("aimnet not installed")

        sdf = _write_minimal_sdf(tmp_path / "in.sdf")
        empty_cache = tmp_path / "empty_aimnet_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("AUTO3D_OFFLINE", "1")
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

        def fail_get_device(gpu_idx, *, use_gpu=True):
            raise AssertionError("get_device must not run when preflight fails")

        monkeypatch.setattr(run_setup_mod, "get_device", fail_get_device)

        with pytest.raises(ModelLoadError):
            run_setup_mod.prepare_single_file_run(
                str(sdf),
                "AIMNET",
                gpu_idx=0,
                use_gpu=False,
                allow_tf32=False,
                out_path=None,
                overwrite=True,
                tag="E",
            )

    def test_models_test_missing_custom_path_exits_2_and_offline_cache_exits_5(
        self, tmp_path, monkeypatch
    ):
        missing = tmp_path / "does_not_exist.pt"
        res_missing = runner.invoke(app, ["models", "test", str(missing), "--no-gpu"])
        assert res_missing.exit_code == 2

        if importlib.util.find_spec("aimnet") is None:
            pytest.skip("aimnet not installed")

        empty_cache = tmp_path / "empty_aimnet_cache"
        empty_cache.mkdir()
        monkeypatch.setenv("AUTO3D_OFFLINE", "1")
        monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

        res_offline = runner.invoke(app, ["models", "test", "AIMNET", "--no-gpu"])
        assert res_offline.exit_code == 5


# ---------------------------------------------------------------------------
# API-5: Pre-run validation on tautomers, thermo, optimize
# ---------------------------------------------------------------------------


class TestPropertyCommandPreRunValidation:
    @pytest.mark.parametrize(
        "extra_args",
        [
            ["--tauto-k", "0"],
            ["--tauto-k", "-1"],
            ["--tauto-window", "0"],
            ["--tauto-window", "-2.5"],
        ],
    )
    def test_tautomers_rejects_invalid_selector_up_front(self, tmp_path, monkeypatch, extra_args):
        smi = _write_minimal_smi(tmp_path / "mols.smi")

        def must_not_run(*args, **kwargs):
            raise AssertionError("get_stable_tautomers must not run on invalid CLI parameters")

        monkeypatch.setattr(entry_tautomer_mod, "get_stable_tautomers", must_not_run)
        res = runner.invoke(app, ["tautomers", str(smi), "--no-gpu", *extra_args])
        assert res.exit_code == 2

    @pytest.mark.parametrize(
        "extra_args",
        [
            ["--temperature", "0"],
            ["--temperature", "-10"],
            ["--temperature", "nan"],
            ["--temperature", "inf"],
            ["--opt-tol", "0"],
            ["--opt-steps", "0"],
            ["--low-freq-cutoff", "-1"],
        ],
    )
    def test_thermo_rejects_invalid_parameters_up_front(self, tmp_path, monkeypatch, extra_args):
        sdf = _write_minimal_sdf(tmp_path / "mols.sdf")

        def must_not_run(*args, **kwargs):
            raise AssertionError("calc_thermo must not run on invalid CLI parameters")

        monkeypatch.setattr(ase_thermo_mod, "calc_thermo", must_not_run)
        res = runner.invoke(app, ["thermo", str(sdf), "--no-gpu", *extra_args])
        assert res.exit_code == 2

    @pytest.mark.parametrize(
        "extra_args",
        [
            ["--opt-steps", "0"],
            ["--opt-tol", "0"],
            ["--opt-tol", "-0.1"],
            ["--batchsize-atoms", "0"],
            ["--patience", "0"],
        ],
    )
    def test_optimize_rejects_invalid_parameters_up_front(self, tmp_path, monkeypatch, extra_args):
        sdf = _write_minimal_sdf(tmp_path / "mols.sdf")

        def must_not_run(*args, **kwargs):
            raise AssertionError("opt_geometry must not run on invalid CLI parameters")

        monkeypatch.setattr(ase_geometry_mod, "opt_geometry", must_not_run)
        res = runner.invoke(app, ["optimize", str(sdf), "--no-gpu", *extra_args])
        assert res.exit_code == 2


# ---------------------------------------------------------------------------
# API-6: AUTO3D_PROGRESS=off gating & chunk eviction
# ---------------------------------------------------------------------------


class TestProgressGatingAndChunkEviction:
    def test_auto3d_progress_off_disables_live_even_on_tty(self, tmp_path, monkeypatch):
        smi = _write_minimal_smi(tmp_path / "mols.smi")
        captured: dict[str, object] = {}

        def fake_main(options, progress_callback=None):
            captured["progress_callback"] = progress_callback
            return str(tmp_path / "out.sdf")

        monkeypatch.setattr(console_mod.error_console, "_force_terminal", True)
        monkeypatch.setenv("AUTO3D_PROGRESS", "off")
        monkeypatch.setattr(entry_auto3d_mod, "main", fake_main)

        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--engine", "ANI2xt", "--no-gpu"])
        assert res.exit_code == 0, res.output
        assert captured["progress_callback"] is None

    def test_run_progress_cb_evicts_finished_chunks_so_step_is_not_pinned(
        self, tmp_path, monkeypatch
    ):
        smi = _write_minimal_smi(tmp_path / "mols.smi")

        def fake_main(options, progress_callback=None):
            assert progress_callback is not None
            # Chunk 1 finishes at step 400.
            progress_callback({"job": 1, "converged": 10, "active": 0, "dropped": 0, "step": 400})
            # Chunk 2 is now active at step 12.
            progress_callback({"job": 2, "converged": 1, "active": 9, "dropped": 0, "step": 12})
            raise KeyboardInterrupt

        monkeypatch.setattr(console_mod.error_console, "_force_terminal", True)
        monkeypatch.delenv("AUTO3D_PROGRESS", raising=False)
        monkeypatch.setattr(entry_auto3d_mod, "main", fake_main)

        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--engine", "ANI2xt", "--no-gpu"])
        assert res.exit_code == 130
        assert "step 12" in res.output
        assert "step 400" not in res.output


# ---------------------------------------------------------------------------
# API-7 & API-9: Atomic config init, non-string YAML keys, legacy YAML selector
# ---------------------------------------------------------------------------


class TestConfigSecurityAndLegacyCLI:
    def test_config_init_refuses_dangling_symlink_and_force_replaces_atomically(self, tmp_path):
        target = tmp_path / "never_created.yaml"
        link = tmp_path / "auto3d.yaml"
        link.symlink_to(target)

        res_refused = runner.invoke(app, ["config", "init", "-o", str(link)])
        assert res_refused.exit_code == 2
        assert link.is_symlink()
        assert not target.exists()

        res_forced = runner.invoke(app, ["config", "init", "-o", str(link), "--force"])
        assert res_forced.exit_code == 0, res_forced.output
        assert link.is_file()
        assert not link.is_symlink()
        assert not target.exists()

    @pytest.mark.parametrize("raw_yaml", ["123: foo\nk: 1\n", "true: bar\nk: 1\n"])
    def test_non_string_yaml_keys_raise_configuration_error_and_exit_2(self, tmp_path, raw_yaml):
        cfg = tmp_path / "bad_keys.yaml"
        cfg.write_text(raw_yaml, encoding="utf-8")

        with pytest.raises(ConfigurationError, match="string"):
            load_yaml_config(cfg, resolve_engine=False)

        res = runner.invoke(app, ["config", "validate", str(cfg)])
        assert res.exit_code == 2

    def test_legacy_yaml_missing_selector_exits_2_before_banner(self, tmp_path, monkeypatch):
        smi = _write_minimal_smi(tmp_path / "mols.smi")
        cfg = tmp_path / "no_selector.yaml"
        cfg.write_text(
            f"path: {smi}\noptimizing_engine: ANI2xt\nuse_gpu: false\n",
            encoding="utf-8",
        )

        banner_called = False

        def spy_banner(*args, **kwargs):
            nonlocal banner_called
            banner_called = True

        monkeypatch.setattr(console_mod, "print_banner", spy_banner)

        with pytest.warns(DeprecationWarning), pytest.raises(SystemExit) as exc:
            legacy_cli_mod._run_legacy_yaml(str(cfg))

        assert exc.value.code == 2
        assert not banner_called


# ---------------------------------------------------------------------------
# API-10: Models info/list accuracy, stderr spinners, JSON interrupt output
# ---------------------------------------------------------------------------


class TestModelsAndStreamHygiene:
    def test_models_info_aimnet2_nse_documents_open_shell_spin_forwarding(self):
        res = runner.invoke(app, ["models", "info", "aimnet2-nse"])
        assert res.exit_code == 0, res.output
        lowered = res.output.lower()
        assert "open-shell" in lowered
        assert "multiplicity" in lowered
        assert "does not yet expose" not in lowered
        assert "default (singlet)" not in lowered

    def test_models_list_reflects_missing_aimnet_dependency(self, monkeypatch):
        hide_aimnet(monkeypatch)
        res = runner.invoke(app, ["models", "list"])
        assert res.exit_code == 0, res.output
        assert "Not installed" in res.output
        assert "Auto-download" not in res.output

    def test_validate_and_models_test_spinners_do_not_use_stdout_console(
        self, tmp_path, monkeypatch
    ):
        smi = _write_minimal_smi(tmp_path / "ok.smi")

        def forbid_stdout_status(*args, **kwargs):
            raise AssertionError("spinner must use error_console, not stdout console")

        monkeypatch.setattr(validate_cmd_mod.console, "status", forbid_stdout_status)
        monkeypatch.setattr(models_cmd_mod.console, "status", forbid_stdout_status)

        res_val = runner.invoke(app, ["validate", str(smi)])
        assert res_val.exit_code == 0, res_val.output

        monkeypatch.setattr(models_cmd_mod, "preflight_model", lambda engine: None)
        monkeypatch.setattr(
            model_factory_mod,
            "create_model",
            lambda engine, device: FakeAdapter(),
        )
        res_test = runner.invoke(app, ["models", "test", "ANI2xt", "--no-gpu"])
        assert res_test.exit_code == 0, res_test.output

    def test_run_json_interrupt_emits_structured_json(self, tmp_path, monkeypatch):
        smi = _write_minimal_smi(tmp_path / "mols.smi")

        def interrupt_main(options, progress_callback=None):
            raise KeyboardInterrupt

        monkeypatch.setattr(entry_auto3d_mod, "main", interrupt_main)

        res = runner.invoke(
            app,
            ["run", str(smi), "--k", "1", "--engine", "ANI2xt", "--no-gpu", "--json"],
        )
        assert res.exit_code == 130
        payload = json.loads(res.stdout)
        assert payload["success"] is False
        assert payload["interrupted"] is True
        assert payload["exit_code"] == 130
        assert "job_directory" in payload


# ---------------------------------------------------------------------------
# QUAL-4 / QUAL-5 / QUAL-6: Notebook AST/import hygiene & Docs checks
# ---------------------------------------------------------------------------


def _strip_ipython_lines(source: str) -> str:
    cleaned: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("%", "!")):
            cleaned.append("")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _extract_sdmolsupplier_calls(text: str) -> list[str]:
    """Return every ``SDMolSupplier(...)`` argument substring using balanced parens."""
    calls: list[str] = []
    needle = "SDMolSupplier("
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        start = idx + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        calls.append(text[start : i - 1])
        pos = i
    return calls


class TestNotebooksAndDocsHygiene:
    def test_all_notebook_auto3d_imports_resolve_and_all_notebooks_compile(self):
        notebooks = sorted(EXAMPLE_DIR.glob("*.ipynb"))
        assert notebooks, f"no notebooks found under {EXAMPLE_DIR}"

        import_count = 0

        for nb_path in notebooks:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            for cell_idx, cell in enumerate(nb.get("cells", [])):
                if cell.get("cell_type") != "code":
                    continue
                raw_source = "".join(cell.get("source", []))
                src = _strip_ipython_lines(raw_source)
                tree = ast.parse(src, filename=f"{nb_path.name}#cell{cell_idx}")
                compile(src, f"{nb_path.name}#cell{cell_idx}", "exec")
                assert "enumerate_isomer=" not in raw_source, (
                    f"deprecated enumerate_isomer= in {nb_path.name} cell {cell_idx}"
                )
                assert "from Auto3D.tautomer import" not in raw_source, (
                    f"removed Auto3D.tautomer import in {nb_path.name} cell {cell_idx}"
                )

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name == "Auto3D" or alias.name.startswith("Auto3D."):
                                import_count += 1
                                importlib.import_module(alias.name)
                    elif isinstance(node, ast.ImportFrom):
                        mod_name = node.module or ""
                        if mod_name == "Auto3D" or mod_name.startswith("Auto3D."):
                            mod = importlib.import_module(mod_name)
                            for alias in node.names:
                                if alias.name == "*":
                                    continue
                                import_count += 1
                                if not hasattr(mod, alias.name):
                                    importlib.import_module(f"{mod_name}.{alias.name}")

        assert import_count > 0

    def test_all_docs_sdmolsupplier_calls_set_removehs_false(self):
        rst_files = sorted(DOCS_DIR.rglob("*.rst"))
        assert rst_files
        total_calls = 0
        offenders: list[str] = []

        for rst in rst_files:
            calls = _extract_sdmolsupplier_calls(rst.read_text(encoding="utf-8"))
            for arg_str in calls:
                total_calls += 1
                if not re.search(r"removeHs\s*=\s*False", arg_str):
                    offenders.append(f"{rst.relative_to(REPO_ROOT)}: SDMolSupplier({arg_str!r})")

        assert total_calls >= 20, (
            f"expected >=20 SDMolSupplier examples in docs, found {total_calls}"
        )
        assert not offenders, "SDMolSupplier calls missing removeHs=False:\n  " + "\n  ".join(
            offenders
        )

    def test_docs_audit_corrections_stay_accurate(self):
        advanced = (DOCS_DIR / "advanced_usage.rst").read_text(encoding="utf-8")
        assert "10 mantissa bits" in advanced
        assert "16,384" in advanced or "16384" in advanced
        assert "--gpu-idx" in advanced
        assert "~1.5x faster" not in advanced

        migration = (DOCS_DIR / "migration-3.0.rst").read_text(encoding="utf-8")
        assert "GoodVibes" in migration

        usage = (DOCS_DIR / "usage.rst").read_text(encoding="utf-8")
        assert "aimnet2-nse" in usage.lower()
        assert "ZPE_hartree" in usage
        assert "--no-enumerate-isomer " not in usage
        assert "enumerate_isomer=" not in usage

        cli_doc = (DOCS_DIR / "cli.rst").read_text(encoding="utf-8")
        for token in ("--low-freq-cutoff", "--relative-gibbs", "AUTO3D_PROGRESS", "AUTO3D_OFFLINE"):
            assert token in cli_doc

        custom_nnp = (DOCS_DIR / "howto" / "custom_nnp.rst").read_text(encoding="utf-8")
        assert "auto3d energy" in custom_nnp

        for rst in DOCS_DIR.rglob("*.rst"):
            content = rst.read_text(encoding="utf-8")
            assert "cu118" not in content, f"stale cu118 reference in {rst}"
            assert "cuda/11.8" not in content, f"stale cuda/11.8 reference in {rst}"

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert "enumerate_isomer=" not in readme
        assert "enumerate_isomers" in readme
