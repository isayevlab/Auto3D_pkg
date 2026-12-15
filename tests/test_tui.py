"""Headless Textual Pilot tests for the Auto3D 4.0 interactive TUI workbench."""

from __future__ import annotations

import asyncio
import csv
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("textual")

from rdkit import Chem
from rdkit.Chem import rdDistGeom
from rdkit.Geometry import Point3D
from textual.widgets import Button, DataTable, Input, Select, Static, Switch

import Auto3D.api.conformers as conformers_api
from Auto3D.cli.tui.app import (
    TAB_INSPECTOR,
    TAB_LOGS,
    TAB_MODELS,
    TAB_RUN,
    Auto3DApp,
)
from Auto3D.cli.tui.inspector_pane import ExportModal
from Auto3D.domain.properties import (
    set_converged,
    set_energy,
    set_enthalpy,
    set_entropy,
    set_fmax,
    set_gibbs,
    set_is_transition_state,
    set_thermo_model,
    set_zpe,
)
from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.events import AdvisoryEvent
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.properties import EnergyBasis, PropertyKey
from Auto3D.io.results import ConformerResult
from Auto3D.io.sdf import open_sdf, write_sdf_atomic


class _FakeGpuProbe:
    def __init__(self, values: dict[int, int | None]) -> None:
        self._values = values
        self.calls: int = 0

    def free_memory_gb(self, gpu_idx: int) -> int | None:
        self.calls += 1
        return self._values.get(gpu_idx)


class _FakeCpuProbe:
    def __init__(self, gb: int = 64, source: str = "fake-ram") -> None:
        self._gb = gb
        self._source = source
        self.calls: int = 0

    def available_gb(self) -> tuple[int, str]:
        self.calls += 1
        return self._gb, self._source


def _make_3d_mol(smiles: str, name: str, *, seed: int = 42) -> Chem.Mol:
    base = Chem.MolFromSmiles(smiles)
    assert base is not None
    mol = Chem.AddHs(base)
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=seed) == 0
    mol.SetProp("_Name", name)
    return mol


def _create_rich_test_sdf(path: Path) -> Path:
    """Create a multi-molecule 3D SDF with E, G, thermo, TS, non-converged, and markup ID."""
    c0 = _make_3d_mol("CCCC", "mol_[evil]", seed=11)
    c0.SetProp(PropertyKey.ID, "mol_[evil]_0_0")
    set_energy(c0, -158.500, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(c0, -158.390)
    set_enthalpy(c0, -158.350)
    set_entropy(c0, 0.000134)
    set_zpe(c0, 0.130)
    set_thermo_model(c0, "truhlar")
    set_fmax(c0, 0.003)
    set_converged(c0, True)

    c1 = _make_3d_mol("CCCC", "mol_[evil]", seed=22)
    c1.SetProp(PropertyKey.ID, "mol_[evil]_0_1")
    set_energy(c1, -158.497, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(c1, -158.410)  # Lower Gibbs valid minimum than c0
    set_enthalpy(c1, -158.360)
    set_entropy(c1, 0.000140)
    set_zpe(c1, 0.129)
    set_thermo_model(c1, "truhlar")
    set_fmax(c1, 0.001)
    set_converged(c1, True)

    c2 = _make_3d_mol("CCCC", "mol_[evil]", seed=33)
    c2.SetProp(PropertyKey.ID, "mol_[evil]_0_2")
    set_energy(c2, -158.490, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(c2, -158.380)
    set_enthalpy(c2, -158.340)
    set_entropy(c2, 0.000130)
    set_zpe(c2, 0.128)
    set_thermo_model(c2, "truhlar")
    set_fmax(c2, 0.090)
    set_converged(c2, False)

    c_ts = _make_3d_mol("CCCC", "mol_[evil]", seed=55)
    c_ts.SetProp(PropertyKey.ID, "mol_[evil]_0_3")
    set_energy(c_ts, -158.495, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(
        c_ts, -158.450
    )  # Even lower G than c1, but flagged TS -> excluded from Gibbs ranking!
    set_enthalpy(c_ts, -158.400)
    set_entropy(c_ts, 0.000150)
    set_zpe(c_ts, 0.127)
    set_thermo_model(c_ts, "truhlar")
    set_fmax(c_ts, 0.002)
    set_converged(c_ts, True)
    set_is_transition_state(c_ts, True)

    eth = _make_3d_mol("CCO", "ethanol_ok", seed=44)
    eth.SetProp(PropertyKey.ID, "ethanol_ok_0_0")
    set_energy(eth, -154.900, basis=EnergyBasis.ELECTRONIC)
    set_gibbs(eth, -154.820)
    set_enthalpy(eth, -154.780)
    set_entropy(eth, 0.000110)
    set_zpe(eth, 0.080)
    set_thermo_model(eth, "truhlar")
    set_fmax(eth, 0.002)
    set_converged(eth, True)

    write_sdf_atomic(path, [c0, c1, c2, c_ts, eth])
    return path


class TestTuiModelsAndStartup:
    """Tests for cold startup, zero-torch import invariant, Models tab, and hardware probes."""

    def test_cold_startup_and_models_tab_zero_torch_in_subprocess(self) -> None:
        script = (
            "import asyncio, sys\n"
            "from Auto3D.cli.tui.app import Auto3DApp, TAB_MODELS\n"
            "class Gpu:\n"
            "    def free_memory_gb(self, idx): return {0: 24}.get(idx)\n"
            "class Cpu:\n"
            "    def available_gb(self): return (64, 'fake')\n"
            "async def main():\n"
            "    app = Auto3DApp(gpu_probe=Gpu(), cpu_probe=Cpu())\n"
            "    async with app.run_test(size=(120, 40)) as pilot:\n"
            "        await pilot.pause()\n"
            "        app.set_focus(None)\n"
            "        await pilot.press('3')\n"
            "        await pilot.pause()\n"
            "        assert app.active_tab == TAB_MODELS\n"
            "        assert app.models_pane.select_potential('ani2xt')\n"
            "        await pilot.pause()\n"
            "        assert app.models_pane.last_periodic_table_potential == 'ani2xt'\n"
            "asyncio.run(main())\n"
            "assert 'torch' not in sys.modules, 'torch was imported during TUI startup/Models tab!'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"

    def test_models_tab_switching_potentials_and_hardware_card(self) -> None:
        gpu_probe = _FakeGpuProbe({0: 24, 1: 16})
        cpu_probe = _FakeCpuProbe(128, "fake-cgroup")

        async def _run() -> None:
            app = Auto3DApp(
                gpu_probe=gpu_probe,
                cpu_probe=cpu_probe,
            )
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                app.set_focus(None)
                await pilot.press("3")
                await pilot.pause()
                assert app.active_tab == TAB_MODELS

                pane = app.models_pane
                hw = pane.last_hardware_snapshot
                assert hw["memory_gb"] == 128
                assert hw["memory_source"] == "fake-cgroup"
                assert len(hw["gpus"]) == 2
                assert [g["free_gb"] for g in hw["gpus"]] == [24, 16]

                # Hardware probe is cached across row highlights / cursor moves (not re-probed).
                cpu_calls_after_mount = cpu_probe.calls
                gpu_calls_after_mount = gpu_probe.calls
                assert cpu_calls_after_mount == 1
                assert gpu_calls_after_mount >= 1

                # Switch potentials and confirm Periodic Table tracks active selection
                assert pane.select_potential("ani2xt") is True
                await pilot.pause()
                assert pane.last_periodic_table_potential == "ani2xt"
                assert pane.selected_spec is not None and pane.selected_spec.name == "ani2xt"

                assert pane.select_potential("aimnet2") is True
                await pilot.pause()
                assert pane.last_periodic_table_potential == "aimnet2"
                assert pane.selected_spec is not None and pane.selected_spec.name == "aimnet2"

                assert cpu_probe.calls == cpu_calls_after_mount
                assert gpu_probe.calls == gpu_calls_after_mount

        asyncio.run(_run())

    def test_tui_import_raises_dependency_error_when_textual_blocked(self) -> None:
        script = (
            "import sys\n"
            "sys.modules['textual'] = None\n"
            "from Auto3D.foundation.exceptions import DependencyError\n"
            "try:\n"
            "    from Auto3D.cli.tui import Auto3DApp\n"
            "except DependencyError as exc:\n"
            "    assert exc.package == 'textual'\n"
            "else:\n"
            "    raise AssertionError('Expected DependencyError when textual is unavailable')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, f"Subprocess failed:\n{proc.stdout}\n{proc.stderr}"


class TestTuiInspectorTab:
    """Tests for Inspector SDF loading, filtering, E/G basis, T(K), 3D rotation, and ExportModal."""

    def test_inspector_search_basis_temp_3d_rotation_switches_and_export_modal(
        self, tmp_path: Path
    ) -> None:
        sdf_path = _create_rich_test_sdf(tmp_path / "ensemble.sdf")
        out_sdf = tmp_path / "exported_filtered.sdf"
        out_csv = tmp_path / "exported_filtered.csv"

        async def _run() -> None:
            app = Auto3DApp(
                initial_path=sdf_path,
                gpu_probe=_FakeGpuProbe({}),
                cpu_probe=_FakeCpuProbe(),
            )
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                assert app.active_tab == TAB_INSPECTOR

                pane = app.inspector_pane
                assert pane.dataset is not None
                assert pane.dataset.n_molecules == 2
                assert pane.dataset.n_conformers == 5
                # Markup-bearing ID loaded cleanly
                mol_table = pane.query_one("#inspector-mol-table", DataTable)
                assert mol_table.row_count == 2
                assert pane.selected_group is not None
                assert pane.selected_group.mol_id == "mol_[evil]"

                # 1. Molecule search filter
                search_input = pane.query_one("#inspector-search-input", Input)
                search_input.value = "ethanol"
                await pilot.pause()
                assert mol_table.row_count == 1
                assert pane.selected_group is not None
                assert pane.selected_group.mol_id == "ethanol_ok"

                # Clear search back to full dataset
                search_input.value = ""
                await pilot.pause()
                assert mol_table.row_count == 2
                assert pane.selected_group is not None
                assert pane.selected_group.mol_id == "mol_[evil]"

                # 2. E / G basis toggle
                assert pane.dataset.basis is EnergyBasis.GIBBS  # auto picked Gibbs (complete)
                top_gibbs_name = pane.selected_group.records[0].name
                assert top_gibbs_name == "mol_[evil]_0_1"  # c1 has lowest G

                next_basis = pane.toggle_basis()
                await pilot.pause()
                assert next_basis == "electronic"
                assert pane.dataset is not None
                assert pane.dataset.basis is EnergyBasis.ELECTRONIC
                assert pane.selected_group is not None
                assert pane.selected_group.records[0].name == "mol_[evil]_0_0"  # c0 has lowest E

                pane.toggle_basis()
                await pilot.pause()
                assert pane.dataset.basis is EnergyBasis.GIBBS

                # 3. T (K) update recalculates Boltzmann weights
                w_before = pane.selected_group.records[0].boltzmann_weight
                temp_input = pane.query_one("#inspector-temp-input", Input)
                temp_input.value = "600"
                await pilot.pause()
                assert pane.dataset is not None
                assert pane.dataset.temperature_k == pytest.approx(600.0)
                w_after = pane.selected_group.records[0].boltzmann_weight
                assert w_before is not None and w_after is not None
                assert w_after != pytest.approx(w_before)

                # 4. h/j/k/l 3D Braille rotation + H hydrogens toggle (clear Input focus first)
                app.set_focus(None)
                yaw0, pitch0 = pane.yaw_deg, pane.pitch_deg
                render_before = pane.last_3d_render
                assert render_before

                await pilot.press("l")
                await pilot.pause()
                assert pane.yaw_deg == pytest.approx((yaw0 + 15.0) % 360.0)
                assert pane.last_3d_render != render_before

                await pilot.press("h")
                await pilot.pause()
                assert pane.yaw_deg == pytest.approx(yaw0)

                await pilot.press("k")
                await pilot.pause()
                assert pane.pitch_deg == pytest.approx(pitch0 + 15.0)

                await pilot.press("j")
                await pilot.pause()
                assert pane.pitch_deg == pytest.approx(pitch0)

                assert pane.show_hydrogens is False
                render_no_h = pane.last_3d_render
                await pilot.press("H")
                await pilot.pause()
                assert pane.show_hydrogens is True
                assert pane.last_3d_render != render_no_h

                # 5. Conv & No TS switches filter dataset
                conv_switch = pane.query_one("#inspector-conv-switch", Switch)
                conv_switch.value = True
                await pilot.pause()
                assert pane.filtered_dataset is not None
                assert pane.filtered_dataset.n_conformers == 4  # c2 dropped

                no_ts_switch = pane.query_one("#inspector-no-ts-switch", Switch)
                no_ts_switch.value = True
                await pilot.pause()
                assert pane.filtered_dataset is not None
                assert pane.filtered_dataset.n_conformers == 3  # c_ts (TS) dropped

                # 6. ExportModal via 'e' key: export filtered .sdf
                app.set_focus(None)
                await pilot.press("e")
                await pilot.pause()
                assert isinstance(app.screen, ExportModal)
                app.screen.query_one("#export-path-input", Input).value = str(out_sdf)
                await pilot.pause()
                await pilot.click("#export-confirm-btn")
                await pilot.pause()
                assert not isinstance(app.screen, ExportModal)
                assert out_sdf.is_file()
                with open_sdf(out_sdf, remove_hs=False) as sup:
                    exported_mols = [m for m in sup if m is not None]
                assert len(exported_mols) == 3

                # 7. ExportModal again: export filtered .csv
                app.set_focus(None)
                await pilot.press("e")
                await pilot.pause()
                assert isinstance(app.screen, ExportModal)
                app.screen.query_one("#export-format-select", Select).value = "csv"
                await pilot.pause()
                app.screen.query_one("#export-path-input", Input).value = str(out_csv)
                await pilot.pause()
                await pilot.click("#export-confirm-btn")
                await pilot.pause()
                assert not isinstance(app.screen, ExportModal)
                assert out_csv.is_file()
                with out_csv.open(encoding="utf-8", newline="") as fh:
                    rows = list(csv.DictReader(fh))
                assert len(rows) == 3

        asyncio.run(_run())

    def test_inspector_ts_exclusion_nan_coords_invalid_temp_and_export_modal_guards(
        self, tmp_path: Path
    ) -> None:
        sdf_path = _create_rich_test_sdf(tmp_path / "ts_check.sdf")
        search_export = tmp_path / "ethanol_only.sdf"

        async def _run() -> None:
            app = Auto3DApp(
                initial_path=sdf_path,
                gpu_probe=_FakeGpuProbe({}),
                cpu_probe=_FakeCpuProbe(),
            )
            async with app.run_test(size=(140, 45)) as pilot:
                await pilot.pause()
                pane = app.inspector_pane
                assert pane.dataset is not None
                assert pane.dataset.basis is EnergyBasis.GIBBS
                assert pane.selected_group is not None

                # Transition state (mol_[evil]_0_3, G=-158.450) is excluded from Gibbs ranking
                # and Boltzmann eligibility despite having a lower raw G than valid minima.
                records = pane.selected_group.records
                assert records[0].name == "mol_[evil]_0_1"
                ts_rec = next(r for r in records if r.name == "mol_[evil]_0_3")
                assert ts_rec.is_transition_state is True
                assert ts_rec.boltzmann_weight is None
                assert ts_rec.g_rel_kcal_mol is None

                # Invalid T(K) emits inline error feedback in #inspector-status.
                temp_input = pane.query_one("#inspector-temp-input", Input)
                temp_input.value = "not-a-number"
                await pilot.pause()
                status_txt = str(pane.query_one("#inspector-status", Static).render())
                assert "Invalid temperature" in status_txt

                temp_input.value = "-5"
                await pilot.pause()
                status_neg = str(pane.query_one("#inspector-status", Static).render())
                assert "Invalid temperature" in status_neg

                # Restore valid T, filter via search to 'ethanol', then test ExportModal guards
                # (directory target, suffix mismatch) and search-filtered export!
                temp_input.value = "298.15"
                await pilot.pause()
                pane.query_one("#inspector-search-input", Input).value = "ethanol"
                await pilot.pause()

                app.set_focus(None)
                await pilot.press("e")
                await pilot.pause()
                assert isinstance(app.screen, ExportModal)

                # Directory path -> inline error, modal remains open.
                app.screen.query_one("#export-path-input", Input).value = str(tmp_path)
                await pilot.pause()
                await pilot.click("#export-confirm-btn")
                await pilot.pause()
                assert isinstance(app.screen, ExportModal)
                err_dir = str(app.screen.query_one("#export-error", Static).render())
                assert "directory" in err_dir.lower()

                # Suffix mismatch (.csv while format is .sdf) -> inline error, modal remains open.
                path_input = app.screen.query_one("#export-path-input", Input)
                path_input.value = str(tmp_path / "wrong.csv")
                path_input.focus()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert isinstance(app.screen, ExportModal)
                err_ext = str(app.screen.query_one("#export-error", Static).render())
                assert "does not match" in err_ext

                # Valid .sdf export writes ONLY the search-filtered molecule (ethanol_ok).
                path_input.value = str(search_export)
                path_input.focus()
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                assert not isinstance(app.screen, ExportModal)
                with open_sdf(search_export, remove_hs=False) as sup:
                    exported = [m for m in sup if m is not None]
                assert [m.GetProp("_Name") for m in exported] == ["ethanol_ok"]

                # NaN 3D coordinates render clean fallback without crashing InspectorPane.
                pane.query_one("#inspector-search-input", Input).value = ""
                await pilot.pause()
                nan_mol = _make_3d_mol("CCO", "nan_mol", seed=7)
                nan_mol.GetConformer().SetAtomPosition(0, Point3D(float("nan"), 0.0, 0.0))
                set_energy(nan_mol, -154.9, basis=EnergyBasis.ELECTRONIC)
                set_converged(nan_mol, True)
                assert pane.load_molecules([nan_mol], source_label="<nan-test>") is True
                await pilot.pause()
                assert "non-finite coordinates" in pane.last_3d_render

        asyncio.run(_run())


class TestTuiRunBuilderTab:
    """Tests for Run Builder presets, config validation, CLI preview, YAML round-trip, and SMILES validation."""

    def test_run_builder_presets_validation_cli_preview_yaml_roundtrip_and_smiles(
        self, tmp_path: Path
    ) -> None:
        saved_yaml = tmp_path / "builder_roundtrip.yaml"

        async def _run() -> None:
            app = Auto3DApp(
                gpu_probe=_FakeGpuProbe({}),
                cpu_probe=_FakeCpuProbe(),
            )
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                app.set_focus(None)
                await pilot.press("2")
                await pilot.pause()
                assert app.active_tab == TAB_RUN

                pane = app.run_pane

                # Quick / Balanced / Thorough presets
                await pilot.click("#preset-quick")
                await pilot.pause()
                cfg_q = pane.build_config()
                assert cfg_q.selection.top_k == 1
                assert cfg_q.optimization.max_steps == 1000

                await pilot.click("#preset-balanced")
                await pilot.pause()
                cfg_b = pane.build_config()
                assert cfg_b.selection.top_k == 5

                await pilot.click("#preset-thorough")
                await pilot.pause()
                cfg_t = pane.build_config()
                assert cfg_t.selection.window_kcal_mol == pytest.approx(5.0)
                assert cfg_t.selection.top_k is None
                assert cfg_t.optimization.max_steps == 5000

                # CLI command preview reflects inline SMILES and thorough settings
                pane.query_one("#run-input", Input).value = "CCO"
                await pilot.pause()
                assert "auto3d run" in pane.last_cli_preview
                assert "-s CCO" in pane.last_cli_preview
                assert "--window 5" in pane.last_cli_preview

                # Inline SMILES validation (valid and invalid)
                await pilot.click("#run-validate-btn")
                await pilot.pause()
                assert pane.last_validation is not None
                assert pane.last_validation.valid is True

                pane.query_one("#run-input", Input).value = "NOT_VALID_SMILES"
                await pilot.pause()
                await pilot.click("#run-validate-btn")
                await pilot.pause()
                assert pane.last_validation is not None
                assert pane.last_validation.valid is False

                # YAML Save & Load round-trip via Auto3DConfig.from_file
                pane.query_one("#run-config-path", Input).value = str(saved_yaml)
                await pilot.pause()
                await pilot.click("#run-save-cfg-btn")
                await pilot.pause()
                assert saved_yaml.is_file()
                loaded_disk = Auto3DConfig.from_file(saved_yaml)
                assert loaded_disk == cfg_t

                # Change form to Quick, then reload Thorough YAML back
                await pilot.click("#preset-quick")
                await pilot.pause()
                assert pane.build_config().selection.top_k == 1

                await pilot.click("#run-load-cfg-btn")
                await pilot.pause()
                assert pane.build_config() == cfg_t

                # Invalid form input raises ConfigurationError in build_config()
                pane.query_one("#run-max-steps", Input).value = "-10"
                await pilot.pause()
                with pytest.raises(ConfigurationError):
                    pane.build_config()

        asyncio.run(_run())

    def test_run_builder_launch_worker_long_smiles_and_preset_preserves_device_tautomers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launched_calls: list[dict[str, object]] = []

        def _fake_generate_conformers(
            inputs: object,
            *,
            config: Auto3DConfig,
            output: Path | None = None,
            overwrite: bool = False,
            on_event: object = None,
            mirror_stderr: bool = True,
        ) -> ConformerResult:
            del output, overwrite, on_event, mirror_stderr
            launched_calls.append({"inputs": inputs, "potential": config.potential})
            mol = _make_3d_mol("CCO", "eth", seed=7)
            set_energy(mol, -154.9, basis=EnergyBasis.ELECTRONIC)
            set_converged(mol, True)
            return ConformerResult(
                output_path=None,
                molecules=(mol,),
                n_molecules=1,
                n_conformers=1,
                elapsed_seconds=0.05,
                potential=config.potential,
            )

        monkeypatch.setattr(conformers_api, "generate_conformers", _fake_generate_conformers)

        async def _run() -> None:
            app = Auto3DApp(
                gpu_probe=_FakeGpuProbe({}),
                cpu_probe=_FakeCpuProbe(),
            )
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                app.set_focus(None)
                await pilot.press("2")
                await pilot.pause()
                pane = app.run_pane

                # 1. Preset overlay preserves custom device and tautomers=True.
                pane.query_one("#run-device-select", Select).value = "cpu"
                pane.query_one("#run-tautomers-switch", Switch).value = True
                await pilot.pause()
                await pilot.click("#preset-quick")
                await pilot.pause()
                cfg_after = pane.build_config()
                assert cfg_after.selection.top_k == 1
                assert cfg_after.compute.device == "cpu"
                assert cfg_after.tautomers.enabled is True

                # 2. Pasting a >255-char SMILES does not crash with ENAMETOOLONG.
                long_smiles = "C" * 300
                pane.query_one("#run-input", Input).value = long_smiles
                await pilot.pause()
                assert "auto3d run" in pane.last_cli_preview

                # 3. Launch Run executes background worker, completes cleanly, and re-enables buttons.
                pane.query_one("#run-input", Input).value = "CCO"
                await pilot.pause()
                await pilot.click("#run-launch-btn")
                for _ in range(40):
                    await pilot.pause(0.05)
                    if not pane.is_job_running and pane._last_result is not None:
                        break
                assert launched_calls
                assert pane.is_job_running is False
                assert pane._last_result is not None
                assert pane._last_result.n_conformers == 1
                assert pane.query_one("#run-launch-btn", Button).disabled is False
                assert pane.query_one("#run-open-inspector-btn", Button).disabled is False

        asyncio.run(_run())


class TestTuiLogsAndInitialRouting:
    """Tests for Logs tab advisories, severity filtering, log file loading, and smart initial tab routing."""

    def test_logs_tab_advisories_severity_filter_and_log_file_loading(self, tmp_path: Path) -> None:
        log_file = tmp_path / "Auto3D.log"
        log_file.write_text(
            "2026-01-01 INFO Startup complete\n"
            "2026-01-01 WARNING Low memory warning\n"
            "2026-01-01 ERROR Convergence failure on mol_9\n",
            encoding="utf-8",
        )

        async def _run() -> None:
            app = Auto3DApp(
                gpu_probe=_FakeGpuProbe({}),
                cpu_probe=_FakeCpuProbe(),
            )
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                app.set_focus(None)
                await pilot.press("4")
                await pilot.pause()
                assert app.active_tab == TAB_LOGS

                pane = app.logs_pane
                pane.clear_logs()
                pane.append_advisory(AdvisoryEvent(level="INFO", message="info-msg", source="test"))
                pane.append_advisory(
                    AdvisoryEvent(level="WARNING", message="warn-msg", source="test")
                )
                pane.append_advisory(AdvisoryEvent(level="ERROR", message="err-msg", source="test"))
                await pilot.pause()

                assert len(pane.entries) == 3
                assert len(pane.visible_entries) == 3

                # Filter WARNING+
                pane.query_one("#logs-level-select", Select).value = "WARNING"
                await pilot.pause()
                assert pane.level_filter == "WARNING"
                assert [e.level for e in pane.visible_entries] == ["WARNING", "ERROR"]

                # Filter ERROR only
                pane.query_one("#logs-level-select", Select).value = "ERROR"
                await pilot.pause()
                assert pane.level_filter == "ERROR"
                assert [e.level for e in pane.visible_entries] == ["ERROR"]

                # Reset to ALL and load Auto3D.log file
                pane.set_level_filter("ALL")
                pane.query_one("#logs-file-input", Input).value = str(log_file)
                await pilot.pause()
                await pilot.click("#logs-open-btn")
                await pilot.pause()
                assert len(pane.entries) == 3
                assert [e.level for e in pane.entries] == ["INFO", "WARNING", "ERROR"]

                pane.set_level_filter("WARNING")
                assert len(pane.visible_entries) == 2

        asyncio.run(_run())

    def test_smart_initial_tab_routing_for_sdf_smi_yaml_and_log(self, tmp_path: Path) -> None:
        sdf = _create_rich_test_sdf(tmp_path / "route.sdf")
        smi = tmp_path / "route.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        yaml_cfg = tmp_path / "route.yaml"
        yaml_cfg.write_text(Auto3DConfig.preset("quick").to_yaml(), encoding="utf-8")
        log_file = tmp_path / "Auto3D.log"
        log_file.write_text("INFO hello\nWARNING caution\n", encoding="utf-8")
        empty_dir = tmp_path / "empty_dir"
        empty_dir.mkdir()

        cases = [
            (sdf, TAB_INSPECTOR),
            (smi, TAB_RUN),
            (yaml_cfg, TAB_RUN),
            (log_file, TAB_LOGS),
            (empty_dir, TAB_INSPECTOR),
        ]

        async def _run() -> None:
            for path, expected_tab in cases:
                app = Auto3DApp(
                    initial_path=path,
                    gpu_probe=_FakeGpuProbe({}),
                    cpu_probe=_FakeCpuProbe(),
                )
                async with app.run_test(size=(120, 40)) as pilot:
                    await pilot.pause()
                    assert app.active_tab == expected_tab, (
                        f"Wrong initial tab for {path.name}: got {app.active_tab}, expected {expected_tab}"
                    )
                    if path == sdf:
                        assert app.inspector_pane.dataset is not None
                    elif path == empty_dir:
                        assert app.inspector_pane.dataset is None
                    elif path == smi:
                        assert app.run_pane.query_one("#run-input", Input).value == str(smi)
                    elif path == yaml_cfg:
                        assert app.run_pane.build_config().optimization.max_steps == 1000
                    elif path == log_file:
                        assert len(app.logs_pane.entries) == 2

        asyncio.run(_run())
