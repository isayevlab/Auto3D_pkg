"""Tests for UI mode resolution, RunDashboard, PlainProgressReporter, summaries, periodic table, and Braille renderers."""

from __future__ import annotations

import io
import logging
import subprocess
import sys
from pathlib import Path

import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdDistGeom
from rdkit.Geometry import Point3D
from rich.console import Console

import Auto3D.cli.dashboard as dashboard_mod
import Auto3D.cli.summaries as summaries_mod
from Auto3D.cli.dashboard import PlainProgressReporter, RunDashboard
from Auto3D.cli.mol_render import render_2d_braille, render_3d_braille
from Auto3D.cli.output import format_duration
from Auto3D.cli.periodic_table import format_element_summary, render_periodic_table
from Auto3D.cli.summaries import (
    print_conformer_summary,
    print_energy_summary,
    print_optimize_summary,
    print_tautomer_summary,
    print_thermo_summary,
)
from Auto3D.cli.ui_mode import (
    ProgressOptionMode,
    UiMode,
    capture_logs_for_dashboard,
    resolve_ui_mode,
)
from Auto3D.domain.properties import set_converged, set_energy, set_fmax, set_gibbs
from Auto3D.foundation.events import (
    AdvisoryEvent,
    EventBus,
    ItemProgressEvent,
    ProgressEvent,
    RunEvent,
    RunStartedEvent,
    StageEvent,
    StageId,
    StageStatus,
    WorkerStatusEvent,
)
from Auto3D.foundation.logging import LOGGER_ROOT
from Auto3D.io.results import (
    ConformerResult,
    EnergyResult,
    FailedRecord,
    OptimizeResult,
    TautomerResult,
    ThermoResult,
)


def _make_3d_mol(smiles: str, name: str, *, seed: int = 42) -> Chem.Mol:
    base = Chem.MolFromSmiles(smiles)
    assert base is not None
    mol = Chem.AddHs(base)
    assert rdDistGeom.EmbedMolecule(mol, randomSeed=seed) == 0
    mol.SetProp("_Name", name)
    return mol


# ---------------------------------------------------------------------------
# 1. resolve_ui_mode & EventBus
# ---------------------------------------------------------------------------


class TestUiModeAndEventBus:
    """Tests for resolve_ui_mode precedence matrix and EventBus sink isolation."""

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            # Basic TTY vs pipe detection
            ({"json_output": False, "quiet": False, "is_tty": True, "env": {}}, UiMode.LIVE),
            ({"json_output": False, "quiet": False, "is_tty": False, "env": {}}, UiMode.PLAIN),
            # CI=true and TERM=dumb downgrade TTY to PLAIN
            (
                {"json_output": False, "quiet": False, "is_tty": True, "env": {"CI": "true"}},
                UiMode.PLAIN,
            ),
            (
                {"json_output": False, "quiet": False, "is_tty": True, "env": {"CI": "1"}},
                UiMode.PLAIN,
            ),
            (
                {"json_output": False, "quiet": False, "is_tty": True, "env": {"TERM": "dumb"}},
                UiMode.PLAIN,
            ),
            # AUTO3D_PROGRESS env overrides TTY, CI, and TERM=dumb
            (
                {
                    "json_output": False,
                    "quiet": False,
                    "is_tty": True,
                    "env": {"AUTO3D_PROGRESS": "off"},
                },
                UiMode.PLAIN,
            ),
            (
                {
                    "json_output": False,
                    "quiet": False,
                    "is_tty": False,
                    "env": {"AUTO3D_PROGRESS": "on", "CI": "true", "TERM": "dumb"},
                },
                UiMode.LIVE,
            ),
            # Explicit --progress on/off beats env and TTY
            (
                {
                    "json_output": False,
                    "quiet": False,
                    "progress": "off",
                    "is_tty": True,
                    "env": {"AUTO3D_PROGRESS": "on"},
                },
                UiMode.PLAIN,
            ),
            (
                {
                    "json_output": False,
                    "quiet": False,
                    "progress": ProgressOptionMode.ON,
                    "is_tty": False,
                    "env": {"AUTO3D_PROGRESS": "off", "CI": "true"},
                },
                UiMode.LIVE,
            ),
            (
                {
                    "json_output": False,
                    "quiet": False,
                    "progress": ProgressOptionMode.AUTO,
                    "is_tty": True,
                    "env": {},
                },
                UiMode.LIVE,
            ),
            # --quiet beats --progress on
            (
                {
                    "json_output": False,
                    "quiet": True,
                    "progress": "on",
                    "is_tty": True,
                    "env": {"AUTO3D_PROGRESS": "on"},
                },
                UiMode.QUIET,
            ),
            # --json beats everything (--quiet, --progress on, TTY)
            (
                {
                    "json_output": True,
                    "quiet": True,
                    "progress": "on",
                    "is_tty": True,
                    "env": {"AUTO3D_PROGRESS": "on"},
                },
                UiMode.JSON,
            ),
        ],
    )
    def test_resolve_ui_mode_matrix(self, kwargs: dict[str, object], expected: UiMode) -> None:
        assert resolve_ui_mode(**kwargs) is expected  # type: ignore[arg-type]

    def test_event_bus_isolates_failing_sinks_and_supports_unsubscribe(self) -> None:
        bus = EventBus()
        seen: list[RunEvent] = []

        def _bad_sink(_event: RunEvent) -> None:
            raise RuntimeError("boom")

        def _good_sink(event: RunEvent) -> None:
            seen.append(event)

        bus.subscribe(_bad_sink)
        bus.subscribe(_good_sink)
        bus.subscribe(_good_sink)  # idempotent

        ev1 = AdvisoryEvent(level="WARNING", message="first")
        bus.emit(ev1)
        assert seen == [ev1]

        bus.unsubscribe(_good_sink)
        bus.unsubscribe(_good_sink)  # no-op
        bus.emit(AdvisoryEvent(level="ERROR", message="second"))
        assert seen == [ev1]


# ---------------------------------------------------------------------------
# 2. RunDashboard
# ---------------------------------------------------------------------------


class TestRunDashboard:
    """Tests for RunDashboard wide/narrow rendering, ring buffer, escaping, and as_stats()."""

    def test_dashboard_full_stream_wide_and_narrow_rendering_and_stats(self) -> None:
        dash = RunDashboard(command="run", input_label="[red]evil[/red].smi", potential="aimnet2")
        assert dash.as_stats() == {}

        # RunStarted + stages + worker status
        dash.on_event(
            RunStartedEvent(
                command="run",
                input_label="[red]evil[/red].smi",
                potential="aimnet2",
                devices=("cuda:0", "cuda:1"),
                memory_gb=24,
                memory_source="nvidia-smi",
                n_inputs=50,
                n_chunks=2,
                batch_atoms=4096,
                selection="top_k=5",
                stages=(
                    StageId.PREFLIGHT,
                    StageId.ISOMERS,
                    StageId.MODEL_LOAD,
                    StageId.OPTIMIZE,
                    StageId.RANK,
                ),
            )
        )
        dash.on_event(
            StageEvent(
                stage=StageId.PREFLIGHT,
                status=StageStatus.COMPLETED,
                elapsed_seconds=0.12,
                detail="50 mols",
            )
        )
        dash.on_event(
            StageEvent(
                stage=StageId.ISOMERS,
                status=StageStatus.RUNNING,
                job=1,
            )
        )
        dash.on_event(
            WorkerStatusEvent(
                worker_id="consumer-1",
                role="consumer",
                device="cuda:0",
                state="loading",
                detail="[red]evil[/red] weights",
            )
        )

        # Render worker state before optimization events arrive
        c_worker = Console(record=True, width=100, force_terminal=False)
        c_worker.print(dash.render(width=100))
        worker_out = c_worker.export_text()
        assert "Active Workers" in worker_out
        assert "consumer-1" in worker_out
        assert "[red]evil[/red]" in worker_out

        # Emit ProgressEvent with non_finite, median_fmax, and buckets
        dash.on_event(
            ProgressEvent(
                job=1,
                step=120,
                total=30,
                converged=12,
                dropped=2,
                active=15,
                non_finite=1,
                device="cuda:0",
                bucket=2,
                n_buckets=4,
                max_steps=500,
                median_fmax=0.0425,
            )
        )
        assert dash.as_stats() == {
            "total": 30,
            "converged": 12,
            "active": 15,
            "dropped": 2,
            "non_finite": 1,
            "step": 120,
        }

        # Push 8 advisories (ring buffer cap is 5), including Rich markup payload
        for i in range(1, 9):
            level = "ERROR" if i == 8 else "WARNING"
            dash.on_event(
                AdvisoryEvent(
                    level=level,
                    message=f"adv-{i} [red]evil[/red]",
                    source="test",
                )
            )

        # Wide (width=100 >= 88 split layout)
        c_wide = Console(record=True, width=100, force_terminal=False)
        c_wide.print(dash)
        wide_text = c_wide.export_text()
        assert "Pipeline Stages" in wide_text
        assert "Batch Optimization" in wide_text
        assert "2/4" in wide_text
        assert "120/500" in wide_text
        assert "0.0425" in wide_text
        assert "showing last 5 of 8" in wide_text
        assert "adv-8 [red]evil[/red]" in wide_text
        assert "adv-4 [red]evil[/red]" in wide_text
        assert "adv-1 [red]evil[/red]" not in wide_text
        assert "adv-3 [red]evil[/red]" not in wide_text

        # Narrow (width=72 < 88 stacked layout)
        c_narrow = Console(record=True, width=72, force_terminal=False)
        c_narrow.print(dash)
        narrow_text = c_narrow.export_text()
        assert "Pipeline Stages" in narrow_text
        assert "Batch Optimization" in narrow_text
        assert "showing last 5 of 8" in narrow_text
        assert "adv-8 [red]evil[/red]" in narrow_text

        # Chunk eviction when job 1 finishes (active=0) and job 2 starts
        dash.on_event(
            ProgressEvent(
                job=1,
                step=250,
                total=30,
                converged=28,
                dropped=2,
                active=0,
                non_finite=0,
                device="cuda:0",
            )
        )
        dash.on_event(
            ProgressEvent(
                job=2,
                step=5,
                total=10,
                converged=1,
                dropped=0,
                active=9,
                non_finite=0,
                device="cuda:1",
            )
        )
        assert dash.as_stats()["step"] == 5
        assert dash.as_stats()["total"] == 10
        assert dash.as_stats()["active"] == 9

    def test_dashboard_item_progress_mode_and_as_stats(self) -> None:
        dash = RunDashboard(command="thermo", input_label="mols.sdf", potential="aimnet2")
        dash.on_event(
            ItemProgressEvent(
                stage=StageId.THERMO,
                completed=3,
                total=5,
                succeeded=2,
                failed=1,
                skipped=0,
                n_transition_states=1,
                current_id="[red]evil[/red]_mol",
                detail="hessian",
            )
        )
        assert dash.as_stats() == {
            "stage": "thermo",
            "completed": 3,
            "total": 5,
            "succeeded": 2,
            "failed": 1,
            "skipped": 0,
            "n_transition_states": 1,
        }

        rec = Console(record=True, width=100, force_terminal=False)
        rec.print(dash)
        rendered = rec.export_text()
        assert "Thermo Telemetry" in rendered
        assert "[red]evil[/red]_mol" in rendered
        assert "1 TS" in rendered
        assert "3/5" in rendered


# ---------------------------------------------------------------------------
# 3. PlainProgressReporter & capture_logs_for_dashboard
# ---------------------------------------------------------------------------


class TestPlainReporterAndLogCapture:
    """Tests for PlainProgressReporter throttling/ANSI-free output and log capture."""

    def test_plain_progress_reporter_milestones_throttling_and_zero_ansi(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        buf = io.StringIO()
        rec = Console(file=buf, width=140, force_terminal=False, no_color=True)
        monkeypatch.setattr(dashboard_mod, "error_console", rec)

        reporter = PlainProgressReporter(min_interval_s=60.0)
        reporter.on_event(
            RunStartedEvent(
                command="run",
                input_label="mols.smi",
                potential="aimnet2",
                devices=("cpu",),
                selection="top_k=1",
            )
        )
        reporter.on_event(
            StageEvent(
                stage=StageId.ISOMERS,
                status=StageStatus.COMPLETED,
                elapsed_seconds=0.4,
                detail="4 conformers",
            )
        )
        # First active progress event prints; second active event within 60s is throttled
        reporter.on_event(
            ProgressEvent(
                job=1,
                step=10,
                total=4,
                converged=1,
                dropped=0,
                active=3,
                device="cpu",
                bucket=1,
                n_buckets=2,
                median_fmax=0.1234,
            )
        )
        reporter.on_event(
            ProgressEvent(
                job=1,
                step=20,
                total=4,
                converged=2,
                dropped=0,
                active=2,
                device="cpu",
                bucket=1,
                n_buckets=2,
            )
        )
        # Final active=0 event ALWAYS bypasses throttle
        reporter.on_event(
            ProgressEvent(
                job=1,
                step=35,
                total=4,
                converged=4,
                dropped=0,
                active=0,
                device="cpu",
                bucket=1,
                n_buckets=2,
            )
        )
        # ItemProgressEvent throttling: intermediate throttled, final completed==total always prints
        reporter.on_event(
            ItemProgressEvent(stage=StageId.THERMO, completed=1, total=3, succeeded=1)
        )
        reporter.on_event(
            ItemProgressEvent(stage=StageId.THERMO, completed=2, total=3, succeeded=2)
        )
        reporter.on_event(
            ItemProgressEvent(
                stage=StageId.THERMO,
                completed=3,
                total=3,
                succeeded=2,
                failed=1,
                n_transition_states=1,
            )
        )
        reporter.on_event(AdvisoryEvent(level="WARNING", message="watch [red]evil[/red]"))

        raw = buf.getvalue()
        assert "\x1b[" not in raw
        assert "\r" not in raw
        assert "potential=aimnet2" in raw
        assert "[COMPLETED] Isomers" in raw
        assert "step 10" in raw
        assert "step 20" not in raw
        assert "step 35" in raw
        assert "med_fmax=0.1234" in raw
        assert "Thermo: 1/3" in raw
        assert "Thermo: 2/3" not in raw
        assert "Thermo: 3/3" in raw
        assert "ts=1" in raw
        assert "watch [red]evil[/red]" in raw

    def test_plain_reporter_preserves_job_brackets_and_dashboard_mixed_chunk_fail_complete(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # PlainProgressReporter preserves [job 1] and [COMPLETED] verbatim (no Rich markup stripping).
        buf = io.StringIO()
        plain_console = Console(file=buf, no_color=True, highlight=False, width=160)
        monkeypatch.setattr(dashboard_mod, "error_console", plain_console)

        reporter = PlainProgressReporter(min_interval_s=0.0)
        reporter.on_event(
            StageEvent(
                stage=StageId.ISOMERS,
                status=StageStatus.COMPLETED,
                job=1,
                detail="2 conformers",
                elapsed_seconds=1.25,
            )
        )
        raw = buf.getvalue()
        assert "[COMPLETED] Isomers [job 1]" in raw

        # RunDashboard transitions cleanly out of RUNNING on mixed chunk fail + complete (both orders).
        for order in (
            [(1, StageStatus.FAILED), (2, StageStatus.COMPLETED)],
            [(1, StageStatus.COMPLETED), (2, StageStatus.FAILED)],
        ):
            dash = RunDashboard(command="run", input_label="mols.smi", potential="aimnet2")
            dash.on_event(
                RunStartedEvent(
                    command="run",
                    input_label="mols.smi",
                    potential="aimnet2",
                    devices=("cpu",),
                    memory_gb=8,
                    memory_source="host",
                    n_inputs=4,
                    n_chunks=2,
                    stages=(StageId.ISOMERS,),
                )
            )
            dash.on_event(StageEvent(stage=StageId.ISOMERS, status=StageStatus.RUNNING, job=1))
            dash.on_event(StageEvent(stage=StageId.ISOMERS, status=StageStatus.RUNNING, job=2))
            for job_id, st in order:
                dash.on_event(StageEvent(stage=StageId.ISOMERS, status=st, job=job_id))
            stage_state = dash._stages[StageId.ISOMERS]
            assert stage_state.status is StageStatus.FAILED
            assert stage_state.completed == 2
            rec = Console(record=True, width=140, force_terminal=False)
            rec.print(dash.render(width=140))
            rendered = " ".join(rec.export_text().split())
            assert "2/2 chunks (1 failed)" in rendered

        # format_duration handles non-finite inputs cleanly without crashing.
        assert format_duration(float("inf")) == "--"
        assert format_duration(float("-inf")) == "--"
        assert format_duration(float("nan")) == "--"

    def test_capture_logs_for_dashboard_intercepts_without_stderr_leak_and_restores(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = logging.getLogger(LOGGER_ROOT)
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setLevel(logging.INFO)
        saved_handlers = list(root.handlers)
        saved_level = root.level
        root.addHandler(stderr_handler)
        root.setLevel(logging.DEBUG)

        try:
            advisories: list[AdvisoryEvent] = []
            child = logging.getLogger(f"{LOGGER_ROOT}.test_dash_capture")

            with capture_logs_for_dashboard(advisories.append, verbose=False):
                assert stderr_handler not in root.handlers
                child.debug("ignored-debug")
                child.info("ignored-info")
                child.warning("captured-warning")
                child.error("captured-error")
                child.warning("dedup-warning", extra={"_auto3d_advisory_emitted": True})

            assert stderr_handler in root.handlers
            assert capsys.readouterr().err == ""
            assert [(a.level, a.message) for a in advisories] == [
                ("WARNING", "captured-warning"),
                ("ERROR", "captured-error"),
            ]

            # verbose=True also captures INFO records
            verbose_adv: list[AdvisoryEvent] = []
            with capture_logs_for_dashboard(verbose_adv.append, verbose=True):
                child.info("captured-info")
            assert ("INFO", "captured-info") in [(a.level, a.message) for a in verbose_adv]
            assert capsys.readouterr().err == ""
        finally:
            root.handlers[:] = saved_handlers
            root.setLevel(saved_level)


# ---------------------------------------------------------------------------
# 4. All 5 summaries.py cards
# ---------------------------------------------------------------------------


class TestSummaryCards:
    """Tests rendering all 5 workflow summary cards cleanly via Console(record=True)."""

    def test_all_five_summary_cards_render_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rec = Console(record=True, width=140, force_terminal=False)
        monkeypatch.setattr(summaries_mod, "console", rec)

        m1 = _make_3d_mol("CCO", "eth_1")
        set_energy(m1, -154.900)
        set_gibbs(m1, -154.820)
        set_fmax(m1, 0.002)
        set_converged(m1, True)

        m2 = _make_3d_mol("CCC", "prop_1")
        set_energy(m2, -118.500)
        set_gibbs(m2, -118.430)
        set_fmax(m2, 0.004)
        set_converged(m2, True)

        job_dir = tmp_path / "job_dir"
        job_dir.mkdir()
        (job_dir / "Auto3D.log").write_text("log line\n", encoding="utf-8")

        many_failures = tuple(
            FailedRecord(id=f"bad_[red]{i}[/red]", reason="opt_failed", stage="optimize")
            for i in range(7)
        )

        # 1. Conformer summary (compact failure truncation + verbose expansion)
        conf_res = ConformerResult(
            output_path=tmp_path / "out.sdf",
            molecules=(m1, m2),
            n_molecules=2,
            n_conformers=2,
            failures=many_failures,
            elapsed_seconds=1.5,
            job_dir=job_dir,
            potential="aimnet2",
        )
        print_conformer_summary(conf_res, verbose=False)
        out_conf = rec.export_text(clear=True)
        assert "Conformer Generation Results" in out_conf
        assert "bad_[red]0[/red]" in out_conf
        assert "... and 2 more failed record(s)" in out_conf
        assert "Auto3D.log" in out_conf
        assert "auto3d inspect" in out_conf

        print_conformer_summary(conf_res, verbose=True)
        out_conf_v = rec.export_text(clear=True)
        assert "bad_[red]6[/red]" in out_conf_v

        # 2. Energy summary
        energy_res = EnergyResult(
            output_path=tmp_path / "spe_E.sdf",
            molecules=(m1, m2),
            energies_hartree=(-154.900, -118.500),
            failures=(),
            elapsed_seconds=0.25,
            potential="aimnet2",
        )
        print_energy_summary(energy_res)
        out_e = rec.export_text(clear=True)
        assert "Single-Point Energy Results" in out_e
        assert "2 evaluated" in out_e
        assert "spread" in out_e

        # 3. Optimize summary
        opt_res = OptimizeResult(
            output_path=tmp_path / "opt.sdf",
            molecules=(m1, m2),
            n_converged=2,
            n_failed=0,
            failures=(),
            elapsed_seconds=0.8,
            potential="ani2xt",
        )
        print_optimize_summary(opt_res)
        out_opt = rec.export_text(clear=True)
        assert "Geometry Optimization Results" in out_opt
        assert "2/2 conv." in out_opt
        assert "Final Fmax:" in out_opt

        # 4. Thermo summary (with transition state)
        thermo_res = ThermoResult(
            output_path=tmp_path / "thermo_G.sdf",
            molecules=(m1, m2),
            records=(),
            n_succeeded=1,
            n_failed=1,
            n_transition_states=1,
            failures=(FailedRecord(id="ts_mol", reason="transition_state", stage="thermo"),),
            elapsed_seconds=2.0,
            temperature_k=298.15,
            model="grimme",
            potential="aimnet2",
        )
        print_thermo_summary(thermo_res)
        out_th = rec.export_text(clear=True)
        assert "Thermochemistry Results" in out_th
        assert "grimme at 298.15 K" in out_th
        assert "1 transition state(s)" in out_th

        # Thermo summary with temperature_k=None (per-molecule T) renders cleanly.
        thermo_none_t = ThermoResult(
            output_path=tmp_path / "thermo_varT.sdf",
            molecules=(m1,),
            records=(),
            n_succeeded=1,
            n_failed=0,
            n_transition_states=0,
            failures=(),
            elapsed_seconds=1.0,
            temperature_k=None,
            model="truhlar",
            potential="aimnet2",
        )
        print_thermo_summary(thermo_none_t)
        out_th_none = rec.export_text(clear=True)
        assert "truhlar (per-molecule T)" in out_th_none

        # 5. Tautomer summary
        taut_res = TautomerResult(
            output_path=tmp_path / "taut.sdf",
            molecules=(m1,),
            n_molecules=1,
            n_tautomers=1,
            failures=(),
            elapsed_seconds=0.6,
            job_dir=job_dir,
            potential="aimnet2",
        )
        print_tautomer_summary(taut_res)
        out_taut = rec.export_text(clear=True)
        assert "Tautomer Results" in out_taut
        assert "1 selected" in out_taut


# ---------------------------------------------------------------------------
# 5. periodic_table.py & mol_render.py
# ---------------------------------------------------------------------------


class TestPeriodicTableAndMolRender:
    """Tests for 18-column Periodic Table (zero torch/rdkit) and 2D/3D Braille renderers."""

    def test_periodic_table_supported_highlighted_fblock_and_zero_heavy_imports(self) -> None:
        assert format_element_summary(None) == "Model-defined"
        assert format_element_summary([]) == "None"
        assert format_element_summary({1, 6, 7, 8}) == "4 elements: H, C, N, O"

        rec = Console(record=True, width=100, force_terminal=False)
        panel = render_periodic_table(
            {1, 6, 7, 8, 9, 15, 16, 17, 57, 92},
            title="Test Coverage [ok]",
            highlight_elements={6, 26},  # C supported, Fe unsupported
        )
        rec.print(panel)
        rendered = rec.export_text()
        assert "Test Coverage [ok]" in rendered
        assert "Supported" in rendered
        assert "Present & supported" in rendered
        assert "Present & unsupported" in rendered
        assert "La" in rendered
        assert "U" in rendered

        # Clean subprocess check: periodic_table.py imports zero torch and zero rdkit
        script = (
            "import sys\n"
            "from rich.console import Console\n"
            "from Auto3D.cli.periodic_table import render_periodic_table\n"
            "c = Console(record=True, width=100)\n"
            "c.print(render_periodic_table({1, 6, 7, 8}, highlight_elements={6, 14}))\n"
            "assert 'torch' not in sys.modules\n"
            "assert 'rdkit' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_mol_render_2d_and_3d_braille_rotation_hydrogens_and_no_3d_fallback(self) -> None:
        mol_3d = _make_3d_mol("CCO", "ethanol", seed=42)

        # 2D Braille depiction
        text_2d = render_2d_braille(mol_3d, width=36, height=12)
        plain_2d = text_2d.plain
        assert "O" in plain_2d
        assert any(0x2800 <= ord(ch) <= 0x28FF for ch in plain_2d)

        # Charged heteroatom 2D depiction
        nh4 = Chem.MolFromSmiles("[NH4+]")
        assert nh4 is not None
        assert "N+" in render_2d_braille(nh4, width=30, height=10).plain

        # 3D Braille depiction across different yaw/pitch angles
        view_a = render_3d_braille(
            mol_3d, yaw_deg=0.0, pitch_deg=0.0, width=36, height=12, show_hydrogens=False
        ).plain
        view_b = render_3d_braille(
            mol_3d, yaw_deg=75.0, pitch_deg=40.0, width=36, height=12, show_hydrogens=False
        ).plain
        assert any(0x2800 <= ord(ch) <= 0x28FF for ch in view_a)
        assert "O" in view_a
        assert "H" not in view_a
        assert view_a != view_b

        # Explicit hydrogens toggle
        view_h = render_3d_braille(
            mol_3d, yaw_deg=0.0, pitch_deg=0.0, width=36, height=12, show_hydrogens=True
        ).plain
        assert "H" in view_h
        assert view_h != view_a

        # No-3D fallback: conformer-less mol AND 2D-only mol
        mol_no_conf = Chem.MolFromSmiles("CCO")
        assert mol_no_conf is not None
        assert "No 3D conformer" in render_3d_braille(mol_no_conf).plain

        mol_2d = Chem.MolFromSmiles("CCO")
        assert mol_2d is not None
        rdDepictor.Compute2DCoords(mol_2d)
        assert not mol_2d.GetConformer().Is3D()
        assert "No 3D conformer" in render_3d_braille(mol_2d).plain

        # NaN 3D coordinates and NaN angles return clean fallback text without crashing.
        mol_nan = _make_3d_mol("CCO", "nan_eth", seed=42)
        mol_nan.GetConformer().SetAtomPosition(0, Point3D(float("nan"), 0.0, 0.0))
        assert "non-finite coordinates" in render_3d_braille(mol_nan).plain
        assert (
            "non-finite coordinates"
            in render_3d_braille(mol_3d, yaw_deg=float("nan"), pitch_deg=0.0).plain
        )

        # Multi-fragment isolated carbons (C.C and C.O) render visible 'C' labels in 2D and 3D.
        for smi in ("C.C", "C.O"):
            m_2d = Chem.MolFromSmiles(smi)
            assert m_2d is not None
            assert "C" in render_2d_braille(m_2d, width=36, height=12).plain

            m_3d = _make_3d_mol(smi, f"mol_{smi}", seed=42)
            rendered_3d = render_3d_braille(m_3d, width=36, height=12, show_hydrogens=False).plain
            assert "C" in rendered_3d
