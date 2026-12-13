"""Focused regression tests for Wave 2 orchestration, supervision, HPC, logging,
input validation, Send2Trash removal, and finalization audit fixes."""

from __future__ import annotations

import ast
import logging
import queue
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from rdkit import Chem

import Auto3D.entry.auto3D as auto3D_mod
import Auto3D.orchestration.chunk_manager as cm_mod
import Auto3D.orchestration.finalize as finalize_mod
import Auto3D.orchestration.supervisor as supervisor_mod
import Auto3D.orchestration.workflow_workers as ww_mod
from Auto3D.foundation.config import Auto3DOptions
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.utils.logging_config import get_logger
from Auto3D.orchestration.chunk_manager import ChunkManager, _cgroup_memory_limit_bytes
from Auto3D.orchestration.workflow import WorkflowOrchestrator


class _FakeProcess:
    """Controllable process double for supervisor tests."""

    def __init__(
        self,
        *,
        pid: int = 1001,
        alive: bool = True,
        exitcode: int | None = None,
        survive_terminate: bool = False,
        die_on_kill: bool = True,
    ) -> None:
        self.pid = pid
        self._alive = alive
        self.exitcode = exitcode
        self._survive_terminate = survive_terminate
        self._die_on_kill = die_on_kill
        self.calls: list[str] = []

    def is_alive(self) -> bool:
        return self._alive

    def join(self, timeout: float | None = None) -> None:
        self.calls.append(f"join({timeout})")

    def terminate(self) -> None:
        self.calls.append("terminate")
        if not self._survive_terminate:
            self._alive = False
            self.exitcode = -15

    def kill(self) -> None:
        self.calls.append("kill")
        if self._die_on_kill:
            self._alive = False
            self.exitcode = -9


class TestSupervisorHardening:
    """ARCH-1: bounded abnormal exit in progress supervision, kill escalation,
    early abort on dead optimizers, and per-chunk isomer isolation."""

    @pytest.mark.timeout(10)
    def test_supervise_with_progress_terminates_and_kills_wedged_optimizer_after_deadline(
        self, monkeypatch
    ):
        """When p1 dies by signal (-9) and p2 is wedged forever,
        _supervise_with_progress must arm the deadline and terminate/kill p2
        instead of hanging forever in `while any(p.is_alive())`."""
        monkeypatch.setattr(supervisor_mod, "_ABNORMAL_EXIT_JOIN_TIMEOUT", 0.05)

        orch = WorkflowOrchestrator(
            Auto3DOptions(path="x.smi", k=1, use_gpu=False),
            progress_callback=lambda ev: None,
        )
        p1 = _FakeProcess(pid=101, alive=False, exitcode=-9)
        p2 = _FakeProcess(pid=202, alive=True, exitcode=None, survive_terminate=True)
        chunk_q: queue.Queue = queue.Queue()
        progress_q: queue.Queue = queue.Queue()

        t0 = time.monotonic()
        orch._supervise_with_progress(p1, [p2], progress_q, chunk_q)
        elapsed = time.monotonic() - t0

        assert elapsed < 3.0
        assert not p2.is_alive()
        assert p2.calls == ["terminate", "join(5.0)", "kill", "join(5.0)"]
        assert p2.exitcode == -9

    def test_join_optimizer_bounded_escalates_from_terminate_to_kill(self, monkeypatch):
        """_join_optimizer_bounded must join with a short timeout after terminate()
        and escalate to kill(); join(timeout=5.0) if the worker ignores SIGTERM."""
        monkeypatch.setattr(supervisor_mod, "_ABNORMAL_EXIT_JOIN_TIMEOUT", 0.01)

        orch = WorkflowOrchestrator(Auto3DOptions(path="x.smi", k=1, use_gpu=False))
        wedged = _FakeProcess(pid=303, alive=True, exitcode=None, survive_terminate=True)

        orch._join_optimizer_bounded(wedged)

        assert wedged.calls == ["join(0.01)", "terminate", "join(5.0)", "kill", "join(5.0)"]
        assert not wedged.is_alive()

    @pytest.mark.timeout(10)
    def test_join_workers_early_aborts_isomer_worker_when_all_optimizers_die(self):
        """If every optimizer worker exits while p1 is still alive, _join_workers
        must terminate (and kill if needed) p1 promptly rather than waiting forever."""
        orch = WorkflowOrchestrator(Auto3DOptions(path="x.smi", k=1, use_gpu=False))
        p1 = _FakeProcess(pid=111, alive=True, exitcode=None, survive_terminate=True)
        p2_a = _FakeProcess(pid=211, alive=False, exitcode=1)
        p2_b = _FakeProcess(pid=212, alive=False, exitcode=1)
        chunk_q: queue.Queue = queue.Queue()

        orch._join_workers(p1, [p2_a, p2_b], chunk_q, top_up_sentinels=True)

        assert not p1.is_alive()
        assert p1.calls == ["terminate", "join(5.0)", "kill", "join(5.0)"]
        assert chunk_q.empty()

    @pytest.mark.timeout(10)
    def test_join_workers_polls_and_aborts_when_optimizer_dies_mid_run(self):
        """Even if p2 is alive initially and crashes shortly after, _join_workers'
        polling loop notices within ~0.5s and terminates p1."""
        orch = WorkflowOrchestrator(Auto3DOptions(path="x.smi", k=1, use_gpu=False))
        p2 = _FakeProcess(pid=222, alive=True, exitcode=None)

        class _PollingIsomer(_FakeProcess):
            def join(self, timeout: float | None = None) -> None:
                super().join(timeout)
                # Simulate p2 dying during the first bounded poll.
                p2._alive = False
                p2.exitcode = 1

        p1 = _PollingIsomer(pid=122, alive=True, exitcode=None)
        chunk_q: queue.Queue = queue.Queue()

        orch._join_workers(p1, [p2], chunk_q, top_up_sentinels=True)

        assert not p1.is_alive()
        assert "join(0.5)" in p1.calls
        assert "terminate" in p1.calls

    @pytest.mark.timeout(10)
    def test_supervise_with_progress_early_aborts_isomer_worker_when_all_optimizers_die(self):
        """In _supervise_with_progress, when all optimizers exit while p1 is still
        running, p1 must be terminated promptly instead of hanging."""
        orch = WorkflowOrchestrator(
            Auto3DOptions(path="x.smi", k=1, use_gpu=False),
            progress_callback=lambda ev: None,
        )
        p1 = _FakeProcess(pid=133, alive=True, exitcode=None, survive_terminate=True)
        p2 = _FakeProcess(pid=233, alive=False, exitcode=1)
        chunk_q: queue.Queue = queue.Queue()
        progress_q: queue.Queue = queue.Queue()

        orch._supervise_with_progress(p1, [p2], progress_q, chunk_q)

        assert not p1.is_alive()
        assert p1.calls == ["terminate", "join(5.0)", "kill", "join(5.0)"]

    def test_isomer_wrapper_isolates_per_chunk_failure_and_continues_to_next_chunk(
        self, tmp_path, monkeypatch
    ):
        """A RuntimeError on chunk 1 must be logged and skipped so chunk 2 is still
        processed and queued, and final 'Done' sentinels are always emitted."""
        attempted: list[str] = []

        class _FlakyIsomerEngine:
            def __init__(self, input_path: str, output_path: str) -> None:
                self._in = input_path
                self._out = output_path

            def run(self) -> None:
                attempted.append(self._in)
                if self._in.endswith("chunk1.smi"):
                    raise RuntimeError("chunk 1 exploded")
                Path(self._out).write_text("ok\n")

        def _fake_create(*, input_path: str, output_path: str, **kwargs):
            return _FlakyIsomerEngine(input_path, output_path)

        monkeypatch.setattr(ww_mod.IsomerEngineFactory, "create", staticmethod(_fake_create))

        d1 = tmp_path / "job1"
        d1.mkdir()
        d2 = tmp_path / "job2"
        d2.mkdir()
        c1 = d1 / "chunk1.smi"
        c2 = d2 / "chunk2.smi"
        c1.write_text("CCO 0\n")
        c2.write_text("CCC 1\n")

        args = Auto3DOptions(path="x.smi", k=1, use_gpu=True, gpu_idx=[0, 1])
        args.input_format = "smi"
        chunk_q: queue.Queue = queue.Queue()
        log_q: queue.Queue = queue.Queue()

        loggers = (logging.getLogger("auto3d"), logging.getLogger("Auto3D"))
        saved = {lg: (list(lg.handlers), lg.level) for lg in loggers}
        try:
            ww_mod.isomer_wrapper([(str(c1), str(d1)), (str(c2), str(d2))], args, chunk_q, log_q)
        finally:
            for lg, (handlers, lvl) in saved.items():
                lg.handlers[:] = handlers
                lg.setLevel(lvl)

        assert attempted == [str(c1), str(c2)]
        items = []
        while not chunk_q.empty():
            items.append(chunk_q.get_nowait())
        # Chunk 2 succeeded and was queued, followed by 2 "Done" sentinels (one per GPU).
        assert len(items) == 3
        assert items[0][1] == str(c2)
        assert items[0][3] == 2
        assert items[1:] == ["Done", "Done"]


class TestSend2TrashRemoved:
    """ARCH-2: no send2trash imports remain in src/Auto3D."""

    def test_no_send2trash_import_in_source_tree(self):
        src_root = Path(ww_mod.__file__).resolve().parents[1]
        for py_file in sorted(src_root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "send2trash" not in alias.name.lower(), py_file
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "send2trash" not in node.module.lower(), py_file


class TestLoggingConsolidation:
    """ARCH-6: verbose level propagation, parent Auto3D->Auto3D.log routing without
    stderr duplication, and clean FileHandler shutdown."""

    def test_parent_auto3d_diagnostics_reach_run_log_without_duplicating_stderr(
        self, tmp_path, capfd
    ):
        """A WARNING logged on a parent Auto3D.* logger (like reconciliation) must
        appear in Auto3D.log via _auto3d_log_handler, and must NOT be printed a
        second time to stderr by logger_process."""
        from Auto3D.foundation.utils.logging_config import configure_logging

        auto3d_root = logging.getLogger("Auto3D")
        auto3d_lo = logging.getLogger("auto3d")
        saved_hi = (list(auto3d_root.handlers), auto3d_root.level)
        saved_lo = (list(auto3d_lo.handlers), auto3d_lo.level)

        auto3d_root.handlers = []
        configure_logging(verbose=True)

        orch = WorkflowOrchestrator(
            Auto3DOptions(path=str(tmp_path / "m.smi"), k=1, use_gpu=False, verbose=True)
        )
        orch.job_dir = tmp_path

        try:
            orch._setup_logging()
            assert auto3d_lo.level == logging.DEBUG
            assert auto3d_root.level == logging.DEBUG

            parent_diag = get_logger("Auto3D.foundation.utils.reconciliation")
            parent_diag.debug("parent debug trace")
            parent_diag.warning("unique parent reconciliation warning 918273")
        finally:
            orch._shutdown_logging()
            auto3d_root.handlers = saved_hi[0]
            auto3d_root.setLevel(saved_hi[1])
            auto3d_lo.handlers = saved_lo[0]
            auto3d_lo.setLevel(saved_lo[1])

        err = capfd.readouterr().err
        log_text = (tmp_path / "Auto3D.log").read_text()

        assert "parent debug trace" in log_text
        assert log_text.count("unique parent reconciliation warning 918273") == 1
        assert err.count("unique parent reconciliation warning 918273") == 1


class TestJobDirAndFinalizeAudit:
    """API-7, ARCH-8, ARCH-9 regression tests."""

    @pytest.mark.parametrize("bad_job_name", ["../escaped", "sub/nested", "../../tmp/pwn"])
    def test_setup_job_directory_rejects_escaping_job_name(self, tmp_path, bad_job_name):
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO ethanol\n")
        cfg = Auto3DOptions(path=str(smi), k=1, use_gpu=False)
        # Simulate direct attribute mutation bypassing construction validator.
        cfg.job_name = bad_job_name
        orch = WorkflowOrchestrator(cfg)

        with pytest.raises(ConfigurationError, match="escapes input directory"):
            orch._setup_job_directory()

        assert sorted(p.name for p in tmp_path.iterdir()) == ["mols.smi"]

    def test_reconcile_output_preserves_at_taut_user_id_when_enumerate_tautomer_false(
        self, tmp_path
    ):
        """ARCH-8: a non-tautomer run with user ID 'mol@taut1' must NOT be falsely
        flagged as a missing molecule."""
        orig_smi = tmp_path / "orig.smi"
        orig_smi.write_text("C mol@taut1\nC mol_plain\n")

        out_sdf = tmp_path / "out.sdf"
        with Chem.SDWriter(str(out_sdf)) as w:
            for name in ("mol@taut1", "mol_plain"):
                mol = Chem.MolFromSmiles("C")
                mol.SetProp("_Name", name)
                w.write(mol)

        cfg = Auto3DOptions(path=str(orig_smi), k=1, use_gpu=False, enumerate_tautomer=False)
        cfg.input_format = "smi"
        orch = WorkflowOrchestrator(cfg)
        orch.logger = None

        orch._reconcile_output(str(out_sdf))
        assert orch.failures == []

    def test_reconcile_output_strips_taut_suffix_when_enumerate_tautomer_true(self, tmp_path):
        """ARCH-8: when enumerate_tautomer=True, '@tautN' suffixes are stripped so
        enumerated tautomers reconcile back to their base input ID."""
        orig_sdf = tmp_path / "orig.sdf"
        with Chem.SDWriter(str(orig_sdf)) as w:
            mol = Chem.MolFromSmiles("C")
            mol.SetProp("_Name", "mol_a")
            w.write(mol)

        out_sdf = tmp_path / "out.sdf"
        with Chem.SDWriter(str(out_sdf)) as w:
            mol = Chem.MolFromSmiles("C")
            mol.SetProp("_Name", "mol_a@taut0")
            w.write(mol)

        cfg = Auto3DOptions(path=str(orig_sdf), k=1, use_gpu=False, enumerate_tautomer=True)
        cfg.input_format = "sdf"
        orch = WorkflowOrchestrator(cfg)
        orch.logger = None

        orch._reconcile_output(str(out_sdf))
        assert orch.failures == []

    def test_finalize_module_has_no_dead_model_factory_import(self):
        """ARCH-9: finalize.py runs in the parent process and must not import ModelFactory."""
        assert not hasattr(finalize_mod, "ModelFactory")
        source = Path(finalize_mod.__file__).read_text()
        assert "ModelFactory" not in source


class TestSmiles2MolsHardening:
    """ARCH-5 / ARCH-9: smiles2mols calls configure_logging and guards gpu_idx."""

    def test_smiles2mols_calls_configure_logging_with_verbose(self, monkeypatch):
        called: list[bool] = []

        def _spy_configure(*, verbose: bool = False) -> None:
            called.append(verbose)

        monkeypatch.setattr(auto3D_mod, "configure_logging", _spy_configure)

        args = Auto3DOptions(k=1, use_gpu=False, verbose=True, enumerate_tautomer=True)
        with pytest.raises(ConfigurationError, match="enumerate_tautomer"):
            auto3D_mod.smiles2mols(["CCO"], args)

        assert called == [True]

    def test_smiles2mols_handles_empty_gpu_idx_on_cpu_without_index_error(self, monkeypatch):
        """If mutated gpu_idx=[] reaches smiles2mols on CPU (bypassing validation),
        it must not crash with IndexError."""
        captured_idx: list[int] = []

        class _StubIsomerEngine:
            def run(self):
                return None

        monkeypatch.setattr(auto3D_mod, "check_valid_configuration", lambda _args: [])
        monkeypatch.setattr(auto3D_mod, "check_input", lambda _args: None)
        monkeypatch.setattr(auto3D_mod, "preflight_model", lambda _engine: None)
        monkeypatch.setattr(
            auto3D_mod.IsomerEngineFactory,
            "create",
            staticmethod(lambda **k: _StubIsomerEngine()),
        )

        def _capture_device(idx, *, use_gpu=True):
            captured_idx.append(idx)
            raise RuntimeError("stop after get_device")

        monkeypatch.setattr(auto3D_mod, "get_device", _capture_device)

        args = Auto3DOptions(k=1, use_gpu=False)
        # Bypass validator via a tiny wrapper returning a copy with mutated gpu_idx=[].
        mutated = args.replace()
        mutated.gpu_idx = []
        monkeypatch.setattr(Auto3DOptions, "replace", lambda self, **ch: mutated)

        with pytest.raises(RuntimeError, match="stop after get_device"):
            auto3D_mod.smiles2mols(["CCO"], args)

        assert captured_idx == [0]


class TestCgroupZeroClamping:
    """ARCH-5: memory.current > memory.max must clamp headroom to 0 (and floor to 1 GB)."""

    def test_cgroup_headroom_clamps_to_zero_when_current_exceeds_limit(self, tmp_path, monkeypatch):
        cg_root = tmp_path / "cgroup"
        leaf = cg_root / "job"
        leaf.mkdir(parents=True)
        (leaf / "memory.max").write_text(str(4 * 1024**3) + "\n")
        (leaf / "memory.current").write_text(str(5 * 1024**3) + "\n")

        proc_cg = tmp_path / "proc_cgroup"
        proc_cg.write_text("0::/job\n")

        monkeypatch.setattr(cm_mod, "PROC_SELF_CGROUP_PATH", proc_cg)
        monkeypatch.setattr(cm_mod, "CGROUP_FS_ROOT", cg_root)
        monkeypatch.setattr(
            cm_mod.psutil,
            "virtual_memory",
            lambda: MagicMock(total=64 * 1024**3, available=32 * 1024**3),
        )

        assert _cgroup_memory_limit_bytes() == 0

        cfg = Auto3DOptions(path="x.smi", k=1, use_gpu=False)
        mgr = ChunkManager(cfg, tmp_path / "in.smi", "smi", tmp_path)
        memory_gb, _, _ = mgr.calculate_memory_and_chunks()
        assert memory_gb == 1
