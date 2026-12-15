"""Tests for L0 foundation primitives and L1 RDKit I/O utilities."""

from __future__ import annotations

import importlib.metadata
import json
import math
import multiprocessing as mp
import os
import pickle
import signal
import stat
import threading
import time
from dataclasses import FrozenInstanceError
from dataclasses import fields as dataclass_fields
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import pytest
from helpers import make_3d_mol, make_mol, read_sdf, write_sdf, write_smi
from pydantic import ValidationError
from rdkit import Chem

from Auto3D.foundation import constants, host_memory
from Auto3D.foundation.config import (
    Auto3DConfig,
    ComputeConfig,
    IsomerConfig,
    OptimizationConfig,
    Preset,
    SelectionConfig,
    TautomerConfig,
    ThermoConfig,
)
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
from Auto3D.foundation.exceptions import (
    Auto3DError,
    ConfigurationError,
    DependencyError,
    FileFormatError,
    GPUError,
    InputValidationError,
    NumericalError,
    OptimizationError,
    OutputExistsError,
    PotentialError,
    PotentialLoadError,
)
from Auto3D.foundation.fs import (
    atomic_write_path,
    check_output_not_input,
    check_output_overwrite,
    derive_output_path,
)
from Auto3D.foundation.process import sigterm_raises, terminate_process
from Auto3D.foundation.properties import EnergyBasis, PropertyKey
from Auto3D.foundation.registry import Entry, Registry
from Auto3D.io.records import (
    UNPARSEABLE_RECORD_ID,
    SkipReason,
    assign_inchikey_ids,
    classify_mols,
    decode_ids,
    detect_input_format,
    encode_ids,
    extract_taut_tag,
    species_id,
    strip_taut_suffix,
)
from Auto3D.io.results import (
    ConformerResult,
    EnergyResult,
    FailedRecord,
    OptimizeResult,
    TautomerResult,
    ThermoResult,
    ValidationIssue,
    ValidationResult,
)
from Auto3D.io.sdf import (
    SdfBoundaryTracker,
    classify_sdf,
    count_sdf_output,
    iter_sdf_raw_blocks,
    open_sdf,
    read_source_ids,
    reconcile_ids,
    reorder_sdf,
    split_sdf_blocks,
    write_sdf_atomic,
)
from Auto3D.io.smi import (
    combine_smi,
    hash_enumerated_smi_ids,
    hash_taut_smi,
    iter_smi_records,
    write_smi_records,
)

# ===========================================================================
# 1. CODATA constants, exceptions & pickling, process signals/termination
# ===========================================================================


class TestConstantsAndExceptions:
    def test_codata_2018_constants_and_identities(self) -> None:
        assert pytest.approx(6.02214076e23, rel=0.0, abs=0.0) == constants.AVOGADRO
        assert pytest.approx(6.62607015e-34, rel=0.0, abs=0.0) == constants.PLANCK_H
        assert pytest.approx(1.380649e-23, rel=0.0, abs=0.0) == constants.BOLTZMANN_K
        assert pytest.approx(2.99792458e10, rel=0.0, abs=0.0) == constants.SPEED_OF_LIGHT_CM
        assert pytest.approx(1.66053906660e-27, rel=0.0, abs=0.0) == constants.AMU_KG
        assert pytest.approx(1.602176634e-19, rel=0.0, abs=0.0) == constants.ELECTRON_CHARGE_C

        assert pytest.approx(1.0, rel=1e-15) == constants.HARTREE_TO_EV * constants.EV_TO_HARTREE
        assert (
            pytest.approx(constants.ELECTRON_CHARGE_C * constants.AVOGADRO / 4184.0, rel=1e-15)
            == constants.EV_TO_KCAL_PER_MOL
        )
        assert (
            pytest.approx(constants.HARTREE_TO_EV * constants.EV_TO_KCAL_PER_MOL, rel=1e-15)
            == constants.HARTREE_TO_KCAL_PER_MOL
        )
        assert pytest.approx(1.0, rel=1e-15) == (
            constants.KCAL_PER_MOL_TO_EV * constants.EV_TO_KCAL_PER_MOL
        )
        assert (
            pytest.approx(constants.HARTREE_TO_EV * constants.ELECTRON_CHARGE_C, rel=1e-15)
            == constants.HARTREE_TO_JOULE
        )
        assert (
            pytest.approx(constants.HARTREE_TO_JOULE * constants.AVOGADRO / 1000.0, rel=1e-15)
            == constants.HARTREE_TO_KJ_PER_MOL
        )
        assert (
            pytest.approx(constants.BOLTZMANN_K / constants.ELECTRON_CHARGE_C, rel=1e-15)
            == constants.GAS_CONSTANT_EV_PER_K
        )
        assert (
            pytest.approx(constants.AVOGADRO * constants.BOLTZMANN_K / 4184.0, rel=1e-15)
            == constants.R_KCAL_PER_MOL_K
        )
        assert constants.STANDARD_PRESSURE_PA == 101325.0
        assert constants.STANDARD_TEMPERATURE_K == 298.15
        assert constants.EXIT_TERMINATED == 143

    def test_exception_hierarchy_and_pickling(self) -> None:
        assert issubclass(ConfigurationError, Auto3DError)
        assert issubclass(InputValidationError, Auto3DError)
        assert issubclass(OutputExistsError, InputValidationError)
        assert issubclass(FileFormatError, Auto3DError)
        assert issubclass(DependencyError, Auto3DError)
        assert issubclass(GPUError, Auto3DError)
        assert issubclass(PotentialError, Auto3DError)
        assert issubclass(PotentialLoadError, PotentialError)
        assert issubclass(NumericalError, PotentialError)
        assert issubclass(OptimizationError, Auto3DError)

        cases: list[Auto3DError] = [
            ConfigurationError("bad cfg"),
            InputValidationError("bad input"),
            OutputExistsError(Path("/tmp/out.sdf"), "already here"),
            FileFormatError("bad ext"),
            DependencyError("missing pkg", package="torchani", install_hint="pip install"),
            GPUError("no gpu", reason="gpu_unavailable"),
            PotentialLoadError("corrupt weights", potential_name="aimnet2", cache_dir="/cache"),
            NumericalError("NaN energy"),
            OptimizationError("none converged"),
        ]
        for exc in cases:
            restored = pickle.loads(pickle.dumps(exc))
            assert type(restored) is type(exc)
            assert str(restored) == str(exc)

        out_exc = pickle.loads(pickle.dumps(OutputExistsError("/tmp/x.sdf")))
        assert out_exc.path == Path("/tmp/x.sdf")

        dep_exc = pickle.loads(
            pickle.dumps(DependencyError("msg", package="openeye", install_hint="hint"))
        )
        assert dep_exc.package == "openeye"
        assert dep_exc.install_hint == "hint"

        gpu_exc = pickle.loads(pickle.dumps(GPUError("msg", reason="oom")))
        assert gpu_exc.reason == "oom"

        pot_exc = pickle.loads(
            pickle.dumps(PotentialLoadError("msg", potential_name="aimnet2", cache_dir="/tmp/c"))
        )
        assert pot_exc.potential_name == "aimnet2"
        assert pot_exc.cache_dir == "/tmp/c"


class _FakeProcess(BaseProcess):
    """Deterministic fake BaseProcess for testing SIGTERM -> SIGKILL escalation."""

    def __init__(self, *, alive: bool = True, stubborn: bool = False) -> None:
        self._alive = alive
        self._stubborn = stubborn
        self.terminated = False
        self.killed = False
        self.join_timeouts: list[float | None] = []

    def is_alive(self) -> bool:
        return self._alive

    def terminate(self) -> None:
        self.terminated = True
        if not self._stubborn:
            self._alive = False

    def kill(self) -> None:
        self.killed = True
        self._alive = False

    def join(self, timeout: float | None = None) -> None:
        self.join_timeouts.append(timeout)


def _sleep_worker() -> None:
    time.sleep(30.0)


class TestProcessPrimitives:
    def test_sigterm_raises_converts_sigterm_and_restores_handler(self) -> None:
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        cleaned_up = False
        try:
            with pytest.raises(SystemExit) as exc_info, sigterm_raises():
                try:
                    os.kill(os.getpid(), signal.SIGTERM)
                finally:
                    cleaned_up = True
            assert exc_info.value.code == constants.EXIT_TERMINATED
            assert cleaned_up is True
            assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        finally:
            signal.signal(signal.SIGTERM, previous)

    def test_sigterm_raises_respects_custom_handler_and_worker_thread(self) -> None:
        previous = signal.getsignal(signal.SIGTERM)
        custom_called: list[int] = []

        def _custom(signum: int, _frame: object) -> None:
            custom_called.append(signum)

        signal.signal(signal.SIGTERM, _custom)
        try:
            with sigterm_raises():
                assert signal.getsignal(signal.SIGTERM) is _custom
        finally:
            signal.signal(signal.SIGTERM, previous)

        # Non-main thread must be a no-op even when SIGTERM is SIG_DFL.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        seen_in_thread: list[Any] = []

        def _worker() -> None:
            with sigterm_raises():
                seen_in_thread.append(signal.getsignal(signal.SIGTERM))

        try:
            t = threading.Thread(target=_worker)
            t.start()
            t.join()
            assert seen_in_thread == [signal.SIG_DFL]
        finally:
            signal.signal(signal.SIGTERM, previous)

    def test_terminate_process_noop_term_and_kill_escalation(self) -> None:
        dead = _FakeProcess(alive=False)
        terminate_process(dead)
        assert not dead.terminated and not dead.killed

        polite = _FakeProcess(alive=True, stubborn=False)
        terminate_process(polite, term_timeout=1.5, kill_timeout=2.5)
        assert polite.terminated and not polite.killed
        assert polite.join_timeouts == [1.5]

        stubborn = _FakeProcess(alive=True, stubborn=True)
        terminate_process(stubborn, term_timeout=0.5, kill_timeout=0.75)
        assert stubborn.terminated and stubborn.killed
        assert stubborn.join_timeouts == [0.5, 0.75]

        # Real spawned subprocess using explicit spawn context (never locks global method).
        ctx = mp.get_context("spawn")
        proc = ctx.Process(target=_sleep_worker)
        proc.start()
        try:
            assert proc.is_alive()
            terminate_process(proc, term_timeout=5.0, kill_timeout=5.0)
            assert not proc.is_alive()
        finally:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2.0)


# ===========================================================================
# 2. Filesystem guards & atomic writes
# ===========================================================================


class TestFilesystemGuards:
    def test_atomic_write_symlink_parent_exdev_defense(self, tmp_path: Path) -> None:
        real_parent = tmp_path / "real_mount"
        real_sub = real_parent / "sub"
        real_sub.mkdir(parents=True)
        link = tmp_path / "link"
        link.symlink_to(real_sub)

        # Target "link/../out.sdf" lives in real_parent, NOT tmp_path!
        target = link / ".." / "out.sdf"
        with atomic_write_path(target, suffix=".sdf") as staging:
            assert staging.parent == real_parent.resolve()
            staging.write_text("hello", encoding="utf-8")

        assert (real_parent / "out.sdf").read_text(encoding="utf-8") == "hello"
        assert not (tmp_path / "out.sdf").exists()

    def test_atomic_write_mode_preservation_and_rollback(self, tmp_path: Path) -> None:
        target = tmp_path / "data.sdf"
        target.write_text("original", encoding="utf-8")
        os.chmod(target, 0o640)

        with atomic_write_path(target, suffix=".sdf") as staging:
            staging.write_text("updated", encoding="utf-8")

        assert target.read_text(encoding="utf-8") == "updated"
        assert stat.S_IMODE(target.stat().st_mode) == 0o640

        # Exception rolls back cleanly without modifying target or leaving staging files.
        before_entries = set(tmp_path.iterdir())
        with pytest.raises(RuntimeError, match="boom"), atomic_write_path(target) as staging:
            staging.write_text("corrupt", encoding="utf-8")
            raise RuntimeError("boom")

        assert target.read_text(encoding="utf-8") == "updated"
        assert set(tmp_path.iterdir()) == before_entries

    def test_check_output_not_input_hardlink_and_symlink(self, tmp_path: Path) -> None:
        inp = tmp_path / "in.sdf"
        inp.write_text("x", encoding="utf-8")
        hard = tmp_path / "hard.sdf"
        os.link(inp, hard)
        sym = tmp_path / "sym.sdf"
        sym.symlink_to(inp)
        other = tmp_path / "other.sdf"

        with pytest.raises(InputValidationError):
            check_output_not_input(inp, inp)
        with pytest.raises(InputValidationError):
            check_output_not_input(inp, hard)
        with pytest.raises(InputValidationError):
            check_output_not_input(inp, sym)

        check_output_not_input(inp, other)

    def test_check_output_overwrite_and_derive_path(self, tmp_path: Path) -> None:
        out = tmp_path / "existing.sdf"
        out.write_text("data", encoding="utf-8")

        with pytest.raises(OutputExistsError) as exc_info:
            check_output_overwrite(out, overwrite=False)
        assert exc_info.value.path == out

        check_output_overwrite(out, overwrite=True)
        check_output_overwrite(tmp_path / "missing.sdf", overwrite=False)

        assert derive_output_path(tmp_path / "ligs.smi", "aimnet2_out", "sdf") == (
            tmp_path / "ligs_aimnet2_out.sdf"
        )
        assert derive_output_path(tmp_path / "ligs.smi", "", ".sdf") == tmp_path / "ligs.sdf"

    def test_atomic_write_readonly_overwrite_nested_dirs_and_dangling_symlink(
        self, tmp_path: Path
    ) -> None:
        # Overwriting a read-only (0o444) file succeeds and preserves permissions.
        readonly = tmp_path / "readonly.sdf"
        readonly.write_text("old", encoding="utf-8")
        os.chmod(readonly, 0o444)
        try:
            with atomic_write_path(readonly, suffix=".sdf") as staging:
                staging.write_text("new-content", encoding="utf-8")
            assert readonly.read_text(encoding="utf-8") == "new-content"
            assert stat.S_IMODE(readonly.stat().st_mode) == 0o444

            mol = make_3d_mol("O", name="w")
            res = ConformerResult(output_path=None, molecules=(mol,), n_molecules=1, n_conformers=1)
            res.to_sdf(readonly, overwrite=True)
            assert len(read_sdf(readonly)) == 1
            assert stat.S_IMODE(readonly.stat().st_mode) == 0o444
        finally:
            if readonly.exists():
                os.chmod(readonly, 0o644)

        # Auto-creates missing nested parent directories.
        nested_target = tmp_path / "deep" / "nested" / "dir" / "out.txt"
        assert not nested_target.parent.exists()
        with atomic_write_path(nested_target, suffix=".txt") as staging:
            staging.write_text("nested", encoding="utf-8")
        assert nested_target.read_text(encoding="utf-8") == "nested"

        # check_output_overwrite rejects dangling symlinks when overwrite=False.
        dangling = tmp_path / "dangling.sdf"
        dangling.symlink_to(tmp_path / "nonexistent_target.sdf")
        assert not dangling.exists()
        assert os.path.lexists(dangling)
        with pytest.raises(OutputExistsError) as exc_info:
            check_output_overwrite(dangling, overwrite=False)
        assert exc_info.value.path == dangling
        check_output_overwrite(dangling, overwrite=True)


# ===========================================================================
# 3. Host and cgroup memory detection
# ===========================================================================


class TestHostMemory:
    def test_linux_meminfo_parsing(self, tmp_path: Path) -> None:
        meminfo = tmp_path / "meminfo"
        meminfo.write_text(
            "MemTotal:       16777216 kB\n"
            "MemFree:         2097152 kB\n"
            "MemAvailable:    8388608 kB\n",
            encoding="utf-8",
        )
        assert host_memory._linux_available_memory_bytes(meminfo) == 8388608 * 1024

        fallback = tmp_path / "meminfo_legacy"
        fallback.write_text(
            "MemFree: 1000 kB\nBuffers: 200 kB\nCached: 300 kB\nSReclaimable: 50 kB\n",
            encoding="utf-8",
        )
        assert host_memory._linux_available_memory_bytes(fallback) == 1550 * 1024

    def test_cgroup_v2_headroom_and_hierarchy(self, tmp_path: Path) -> None:
        cg_root = tmp_path / "cgroup"
        parent_dir = cg_root / "slice"
        leaf_dir = parent_dir / "job"
        leaf_dir.mkdir(parents=True)

        # Parent allows 4 GiB headroom (6 - 2), leaf allows 2 GiB headroom (3 - 1).
        gib = 1024**3
        (parent_dir / "memory.max").write_text(str(6 * gib))
        (parent_dir / "memory.current").write_text(str(2 * gib))
        (leaf_dir / "memory.max").write_text(str(3 * gib))
        (leaf_dir / "memory.current").write_text(str(1 * gib))

        proc_cg = tmp_path / "cgroup_proc"
        proc_cg.write_text("0::/slice/job\n", encoding="utf-8")

        assert host_memory.cgroup_memory_headroom_bytes(proc_cg, cg_root) == 2 * gib

        # If leaf is "max" (unbounded), parent limit wins.
        (leaf_dir / "memory.max").write_text("max\n")
        assert host_memory.cgroup_memory_headroom_bytes(proc_cg, cg_root) == 4 * gib

    def test_cgroup_v1_limit_in_bytes_and_floor_at_1gb(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gib = 1024**3
        cg_root = tmp_path / "cg"
        leaf = cg_root / "memory" / "docker" / "c1"
        leaf.mkdir(parents=True)
        (leaf / "memory.limit_in_bytes").write_text(str(5 * gib))
        (leaf / "memory.usage_in_bytes").write_text(str(2 * gib))

        proc_cg = tmp_path / "proc_cg"
        proc_cg.write_text("4:memory:/docker/c1\n", encoding="utf-8")
        assert host_memory.cgroup_memory_headroom_bytes(proc_cg, cg_root) == 3 * gib

        monkeypatch.setattr(host_memory, "host_available_memory_bytes", lambda: 16 * gib)
        gb, src = host_memory.available_memory_gb(cgroup_proc=proc_cg, cgroup_root=cg_root)
        assert gb == 3
        assert "cgroup limit" in src

        # Sub-1 GiB headroom floors cleanly to 1 GB.
        (leaf / "memory.limit_in_bytes").write_text(str(512 * 1024**2))
        (leaf / "memory.usage_in_bytes").write_text("0")
        gb_floor, src_floor = host_memory.available_memory_gb(
            cgroup_proc=proc_cg, cgroup_root=cg_root
        )
        assert gb_floor == 1
        assert "floored to 1 GB" in src_floor

        # Host floor at 1 GB when no cgroup limit exists.
        monkeypatch.setattr(host_memory, "host_available_memory_bytes", lambda: 256 * 1024**2)
        gb_host, src_host = host_memory.available_memory_gb(
            cgroup_proc=tmp_path / "missing", cgroup_root=tmp_path / "missing_root"
        )
        assert gb_host == 1
        assert "floored to 1 GB" in src_host


# ===========================================================================
# 4. Generic Registry (replace, unregister, lazy entry_points) & EventBus
# ===========================================================================


class _FakeEntryPoint:
    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


class TestRegistryAndEvents:
    def test_register_aliases_replace_unregister_and_case_folding(self) -> None:
        reg: Registry[int, str] = Registry("backend", case_insensitive=True)
        reg.register("Alpha", 1, "first", aliases=("a1", "al"))
        reg.register("Beta", 2, "second", aliases=("b1",))

        assert "alpha" in reg
        assert "A1" in reg
        assert 123 not in reg
        assert len(reg) == 2
        assert reg.resolve("ALPHA") == 1
        assert reg.entry("a1").name == "Alpha"
        assert reg.names() == ["Alpha", "Beta"]
        assert [e.value for e in reg.entries()] == [1, 2]

        with pytest.raises(ConfigurationError):
            reg.register("alpha", 99, "dup")
        with pytest.raises(ConfigurationError):
            reg.register("Gamma", 3, "dup alias", aliases=("AL",))
        with pytest.raises(ConfigurationError):
            reg.register("Delta", 4, "self dup", aliases=("delta",))
        with pytest.raises(ConfigurationError):
            reg.resolve("nonexistent")

        # replace=True cleanly swaps value & old aliases, while still rejecting collisions
        # with distinct registered entries.
        reg.register("Alpha", 10, "replaced", aliases=("a_new",), replace=True)
        assert reg.resolve("alpha") == 10
        assert reg.resolve("A_NEW") == 10
        assert "a1" not in reg
        assert "al" not in reg

        with pytest.raises(ConfigurationError):
            reg.register("Alpha", 11, "bad collision", aliases=("b1",), replace=True)

        # unregister removes canonical entry and all its aliases.
        assert reg.unregister("A_NEW") is True
        assert "Alpha" not in reg
        assert "a_new" not in reg
        assert reg.unregister("Alpha") is False
        assert reg.names() == ["Beta"]

        cs_reg: Registry[int, str] = Registry("cs", case_insensitive=False)
        cs_reg.register("Alpha", 1, "m")
        assert "Alpha" in cs_reg
        assert "alpha" not in cs_reg

    def test_lazy_entry_points_discovery(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[str] = []

        def _registrar(registry: Registry[int, str]) -> None:
            registry.register("from_fn", 20, "fn")

        def _fake_eps(*, group: str) -> list[_FakeEntryPoint]:
            calls.append(group)
            return [
                _FakeEntryPoint("ep_entry", lambda: Entry(name="from_entry", value=10, meta="e")),
                _FakeEntryPoint("ep_fn", lambda: _registrar),
                _FakeEntryPoint("ep_broken", lambda: (_ for _ in ()).throw(RuntimeError("bad ep"))),
                _FakeEntryPoint(
                    "ep_dup", lambda: Entry(name="from_entry", value=99, meta="dup_ignored")
                ),
            ]

        monkeypatch.setattr(importlib.metadata, "entry_points", _fake_eps)
        reg: Registry[int, str] = Registry("plugin", entry_point_group="auto3d.test_group")
        # Not discovered until first access.
        assert calls == []
        assert reg.resolve("from_entry") == 10
        assert reg.resolve("from_fn") == 20
        assert calls == ["auto3d.test_group"]
        # Subsequent lookups do not re-trigger discovery.
        assert len(reg) == 2
        assert calls == ["auto3d.test_group"]

    def test_registry_non_string_name_and_lock_free_discovery(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reg: Registry[int, str] = Registry("plugin", entry_point_group="auto3d.lockfree")

        # Non-string names raise ConfigurationError rather than AttributeError.
        bad_name: Any = 123
        with pytest.raises(ConfigurationError, match="must be a string"):
            reg.register(bad_name, 1, "m")
        with pytest.raises(ConfigurationError, match="must be a string"):
            reg.resolve(bad_name)
        with pytest.raises(ConfigurationError, match="must be a string"):
            reg.entry(bad_name)
        with pytest.raises(ConfigurationError, match="must be a string"):
            reg.unregister(bad_name)

        # Entry-point discovery runs outside self._lock so concurrent register(..., discover=False)
        # does not deadlock while ep.load() is executing.
        entered_ep = threading.Event()
        unblock_ep = threading.Event()

        def _slow_ep_load() -> Entry[int, str]:
            entered_ep.set()
            assert unblock_ep.wait(timeout=5.0), "Timed out waiting for concurrent register"
            return Entry(name="from_ep", value=42, meta="ep")

        monkeypatch.setattr(
            importlib.metadata,
            "entry_points",
            lambda *, group: [_FakeEntryPoint("slow", _slow_ep_load)],
        )

        resolved: list[int] = []

        def _discover_thread() -> None:
            resolved.append(reg.resolve("from_ep"))

        t = threading.Thread(target=_discover_thread)
        t.start()
        try:
            assert entered_ep.wait(timeout=5.0)
            reg.register("concurrent", 7, "m", discover=False)
            unblock_ep.set()
            t.join(timeout=5.0)
            assert not t.is_alive()
        finally:
            unblock_ep.set()
            t.join(timeout=2.0)

        assert resolved == [42]
        assert reg.resolve("concurrent") == 7

    def test_event_bus_and_pickleable_run_events(self) -> None:
        events: list[RunEvent] = [
            ProgressEvent(
                job=0,
                step=10,
                total=12,
                converged=5,
                dropped=1,
                active=5,
                non_finite=1,
                device="cpu",
                bucket=1,
                n_buckets=2,
                max_steps=100,
                median_fmax=0.042,
            ),
            RunStartedEvent(
                command="run",
                input_label="ligands.smi",
                potential="aimnet2",
                devices=("cpu",),
                memory_gb=8,
                n_inputs=4,
                stages=(StageId.ISOMERS, StageId.OPTIMIZE, StageId.RANK),
            ),
            StageEvent(
                stage=StageId.OPTIMIZE,
                status=StageStatus.RUNNING,
                job=0,
                device="cpu",
                completed=5,
                total=12,
                detail="bucket 1/2",
                elapsed_seconds=1.25,
            ),
            WorkerStatusEvent(
                worker_id="w0",
                role="optimize",
                device="cpu",
                state="busy",
                job=0,
                detail="running",
            ),
            ItemProgressEvent(
                stage=StageId.THERMO,
                completed=2,
                total=4,
                succeeded=1,
                failed=1,
                skipped=0,
                n_transition_states=1,
                current_id="mol_2",
                detail="hessian",
            ),
            AdvisoryEvent(level="WARNING", message="zwitterion detected", source="policy", job=0),
        ]

        for ev in events:
            restored = pickle.loads(pickle.dumps(ev))
            assert restored == ev
            first_field = dataclass_fields(ev)[0].name
            with pytest.raises((FrozenInstanceError, AttributeError)):
                setattr(ev, first_field, "mutated")

        bus = EventBus()
        seen_a: list[RunEvent] = []
        seen_b: list[RunEvent] = []

        def _bad_sink(_ev: RunEvent) -> None:
            raise RuntimeError("sink exploded")

        bus.subscribe(seen_a.append)
        bus.subscribe(seen_a.append)  # duplicate subscribe is a no-op
        bus.subscribe(_bad_sink)
        bus.subscribe(seen_b.append)

        for ev in events:
            bus.emit(ev)

        assert seen_a == events
        assert seen_b == events

        bus.unsubscribe(seen_a.append)
        bus.unsubscribe(seen_a.append)  # idempotent unsubscribe
        bus.emit(events[0])
        assert len(seen_a) == len(events)
        assert len(seen_b) == len(events) + 1


# ===========================================================================
# 5. Auto3DConfig & sub-configs
# ===========================================================================


class _DuckDevice:
    """Minimal torch.device-like object for zero-torch device coercion tests."""

    def __init__(self, device_type: str, text: str) -> None:
        self.type = device_type
        self._text = text

    def __str__(self) -> str:
        return self._text


class TestAuto3DConfig:
    def test_valid_default_frozen_extra_forbid_and_numeric_guards(self) -> None:
        cfg = Auto3DConfig()
        assert cfg.potential == "aimnet2"
        assert cfg.selection.top_k == 1
        assert cfg.selection.window_kcal_mol is None
        assert cfg.thermo == ThermoConfig()
        assert cfg.compute.offline is False

        with pytest.raises((ValidationError, TypeError, AttributeError)):
            cfg.potential = "ani2x"

        with pytest.raises(ConfigurationError):
            Auto3DConfig(unknown_option=1)  # type: ignore[call-arg]

        # Bool / NaN / Inf rejection across int and float fields.
        bad_ks: tuple[Any, ...] = (True, False, 0, -1, 1.5)
        for bad_k in bad_ks:
            with pytest.raises(ConfigurationError):
                SelectionConfig(top_k=bad_k)

        bad_wins: tuple[Any, ...] = (True, float("nan"), float("inf"), float("-inf"), -0.1)
        for bad_win in bad_wins:
            with pytest.raises(ConfigurationError):
                SelectionConfig(window_kcal_mol=bad_win)

        bad_tols: tuple[Any, ...] = (True, 0.0, -1.0, float("nan"), float("inf"))
        for bad_tol in bad_tols:
            with pytest.raises(ConfigurationError):
                OptimizationConfig(force_tol=bad_tol)

        bad_temps: tuple[Any, ...] = (True, 0.0, -5.0, float("nan"), float("inf"))
        for bad_temp in bad_temps:
            with pytest.raises(ConfigurationError):
                ThermoConfig(temperature_k=bad_temp)

        # ThermoConfig allows max_steps=0 (--no-relax) and rejects negative/bool values.
        t_norelax = ThermoConfig(
            model="GRIMME",
            temperature_k=300,
            low_freq_cutoff_cm=0,
            max_steps=0,
            model_options={"alpha": 4.0},
        )
        assert t_norelax.model == "grimme"
        assert t_norelax.temperature_k == 300.0
        assert t_norelax.max_steps == 0
        with pytest.raises(ConfigurationError):
            ThermoConfig(max_steps=-1)

        # Plain ints are accepted for float fields.
        assert SelectionConfig(window_kcal_mol=5).window_kcal_mol == 5.0
        assert SelectionConfig(window_kcal_mol=5).top_k is None
        assert OptimizationConfig(force_tol=1).force_tol == 1.0

        # Plugin-open backend names on IsomerConfig and TautomerConfig.
        iso_custom = IsomerConfig(
            backend="Custom_Iso",
            enumerate_stereo=False,
            max_conformers=25,
            options={"mode": "fast"},
        )
        assert iso_custom.backend == "custom_iso"
        assert iso_custom.enumerate_stereo is False
        assert iso_custom.max_conformers == 25
        assert iso_custom.options == {"mode": "fast"}

        taut_custom = TautomerConfig(
            enabled=True,
            backend="Custom_Taut",
            options={"pka_norm": False},
        )
        assert taut_custom.enabled is True
        assert taut_custom.backend == "custom_taut"
        assert taut_custom.options == {"pka_norm": False}

    def test_selection_exclusivity_presets_and_validated_overrides(self) -> None:
        with pytest.raises(ConfigurationError):
            SelectionConfig(top_k=1, window_kcal_mol=2.0)

        with pytest.raises(ConfigurationError):
            SelectionConfig(top_k=None, window_kcal_mol=None)

        quick = Auto3DConfig.preset(Preset.QUICK)
        assert quick.selection.top_k == 1
        assert quick.selection.window_kcal_mol is None
        assert quick.optimization.max_steps == 1000
        assert quick.optimization.force_tol == 0.02

        bal = Auto3DConfig.preset("balanced", potential="aimnet2-2025")
        assert bal.potential == "aimnet2-2025"
        assert bal.selection.top_k == 5
        assert bal.optimization.max_steps == 2000

        tho = Auto3DConfig.preset("thorough")
        assert tho.selection.top_k is None
        assert tho.selection.window_kcal_mol == 5.0
        assert tho.optimization.max_steps == 5000
        assert tho.optimization.force_tol == 0.005

        with pytest.raises(ConfigurationError):
            Auto3DConfig.preset("nonexistent")

        # Smart top_k <-> window_kcal_mol substitution via with_overrides AND model_copy(update=...).
        cfg_win = quick.with_overrides(selection={"window_kcal_mol": 3.5})
        assert cfg_win.selection.top_k is None
        assert cfg_win.selection.window_kcal_mol == 3.5

        cfg_k = cfg_win.model_copy(update={"selection": {"top_k": 4}, "potential": "ani2xt"})
        assert cfg_k.selection.top_k == 4
        assert cfg_k.selection.window_kcal_mol is None
        assert cfg_k.potential == "ani2xt"

        # Validated model_copy rejects invalid updates with ConfigurationError.
        with pytest.raises(ConfigurationError):
            cfg_k.model_copy(update={"optimization": {"force_tol": -1.0}})
        with pytest.raises(ConfigurationError):
            cfg_k.model_copy(update={"bogus_field": 123})

        # validate_partial and json_schema.
        partial = Auto3DConfig.validate_partial({"potential": "ani2x", "selection": {"top_k": 3}})
        assert partial.potential == "ani2x" and partial.selection.top_k == 3
        schema = Auto3DConfig.json_schema()
        assert "properties" in schema and "potential" in schema["properties"]

    def test_yaml_json_toml_round_trip_and_security_refusals(self, tmp_path: Path) -> None:
        cfg = Auto3DConfig(
            potential="aimnet2-nse",
            selection=SelectionConfig(window_kcal_mol=2.5, rmsd_tol=0.25),
            isomers=IsomerConfig(
                backend="rdkit",
                enumerate_stereo=False,
                max_conformers=20,
                parallel=False,
                random_seed=7,
            ),
            tautomers=TautomerConfig(enabled=True, backend="oechem", options={"pka_norm": False}),
            optimization=OptimizationConfig(
                max_steps=300,
                force_tol=0.005,
                options={"preset": "bitzek2006"},
            ),
            thermo=ThermoConfig(model="grimme", temperature_k=310.0, max_steps=0),
            compute=ComputeConfig(
                device=("cuda:0", "cuda:1"),
                memory_gb=8,
                execution="inprocess",
                offline=True,
            ),
            job_name="run_01",
            keep_intermediates=True,
        )

        # YAML round-trip via to_file / from_file and overwrite guard.
        yaml_file = tmp_path / "cfg.yaml"
        cfg.to_file(yaml_file)
        assert Auto3DConfig.from_file(yaml_file) == cfg
        with pytest.raises(OutputExistsError):
            cfg.to_file(yaml_file, overwrite=False)
        cfg.to_file(yaml_file, overwrite=True)

        # JSON round-trip via to_file / from_file.
        json_file = tmp_path / "cfg.json"
        cfg.to_file(json_file)
        assert Auto3DConfig.from_file(json_file) == cfg
        assert json.loads(cfg.to_json())["potential"] == "aimnet2-nse"

        # TOML load via from_file / from_toml.
        toml_file = tmp_path / "cfg.toml"
        toml_file.write_text(
            'potential = "aimnet2-2025"\n'
            'job_name = "toml_run"\n'
            "\n"
            "[selection]\n"
            "window_kcal_mol = 3.0\n"
            "rmsd_tol = 0.25\n"
            "\n"
            "[thermo]\n"
            'model = "grimme"\n'
            "temperature_k = 310.0\n"
            "max_steps = 0\n"
            "\n"
            "[compute]\n"
            'device = "cpu"\n'
            "offline = true\n",
            encoding="utf-8",
        )
        loaded_toml = Auto3DConfig.from_file(toml_file)
        assert loaded_toml.potential == "aimnet2-2025"
        assert loaded_toml.job_name == "toml_run"
        assert loaded_toml.selection.top_k is None
        assert loaded_toml.selection.window_kcal_mol == 3.0
        assert loaded_toml.thermo.model == "grimme"
        assert loaded_toml.thermo.max_steps == 0
        assert loaded_toml.compute.offline is True

        # Unsupported extensions rejected.
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_file(tmp_path / "cfg.ini")
        with pytest.raises(ConfigurationError):
            cfg.to_file(tmp_path / "cfg.toml")

        # Unsafe YAML tag refused.
        evil = tmp_path / "evil.yaml"
        evil.write_text(
            'potential: !!python/object/apply:os.system ["echo hi"]\n', encoding="utf-8"
        )
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_yaml(evil)

        # Non-string YAML key refused (top-level and nested).
        bad_key = tmp_path / "bad_key.yaml"
        bad_key.write_text("123: aimnet2\n", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="non-string"):
            Auto3DConfig.from_yaml(bad_key)

        nested_bad_key = tmp_path / "nested_bad_key.yaml"
        nested_bad_key.write_text("selection:\n  1: 2\n", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="non-string"):
            Auto3DConfig.from_yaml(nested_bad_key)

        # Empty and list YAML refused.
        empty = tmp_path / "empty.yaml"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_yaml(empty)

        seq = tmp_path / "seq.yaml"
        seq.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_yaml(seq)

    def test_device_offline_and_job_name_validation(self) -> None:
        assert ComputeConfig(device="AUTO").device == "auto"
        assert ComputeConfig(device="cpu", offline=True).offline is True
        assert ComputeConfig(device="cuda").device == "cuda"
        assert ComputeConfig(device="CUDA:02").device == "cuda:2"
        duck_dev: Any = _DuckDevice("cuda", "cuda:1")
        assert ComputeConfig(device=duck_dev).device == "cuda:1"
        dev_list: Any = ["cuda:0", "CUDA:1"]
        assert ComputeConfig(device=dev_list).device == ("cuda:0", "cuda:1")

        bad_devs: tuple[Any, ...] = ("", "   ", [], (), "cuda:-1", "cuda:abc", "mps", True, ["cpu"])
        for bad_dev in bad_devs:
            with pytest.raises(ConfigurationError):
                ComputeConfig(device=bad_dev)

        assert Auto3DConfig(job_name="valid_job-1").job_name == "valid_job-1"
        assert Auto3DConfig(job_name="  trimmed_job  ").job_name == "trimmed_job"
        for bad_name in ("../escape", "a/../b", "dir/sub", "dir\\sub", "bad\x00name", "bad\nname"):
            with pytest.raises(ConfigurationError):
                Auto3DConfig(job_name=bad_name)

        # random_seed bounds: [0, 2**32 - 1]
        assert ComputeConfig(random_seed=0).random_seed == 0
        assert ComputeConfig(random_seed=2**32 - 1).random_seed == 2**32 - 1
        for bad_seed in (-1, 2**32):
            with pytest.raises(ConfigurationError):
                ComputeConfig(random_seed=bad_seed)

    def test_config_corrupt_and_non_utf8_json_toml_yaml_errors(self, tmp_path: Path) -> None:
        corrupt_json = tmp_path / "corrupt.json"
        corrupt_json.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_json(corrupt_json)

        non_utf8_json = tmp_path / "non_utf8.json"
        non_utf8_json.write_bytes(b"\xff\xfe\x00\x01")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_json(non_utf8_json)

        corrupt_toml = tmp_path / "corrupt.toml"
        corrupt_toml.write_text("potential = [unclosed", encoding="utf-8")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_toml(corrupt_toml)

        non_utf8_toml = tmp_path / "non_utf8.toml"
        non_utf8_toml.write_bytes(b"\xff\xfe\x00\x01")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_toml(non_utf8_toml)

        non_utf8_yaml = tmp_path / "non_utf8.yaml"
        non_utf8_yaml.write_bytes(b"\xff\xfe\x00\x01")
        with pytest.raises(ConfigurationError):
            Auto3DConfig.from_yaml(non_utf8_yaml)


# ===========================================================================
# 6. L1 I/O: records, smi, sdf, and Pythonic result objects
# ===========================================================================


class TestIORecordsSmiSdfResults:
    def test_sdf_boundary_tracker_embedded_dollars(self, tmp_path: Path) -> None:
        mol_a = make_3d_mol("O", name="water")
        mol_b = make_3d_mol("C", name="methane")
        block_a = Chem.MolToMolBlock(mol_a)
        block_b = Chem.MolToMolBlock(mol_b)

        # Embed literal "$$$$" inside an SD property value (immediately after property header).
        sdf_text = f"{block_a}>  <Notes>\n$$$$\nstill inside mol A\n\n$$$$\n{block_b}$$$$\n"
        sdf_path = tmp_path / "embedded.sdf"
        sdf_path.write_text(sdf_text, encoding="utf-8")

        blocks = list(iter_sdf_raw_blocks(sdf_path))
        assert len(blocks) == 2
        assert "still inside mol A" in "".join(blocks[0])
        assert "methane" in "".join(blocks[1])

        chunks = split_sdf_blocks(sdf_path, 3)
        assert len(chunks) == 2

        tracker = SdfBoundaryTracker()
        assert not tracker.feed("$$$$")
        assert tracker.feed("M  END") is False
        assert tracker.feed("$$$$") is True
        assert tracker.terminators_seen == 1
        assert tracker.ever_saw_m_end is True

    def test_encode_ids_and_atomic_decode_ids_smi_and_sdf(self, tmp_path: Path) -> None:
        smi_path = write_smi(tmp_path / "in.smi", [("O", "water_mol"), ("CCO", "ethanol_mol")])
        encoded_smi, mapping = encode_ids(smi_path, tmp_path)
        assert mapping == {"water_mol": 0, "ethanol_mol": 1}
        recs = list(iter_smi_records(encoded_smi))
        assert [(r.smiles, r.name) for r in recs] == [("O", "0"), ("CCO", "1")]

        # Decode SDF preserving @tautN and isomer suffixes in PropertyKey.ID.
        m0 = make_3d_mol("O", name="0@taut1", props={PropertyKey.ID: "0@taut1_0_2"})
        m1 = make_3d_mol("CCO", name="1", props={PropertyKey.ID: "1_0_0"})
        opt_sdf = write_sdf(tmp_path / "opt.sdf", [m0, m1])
        decoded_sdf = decode_ids(opt_sdf, tmp_path / "decoded.sdf", mapping)

        mols = read_sdf(decoded_sdf)
        assert [m.GetProp("_Name") for m in mols] == ["water_mol@taut1", "ethanol_mol"]
        assert [m.GetProp(PropertyKey.ID) for m in mols] == [
            "water_mol@taut1_0_2",
            "ethanol_mol_0_0",
        ]

        # SDF encoding rejects blank _Name and duplicate _Name.
        blank_sdf = write_sdf(tmp_path / "blank.sdf", [make_3d_mol("O", name="")])
        with pytest.raises(InputValidationError):
            encode_ids(blank_sdf, tmp_path)

        dup_sdf = write_sdf(
            tmp_path / "dup.sdf", [make_3d_mol("O", name="dup"), make_3d_mol("C", name="dup")]
        )
        with pytest.raises(InputValidationError):
            encode_ids(dup_sdf, tmp_path)

        # Unknown encoded ID rejected during decode.
        bad_opt = write_sdf(tmp_path / "bad_opt.sdf", [make_3d_mol("O", name="99")])
        with pytest.raises(InputValidationError):
            decode_ids(bad_opt, tmp_path / "bad_dec.sdf", mapping)

    def test_assign_inchikey_ids_collision_and_dummy_skip(self) -> None:
        # Ethanol repeated twice + dummy atom skipped.
        assigned = assign_inchikey_ids(["CCO", "OCC", "O", "*C"])
        assert len(assigned) == 3
        ik_0 = assigned[0][1]
        ik_1 = assigned[1][1]
        assert ik_1 == f"{ik_0}_1"
        assert assigned[2][1] != ik_0

        with pytest.raises(InputValidationError):
            assign_inchikey_ids(["not_a_smiles"])

    def test_reconcile_ids_linear_time_tautomers_and_unparseable_placeholder(
        self, tmp_path: Path
    ) -> None:
        # Build SDF with a corrupt record in the middle to test UNPARSEABLE placeholder.
        m_a = make_3d_mol("O", name="mol_a")
        m_c = make_3d_mol("C", name="mol_c")
        corrupt_sdf = tmp_path / "mixed.sdf"
        corrupt_sdf.write_text(
            Chem.MolToMolBlock(m_a)
            + "$$$$\nCORRUPT\n  BAD\n\n999999 999999  0  0  0  0\nM  END\n$$$$\n"
            + Chem.MolToMolBlock(m_c)
            + "$$$$\n",
            encoding="utf-8",
        )
        source_ids = read_source_ids(corrupt_sdf)
        assert source_ids == ["mol_a", UNPARSEABLE_RECORD_ID.format(index=1), "mol_c"]

        out_sdf = write_sdf(
            tmp_path / "out.sdf",
            [make_3d_mol("O", name="mol_a@taut1"), make_3d_mol("C", name="mol_c")],
        )
        # strip_tautomers=True matches mol_a@taut1 -> mol_a, leaving only UNPARSEABLE missing.
        assert reconcile_ids(source_ids, out_sdf, strip_tautomers=True) == [
            UNPARSEABLE_RECORD_ID.format(index=1)
        ]
        # strip_tautomers=False keeps mol_a@taut1 distinct from mol_a.
        assert reconcile_ids(
            ["mol_a@taut1", "mol_a@taut2", "mol_c"], out_sdf, strip_tautomers=False
        ) == ["mol_a@taut2"]

        assert count_sdf_output(out_sdf, strip_tautomers=True) == (2, 2)
        assert count_sdf_output(tmp_path / "missing.sdf") == (0, 0)

        # O(N) performance check on 5,000 IDs.
        large_expected = [f"id_{i}" for i in range(5000)]
        t0 = time.monotonic()
        missing = reconcile_ids(large_expected, out_sdf)
        assert len(missing) == 5000
        assert time.monotonic() - t0 < 1.0

    def test_record_helpers_classification_and_smi_utilities(self, tmp_path: Path) -> None:
        assert detect_input_format("a.SMI") == "smi"
        assert detect_input_format("a.sdf") == "sdf"
        with pytest.raises(FileFormatError):
            detect_input_format("a.xyz")

        assert strip_taut_suffix("lig@taut2_0_1") == "lig"
        assert extract_taut_tag("lig@taut2_0_1") == "@taut2"
        assert extract_taut_tag("lig_0_1") is None
        assert species_id("lig_name_1_2") == "lig_name"

        # Classification across all skip reasons.
        valid_mol = make_3d_mol("O", name="ok")
        no_conf = make_mol("O", name="noconf", add_hs=True)
        imp_h = make_3d_mol("O", name="imph", add_hs=False)
        dummy = make_3d_mol("*C", name="dummy")
        classified = classify_mols([None, valid_mol, no_conf, imp_h, dummy])
        assert [r.name for r in classified.kept] == ["ok"]
        assert [s.reason for s in classified.skipped] == [
            "unparseable",
            "no_conformer",
            "implicit_hydrogens",
            "dummy_atoms",
        ]
        # keep=("no_conformer",) still catches dummy_atoms.
        keep_reasons: tuple[SkipReason, ...] = ("no_conformer",)
        kept_no_conf = classify_mols(
            [no_conf, make_mol("*C", name="d", add_hs=True)], keep=keep_reasons
        )
        assert len(kept_no_conf.kept) == 1
        assert kept_no_conf.skipped[0].reason == "dummy_atoms"

        # reorder_sdf preserves expected order and appends unexpected IDs.
        sdf = write_sdf_atomic(
            tmp_path / "order.sdf",
            [
                make_3d_mol("C", name="b@taut1"),
                make_3d_mol("O", name="extra"),
                make_3d_mol("CC", name="a"),
            ],
        )
        reorder_sdf(sdf, ["a", "b"])
        assert [m.GetProp("_Name") for m in read_sdf(sdf)] == ["a", "b@taut1", "extra"]
        assert len(classify_sdf(sdf).kept) == 3

        # smi utilities.
        s1 = write_smi_records(tmp_path / "s1.smi", [("O", "m1"), ("C", "m1")])
        s2 = write_smi_records(tmp_path / "s2.smi", [("O", "m1"), ("CC", "m2")])
        comb = combine_smi([s1, s2], tmp_path / "comb.smi")
        assert len(list(iter_smi_records(comb))) == 3

        hashed_iso = hash_enumerated_smi_ids(comb, tmp_path / "h_iso.smi")
        assert [r.name for r in iter_smi_records(hashed_iso)] == ["m1", "m1_0", "m2"]

        hashed_taut = hash_taut_smi(comb, tmp_path / "h_taut.smi")
        assert [r.name for r in iter_smi_records(hashed_taut)] == [
            "m1@taut1",
            "m1@taut2",
            "m2@taut1",
        ]

    def test_pythonic_result_methods_and_validation_result_contract(self, tmp_path: Path) -> None:
        m_low = make_3d_mol(
            "CCO",
            name="eth",
            props={
                PropertyKey.ID: "eth_0_0",
                PropertyKey.E_HARTREE: "-155.002",
                PropertyKey.E_REL_KCAL_MOL: "0.0",
                PropertyKey.CONVERGED: "True",
                PropertyKey.FMAX_EV_A: "0.001",
            },
        )
        m_high = make_3d_mol(
            "CCO",
            name="eth",
            props={
                PropertyKey.ID: "eth_0_1",
                PropertyKey.E_HARTREE: "-155.000",
                PropertyKey.E_REL_KCAL_MOL: str(0.002 * constants.HARTREE_TO_KCAL_PER_MOL),
                PropertyKey.CONVERGED: "True",
                PropertyKey.FMAX_EV_A: "0.002",
            },
        )
        m_wat = make_3d_mol(
            "O",
            name="wat",
            props={
                PropertyKey.ID: "wat_0_0",
                PropertyKey.E_HARTREE: "-76.000",
                PropertyKey.E_REL_KCAL_MOL: "0.0",
                PropertyKey.CONVERGED: "True",
            },
        )

        fail = FailedRecord(id="bad_mol", reason="exploded", stage="optimize", source_index=3)
        conf_res = ConformerResult(
            output_path=None,
            molecules=(m_high, m_low, m_wat),
            n_molecules=2,
            n_conformers=3,
            failures=(fail,),
            elapsed_seconds=0.5,
            potential="aimnet2",
        )

        # Sequence protocol & truthiness.
        assert bool(conf_res) is True
        assert len(conf_res) == 3
        assert [m.GetProp(PropertyKey.ID) for m in conf_res] == ["eth_0_1", "eth_0_0", "wat_0_0"]
        assert conf_res[0].GetProp(PropertyKey.ID) == "eth_0_1"
        assert len(conf_res[:2]) == 2
        assert conf_res.ok is False
        with pytest.raises(OptimizationError, match="bad_mol"):
            conf_res.raise_for_failures()

        empty_res = ConformerResult(
            output_path=None,
            molecules=(),
            n_molecules=0,
            n_conformers=0,
        )
        assert bool(empty_res) is False
        assert empty_res.ok is True
        assert empty_res.raise_for_failures() is empty_res

        # Grouping, lowest_energy, Boltzmann weights, records, JSON, and atomic SDF export.
        grouped = conf_res.by_molecule()
        assert list(grouped) == ["eth", "wat"]
        assert len(grouped["eth"]) == 2

        best_eth = conf_res.lowest_energy("eth")
        assert best_eth.GetProp(PropertyKey.ID) == "eth_0_0"
        assert conf_res.lowest_energy().GetProp(PropertyKey.ID) == "eth_0_0"
        assert set(conf_res.lowest_by_molecule()) == {"eth", "wat"}

        weights = conf_res.boltzmann_weights(temperature_k=298.15)
        assert math.isclose(sum(weights["eth"]), 1.0, rel_tol=1e-12)
        assert weights["eth"][1] > weights["eth"][0]  # m_low is index 1
        assert weights["wat"] == (1.0,)

        recs = conf_res.to_records()
        assert len(recs) == 3
        assert recs[1][PropertyKey.ID.value] == "eth_0_0"
        assert recs[1][PropertyKey.E_HARTREE.value] == pytest.approx(-155.002)
        assert recs[1][PropertyKey.CONVERGED.value] is True

        parsed_json = json.loads(conf_res.to_json())
        assert parsed_json["n_conformers"] == 3
        assert parsed_json["failures"][0]["stage"] == "optimize"

        exported = conf_res.to_sdf(tmp_path / "exported.sdf")
        assert len(read_sdf(exported)) == 3
        with pytest.raises(OutputExistsError):
            conf_res.to_sdf(exported, overwrite=False)
        conf_res.to_sdf(exported, overwrite=True)

        # File-backed ConformerResult resolves molecules lazily from output_path.
        disk_res = ConformerResult(
            output_path=exported,
            molecules=None,
            n_molecules=2,
            n_conformers=3,
        )
        assert len(disk_res) == 3
        assert len(disk_res.to_mols()) == 3
        assert "ConformerResult" in disk_res.summary()
        assert "ConformerResult" in repr(disk_res)
        assert "ConformerResult" in conf_res._repr_html_()

        # Other workflow Result dataclasses.
        e_res = EnergyResult(None, (m_wat,), (-76.0,), (), 0.1, potential="aimnet2")
        assert e_res.to_dict()["n_molecules"] == 1
        assert e_res.energies(basis=EnergyBasis.ELECTRONIC, unit="hartree") == (-76.0,)

        opt_res = OptimizeResult(None, (m_low,), 1, 0, (), 0.1, potential="aimnet2")
        assert len(opt_res.converged) == 1 and len(opt_res.unconverged) == 0
        assert opt_res.to_dict()["n_converged"] == 1

        th_res = ThermoResult(None, (m_wat,), (), 1, 0, 0, (), 0.1, potential="aimnet2")
        assert th_res.to_dict()["n_succeeded"] == 1

        taut_res = TautomerResult(None, (m_wat,), 1, 1, (), 0.1, potential="aimnet2")
        assert taut_res.to_dict()["n_tautomers"] == 1

        # ValidationResult __bool__ & raise_if_invalid.
        val_ok = ValidationResult(source=tmp_path / "ok.smi", valid=True, n_records=2)
        assert bool(val_ok) is True
        assert val_ok.raise_if_invalid() is val_ok

        val_bad = ValidationResult(
            source=tmp_path / "bad.smi",
            valid=False,
            n_records=1,
            issues=(ValidationIssue(line=1, id="bad", reason="Invalid SMILES"),),
        )
        assert bool(val_bad) is False
        assert val_bad.to_dict()["issues"][0]["line"] == 1
        assert json.loads(val_bad.to_json())["valid"] is False
        with pytest.raises(InputValidationError, match="Invalid SMILES"):
            val_bad.raise_if_invalid()

    def test_open_sdf_zero_byte_and_result_regressions(self, tmp_path: Path) -> None:
        from types import SimpleNamespace

        from rich.console import Console

        # open_sdf on a 0-byte SDF yields an empty iterator cleanly.
        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_bytes(b"")
        with open_sdf(empty_sdf) as supplier:
            assert list(supplier) == []

        # by_molecule() keeps user IDs with _<int>_<int> suffixes distinct.
        m_a = make_3d_mol(
            "O",
            name="cmpd_1_2",
            props={PropertyKey.E_HARTREE: "-76.002", PropertyKey.CONVERGED: "True"},
        )
        m_b = make_3d_mol(
            "C",
            name="cmpd_3_4",
            props={PropertyKey.E_HARTREE: "-40.000", PropertyKey.CONVERGED: "True"},
        )
        m_a_hi = make_3d_mol(
            "O",
            name="cmpd_1_2",
            props={PropertyKey.E_HARTREE: "-76.000", PropertyKey.CONVERGED: "True"},
        )
        distinct_res = ConformerResult(
            output_path=None,
            molecules=(m_a, m_a_hi, m_b),
            n_molecules=2,
            n_conformers=3,
            potential="[aimnet2][/1]",
        )
        grouped = distinct_res.by_molecule()
        assert list(grouped) == ["cmpd_1_2", "cmpd_3_4"]
        assert len(grouped["cmpd_1_2"]) == 2
        assert len(grouped["cmpd_3_4"]) == 1

        # boltzmann_weights(temperature_k=1e-322) hits 0 K limit cleanly without overflow/ZeroDiv.
        weights_0k = distinct_res.boltzmann_weights(temperature_k=1e-322)
        assert weights_0k["cmpd_1_2"] == (1.0, 0.0)
        assert weights_0k["cmpd_3_4"] == (1.0,)

        # _MolResultMixin.__rich__() and ValidationResult.__rich__() escape Rich markup tokens.
        console = Console(record=True, width=120)
        console.print(distinct_res)
        rendered_res = console.export_text()
        assert "[aimnet2][/1]" in rendered_res

        val_ok_markup = ValidationResult(source=Path("[test.smi]"), valid=True, n_records=1)
        val_bad_markup = ValidationResult(
            source=Path("[test.smi]"),
            valid=False,
            n_records=1,
            issues=(
                ValidationIssue(
                    line=1,
                    id="mol[/1]",
                    reason="unsupported [aimnet2] tag in [test.smi]",
                ),
            ),
        )
        console_v = Console(record=True, width=120)
        console_v.print(val_ok_markup)
        console_v.print(val_bad_markup)
        rendered_val = console_v.export_text()
        assert "[test.smi]" in rendered_val
        assert "mol[/1]" in rendered_val
        assert "[aimnet2]" in rendered_val

        # OptimizeResult.summary() does not double-count optimize failures as skipped.
        opt_fail_only = OptimizeResult(
            output_path=None,
            molecules=(m_a, m_b),
            n_converged=1,
            n_failed=1,
            failures=(FailedRecord(id="cmpd_3_4", reason="unconverged", stage="optimize"),),
            elapsed_seconds=0.25,
            potential="aimnet2",
        )
        assert "skipped" not in opt_fail_only.summary()
        assert "1 failed" in opt_fail_only.summary()

        opt_with_skip = OptimizeResult(
            output_path=None,
            molecules=(m_a,),
            n_converged=1,
            n_failed=1,
            failures=(
                FailedRecord(id="cmpd_3_4", reason="unconverged", stage="optimize"),
                FailedRecord(id="bad", reason="dummy_atoms", stage=StageId.PREFLIGHT.value),
            ),
            elapsed_seconds=0.25,
            potential="aimnet2",
        )
        assert "1 failed, 1 skipped" in opt_with_skip.summary()

        # ThermoResult properties & temperature_k=None support.
        rec_min: Any = SimpleNamespace(
            mol=m_a,
            terms=SimpleNamespace(
                electronic_hartree=-76.002,
                gibbs_hartree=-76.010,
                enthalpy_hartree=-75.990,
                entropy_hartree_per_k=0.000067,
                zpe_hartree=0.021,
            ),
            spectrum=SimpleNamespace(
                raw_wavenumbers_cm=(1600.0, 3650.0, 3750.0),
                real_wavenumbers_cm=(1600.0, 3650.0, 3750.0),
                is_transition_state=False,
            ),
            failed_reason=None,
        )
        rec_ts: Any = SimpleNamespace(
            mol=m_b,
            terms=SimpleNamespace(
                electronic_hartree=-40.000,
                gibbs_hartree=-40.005,
                enthalpy_hartree=-39.985,
                entropy_hartree_per_k=0.000055,
                zpe_hartree=0.044,
            ),
            spectrum=SimpleNamespace(
                raw_wavenumbers_cm=(-180.5, 1300.0, 3000.0),
                real_wavenumbers_cm=(1300.0, 3000.0),
                is_transition_state=True,
            ),
            failed_reason=None,
        )
        rec_fail: Any = SimpleNamespace(
            mol=m_a_hi,
            terms=None,
            spectrum=None,
            failed_reason="hessian_failed",
        )
        thermo_res = ThermoResult(
            output_path=None,
            molecules=(m_a, m_b, m_a_hi),
            records=(rec_min, rec_ts, rec_fail),
            n_succeeded=2,
            n_failed=1,
            n_transition_states=1,
            temperature_k=None,
            model="truhlar",
            potential="aimnet2",
        )
        assert thermo_res.gibbs_hartree == (-76.010, -40.005, None)
        assert thermo_res.enthalpies_hartree == (-75.990, -39.985, None)
        assert thermo_res.entropies_hartree_per_k == (0.000067, 0.000055, None)
        assert thermo_res.zpes_hartree == (0.021, 0.044, None)
        assert thermo_res.frequencies_cm == (
            (1600.0, 3650.0, 3750.0),
            (-180.5, 1300.0, 3000.0),
            None,
        )
        assert len(thermo_res.transition_states) == 1
        assert thermo_res.transition_states[0] is rec_ts
        assert thermo_res.temperature_k is None
        assert " at " not in thermo_res.summary()
        assert json.loads(thermo_res.to_json())["temperature_k"] is None
