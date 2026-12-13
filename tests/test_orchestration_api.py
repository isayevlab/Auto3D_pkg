"""Unit and slow end-to-end tests for Auto3D 4.0 orchestration (L4) and public API (L5)."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import subprocess
import tarfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdDistGeom

import Auto3D.api.tautomers as tautomers_api
import Auto3D.orchestration.resources as resources_mod
from Auto3D.api.conformers import generate_conformers
from Auto3D.api.energy import compute_energy
from Auto3D.api.models import get_model_info, list_models
from Auto3D.api.optimize import optimize_geometry
from Auto3D.api.tautomers import generate_tautomers, select_tautomers
from Auto3D.api.thermo import compute_thermo
from Auto3D.domain.properties import (
    CONVERGED_PROP,
    E_HARTREE_PROP,
    E_TAUTOMER_REL_PROP,
    E_TOT_PROP,
    G_HARTREE_PROP,
    THERMO_FAILED_PROP,
    set_e_tot_from_ev,
)
from Auto3D.domain.validation import validate_input
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.spec import (
    BackendDisplay,
    BackendSpec,
    Capabilities,
)
from Auto3D.foundation.config import (
    Auto3DConfig,
    ComputeConfig,
    IsomerConfig,
    OptimizationConfig,
    SelectionConfig,
    ThermoConfig,
)
from Auto3D.foundation.constants import MAX_SCALED_BATCH_ATOMS
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    FileFormatError,
    InputValidationError,
    OptimizationError,
)
from Auto3D.foundation.logging import LOGGER_ROOT
from Auto3D.foundation.process import QueueLike
from Auto3D.io.results import ConformerResult, ProgressEvent
from Auto3D.io.sdf import open_sdf, reconcile_ids, write_sdf_atomic
from Auto3D.orchestration.finalizer import OutputFinalizer
from Auto3D.orchestration.logging_runtime import RunLogger, attach_worker_log_handler
from Auto3D.orchestration.resources import (
    ComputeBudget,
    NvidiaSmiGpuProbe,
    plan_compute_budget,
    scaled_batch_atoms,
)
from Auto3D.orchestration.supervisor import WorkerSupervisor
from Auto3D.orchestration.workspace import ChunkPaths, ChunkPlan, ChunkPlanner, ChunkWorkspace

# ---------------------------------------------------------------------------
# Lightweight inline test doubles & spawn-safe multiprocessing worker targets
# ---------------------------------------------------------------------------


def _make_3d_mol(smiles: str, name: str, *, seed: int = 42) -> Chem.Mol:
    base = Chem.MolFromSmiles(smiles)
    assert base is not None
    mol = Chem.AddHs(base)
    rc = rdDistGeom.EmbedMolecule(mol, randomSeed=seed)
    assert rc == 0, f"RDKit failed to embed {smiles!r}"
    mol.SetProp("_Name", name)
    return mol


def _make_fake_spec(name: str = "fake-harmonic") -> BackendSpec:
    def _unused_loader(
        name: str,
        device: Any,
        *,
        compile_model: bool = False,
    ) -> Any:
        del name, device, compile_model
        raise AssertionError("Fake spec loader should not be invoked directly.")

    return BackendSpec(
        name=name,
        loader=_unused_loader,
        capabilities=Capabilities(
            elements=frozenset({1, 6, 7, 8, 9, 15, 16, 17}),
            supports_charge=True,
            supports_spin=True,
            supports_fp64=True,
            has_analytic_hessian=False,
            coord_pad=0.0,
            species_pad=-1,
        ),
        display=BackendDisplay(
            title=name,
            description="Lightweight harmonic fake potential for fast unit tests.",
            networks_per_step="1",
        ),
    )


class _GentleFakePotential:
    """Fast, smooth, zero-weight Potential converging immediately without distorting bonds."""

    def __init__(self, *, energy_offset_ev: float = -100.0) -> None:
        self._spec = _make_fake_spec()
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._offset = energy_offset_ev

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]:
        return [int(z) for z in atomic_numbers]

    def energy(self, batch: MolecularBatch) -> torch.Tensor:
        mask = batch.atom_mask.to(dtype=batch.coords.dtype).unsqueeze(-1)
        # Small atom-count + gentle coordinate-norm term (translation-light, smooth)
        atom_counts = mask.sum(dim=(1, 2))
        centered = batch.coords - (batch.coords * mask).sum(
            dim=1, keepdim=True
        ) / atom_counts.clamp(min=1.0).view(-1, 1, 1)
        quad = 1e-4 * ((centered * mask) ** 2).sum(dim=(1, 2))
        return self._offset - atom_counts + quad

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        coords = batch.coords.detach().to(self._dtype).requires_grad_(True)
        eval_batch = batch.with_coords(coords)
        energies = self.energy(eval_batch)
        grad = torch.autograd.grad((energies.sum(),), (coords,), create_graph=False)[0]
        forces = -grad
        mask = batch.atom_mask.to(dtype=torch.bool).unsqueeze(-1)
        forces = forces.masked_fill(~mask, 0.0)
        return energies.detach(), forces.detach().to(batch.coords.dtype)

    def analytic_hessian(self, batch: MolecularBatch) -> torch.Tensor | None:
        del batch
        return None

    def to_double(self) -> None:
        self._dtype = torch.float64


class _PairwiseSpringPotential:
    """Translationally & rotationally invariant harmonic spring potential for fast thermo tests.

    Has an exact stationary point at ``ref_mol``'s geometry with 6 zero trans/rot modes
    and strictly positive internal vibrational eigenvalues so real Hessians and RRHO/qRRHO
    thermochemistry succeed without imaginary modes.
    """

    def __init__(self, ref_mol: Chem.Mol, *, spring_k: float = 20.0) -> None:
        self._spec = _make_fake_spec("fake-spring")
        self._device = torch.device("cpu")
        self._dtype = torch.float64
        self._k = spring_k
        pos = torch.tensor(ref_mol.GetConformer().GetPositions(), dtype=torch.float64)
        self._ref_dist = torch.cdist(pos, pos)

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]:
        return [int(z) for z in atomic_numbers]

    def energy(self, batch: MolecularBatch) -> torch.Tensor:
        coords = batch.coords
        n = coords.shape[1]
        ref = self._ref_dist[:n, :n].to(device=coords.device, dtype=coords.dtype)
        diff = coords.unsqueeze(2) - coords.unsqueeze(1)
        sq = (diff * diff).sum(dim=-1)
        triu = torch.triu(torch.ones((n, n), dtype=torch.bool, device=coords.device), diagonal=1)
        dist = torch.sqrt(sq[:, triu] + 1e-24)
        ref_pairs = ref[triu].unsqueeze(0)
        e_spring = 0.5 * self._k * ((dist - ref_pairs) ** 2).sum(dim=-1)
        return -50.0 + e_spring

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        coords = batch.coords.detach().to(self._dtype).requires_grad_(True)
        energies = self.energy(batch.with_coords(coords))
        grad = torch.autograd.grad((energies.sum(),), (coords,), create_graph=False)[0]
        return energies.detach(), (-grad).detach().to(batch.coords.dtype)

    def analytic_hessian(self, batch: MolecularBatch) -> torch.Tensor | None:
        del batch
        return None

    def to_double(self) -> None:
        self._dtype = torch.float64


class _StubGpuProbe:
    def __init__(self, values: dict[int, int | None]) -> None:
        self._values = values

    def free_memory_gb(self, gpu_idx: int) -> int | None:
        return self._values.get(gpu_idx)


class _StubCpuProbe:
    def __init__(self, gb: int, source: str = "stub-cpu") -> None:
        self._gb = gb
        self._source = source

    def available_gb(self) -> tuple[int, str]:
        return self._gb, self._source


def _worker_log_emitter(
    log_queue: QueueLike[logging.LogRecord | None],
    level: int,
) -> None:
    attach_worker_log_handler(log_queue, level=level)
    child_logger = logging.getLogger(f"{LOGGER_ROOT}.test_worker")
    child_logger.debug("worker-debug-marker")
    child_logger.info("worker-info-marker")


def _sup_producer_normal(
    chunk_queue: QueueLike[Any],
    progress_queue: QueueLike[ProgressEvent],
) -> None:
    chunk_queue.put("chunk-1")
    progress_queue.put(ProgressEvent(job=1, step=1, total=2, converged=1, dropped=0, active=1))
    chunk_queue.put(None)


def _sup_consumer_drain(
    chunk_queue: QueueLike[Any],
    progress_queue: QueueLike[ProgressEvent] | None = None,
) -> None:
    while True:
        item = chunk_queue.get()
        if item is None:
            break
        if progress_queue is not None:
            progress_queue.put(
                ProgressEvent(job=1, step=2, total=2, converged=2, dropped=0, active=0)
            )
            # Ensure producer completes process teardown before consumer exits.
            time.sleep(0.15)


def _sup_producer_crash_nonzero() -> None:
    raise SystemExit(2)


def _sup_producer_sigkill() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def _sup_consumer_wedged_ignore_sigterm() -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(30.0)


def _sup_producer_sleep_forever() -> None:
    time.sleep(30.0)


def _sup_consumer_die_immediately() -> None:
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# 1. orchestration/resources.py
# ---------------------------------------------------------------------------


class TestResources:
    """Tests for NvidiaSmiGpuProbe, scaled_batch_atoms, and CPU-RAM chunk capping."""

    def test_nvidia_smi_probe_cuda_visible_devices_ordinal_and_uuid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(cmd)
            smi_id = cmd[cmd.index("-i") + 1]
            vram_by_id = {
                "2": "16384\n",
                "3": "8192\n",
                "GPU-aaaa-1111": "24576\n",
                "GPU-bbbb-2222": "12288\n",
            }
            return subprocess.CompletedProcess(
                args=cmd, returncode=0, stdout=vram_by_id[smi_id], stderr=""
            )

        monkeypatch.setattr(resources_mod.shutil, "which", lambda _exe: "/usr/bin/nvidia-smi")
        monkeypatch.setattr(resources_mod.subprocess, "run", _fake_run)

        probe = NvidiaSmiGpuProbe()

        # Ordinal mapping
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
        assert probe.free_memory_gb(0) == 16
        assert probe.free_memory_gb(1) == 8
        assert probe.free_memory_gb(2) is None
        assert seen_cmds[0][seen_cmds[0].index("-i") + 1] == "2"
        assert seen_cmds[1][seen_cmds[1].index("-i") + 1] == "3"

        # UUID mapping
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-1111,GPU-bbbb-2222")
        assert probe.free_memory_gb(0) == 24
        assert probe.free_memory_gb(1) == 12
        assert seen_cmds[2][seen_cmds[2].index("-i") + 1] == "GPU-aaaa-1111"
        assert seen_cmds[3][seen_cmds[3].index("-i") + 1] == "GPU-bbbb-2222"

        # Disabled visibility tokens
        for disabled in ("", "-1", "NoDevFiles"):
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", disabled)
            assert probe.free_memory_gb(0) is None

    def test_multi_gpu_takes_min_vram_and_handles_missing_probe(self) -> None:
        cfg = ComputeConfig(device=("cuda:0", "cuda:1"), capacity_per_gb=40, batch_atoms_per_gb=512)
        budget = plan_compute_budget(
            cfg,
            gpu_probe=_StubGpuProbe({0: 24, 1: 12}),
            cpu_probe=_StubCpuProbe(64),
        )
        assert budget.devices == ("cuda:0", "cuda:1")
        assert budget.memory_gb == 12
        assert budget.chunk_size == 12 * 40
        assert budget.batch_atoms == 12 * 512

        fallback = plan_compute_budget(
            cfg,
            gpu_probe=_StubGpuProbe({0: 24, 1: None}),
            cpu_probe=_StubCpuProbe(64),
        )
        assert fallback.memory_gb == 1
        assert "fallback" in fallback.memory_source

    def test_scaled_batch_atoms_caps_at_16384(self) -> None:
        assert MAX_SCALED_BATCH_ATOMS == 16384
        assert scaled_batch_atoms(1024, 4) == 4096
        assert scaled_batch_atoms(1024, 16) == 16384
        assert scaled_batch_atoms(1024, 80) == 16384
        assert scaled_batch_atoms(20000, 1) == 20000

    def test_high_vram_low_cpu_ram_caps_chunk_size_only(self) -> None:
        cfg = ComputeConfig(device="cuda:0", capacity_per_gb=42, batch_atoms_per_gb=1024)
        budget = plan_compute_budget(
            cfg,
            gpu_probe=_StubGpuProbe({0: 48}),
            cpu_probe=_StubCpuProbe(6, "cgroup-v2"),
        )
        assert budget.devices == ("cuda:0",)
        assert budget.memory_gb == 48
        assert budget.batch_atoms == MAX_SCALED_BATCH_ATOMS
        assert budget.chunk_size == 6 * 42


# ---------------------------------------------------------------------------
# 2. orchestration/workspace.py
# ---------------------------------------------------------------------------


class TestWorkspace:
    """Tests for ChunkPlanner bare mkdir, path-traversal guard, rollback, and ChunkWorkspace."""

    def test_chunk_planner_bare_mkdir_refuses_existing_job_dir(self, tmp_path: Path) -> None:
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO eth\nCCC prop\n", encoding="utf-8")
        cfg = Auto3DConfig(
            selection=SelectionConfig(k=1),
            compute=ComputeConfig(device="cpu", memory_gb=2),
            job_name="run1",
        )
        planner = ChunkPlanner()
        plan = planner.plan_file(smi, cfg)
        assert plan.job_dir.is_dir()
        assert len(plan.chunks) >= 1

        # Second plan with identical job_name must fail due to bare mkdir() without exist_ok.
        with pytest.raises(ConfigurationError, match="already exists"):
            planner.plan_file(smi, cfg)
        assert plan.job_dir.is_dir()

    def test_chunk_planner_path_traversal_guard(self, tmp_path: Path) -> None:
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")

        with pytest.raises(ConfigurationError, match="job_name"):
            Auto3DConfig(job_name="../escape")

        # Exercise ChunkPlanner's own defense-in-depth parent check directly.
        crafted_cfg = Auto3DConfig.model_construct(
            engine="aimnet2",
            selection=SelectionConfig(k=1),
            isomers=IsomerConfig(),
            compute=ComputeConfig(device="cpu", memory_gb=2),
            job_name="/../../escape",
            keep_intermediates=False,
        )
        with pytest.raises(ConfigurationError, match="escapes input directory"):
            ChunkPlanner().plan_file(smi, crafted_cfg)

    @pytest.mark.parametrize(
        ("filename", "content", "exc_types"),
        [
            ("empty.smi", "# comment only\n\n", (InputValidationError,)),
            ("missing_id.smi", "CCO\n", (InputValidationError,)),
            ("dup_ids.smi", "CCO mol1\nCCC mol1\n", (InputValidationError,)),
            ("zero_rec.sdf", "   \n", (InputValidationError,)),
            ("empty.sdf", "", (InputValidationError, OSError)),
        ],
    )
    def test_chunk_planner_rolls_back_job_dir_on_bad_or_empty_input(
        self,
        tmp_path: Path,
        filename: str,
        content: str,
        exc_types: tuple[type[Exception], ...],
    ) -> None:
        inp = tmp_path / filename
        inp.write_text(content, encoding="utf-8")
        cfg = Auto3DConfig(
            selection=SelectionConfig(k=1),
            compute=ComputeConfig(device="cpu", memory_gb=2),
            job_name="rollback_test",
        )
        expected_dir = tmp_path / f"{inp.stem}_rollback_test"

        with pytest.raises(exc_types):
            ChunkPlanner().plan_file(inp, cfg)
        assert not expected_dir.exists(), "Failed ChunkPlanner intake leaked job_dir on disk"

    def test_chunk_workspace_cleanup_vs_tarball_preservation(self, tmp_path: Path) -> None:
        # Case 1: keep_intermediates=False -> direct cleanup, no verbose.tar.gz
        chunk_dir_clean = tmp_path / "job1"
        chunk_dir_clean.mkdir()
        sibling_sentinel = tmp_path / "do_not_touch.txt"
        sibling_sentinel.write_text("safe", encoding="utf-8")

        paths_clean = ChunkPaths.for_chunk(chunk_dir_clean, chunk_dir_clean / "mols_1.smi")
        paths_clean.input_path.write_text("CCO 0\n", encoding="utf-8")
        paths_clean.isomer_sdf.write_text("isomers", encoding="utf-8")
        paths_clean.optimized_sdf.write_text("optimized", encoding="utf-8")
        paths_clean.ranked_sdf.write_text("ranked", encoding="utf-8")
        nested = chunk_dir_clean / "scratch_dir"
        nested.mkdir()
        (nested / "tmp.txt").write_text("tmp", encoding="utf-8")

        ChunkWorkspace.archive_or_cleanup(paths_clean, keep_intermediates=False)

        assert paths_clean.ranked_sdf.read_text(encoding="utf-8") == "ranked"
        assert not paths_clean.isomer_sdf.exists()
        assert not paths_clean.optimized_sdf.exists()
        assert not nested.exists()
        assert not (chunk_dir_clean / "verbose.tar.gz").exists()
        assert sibling_sentinel.read_text(encoding="utf-8") == "safe"

        # Case 2: keep_intermediates=True -> archive intermediates in verbose.tar.gz
        chunk_dir_keep = tmp_path / "job2"
        chunk_dir_keep.mkdir()
        paths_keep = ChunkPaths.for_chunk(chunk_dir_keep, chunk_dir_keep / "mols_2.smi")
        paths_keep.input_path.write_text("CCO 0\n", encoding="utf-8")
        paths_keep.isomer_sdf.write_text("isomers-2", encoding="utf-8")
        paths_keep.optimized_sdf.write_text("optimized-2", encoding="utf-8")
        paths_keep.ranked_sdf.write_text("ranked-2", encoding="utf-8")

        ChunkWorkspace.archive_or_cleanup(paths_keep, keep_intermediates=True)

        archive = chunk_dir_keep / "verbose.tar.gz"
        assert paths_keep.ranked_sdf.read_text(encoding="utf-8") == "ranked-2"
        assert archive.is_file()
        assert not (chunk_dir_keep / "verbose").exists()
        with tarfile.open(archive, "r:gz") as tar:
            names = set(tar.getnames())
        assert "verbose/isomers.sdf" in names
        assert "verbose/mols_2_3d0.sdf" in names
        assert f"verbose/{paths_keep.ranked_sdf.name}" not in names


# ---------------------------------------------------------------------------
# 3. orchestration/logging_runtime.py
# ---------------------------------------------------------------------------


class TestLoggingRuntime:
    """Tests for RunLogger parent/worker routing, DEBUG verbosity, and clean shutdown."""

    def test_run_logger_routes_parent_and_worker_logs_and_respects_debug(
        self, tmp_path: Path
    ) -> None:
        log_path = tmp_path / "Auto3D.log"
        ctx = mp.get_context("spawn")
        root_logger = logging.getLogger(LOGGER_ROOT)
        before_handlers = list(root_logger.handlers)
        before_level = root_logger.level

        with RunLogger(log_path, log_level=logging.DEBUG, mp_context=ctx) as run_logger:
            logging.getLogger(f"{LOGGER_ROOT}.parent_test").debug("parent-debug-marker")
            logging.getLogger(f"{LOGGER_ROOT}.parent_test").info("parent-info-marker")

            worker = ctx.Process(
                target=_worker_log_emitter,
                args=(run_logger.queue, logging.DEBUG),
            )
            worker.start()
            worker.join(timeout=15)
            assert worker.exitcode == 0

        # Clean teardown checks
        assert root_logger.handlers == before_handlers
        assert root_logger.level == before_level

        log_text = log_path.read_text(encoding="utf-8")
        assert "parent-debug-marker" in log_text
        assert "parent-info-marker" in log_text
        assert "worker-debug-marker" in log_text
        assert "worker-info-marker" in log_text

    def test_run_logger_info_level_filters_debug_records(self, tmp_path: Path) -> None:
        log_path = tmp_path / "Auto3D_info.log"
        ctx = mp.get_context("spawn")
        root_logger = logging.getLogger(LOGGER_ROOT)
        saved_level = root_logger.level
        root_logger.setLevel(logging.NOTSET)
        try:
            with RunLogger(log_path, log_level=logging.INFO, mp_context=ctx):
                logging.getLogger(f"{LOGGER_ROOT}.filter_test").debug("should-not-appear")
                logging.getLogger(f"{LOGGER_ROOT}.filter_test").info("should-appear")
        finally:
            root_logger.setLevel(saved_level)

        log_text = log_path.read_text(encoding="utf-8")
        assert "should-appear" in log_text
        assert "should-not-appear" not in log_text


# ---------------------------------------------------------------------------
# 4. orchestration/supervisor.py
# ---------------------------------------------------------------------------


class TestWorkerSupervisor:
    """Tests for WorkerSupervisor normal completion, sentinel top-up, SIGKILL, and reverse-abort."""

    def test_normal_completion_drains_progress_events(self) -> None:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            chunk_q: QueueLike[Any] = manager.Queue()
            progress_q: QueueLike[ProgressEvent] = manager.Queue()
            events: list[ProgressEvent] = []

            producer = ctx.Process(target=_sup_producer_normal, args=(chunk_q, progress_q))
            consumer = ctx.Process(target=_sup_consumer_drain, args=(chunk_q, progress_q))
            producer.start()
            consumer.start()

            report = WorkerSupervisor(poll_interval=0.05).supervise(
                producer,
                [consumer],
                chunk_q,
                progress_queue=progress_q,
                on_progress=events.append,
            )

        assert report.producer_exitcode == 0
        assert report.consumer_exitcodes == (0,)
        assert report.timed_out is False
        assert report.aborted_producer is False
        assert len(events) == 2
        assert {ev.step for ev in events} == {1, 2}

    def test_abnormal_nonzero_producer_exit_tops_up_sentinels(self) -> None:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            chunk_q: QueueLike[Any] = manager.Queue()

            producer = ctx.Process(target=_sup_producer_crash_nonzero)
            consumer = ctx.Process(target=_sup_consumer_drain, args=(chunk_q,))
            producer.start()
            consumer.start()

            report = WorkerSupervisor(poll_interval=0.05).supervise(
                producer,
                [consumer],
                chunk_q,
            )

        assert report.producer_exitcode == 2
        assert report.consumer_exitcodes == (0,)
        assert report.timed_out is False
        assert report.aborted_producer is False

    def test_signal_killed_producer_bounds_wedged_consumer_with_sigkill(self) -> None:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            chunk_q: QueueLike[Any] = manager.Queue()

            producer = ctx.Process(target=_sup_producer_sigkill)
            consumer = ctx.Process(target=_sup_consumer_wedged_ignore_sigterm)
            producer.start()
            consumer.start()

            started = time.monotonic()
            report = WorkerSupervisor(
                abnormal_exit_timeout=0.25,
                poll_interval=0.05,
                terminate_timeout=0.25,
            ).supervise(producer, [consumer], chunk_q)
            elapsed = time.monotonic() - started

        assert report.producer_exitcode == -signal.SIGKILL
        assert report.consumer_exitcodes == (-signal.SIGKILL,)
        assert report.timed_out is True
        assert report.aborted_producer is False
        assert not consumer.is_alive()
        assert elapsed < 10.0

    def test_reverse_abort_terminates_producer_when_all_consumers_die(self) -> None:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            chunk_q: QueueLike[Any] = manager.Queue()

            producer = ctx.Process(target=_sup_producer_sleep_forever)
            consumer = ctx.Process(target=_sup_consumer_die_immediately)
            producer.start()
            consumer.start()

            report = WorkerSupervisor(
                poll_interval=0.05,
                terminate_timeout=0.5,
            ).supervise(producer, [consumer], chunk_q)

        assert report.aborted_producer is True
        assert report.consumer_exitcodes == (1,)
        assert report.producer_exitcode is not None and report.producer_exitcode != 0
        assert not producer.is_alive()


# ---------------------------------------------------------------------------
# 5. orchestration/finalizer.py
# ---------------------------------------------------------------------------


class TestOutputFinalizer:
    """Tests for streaming SDF combination (embedded $$$$), reorder, atomic decode, reconcile_ids."""

    def test_finalize_combines_embedded_dollar_reorders_decodes_and_reconciles(
        self, tmp_path: Path
    ) -> None:
        job_dir = tmp_path / "mols_job"
        job_dir.mkdir()
        chunk1_dir = job_dir / "job1"
        chunk2_dir = job_dir / "job2"
        chunk1_dir.mkdir()
        chunk2_dir.mkdir()

        chunk1 = ChunkPaths.for_chunk(chunk1_dir, chunk1_dir / "mols_1.smi")
        chunk2 = ChunkPaths.for_chunk(chunk2_dir, chunk2_dir / "mols_2.smi")

        # Chunk 1 has encoded ID 1 ("mol_b@taut1" after decoding) WITH an embedded $$$$ property!
        m1 = _make_3d_mol("CCC", "1@taut1")
        m1.SetProp("ID", "1@taut1_0_0")
        m1.SetProp("Note", "line1\n$$$$\nline2")
        write_sdf_atomic(chunk1.ranked_sdf, [m1])

        # Chunk 2 has encoded ID 0 ("mol_a") so order is deliberately reversed across chunks!
        m0 = _make_3d_mol("CCO", "0")
        m0.SetProp("ID", "0_0_0")
        write_sdf_atomic(chunk2.ranked_sdf, [m0])

        out_path = job_dir / "mols_out.sdf"
        plan = ChunkPlan(
            input_path=tmp_path / "mols.smi",
            input_format="smi",
            job_dir=job_dir,
            output_path=out_path,
            encoded_input_path=job_dir / "mols_encoded.smi",
            id_mapping={"mol_a": 0, "mol_b": 1, "mol_missing": 2},
            expected_ids=("mol_a", "mol_b", "mol_missing"),
            chunks=(chunk1, chunk2),
            budget=ComputeBudget(
                devices=("cpu",),
                memory_gb=2,
                memory_source="test",
                chunk_size=10,
                batch_atoms=1024,
            ),
        )

        result = OutputFinalizer().finalize(
            plan,
            elapsed_seconds=1.25,
            strip_tautomers=True,
            overwrite=False,
        )

        assert result.output_path == out_path
        assert out_path.is_file()
        assert result.n_molecules == 2
        assert result.n_conformers == 2
        assert [f.id for f in result.failures] == ["mol_missing"]

        with open_sdf(out_path, remove_hs=False) as supplier:
            mols = [m for m in supplier if m is not None]
        assert [m.GetProp("_Name") for m in mols] == ["mol_a", "mol_b@taut1"]
        assert [m.GetProp("ID") for m in mols] == ["mol_a_0_0", "mol_b@taut1_0_0"]
        assert "$$$$\nline2" in mols[1].GetProp("Note")

        # reconcile_ids with strip_tautomers=False preserves mol@taut1 literally.
        assert reconcile_ids(["mol_a", "mol_b@taut1"], out_path, strip_tautomers=False) == []
        assert reconcile_ids(["mol_a", "mol_b"], out_path, strip_tautomers=False) == ["mol_b"]
        assert reconcile_ids(["mol_a", "mol_b"], out_path, strip_tautomers=True) == []

    def test_finalize_raises_when_no_chunk_output_exists(self, tmp_path: Path) -> None:
        job_dir = tmp_path / "empty_job"
        job_dir.mkdir()
        chunk_dir = job_dir / "job1"
        chunk_dir.mkdir()
        chunk = ChunkPaths.for_chunk(chunk_dir, chunk_dir / "mols_1.smi")
        plan = ChunkPlan(
            input_path=tmp_path / "mols.smi",
            input_format="smi",
            job_dir=job_dir,
            output_path=job_dir / "mols_out.sdf",
            encoded_input_path=job_dir / "mols_encoded.smi",
            id_mapping={"mol_a": 0},
            expected_ids=("mol_a",),
            chunks=(chunk,),
            budget=ComputeBudget(
                devices=("cpu",),
                memory_gb=2,
                memory_source="test",
                chunk_size=10,
                batch_atoms=1024,
            ),
        )
        with pytest.raises(OptimizationError, match="No chunk produced"):
            OutputFinalizer().finalize(plan, elapsed_seconds=0.1, strip_tautomers=False)


# ---------------------------------------------------------------------------
# 6. Public API (L5) fast unit tests with lightweight inline fake Potential
# ---------------------------------------------------------------------------


class TestPublicAPIFast:
    """Fast unit tests for L5 APIs using lightweight inline Potential doubles."""

    def test_generate_conformers_in_memory_smiles_mapping_and_mols(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        cfg = Auto3DConfig(
            selection=SelectionConfig(k=1),
            isomers=IsomerConfig(max_confs=2, parallel=False),
            optimization=OptimizationConfig(max_steps=10),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        # 1. Sequence[str] SMILES
        res_smi = generate_conformers(["CCO", "CCC"], config=cfg, potential=fake)
        assert res_smi.output_path is None
        assert res_smi.job_dir is None
        assert res_smi.n_molecules == 2
        assert res_smi.n_conformers == 2
        assert res_smi.molecules is not None and len(res_smi.molecules) == 2
        assert res_smi.failures == ()

        # 2. Mapping[str, str] preserving caller IDs + optional output write
        out_sdf = tmp_path / "mapped.sdf"
        res_map = generate_conformers(
            {"ethanol": "CCO", "propane": "CCC"},
            config=cfg,
            potential=fake,
            output=out_sdf,
        )
        assert res_map.output_path == out_sdf
        assert out_sdf.is_file()
        assert res_map.molecules is not None
        assert [m.GetProp("_Name") for m in res_map.molecules] == ["ethanol", "propane"]

        # 3. Sequence[Chem.Mol]
        m_in = _make_3d_mol("CCO", "mol_from_rdkit")
        res_mols = generate_conformers([m_in], config=cfg, potential=fake)
        assert res_mols.n_molecules == 1
        assert res_mols.molecules is not None
        assert res_mols.molecules[0].GetProp("_Name") == "mol_from_rdkit"

    def test_generate_conformers_smi_and_sdf_files_inprocess(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        cfg = Auto3DConfig(
            selection=SelectionConfig(k=1),
            isomers=IsomerConfig(enumerate=False, max_confs=2, parallel=False),
            optimization=OptimizationConfig(max_steps=10),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        smi_file = tmp_path / "inputs.smi"
        smi_file.write_text("CCO eth\nCCC prop\n", encoding="utf-8")
        smi_out = tmp_path / "smi_out.sdf"
        res_smi = generate_conformers(
            smi_file,
            config=cfg,
            output=smi_out,
            mode="inprocess",
            potential=fake,
        )
        assert res_smi.output_path == smi_out
        assert smi_out.is_file()
        assert res_smi.n_molecules == 2
        assert [m.GetProp("_Name") for m in res_smi.to_mols()] == ["eth", "prop"]

        sdf_file = tmp_path / "inputs.sdf"
        write_sdf_atomic(sdf_file, [_make_3d_mol("CCO", "sdf_eth")])
        sdf_out = tmp_path / "sdf_out.sdf"
        res_sdf = generate_conformers(
            sdf_file,
            config=cfg,
            output=sdf_out,
            mode="inprocess",
            potential=fake,
        )
        assert res_sdf.output_path == sdf_out
        assert sdf_out.is_file()
        assert res_sdf.n_molecules == 1
        assert [m.GetProp("_Name") for m in res_sdf.to_mols()] == ["sdf_eth"]

    def test_compute_energy_in_memory_and_file(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        m1 = _make_3d_mol("O", "water")
        m2 = _make_3d_mol("C", "methane")

        res = compute_energy([m1, m2], engine=fake, device="cpu")
        assert res.output_path is None
        assert len(res.molecules) == 2
        assert len(res.energies_hartree) == 2
        assert all(m.HasProp(E_HARTREE_PROP) and m.HasProp(E_TOT_PROP) for m in res.molecules)
        # In-memory input molecules must not be mutated
        assert not m1.HasProp(E_TOT_PROP)

        sdf_in = tmp_path / "spe.sdf"
        write_sdf_atomic(sdf_in, [m1, m2])
        res_file = compute_energy(sdf_in, engine=fake, device="cpu")
        assert res_file.output_path is not None and res_file.output_path.is_file()
        assert res_file.output_path.name.endswith("_E.sdf")

    def test_optimize_geometry_in_memory_and_file(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        m1 = _make_3d_mol("CCO", "eth")

        res = optimize_geometry([m1], engine=fake, device="cpu", max_steps=15)
        assert res.output_path is None
        assert res.n_converged == 1
        assert res.n_failed == 0
        assert res.molecules[0].GetProp(CONVERGED_PROP) == "True"
        assert not m1.HasProp(CONVERGED_PROP)

        sdf_in = tmp_path / "geom.sdf"
        write_sdf_atomic(sdf_in, [m1])
        res_file = optimize_geometry(sdf_in, engine=fake, device="cpu", max_steps=15)
        assert res_file.output_path is not None and res_file.output_path.is_file()
        assert res_file.output_path.name.endswith("_opt.sdf")
        assert res_file.n_converged == 1

    def test_compute_thermo_truhlar_grimme_and_skipped_interleaving(self, tmp_path: Path) -> None:
        water = _make_3d_mol("O", "water")
        spring = _PairwiseSpringPotential(water)

        res_truhlar = compute_thermo(
            [water],
            engine=spring,
            device="cpu",
            thermo=ThermoConfig(thermo_model="truhlar", force_tol=1e-3, max_steps=50),
        )
        assert res_truhlar.n_succeeded == 1
        assert res_truhlar.n_failed == 0
        mol_t = res_truhlar.molecules[0]
        assert mol_t.HasProp(G_HARTREE_PROP)
        assert mol_t.HasProp("ZPE_hartree")
        assert mol_t.HasProp("H_hartree")
        assert mol_t.HasProp("S_hartree_per_K")
        assert "Truhlar" in mol_t.GetProp("Thermo_convention")

        res_grimme = compute_thermo(
            [water],
            engine=spring,
            device="cpu",
            thermo_model="grimme",
            force_tol=1e-3,
            max_steps=50,
        )
        assert res_grimme.n_succeeded == 1
        assert "Grimme" in res_grimme.molecules[0].GetProp("Thermo_convention")

        # Interleaving a parseable skipped record (no_conformer) preserves input order.
        bad_no_conf = Chem.AddHs(Chem.MolFromSmiles("O"))
        bad_no_conf.SetProp("_Name", "no_coords")
        out_sdf = tmp_path / "thermo_out.sdf"
        res_mixed = compute_thermo(
            [bad_no_conf, water],
            engine=spring,
            device="cpu",
            force_tol=1e-3,
            max_steps=50,
            output=out_sdf,
        )
        assert out_sdf.is_file()
        assert res_mixed.n_succeeded == 1
        assert res_mixed.n_failed == 1
        assert [m.GetProp("_Name") for m in res_mixed.molecules] == ["no_coords", "water"]
        assert res_mixed.molecules[0].GetProp(THERMO_FAILED_PROP) == "no_conformer"
        assert res_mixed.molecules[1].HasProp(G_HARTREE_PROP)

    def test_generate_tautomers_fails_upfront_before_running_conformers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        called = False

        def _forbidden_generate_conformers(*_args: Any, **_kwargs: Any) -> ConformerResult:
            nonlocal called
            called = True
            raise AssertionError("generate_conformers must not run on invalid tautomer selector")

        monkeypatch.setattr(tautomers_api, "generate_conformers", _forbidden_generate_conformers)

        with pytest.raises(ConfigurationError, match="Either k or window"):
            generate_tautomers(["O=c1cccc[nH]1"])
        with pytest.raises(ConfigurationError, match="Only one of k or window"):
            generate_tautomers(["O=c1cccc[nH]1"], k=1, window=2.0)
        with pytest.raises(ConfigurationError):
            generate_tautomers(["O=c1cccc[nH]1"], k=0)
        assert called is False

    def test_select_tautomers_and_generate_tautomers_flow(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        t1 = _make_3d_mol("O=c1cccc[nH]1", "pyridone@taut1")
        set_e_tot_from_ev(t1, -100.0)
        t2 = _make_3d_mol("Oc1ccccn1", "pyridone@taut2")
        set_e_tot_from_ev(t2, -99.95)
        t3 = _make_3d_mol("O=c1cccc[nH]1", "pyridone@taut3")
        set_e_tot_from_ev(t3, -99.50)

        res_k1 = select_tautomers([t1, t2, t3], k=1)
        assert res_k1.n_molecules == 1
        assert res_k1.n_tautomers == 1
        assert res_k1.molecules[0].GetProp("_Name") == "pyridone"
        assert float(res_k1.molecules[0].GetProp(E_TAUTOMER_REL_PROP)) == pytest.approx(0.0)

        out_sdf = tmp_path / "selected_tauts.sdf"
        res_win = select_tautomers([t1, t2, t3], window=2.0, output=out_sdf)
        assert out_sdf.is_file()
        assert res_win.n_tautomers == 2

        fake_conf = ConformerResult(
            output_path=None,
            molecules=(t1, t2),
            n_molecules=1,
            n_conformers=2,
            failures=(),
            elapsed_seconds=0.05,
        )
        monkeypatch.setattr(tautomers_api, "generate_conformers", lambda *_a, **_kw: fake_conf)
        res_gen = generate_tautomers(["O=c1cccc[nH]1"], k=2)
        assert res_gen.n_molecules == 1
        assert res_gen.n_tautomers == 2

    def test_validate_input_smi_sdf_and_error_cases(self, tmp_path: Path) -> None:
        good_smi = tmp_path / "good.smi"
        good_smi.write_text("CCO eth\nCCC prop\n", encoding="utf-8")
        r_good = validate_input(good_smi)
        assert r_good.valid is True
        assert r_good.file_format == "smi"
        assert r_good.n_records == 2

        bad_smi = tmp_path / "bad.smi"
        bad_smi.write_text("NOT_A_SMILES mol1\nCCO mol1\nCCC\n", encoding="utf-8")
        r_bad = validate_input(bad_smi)
        assert r_bad.valid is False
        assert len(r_bad.issues) >= 3

        good_sdf = tmp_path / "good.sdf"
        write_sdf_atomic(good_sdf, [_make_3d_mol("CCO", "eth")])
        assert validate_input(good_sdf).valid is True

        blank_sdf = tmp_path / "blank.sdf"
        m_blank = _make_3d_mol("CCO", "")
        write_sdf_atomic(blank_sdf, [m_blank])
        r_blank = validate_input(blank_sdf)
        assert r_blank.valid is False

        bad_ext = tmp_path / "data.xyz"
        bad_ext.write_text("1\n\nH 0 0 0\n", encoding="utf-8")
        with pytest.raises(FileFormatError):
            validate_input(bad_ext)
        with pytest.raises(InputValidationError):
            validate_input(tmp_path / "missing.smi")

    def test_list_models_and_get_model_info(self) -> None:
        specs = list_models()
        names = {spec.name for spec in specs}
        assert {"aimnet2", "aimnet2-nse", "ANI2x", "ANI2xt"} <= names

        nse = get_model_info("aimnet2-nse")
        assert nse.capabilities.supports_spin is True
        assert nse.capabilities.supports_charge is True
        assert nse.capabilities.has_analytic_hessian is True

        ani2xt = get_model_info("ANI2xt")
        assert ani2xt.capabilities.supports_charge is False
        assert ani2xt.capabilities.supports_spin is False

        with pytest.raises(ConfigurationError, match="Unknown potential"):
            get_model_info("nonexistent_engine_xyz")


# ---------------------------------------------------------------------------
# 7. Slow end-to-end real-NNP tests (@pytest.mark.slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestRealNNPEndToEnd:
    """Real neural-network potential end-to-end tests across ANI2xt and AIMNet2."""

    @pytest.mark.parametrize("engine", ["ANI2xt", "AIMNet2"])
    def test_generate_conformers_in_memory_and_multiprocess_smi(
        self, tmp_path: Path, engine: str
    ) -> None:
        if engine.lower().startswith("ani"):
            pytest.importorskip("torchani")
        else:
            pytest.importorskip("aimnet")

        cfg = Auto3DConfig(
            engine=engine,
            selection=SelectionConfig(k=1),
            isomers=IsomerConfig(max_confs=2, parallel=False),
            optimization=OptimizationConfig(max_steps=500),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        # In-memory SMILES
        res_mem = generate_conformers(["CCO"], config=cfg)
        assert res_mem.n_molecules == 1
        assert res_mem.n_conformers == 1
        assert res_mem.molecules is not None
        assert res_mem.molecules[0].HasProp(E_TOT_PROP)
        assert float(res_mem.molecules[0].GetProp(E_TOT_PROP)) < 0.0

        # Multiprocess .smi file
        smi_path = tmp_path / f"mp_{engine.lower()}.smi"
        smi_path.write_text("CCO eth\n", encoding="utf-8")
        out_path = tmp_path / f"mp_{engine.lower()}_out.sdf"
        res_mp = generate_conformers(
            smi_path,
            config=cfg,
            output=out_path,
            mode="multiprocess",
        )
        assert res_mp.output_path == out_path
        assert out_path.is_file()
        assert res_mp.n_molecules == 1
        assert res_mp.failures == ()

    def test_compute_energy_and_optimize_geometry_real_nnp(self) -> None:
        pytest.importorskip("torchani")
        mol = _make_3d_mol("CCO", "eth")

        spe = compute_energy([mol], engine="ANI2xt", device="cpu")
        assert len(spe.energies_hartree) == 1
        assert spe.energies_hartree[0] < -100.0

        opt = optimize_geometry([mol], engine="ANI2xt", device="cpu", max_steps=500)
        assert opt.n_converged == 1
        assert opt.n_failed == 0
        assert float(opt.molecules[0].GetProp(E_TOT_PROP)) <= spe.energies_hartree[0] + 1e-3

    def test_compute_thermo_truhlar_and_grimme_real_nnp(self) -> None:
        pytest.importorskip("aimnet")
        mol = _make_3d_mol("O", "water")

        res_truhlar = compute_thermo(
            [mol],
            engine="aimnet2",
            device="cpu",
            thermo_model="truhlar",
            max_steps=500,
        )
        assert res_truhlar.n_succeeded == 1
        assert res_truhlar.n_failed == 0
        assert res_truhlar.molecules[0].HasProp(G_HARTREE_PROP)
        assert "Truhlar" in res_truhlar.molecules[0].GetProp("Thermo_convention")

        res_grimme = compute_thermo(
            [mol],
            engine="aimnet2",
            device="cpu",
            thermo_model="grimme",
            max_steps=500,
        )
        assert res_grimme.n_succeeded == 1
        assert res_grimme.n_failed == 0
        assert res_grimme.molecules[0].HasProp(G_HARTREE_PROP)
        assert "Grimme" in res_grimme.molecules[0].GetProp("Thermo_convention")

    def test_generate_tautomers_2_pyridone_real_nnp(self) -> None:
        pytest.importorskip("torchani")
        cfg = Auto3DConfig(
            engine="ANI2xt",
            isomers=IsomerConfig(max_confs=2, parallel=False),
            optimization=OptimizationConfig(max_steps=500),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )
        res = generate_tautomers(
            {"pyridone": "O=c1cccc[nH]1"},
            k=2,
            conformer_k=1,
            config=cfg,
        )
        assert res.n_molecules == 1
        assert res.n_tautomers == 2
        assert res.failures == ()
        assert all(m.HasProp(E_TAUTOMER_REL_PROP) for m in res.molecules)
