"""Unit and slow end-to-end tests for Auto3D 4.0 orchestration (L4) and public API (L5)."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue as stdlib_queue
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdDistGeom

import Auto3D
import Auto3D.api.conformers as conformers_api
import Auto3D.api.potentials as potentials_api
import Auto3D.orchestration.preflight as preflight_mod
import Auto3D.orchestration.resources as resources_mod
import Auto3D.orchestration.runner as runner_mod
import Auto3D.orchestration.stages as stages_mod
import Auto3D.orchestration.workspace as workspace_mod
import Auto3D.plugins as plugins_facade
from Auto3D.api._io import classify_conformer_input
from Auto3D.api.conformers import generate_conformers
from Auto3D.api.energy import compute_energy
from Auto3D.api.optimize import optimize_geometry
from Auto3D.api.potentials import (
    clear_potential_cache,
    fetch_potential,
    get_potential_info,
    list_potentials,
)
from Auto3D.api.ranking import rank_conformers
from Auto3D.api.tautomers import enumerate_tautomers, generate_tautomers, select_tautomers
from Auto3D.api.thermo import compute_thermo
from Auto3D.api.validation import validate_input
from Auto3D.domain.filtering import FilterResult, RMSDConformerFilter
from Auto3D.domain.properties import (
    get_tautomer_rel,
    get_thermo_convention,
    is_converged,
    is_oscillating,
    set_energy,
    set_energy_from_ev,
    set_gibbs,
)
from Auto3D.engines.batch_opt.steppers import FIRE
from Auto3D.engines.isomers.rdkit import RDKitIsomerBackend
from Auto3D.engines.potentials import registry as pot_registry_mod
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.engines.potentials.registry import PotentialRegistry, ResolvedPotential
from Auto3D.engines.potentials.spec import (
    CacheStatus,
    Capabilities,
    PotentialDisplay,
    PotentialSpec,
)
from Auto3D.engines.thermo.rrho import TruhlarQRRHOModel
from Auto3D.engines.thermo.runner import MolThermoResult
from Auto3D.foundation.config import (
    Auto3DConfig,
    ComputeConfig,
    IsomerConfig,
    OptimizationConfig,
    SelectionConfig,
    ThermoConfig,
)
from Auto3D.foundation.constants import MAX_SCALED_BATCH_ATOMS
from Auto3D.foundation.events import (
    AdvisoryEvent,
    ProgressEvent,
    RunEvent,
    StageId,
    StageStatus,
    WorkerStatusEvent,
)
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    FileFormatError,
    GPUError,
    InputValidationError,
    NumericalError,
    OptimizationError,
    PotentialLoadError,
)
from Auto3D.foundation.logging import LOGGER_ROOT
from Auto3D.foundation.process import QueueLike
from Auto3D.foundation.properties import EnergyBasis, PropertyKey
from Auto3D.io.records import MolRecord
from Auto3D.io.results import ConformerResult
from Auto3D.io.sdf import open_sdf, reconcile_ids, write_sdf_atomic
from Auto3D.orchestration.finalizer import OutputFinalizer
from Auto3D.orchestration.logging_runtime import RunLogger, attach_worker_log_handler
from Auto3D.orchestration.resources import (
    ComputeBudget,
    NvidiaSmiGpuProbe,
    plan_compute_budget,
    scaled_batch_atoms,
)
from Auto3D.orchestration.runner import (
    ConformerPipeline,
    MultiprocessExecutor,
    _check_supervision_report,
)
from Auto3D.orchestration.supervisor import (
    SupervisionReport,
    WorkerSupervisor,
    serialize_worker_error,
)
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


def _make_fake_spec(name: str = "fake-harmonic") -> PotentialSpec:
    def _unused_loader(
        name: str,
        device: Any,
        *,
        compile_model: bool = False,
    ) -> Any:
        del name, device, compile_model
        raise AssertionError("Fake spec loader should not be invoked directly.")

    return PotentialSpec(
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
        display=PotentialDisplay(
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
    def spec(self) -> PotentialSpec:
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


class _ConstantForcePotential:
    """Synthetic potential with constant non-zero force so fmax never decreases (tests patience)."""

    def __init__(self, *, force_mag: float = 0.5) -> None:
        self._spec = _make_fake_spec("fake-const-force")
        self._device = torch.device("cpu")
        self._dtype = torch.float32
        self._force_mag = force_mag

    @property
    def spec(self) -> PotentialSpec:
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
        return torch.full(
            (batch.coords.shape[0],),
            -10.0,
            dtype=batch.coords.dtype,
            device=batch.coords.device,
        )

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        energies = self.energy(batch)
        forces = torch.zeros_like(batch.coords)
        forces[:, :, 0] = self._force_mag
        mask = batch.atom_mask.to(dtype=torch.bool).unsqueeze(-1)
        forces = forces.masked_fill(~mask, 0.0)
        return energies, forces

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
    def spec(self) -> PotentialSpec:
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


def _worker_advisory_emitter(
    log_queue: QueueLike[logging.LogRecord | None],
) -> None:
    attach_worker_log_handler(log_queue, level=logging.INFO)
    child_logger = logging.getLogger(f"{LOGGER_ROOT}.test_advisory_worker")
    child_logger.info("worker-info-only")
    child_logger.warning("worker-warning-advisory")
    child_logger.error("worker-error-advisory")


def _sup_producer_normal(
    chunk_queue: QueueLike[Any],
    event_queue: QueueLike[RunEvent],
) -> None:
    chunk_queue.put("chunk-1")
    event_queue.put(ProgressEvent(job=1, step=1, total=2, converged=1, dropped=0, active=1))
    chunk_queue.put(None)


def _sup_consumer_drain(
    chunk_queue: QueueLike[Any],
    event_queue: QueueLike[RunEvent] | None = None,
) -> None:
    while True:
        item = chunk_queue.get()
        if item is None:
            break
        if event_queue is not None:
            event_queue.put(ProgressEvent(job=1, step=2, total=2, converged=2, dropped=0, active=0))
            time.sleep(0.5)


def _sup_producer_crash_nonzero() -> None:
    raise SystemExit(2)


def _sup_producer_sigkill() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def _sup_consumer_wedged_ignore_sigterm(ready: Any) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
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

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
        assert probe.free_memory_gb(0) == 16
        assert probe.free_memory_gb(1) == 8
        assert probe.free_memory_gb(2) is None
        assert seen_cmds[0][seen_cmds[0].index("-i") + 1] == "2"
        assert seen_cmds[1][seen_cmds[1].index("-i") + 1] == "3"

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-1111,GPU-bbbb-2222")
        assert probe.free_memory_gb(0) == 24
        assert probe.free_memory_gb(1) == 12
        assert seen_cmds[2][seen_cmds[2].index("-i") + 1] == "GPU-aaaa-1111"
        assert seen_cmds[3][seen_cmds[3].index("-i") + 1] == "GPU-bbbb-2222"

        for disabled in ("", "-1", "NoDevFiles"):
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", disabled)
            assert probe.free_memory_gb(0) is None

    def test_multi_gpu_takes_min_vram_and_handles_missing_probe(self) -> None:
        cfg = ComputeConfig(
            device=("cuda:0", "cuda:1"), molecules_per_gb=40, batch_atoms_per_gb=512
        )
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
        cfg = ComputeConfig(device="cuda:0", molecules_per_gb=42, batch_atoms_per_gb=1024)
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
            selection=SelectionConfig(top_k=1),
            compute=ComputeConfig(device="cpu", memory_gb=2),
            job_name="run1",
        )
        planner = ChunkPlanner()
        plan = planner.plan_file(smi, cfg)
        assert plan.job_dir.is_dir()
        assert len(plan.chunks) >= 1

        with pytest.raises(ConfigurationError, match="already exists"):
            planner.plan_file(smi, cfg)
        assert plan.job_dir.is_dir()

    def test_chunk_planner_path_traversal_guard(self, tmp_path: Path) -> None:
        smi = tmp_path / "mols.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")

        with pytest.raises(ConfigurationError, match="job_name"):
            Auto3DConfig(job_name="../escape")

        crafted_cfg = Auto3DConfig.model_construct(
            potential="aimnet2",
            selection=SelectionConfig(top_k=1),
            isomers=IsomerConfig(),
            optimization=OptimizationConfig(),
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
            selection=SelectionConfig(top_k=1),
            compute=ComputeConfig(device="cpu", memory_gb=2),
            job_name="rollback_test",
        )
        expected_dir = tmp_path / f"{inp.stem}_rollback_test"

        with pytest.raises(exc_types):
            ChunkPlanner().plan_file(inp, cfg)
        assert not expected_dir.exists(), "Failed ChunkPlanner intake leaked job_dir on disk"

    def test_chunk_workspace_cleanup_vs_intermediates_tarball(self, tmp_path: Path) -> None:
        # Case 1: keep_intermediates=False -> direct cleanup, no intermediates.tar.gz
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
        assert not (chunk_dir_clean / "intermediates.tar.gz").exists()
        assert not (chunk_dir_clean / "verbose.tar.gz").exists()
        assert sibling_sentinel.read_text(encoding="utf-8") == "safe"

        # Case 2: keep_intermediates=True -> archive intermediates in intermediates.tar.gz
        chunk_dir_keep = tmp_path / "job2"
        chunk_dir_keep.mkdir()
        paths_keep = ChunkPaths.for_chunk(chunk_dir_keep, chunk_dir_keep / "mols_2.smi")
        paths_keep.input_path.write_text("CCO 0\n", encoding="utf-8")
        paths_keep.isomer_sdf.write_text("isomers-2", encoding="utf-8")
        paths_keep.optimized_sdf.write_text("optimized-2", encoding="utf-8")
        paths_keep.ranked_sdf.write_text("ranked-2", encoding="utf-8")

        ChunkWorkspace.archive_or_cleanup(paths_keep, keep_intermediates=True)

        archive = chunk_dir_keep / "intermediates.tar.gz"
        assert paths_keep.ranked_sdf.read_text(encoding="utf-8") == "ranked-2"
        assert archive.is_file()
        assert not (chunk_dir_keep / "intermediates").exists()
        assert not (chunk_dir_keep / "verbose.tar.gz").exists()
        with tarfile.open(archive, "r:gz") as tar:
            names = set(tar.getnames())
        assert "intermediates/isomers.sdf" in names
        assert "intermediates/optimized.sdf" in names
        assert f"intermediates/{paths_keep.ranked_sdf.name}" not in names

    def test_chunk_workspace_archive_oserror_logs_warning_without_failing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        chunk_dir = tmp_path / "job_tar_fail"
        chunk_dir.mkdir()
        paths = ChunkPaths.for_chunk(chunk_dir, chunk_dir / "mols_1.smi")
        paths.input_path.write_text("CCO 0\n", encoding="utf-8")
        paths.isomer_sdf.write_text("isomers", encoding="utf-8")
        paths.ranked_sdf.write_text("ranked", encoding="utf-8")

        def _boom_tar(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("simulated disk full")

        monkeypatch.setattr(workspace_mod.tarfile, "open", _boom_tar)
        with caplog.at_level(logging.WARNING, logger="Auto3D.orchestration.workspace"):
            ChunkWorkspace.archive_or_cleanup(paths, keep_intermediates=True)

        assert any("Could not archive intermediates" in r.message for r in caplog.records)
        assert paths.ranked_sdf.read_text(encoding="utf-8") == "ranked"
        assert (chunk_dir / "intermediates" / "isomers.sdf").is_file()


# ---------------------------------------------------------------------------
# 3. orchestration/logging_runtime.py
# ---------------------------------------------------------------------------


class TestLoggingRuntime:
    """Tests for RunLogger parent/worker routing, mirror_stderr=False, and AdvisoryEvent."""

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

    def test_run_logger_mirror_stderr_false_emits_advisories_and_zero_stderr(
        self, tmp_path: Path
    ) -> None:
        log_path = tmp_path / "Auto3D.log"
        ctx = mp.get_context("spawn")

        with ctx.Manager() as manager:
            event_q: QueueLike[RunEvent] = manager.Queue()
            with RunLogger(
                log_path,
                log_level=logging.INFO,
                mirror_stderr=False,
                event_queue=event_q,
                mp_context=ctx,
            ) as run_logger:
                worker = ctx.Process(target=_worker_advisory_emitter, args=(run_logger.queue,))
                worker.start()
                worker.join(timeout=15)
                assert worker.exitcode == 0

            advisories: list[AdvisoryEvent] = []
            while True:
                try:
                    ev = event_q.get_nowait()
                except stdlib_queue.Empty:
                    break
                if isinstance(ev, AdvisoryEvent):
                    advisories.append(ev)

        log_text = log_path.read_text(encoding="utf-8")
        assert "worker-info-only" in log_text
        assert "worker-warning-advisory" in log_text
        assert "worker-error-advisory" in log_text

        levels_and_msgs = [(adv.level, adv.message) for adv in advisories]
        assert ("WARNING", "worker-warning-advisory") in levels_and_msgs
        assert ("ERROR", "worker-error-advisory") in levels_and_msgs
        assert all(msg != "worker-info-only" for _, msg in levels_and_msgs)

        # Verify in an isolated subprocess that ZERO bytes hit OS stderr when mirror_stderr=False
        sub_log = tmp_path / "sub_Auto3D.log"
        script = (
            "import logging, multiprocessing as mp\n"
            "from Auto3D.orchestration.logging_runtime import RunLogger\n"
            "if __name__ == '__main__':\n"
            "    ctx = mp.get_context('spawn')\n"
            "    with ctx.Manager() as mgr:\n"
            "        ev_q = mgr.Queue()\n"
            f"        with RunLogger({str(sub_log)!r}, mirror_stderr=False, event_queue=ev_q, mp_context=ctx) as rl:\n"
            "            rec = logging.LogRecord('Auto3D.sub', logging.WARNING, '', 0, 'silent-warn', (), None)\n"
            "            rl.queue.put(rec)\n"
            "            rec2 = logging.LogRecord('Auto3D.sub', logging.ERROR, '', 0, 'silent-err', (), None)\n"
            "            rl.queue.put(rec2)\n"
            "        items = []\n"
            "        while not ev_q.empty(): items.append(ev_q.get_nowait())\n"
            "        assert len(items) == 2, items\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert proc.stderr == ""
        sub_text = sub_log.read_text(encoding="utf-8")
        assert "silent-warn" in sub_text
        assert "silent-err" in sub_text

    def test_run_logger_detaches_parent_stderr_no_file_only_double_advisory_and_dead_close(
        self, tmp_path: Path
    ) -> None:
        log_path = tmp_path / "Auto3D_parent.log"
        ctx = mp.get_context("spawn")
        root_logger = logging.getLogger(LOGGER_ROOT)
        stderr_handler = logging.StreamHandler(sys.stderr)
        root_logger.addHandler(stderr_handler)
        try:
            with ctx.Manager() as manager:
                event_q: QueueLike[RunEvent] = manager.Queue()
                with RunLogger(
                    log_path,
                    log_level=logging.INFO,
                    mirror_stderr=False,
                    event_queue=event_q,
                    mp_context=ctx,
                ):
                    # Parent stderr StreamHandler is detached while mirror_stderr=False is active.
                    assert stderr_handler not in root_logger.handlers
                    # Parent log records are marked _auto3d_file_only and must NOT be re-emitted
                    # as AdvisoryEvent duplicates by the logger process.
                    logging.getLogger(f"{LOGGER_ROOT}.parent_warn").warning("parent-file-only-warn")

                # Parent stderr handler restored cleanly on exit.
                assert stderr_handler in root_logger.handlers

                advisories: list[AdvisoryEvent] = []
                while True:
                    try:
                        ev = event_q.get_nowait()
                    except stdlib_queue.Empty:
                        break
                    if isinstance(ev, AdvisoryEvent):
                        advisories.append(ev)
                assert all("parent-file-only-warn" not in adv.message for adv in advisories)
            assert "parent-file-only-warn" in log_path.read_text(encoding="utf-8")
        finally:
            root_logger.removeHandler(stderr_handler)

        # Dead logger process: close() must not block calling queue.put(None).
        class _DeadProc:
            def is_alive(self) -> bool:
                return False

            def join(self, timeout: float | None = None) -> None:
                del timeout

        class _BoomQueue:
            def put(self, _item: Any, timeout: float | None = None) -> None:
                del timeout
                raise AssertionError("close() must not put sentinel when logger process is dead")

        rl = RunLogger(tmp_path / "dead.log")
        rl._proc = _DeadProc()  # type: ignore[assignment]
        rl._queue = _BoomQueue()  # type: ignore[assignment]
        rl.close()


# ---------------------------------------------------------------------------
# 4. orchestration/supervisor.py
# ---------------------------------------------------------------------------


class TestWorkerSupervisor:
    """Tests for WorkerSupervisor normal completion, sentinel top-up, SIGKILL, and reverse-abort."""

    def test_normal_completion_drains_event_queue(self) -> None:
        ctx = mp.get_context("spawn")
        with ctx.Manager() as manager:
            chunk_q: QueueLike[Any] = manager.Queue()
            event_q: QueueLike[RunEvent] = manager.Queue()
            events: list[ProgressEvent] = []

            producer = ctx.Process(target=_sup_producer_normal, args=(chunk_q, event_q))
            consumer = ctx.Process(target=_sup_consumer_drain, args=(chunk_q, event_q))
            producer.start()
            consumer.start()

            report = WorkerSupervisor(poll_interval=0.05).supervise(
                producer,
                [consumer],
                chunk_q,
                event_queue=event_q,
                progress=events.append,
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
            ready = manager.Event()

            consumer = ctx.Process(target=_sup_consumer_wedged_ignore_sigterm, args=(ready,))
            consumer.start()
            assert ready.wait(timeout=30.0), "Consumer did not install SIG_IGN in time"

            producer = ctx.Process(target=_sup_producer_sigkill)
            producer.start()

            started = time.monotonic()
            report = WorkerSupervisor(
                abnormal_exit_timeout=0.25,
                poll_interval=0.05,
                terminate_timeout=1.0,
            ).supervise(producer, [consumer], chunk_q)
            elapsed = time.monotonic() - started

        assert report.producer_exitcode == -signal.SIGKILL
        assert report.consumer_exitcodes == (-signal.SIGKILL,)
        assert report.timed_out is True
        assert report.aborted_producer is False
        assert not consumer.is_alive()
        assert elapsed < 25.0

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

    def test_supervision_report_failure_handling_and_exact_domain_reraise(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        job_dir = tmp_path / "job_sup"
        job_dir.mkdir()

        # 1. Clean report passes.
        _check_supervision_report(
            SupervisionReport(
                producer_exitcode=0,
                consumer_exitcodes=(0,),
                timed_out=False,
                aborted_producer=False,
            ),
            job_dir,
        )

        # 2. SIGKILL (-9) and non-zero exit codes raise OptimizationError (no silent partial output).
        with pytest.raises(OptimizationError, match="SIGKILL"):
            _check_supervision_report(
                SupervisionReport(
                    producer_exitcode=0,
                    consumer_exitcodes=(-int(signal.SIGKILL),),
                    timed_out=False,
                    aborted_producer=True,
                ),
                job_dir,
            )

        with pytest.raises(OptimizationError, match="exited abnormally"):
            _check_supervision_report(
                SupervisionReport(
                    producer_exitcode=2,
                    consumer_exitcodes=(0,),
                    timed_out=False,
                    aborted_producer=False,
                ),
                job_dir,
            )

        # 3. timed_out=True raises OptimizationError.
        with pytest.raises(OptimizationError, match="timed out"):
            _check_supervision_report(
                SupervisionReport(
                    producer_exitcode=-int(signal.SIGKILL),
                    consumer_exitcodes=(-int(signal.SIGKILL),),
                    timed_out=True,
                    aborted_producer=False,
                ),
                job_dir,
            )

        # 4. Serialized GPUError and PotentialLoadError in worker_errors re-raise exact domain type!
        gpu_payload = serialize_worker_error(GPUError("CUDA device lost", reason="device_lost"))
        with pytest.raises(GPUError, match="CUDA device lost") as gpu_exc:
            _check_supervision_report(
                SupervisionReport(
                    producer_exitcode=0,
                    consumer_exitcodes=(1,),
                    timed_out=False,
                    aborted_producer=True,
                    worker_errors=(gpu_payload,),
                ),
                job_dir,
            )
        assert gpu_exc.value.reason == "device_lost"

        pot_payload = serialize_worker_error(
            PotentialLoadError("missing weights", potential_name="aimnet2", cache_dir="/cache")
        )
        with pytest.raises(PotentialLoadError, match="missing weights") as pot_exc:
            _check_supervision_report(
                SupervisionReport(
                    producer_exitcode=0,
                    consumer_exitcodes=(1,),
                    timed_out=False,
                    aborted_producer=True,
                    worker_errors=(pot_payload,),
                ),
                job_dir,
            )
        assert pot_exc.value.potential_name == "aimnet2"
        assert pot_exc.value.cache_dir == "/cache"

        # 5. End-to-end ConformerPipeline.run_file aborts before finalization on SIGKILL report.
        smi = tmp_path / "fail_mp.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        out_sdf = tmp_path / "never_written.sdf"
        cfg = Auto3DConfig(
            potential="aimnet2",
            selection=SelectionConfig(top_k=1),
            compute=ComputeConfig(device="cpu", memory_gb=2, execution="multiprocess"),
            job_name="mp_sigkill_guard",
        )
        monkeypatch.setattr(
            runner_mod,
            "validate_environment",
            lambda _cfg, **_kw: ResolvedPotential(
                spec=_make_fake_spec("aimnet2"), canonical="aimnet2", is_custom_path=False
            ),
        )
        monkeypatch.setattr(runner_mod, "validate_file_for_potential", lambda *_a, **_kw: None)
        monkeypatch.setattr(
            MultiprocessExecutor,
            "run",
            lambda self, *_a, **_kw: SupervisionReport(
                producer_exitcode=0,
                consumer_exitcodes=(-int(signal.SIGKILL),),
                timed_out=False,
                aborted_producer=True,
            ),
        )
        with pytest.raises(OptimizationError, match="SIGKILL"):
            ConformerPipeline(cfg).run_file(smi, output_path=out_sdf)
        assert not out_sdf.exists()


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

        # Chunk 1 has encoded ID 1 ("mol_b@taut1" after decoding) WITH an embedded $$$$ property
        m1 = _make_3d_mol("CCC", "1@taut1")
        m1.SetProp(PropertyKey.ID, "1@taut1_0_0")
        m1.SetProp("Note", "line1\n$$$$\nline2")
        write_sdf_atomic(chunk1.ranked_sdf, [m1])

        # Chunk 2 has encoded ID 0 ("mol_a") so order is deliberately reversed across chunks
        m0 = _make_3d_mol("CCO", "0")
        m0.SetProp(PropertyKey.ID, "0_0_0")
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
        assert [m.GetProp(PropertyKey.ID) for m in mols] == ["mol_a_0_0", "mol_b@taut1_0_0"]
        assert "$$$$\nline2" in mols[1].GetProp("Note")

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
# 6. Public API (L5) fast unit tests with deterministic synthetic Potential
# ---------------------------------------------------------------------------


class TestPublicAPIFast:
    """Fast unit and regression tests for Auto3D 4.0 L5 public APIs."""

    def test_bare_str_single_smiles_vs_path_file_and_path_hint(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        cfg = Auto3DConfig(
            selection=SelectionConfig(top_k=1),
            isomers=IsomerConfig(max_conformers=2, parallel=False),
            optimization=OptimizationConfig(max_steps=10),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        # Bare str is parsed as a single SMILES string
        res_single = generate_conformers("CCO", config=cfg, potential=fake)
        assert res_single.output_path is None
        assert res_single.job_dir is None
        assert res_single.n_molecules == 1
        assert res_single.n_conformers == 1
        assert res_single.molecules is not None and len(res_single.molecules) == 1

        # Bare str resembling a file path yields an actionable Path(...) hint
        with pytest.raises(InputValidationError, match=r"looks like a file path.*Path\("):
            generate_conformers("nonexistent.smi", config=cfg, potential=fake)

        # Path is read as a file on disk
        smi_file = tmp_path / "inputs.smi"
        smi_file.write_text("CCO eth\nCCC prop\n", encoding="utf-8")
        smi_out = tmp_path / "smi_out.sdf"
        res_file = generate_conformers(
            smi_file,
            config=cfg,
            output=smi_out,
            execution="inprocess",
            potential=fake,
        )
        assert res_file.output_path == smi_out
        assert smi_out.is_file()
        assert res_file.n_molecules == 2
        assert [m.GetProp("_Name") for m in res_file.to_mols()] == ["eth", "prop"]

        # SDF file input via Path
        sdf_file = tmp_path / "inputs.sdf"
        write_sdf_atomic(sdf_file, [_make_3d_mol("CCO", "sdf_eth")])
        sdf_out = tmp_path / "sdf_out.sdf"
        res_sdf = generate_conformers(
            sdf_file,
            config=cfg.with_overrides(isomers={"enumerate_stereo": False}),
            output=sdf_out,
            execution="inprocess",
            potential=fake,
        )
        assert res_sdf.output_path == sdf_out
        assert sdf_out.is_file()
        assert [m.GetProp("_Name") for m in res_sdf.to_mols()] == ["sdf_eth"]

    def test_generate_conformers_in_memory_sequences_mappings_and_mols(
        self, tmp_path: Path
    ) -> None:
        fake = _GentleFakePotential()
        cfg = Auto3DConfig(
            selection=SelectionConfig(top_k=1),
            isomers=IsomerConfig(max_conformers=2, parallel=False),
            optimization=OptimizationConfig(max_steps=10),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        res_smi = generate_conformers(["CCO", "CCC"], config=cfg, potential=fake)
        assert res_smi.n_molecules == 2
        assert res_smi.n_conformers == 2
        assert res_smi.failures == ()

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

        m_in = _make_3d_mol("CCO", "mol_from_rdkit")
        res_mols = generate_conformers([m_in], config=cfg, potential=fake)
        assert res_mols.n_molecules == 1
        assert res_mols.molecules is not None
        assert res_mols.molecules[0].GetProp("_Name") == "mol_from_rdkit"

    def test_input3d_rejects_bare_str_cleanly(self) -> None:
        fake = _GentleFakePotential()
        for fn, kwargs in (
            (compute_energy, {"potential": fake, "device": "cpu"}),
            (optimize_geometry, {"potential": fake, "device": "cpu"}),
            (compute_thermo, {"potential": fake, "device": "cpu"}),
            (rank_conformers, {}),
            (select_tautomers, {}),
        ):
            with pytest.raises(InputValidationError, match=r"Path\("):
                fn("molecules.sdf", **kwargs)  # type: ignore[arg-type]

    def test_empty_input_short_circuits_with_zero_preflight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _forbid_preflight(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Empty input must short-circuit before preflight!")

        monkeypatch.setattr(preflight_mod, "validate_environment", _forbid_preflight)
        monkeypatch.setattr(preflight_mod, "validate_backends", _forbid_preflight)

        res_conf = generate_conformers([], potential="nonexistent_should_not_preflight")
        assert res_conf.n_molecules == 0
        assert res_conf.n_conformers == 0
        assert res_conf.molecules == ()
        assert res_conf.failures == ()

        res_e = compute_energy([], potential="nonexistent_should_not_preflight")
        assert res_e.molecules == ()
        assert res_e.energies_hartree == ()

        res_opt = optimize_geometry([], potential="nonexistent_should_not_preflight")
        assert res_opt.molecules == ()
        assert res_opt.n_converged == 0
        assert res_opt.n_failed == 0

        res_th = compute_thermo([], potential="nonexistent_should_not_preflight")
        assert res_th.molecules == ()
        assert res_th.records == ()
        assert res_th.n_succeeded == 0

    def test_in_memory_generate_conformers_honors_isomers_parallel(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression test: in-memory pipeline must pass config.isomers.parallel unchanged."""
        observed_parallel: list[bool | str] = []
        real_backend = RDKitIsomerBackend()

        class _SpyIsomerBackend:
            name = "rdkit"

            def preflight(self, config: IsomerConfig) -> None:
                real_backend.preflight(config)

            def generate(
                self,
                records: Sequence[MolRecord],
                config: IsomerConfig,
                *,
                rmsd_tol: float = 0.3,
                on_event: Any = None,
            ) -> Iterator[MolRecord]:
                observed_parallel.append(config.parallel)
                safe_cfg = config.with_overrides(parallel=False)
                yield from real_backend.generate(
                    records, safe_cfg, rmsd_tol=rmsd_tol, on_event=on_event
                )

            def run_file(self, *args: Any, **kwargs: Any) -> Path:
                return real_backend.run_file(*args, **kwargs)

        monkeypatch.setattr(stages_mod, "create_isomer_backend", lambda _name: _SpyIsomerBackend())
        fake = _GentleFakePotential()

        for setting in (True, "auto", False):
            cfg = Auto3DConfig(
                selection=SelectionConfig(top_k=1),
                isomers=IsomerConfig(max_conformers=2, parallel=setting),
                optimization=OptimizationConfig(max_steps=10),
                compute=ComputeConfig(device="cpu", memory_gb=2),
            )
            res = generate_conformers("CCO", config=cfg, potential=fake)
            assert res.n_molecules == 1

        assert observed_parallel == [True, "auto", False]

    def test_optimize_geometry_patience_none_disables_oscillation_dropping(self) -> None:
        """Regression test for _UNSET sentinel: patience=None disables dropping, omitted keeps config."""
        mol = _make_3d_mol("CCO", "eth")
        const_pot = _ConstantForcePotential(force_mag=0.5)
        cfg = OptimizationConfig(max_steps=10, force_tol=0.01, patience=3)

        # Omitting patience preserves config.patience=3 -> drops as oscillating before max_steps
        res_default = optimize_geometry([mol], potential=const_pot, device="cpu", config=cfg)
        assert res_default.n_converged == 0
        assert res_default.n_failed == 1
        assert is_oscillating(res_default.molecules[0]) is True
        assert any(f.reason == "oscillating" for f in res_default.failures)

        # Explicit patience=None overrides config.patience=3 -> runs full max_steps without oscillating
        res_disabled = optimize_geometry(
            [mol],
            potential=const_pot,
            device="cpu",
            config=cfg,
            patience=None,
        )
        assert res_disabled.n_converged == 0
        assert res_disabled.n_failed == 1
        assert is_oscillating(res_disabled.molecules[0]) is False
        assert any(f.reason == "not_converged" for f in res_disabled.failures)

    def test_compute_energy_and_optimize_geometry_in_memory_and_file(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        m1 = _make_3d_mol("O", "water")
        m2 = _make_3d_mol("C", "methane")

        res = compute_energy([m1, m2], potential=fake, device="cpu")
        assert res.output_path is None
        assert len(res.molecules) == 2
        assert len(res.energies_hartree) == 2
        assert all(m.HasProp(PropertyKey.E_HARTREE) for m in res.molecules)
        assert not m1.HasProp(PropertyKey.E_HARTREE)

        sdf_in = tmp_path / "spe.sdf"
        write_sdf_atomic(sdf_in, [m1, m2])
        res_file = compute_energy(sdf_in, potential=fake, device="cpu")
        assert res_file.output_path is not None and res_file.output_path.is_file()
        assert res_file.output_path.name.endswith("_E.sdf")

        m_eth = _make_3d_mol("CCO", "eth")
        opt = optimize_geometry([m_eth], potential=fake, device="cpu", max_steps=15)
        assert opt.output_path is None
        assert opt.n_converged == 1
        assert opt.n_failed == 0
        assert is_converged(opt.molecules[0]) is True
        assert not m_eth.HasProp(PropertyKey.CONVERGED)

        opt_in = tmp_path / "geom.sdf"
        write_sdf_atomic(opt_in, [m_eth])
        opt_file = optimize_geometry(opt_in, potential=fake, device="cpu", max_steps=15)
        assert opt_file.output_path is not None and opt_file.output_path.is_file()
        assert opt_file.output_path.name.endswith("_opt.sdf")
        assert opt_file.n_converged == 1

    def test_compute_thermo_preserves_records_and_no_double_counting_skipped(
        self, tmp_path: Path
    ) -> None:
        water = _make_3d_mol("O", "water")
        spring = _PairwiseSpringPotential(water)

        res_truhlar = compute_thermo(
            [water],
            potential=spring,
            device="cpu",
            config=ThermoConfig(model="truhlar", force_tol=1e-3, max_steps=50),
        )
        assert res_truhlar.n_succeeded == 1
        assert res_truhlar.n_failed == 0
        assert len(res_truhlar.records) == 1
        rec0 = res_truhlar.records[0]
        assert isinstance(rec0, MolThermoResult)
        assert rec0.failed_reason is None
        assert rec0.terms is not None
        assert rec0.spectrum is not None
        assert rec0.projection is not None
        mol_t = res_truhlar.molecules[0]
        assert mol_t.HasProp(PropertyKey.G_HARTREE)
        assert mol_t.HasProp(PropertyKey.ZPE_HARTREE)
        assert mol_t.HasProp(PropertyKey.H_HARTREE)
        assert mol_t.HasProp(PropertyKey.S_HARTREE_PER_K)
        assert "Truhlar" in (get_thermo_convention(mol_t) or "")

        res_grimme = compute_thermo(
            [water],
            potential=spring,
            device="cpu",
            model="grimme",
            force_tol=1e-3,
            max_steps=50,
        )
        assert res_grimme.n_succeeded == 1
        assert len(res_grimme.records) == 1
        assert "Grimme" in (get_thermo_convention(res_grimme.molecules[0]) or "")

        # Defective skipped input (no_conformer) goes ONLY into failures (stage='preflight')
        # and is NOT double-counted into molecules, records, or n_failed.
        bad_no_conf = Chem.AddHs(Chem.MolFromSmiles("O"))
        bad_no_conf.SetProp("_Name", "no_coords")
        out_sdf = tmp_path / "thermo_out.sdf"
        res_mixed = compute_thermo(
            [bad_no_conf, water],
            potential=spring,
            device="cpu",
            force_tol=1e-3,
            max_steps=50,
            output=out_sdf,
        )
        assert out_sdf.is_file()
        assert res_mixed.n_succeeded == 1
        assert res_mixed.n_failed == 0
        assert len(res_mixed.molecules) == 1
        assert len(res_mixed.records) == 1
        assert res_mixed.molecules[0].GetProp("_Name") == "water"
        assert res_mixed.molecules[0].HasProp(PropertyKey.G_HARTREE)
        assert len(res_mixed.failures) == 1
        assert res_mixed.failures[0].id == "no_coords"
        assert res_mixed.failures[0].stage == "preflight"
        assert res_mixed.failures[0].reason == "no_conformer"

        # Callable temperature_k sets uniform float or None on ThermoResult.temperature_k.
        w1 = _make_3d_mol("O", "w1")
        w2 = _make_3d_mol("O", "w2")
        res_unif = compute_thermo(
            [w1, w2],
            potential=spring,
            device="cpu",
            temperature_k=lambda _m: 310.0,
            force_tol=1e-3,
            max_steps=50,
        )
        assert res_unif.temperature_k == pytest.approx(310.0)

        res_mixed_t = compute_thermo(
            [w1, w2],
            potential=spring,
            device="cpu",
            temperature_k=lambda m: 300.0 if m.GetProp("_Name") == "w1" else 350.0,
            force_tol=1e-3,
            max_steps=50,
        )
        assert res_mixed_t.temperature_k is None

        # Combining a ThermoModel instance with low_freq_cutoff_cm raises ConfigurationError.
        with pytest.raises(ConfigurationError, match="low_freq_cutoff_cm"):
            compute_thermo(
                [water],
                potential=spring,
                device="cpu",
                model=TruhlarQRRHOModel(),
                low_freq_cutoff_cm=50.0,
            )

    def test_rank_conformers_electronic_and_gibbs(self, tmp_path: Path) -> None:
        # Two conformers of butane with opposite E vs G ordering
        c1 = _make_3d_mol("CCCC", "butane_0_0", seed=11)
        c2 = _make_3d_mol("CCCC", "butane_0_1", seed=99)
        set_energy(c1, -158.500, basis=EnergyBasis.ELECTRONIC)
        set_energy(c2, -158.490, basis=EnergyBasis.ELECTRONIC)
        set_gibbs(c1, -158.400)
        set_gibbs(c2, -158.410)  # c2 is lower in Gibbs free energy

        res_e = rank_conformers([c1, c2], top_k=1, basis=EnergyBasis.ELECTRONIC, rmsd_tol=0.01)
        assert res_e.n_molecules == 1
        assert res_e.n_conformers == 1
        assert res_e.molecules is not None
        assert float(res_e.molecules[0].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-158.500)

        out_g = tmp_path / "ranked_gibbs.sdf"
        res_g = rank_conformers(
            [c1, c2],
            top_k=1,
            basis=EnergyBasis.GIBBS,
            rmsd_tol=0.01,
            output=out_g,
        )
        assert out_g.is_file()
        assert res_g.n_conformers == 1
        assert res_g.molecules is not None
        assert float(res_g.molecules[0].GetProp(PropertyKey.G_HARTREE)) == pytest.approx(-158.410)
        assert float(res_g.molecules[0].GetProp(PropertyKey.G_REL_KCAL_MOL)) == pytest.approx(0.0)

        # Distinct user IDs ending in _<int>_<int> are preserved for both Mol lists & ConformerResult.
        m_12 = _make_3d_mol("O", "cmpd_1_2")
        m_34 = _make_3d_mol("C", "cmpd_3_4")
        set_energy(m_12, -76.1, basis=EnergyBasis.ELECTRONIC)
        set_energy(m_34, -40.2, basis=EnergyBasis.ELECTRONIC)

        ranked_list = rank_conformers([Chem.Mol(m_12), Chem.Mol(m_34)], top_k=1)
        assert [m.GetProp("_Name") for m in ranked_list.to_mols()] == ["cmpd_1_2", "cmpd_3_4"]

        conf_res = ConformerResult(
            output_path=None,
            molecules=(Chem.Mol(m_12), Chem.Mol(m_34)),
            n_molecules=2,
            n_conformers=2,
        )
        ranked_res = rank_conformers(conf_res, top_k=1)
        assert [m.GetProp("_Name") for m in ranked_res.to_mols()] == ["cmpd_1_2", "cmpd_3_4"]

    def test_select_tautomers_electronic_gibbs_and_enumerate_tautomers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # enumerate_tautomers (pure 2D RDKit)
        taut_recs = enumerate_tautomers({"pyridone": "O=c1cccc[nH]1"})
        assert len(taut_recs) >= 2
        assert all(rec.name.startswith("pyridone@taut") for rec in taut_recs)

        # select_tautomers under Electronic and Gibbs bases
        t1 = _make_3d_mol("O=c1cccc[nH]1", "pyridone@taut1")
        set_energy_from_ev(t1, -100.0)
        set_gibbs(t1, -3.60)

        t2 = _make_3d_mol("Oc1ccccn1", "pyridone@taut2")
        set_energy_from_ev(t2, -99.95)
        set_gibbs(t2, -3.65)  # lower Gibbs than t1

        res_k1_e = select_tautomers([t1, t2], top_k=1, basis=EnergyBasis.ELECTRONIC)
        assert res_k1_e.n_molecules == 1
        assert res_k1_e.n_tautomers == 1
        assert res_k1_e.molecules[0].GetProp("_Name") == "pyridone"
        assert get_tautomer_rel(res_k1_e.molecules[0]) == pytest.approx(0.0)
        assert float(res_k1_e.molecules[0].GetProp(PropertyKey.G_HARTREE)) == pytest.approx(-3.60)

        res_k1_g = select_tautomers([t1, t2], top_k=1, basis=EnergyBasis.GIBBS)
        assert res_k1_g.n_tautomers == 1
        assert float(res_k1_g.molecules[0].GetProp(PropertyKey.G_HARTREE)) == pytest.approx(-3.65)
        assert get_tautomer_rel(res_k1_g.molecules[0]) == pytest.approx(0.0)

        out_sdf = tmp_path / "selected_tauts.sdf"
        res_win = select_tautomers([t1, t2], window_kcal_mol=2.0, output=out_sdf)
        assert out_sdf.is_file()
        assert res_win.n_tautomers == 2

        # generate_tautomers rejects invalid selector upfront before invoking generate_conformers
        called = False

        def _forbid(*_a: Any, **_kw: Any) -> ConformerResult:
            nonlocal called
            called = True
            raise AssertionError("generate_conformers must not run on invalid selector")

        monkeypatch.setattr(conformers_api, "generate_conformers", _forbid)
        with pytest.raises(ConfigurationError, match="Only one of top_k or window_kcal_mol"):
            generate_tautomers(["O=c1cccc[nH]1"], top_k=1, window_kcal_mol=2.0)
        with pytest.raises(ConfigurationError):
            generate_tautomers(["O=c1cccc[nH]1"], top_k=0)
        assert called is False

        fake_conf = ConformerResult(
            output_path=None,
            molecules=(t1, t2),
            n_molecules=1,
            n_conformers=2,
            failures=(),
            elapsed_seconds=0.05,
            potential="fake",
        )
        monkeypatch.setattr(conformers_api, "generate_conformers", lambda *_a, **_kw: fake_conf)
        res_gen = generate_tautomers(["O=c1cccc[nH]1"], top_k=2)
        assert res_gen.n_molecules == 1
        assert res_gen.n_tautomers == 2

    def test_validate_input_file_in_memory_and_potential_capabilities(self, tmp_path: Path) -> None:
        good_smi = tmp_path / "good.smi"
        good_smi.write_text("CCO eth\nCCC prop\n", encoding="utf-8")
        r_good = validate_input(good_smi)
        assert r_good.valid is True
        assert r_good.n_records == 2

        bad_smi = tmp_path / "bad.smi"
        bad_smi.write_text("NOT_A_SMILES mol1\nCCO mol1\nCCC\n", encoding="utf-8")
        r_bad = validate_input(bad_smi)
        assert r_bad.valid is False
        assert len(r_bad.issues) >= 3

        good_sdf = tmp_path / "good.sdf"
        write_sdf_atomic(good_sdf, [_make_3d_mol("CCO", "eth")])
        assert validate_input(good_sdf, require_3d=True).valid is True

        # In-memory SMILES + potential capability checks (ani2xt: neutral CHNOFSCl only)
        assert validate_input("CCO", potential="ani2xt").valid is True
        r_charged = validate_input("[NH4+]", potential="ani2xt")
        assert r_charged.valid is False
        assert any("charge" in issue.reason.lower() for issue in r_charged.issues)

        r_silicon = validate_input("[SiH4]", potential="ani2xt")
        assert r_silicon.valid is False
        assert any("Si" in issue.reason for issue in r_silicon.issues)

        # aimnet2 supports charged molecules and silicon
        assert validate_input("[NH4+]", potential="aimnet2").valid is True
        assert validate_input("[SiH4]", potential="aimnet2").valid is True

        bad_ext = tmp_path / "data.xyz"
        bad_ext.write_text("1\n\nH 0 0 0\n", encoding="utf-8")
        with pytest.raises(FileFormatError):
            validate_input(bad_ext)
        with pytest.raises(InputValidationError):
            validate_input(tmp_path / "missing.smi")

    def test_conformer_filter_and_stepper_factory_injection(self, tmp_path: Path) -> None:
        fake = _GentleFakePotential()
        filter_calls = 0
        stepper_calls = 0

        class _SpyFilter:
            def __init__(self) -> None:
                self._inner = RMSDConformerFilter()

            def filter(
                self,
                mols: Sequence[Chem.Mol | None],
                *,
                basis: EnergyBasis = EnergyBasis.ELECTRONIC,
            ) -> FilterResult:
                nonlocal filter_calls
                filter_calls += 1
                return self._inner.filter(mols, basis=basis)

        def _spy_stepper_factory(coords: torch.Tensor) -> FIRE:
            nonlocal stepper_calls
            stepper_calls += 1
            return FIRE(coords)

        cfg = Auto3DConfig(
            selection=SelectionConfig(top_k=2),
            isomers=IsomerConfig(max_conformers=4, parallel=False),
            optimization=OptimizationConfig(max_steps=10),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        # Both hooks run during in-memory generate_conformers
        res = generate_conformers(
            "CCCC",
            config=cfg,
            potential=fake,
            conformer_filter=_SpyFilter(),
            stepper_factory=_spy_stepper_factory,
        )
        assert res.n_molecules == 1
        assert filter_calls >= 1
        assert stepper_calls >= 1

        # Non-picklable closure rejected cleanly when execution="multiprocess" is forced
        smi = tmp_path / "one.smi"
        smi.write_text("CCO eth\n", encoding="utf-8")
        with pytest.raises(ConfigurationError, match="cannot cross the spawn boundary"):
            generate_conformers(
                smi,
                config=cfg,
                execution="multiprocess",
                stepper_factory=_spy_stepper_factory,
            )

    def test_list_potentials_and_get_potential_info(self) -> None:
        specs = list_potentials()
        names = {spec.name for spec in specs}
        assert {"aimnet2", "aimnet2-nse", "ani2x", "ani2xt"} <= names

        nse = get_potential_info("aimnet2-nse")
        assert nse.capabilities.supports_spin is True
        assert nse.capabilities.supports_charge is True
        assert nse.capabilities.has_analytic_hessian is True

        ani2xt = get_potential_info("ani2xt")
        assert ani2xt.capabilities.supports_charge is False
        assert ani2xt.capabilities.supports_spin is False

        with pytest.raises(ConfigurationError, match="Unknown potential"):
            get_potential_info("nonexistent_potential_xyz")

    def test_api_io_smiles_title_record_fallback_potentials_api_and_facade_exports(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 1. api/_io.py: "CCO eth" preserves explicit title "eth".
        _, single_cls = classify_conformer_input(
            "CCO eth", keep=("no_conformer", "implicit_hydrogens")
        )
        assert [r.name for r in single_cls.kept] == ["eth"]

        _, seq_cls = classify_conformer_input(
            ["CCO eth", "O wat"], keep=("no_conformer", "implicit_hydrogens")
        )
        assert [r.name for r in seq_cls.kept] == ["eth", "wat"]

        # Explicit _Name="record 1" never collides with unnamed Mol fallback naming.
        m_unnamed = _make_3d_mol("O", "")
        m_explicit = _make_3d_mol("C", "record 1")
        m_unnamed_1 = _make_3d_mol("CC", "")
        _, mol_cls = classify_conformer_input(
            [m_unnamed, m_unnamed_1, m_explicit],
            keep=(),
            check_duplicate_ids=True,
        )
        names = [r.name for r in mol_cls.kept]
        assert "record 1" in names
        assert len(set(names)) == 3
        assert mol_cls.kept[2].name == "record 1"

        # 2. api/potentials.py: fetch_potential, test_potential (happy + NumericalError), clear_potential_cache.
        fake_spec = _make_fake_spec("mock-nnp")
        resolved = ResolvedPotential(spec=fake_spec, canonical="mock-nnp", is_custom_path=False)
        preflight_calls: list[tuple[str, bool]] = []

        def _fake_preflight(name: str, *, offline: bool = False) -> ResolvedPotential:
            preflight_calls.append((name, offline))
            return resolved

        monkeypatch.setattr(potentials_api, "preflight_potential", _fake_preflight)
        monkeypatch.setattr(
            potentials_api,
            "potential_cache_status",
            lambda canonical: CacheStatus(cached=True, detail=f"cached:{canonical}"),
        )
        status = fetch_potential("mock-nnp")
        assert status.cached is True
        assert status.detail == "cached:mock-nnp"
        assert preflight_calls[-1] == ("mock-nnp", False)

        monkeypatch.setattr(
            potentials_api,
            "create_potential",
            lambda *_a, **_kw: _GentleFakePotential(),
        )
        smoke = potentials_api.test_potential("mock-nnp", device="cpu")
        assert smoke["potential"] == "mock-nnp"
        assert smoke["canonical_name"] == "mock-nnp"
        assert smoke["device"] == "cpu"
        assert smoke["dtype"] == "float32"
        assert smoke["energy_ev"] < 0.0
        assert smoke["max_force_ev_a"] >= 0.0

        class _NanPotential(_GentleFakePotential):
            def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
                return (
                    torch.full((batch.batch_size,), float("nan"), dtype=torch.float64),
                    torch.zeros_like(batch.coords),
                )

        monkeypatch.setattr(
            potentials_api,
            "create_potential",
            lambda *_a, **_kw: _NanPotential(),
        )
        with pytest.raises(NumericalError, match="non-finite"):
            potentials_api.test_potential("mock-nnp", device="cpu")

        cleared: list[bool] = []
        monkeypatch.setattr(potentials_api, "_clear_potential_cache", lambda: cleared.append(True))
        clear_potential_cache()
        assert cleared == [True]

        # 3. Facade exports: Auto3D.{StageId,StageStatus,WorkerStatusEvent} and
        # Auto3D.plugins.unregister_potential_family.
        assert {"StageId", "StageStatus", "WorkerStatusEvent"} <= set(Auto3D.__all__)
        assert Auto3D.StageId is StageId
        assert Auto3D.StageStatus is StageStatus
        assert Auto3D.WorkerStatusEvent is WorkerStatusEvent

        assert "unregister_potential_family" in plugins_facade.__all__
        isolated = PotentialRegistry(load_builtins=False, load_plugins=False)

        class _TinyFamily:
            prefix = "tiny"

            def featured_specs(self) -> Sequence[PotentialSpec]:
                return (_make_fake_spec("tiny-1"),)

            def resolve(self, name: str) -> PotentialSpec | None:
                return _make_fake_spec(name.lower()) if name.lower().startswith("tiny-") else None

        monkeypatch.setattr(pot_registry_mod, "POTENTIALS", isolated)
        plugins_facade.register_potential_family(_TinyFamily())
        assert plugins_facade.unregister_potential_family("tiny") is True
        assert plugins_facade.unregister_potential_family("tiny") is False


# ---------------------------------------------------------------------------
# 7. Slow end-to-end real-NNP tests (@pytest.mark.slow)
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestRealNNPEndToEnd:
    """Real neural-network potential end-to-end tests across ani2xt and aimnet2."""

    @pytest.mark.parametrize("potential_name", ["ani2xt", "aimnet2"])
    def test_generate_conformers_single_smiles_and_multiprocess_smi(
        self, tmp_path: Path, potential_name: str
    ) -> None:
        if potential_name.startswith("ani"):
            pytest.importorskip("torchani")
        else:
            pytest.importorskip("aimnet")

        cfg = Auto3DConfig(
            potential=potential_name,
            selection=SelectionConfig(top_k=1),
            isomers=IsomerConfig(max_conformers=2, parallel=False),
            optimization=OptimizationConfig(max_steps=500),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )

        # Bare single SMILES string in-memory
        res_mem = generate_conformers("CCO", config=cfg, top_k=1)
        assert res_mem.n_molecules == 1
        assert res_mem.n_conformers == 1
        assert res_mem.molecules is not None
        assert res_mem.molecules[0].HasProp(PropertyKey.E_HARTREE)
        assert float(res_mem.molecules[0].GetProp(PropertyKey.E_HARTREE)) < 0.0

        # Multiprocess .smi file via Path
        smi_path = tmp_path / f"mp_{potential_name}.smi"
        smi_path.write_text("CCO eth\n", encoding="utf-8")
        out_path = tmp_path / f"mp_{potential_name}_out.sdf"
        res_mp = generate_conformers(
            smi_path,
            config=cfg,
            output=out_path,
            execution="multiprocess",
        )
        assert res_mp.output_path == out_path
        assert out_path.is_file()
        assert res_mp.n_molecules == 1
        assert res_mp.failures == ()

    def test_compute_energy_and_optimize_geometry_real_nnp(self) -> None:
        pytest.importorskip("torchani")
        mol = _make_3d_mol("CCO", "eth")

        spe = compute_energy([mol], potential="ani2xt", device="cpu")
        assert len(spe.energies_hartree) == 1
        assert spe.energies_hartree[0] < -100.0

        opt = optimize_geometry([mol], potential="ani2xt", device="cpu", max_steps=500)
        assert opt.n_converged == 1
        assert opt.n_failed == 0
        assert (
            float(opt.molecules[0].GetProp(PropertyKey.E_HARTREE)) <= spe.energies_hartree[0] + 1e-3
        )

    def test_compute_thermo_truhlar_grimme_and_gibbs_ranking_real_nnp(self) -> None:
        pytest.importorskip("aimnet")
        mol = _make_3d_mol("O", "water")

        res_truhlar = compute_thermo(
            [mol],
            potential="aimnet2",
            device="cpu",
            model="truhlar",
            max_steps=500,
        )
        assert res_truhlar.n_succeeded == 1
        assert res_truhlar.n_failed == 0
        assert len(res_truhlar.records) == 1
        assert isinstance(res_truhlar.records[0], MolThermoResult)
        assert res_truhlar.records[0].terms is not None
        assert res_truhlar.molecules[0].HasProp(PropertyKey.G_HARTREE)
        assert "Truhlar" in (get_thermo_convention(res_truhlar.molecules[0]) or "")

        res_grimme = compute_thermo(
            [mol],
            potential="aimnet2",
            device="cpu",
            model="grimme",
            max_steps=500,
        )
        assert res_grimme.n_succeeded == 1
        assert res_grimme.n_failed == 0
        assert len(res_grimme.records) == 1
        assert isinstance(res_grimme.records[0], MolThermoResult)
        assert res_grimme.molecules[0].HasProp(PropertyKey.G_HARTREE)
        assert "Grimme" in (get_thermo_convention(res_grimme.molecules[0]) or "")

        ranked_g = rank_conformers(res_truhlar, top_k=1, basis=EnergyBasis.GIBBS)
        assert ranked_g.n_molecules == 1
        assert ranked_g.n_conformers == 1

    def test_generate_and_select_tautomers_2_pyridone_real_nnp(self) -> None:
        pytest.importorskip("torchani")
        cfg = Auto3DConfig(
            potential="ani2xt",
            isomers=IsomerConfig(max_conformers=2, parallel=False),
            optimization=OptimizationConfig(max_steps=500),
            compute=ComputeConfig(device="cpu", memory_gb=2),
        )
        res = generate_tautomers(
            {"pyridone": "O=c1cccc[nH]1"},
            top_k=2,
            conformer_selection=SelectionConfig(top_k=1),
            config=cfg,
        )
        assert res.n_molecules == 1
        assert res.n_tautomers == 2
        assert res.failures == ()
        assert all(m.HasProp(PropertyKey.TAUTOMER_REL_KCAL_MOL) for m in res.molecules)

        top1 = select_tautomers(res.molecules, top_k=1, basis=EnergyBasis.ELECTRONIC)
        assert top1.n_molecules == 1
        assert top1.n_tautomers == 1
