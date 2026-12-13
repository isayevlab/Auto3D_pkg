"""Tests for Auto3D.orchestration.chunk_manager module."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import Auto3D.orchestration.chunk_manager
from Auto3D.foundation.config import Auto3DOptions
from Auto3D.orchestration.chunk_manager import ChunkManager


@pytest.fixture
def smi_input(tmp_path):
    """A two-line, already-ID-encoded ``.smi`` file, as ``prepare_chunks``
    expects its input (see ``TestPrepareChunks``)."""
    path = tmp_path / "test_encoded.smi"
    path.write_text("CCO ethanol\nCCCO propanol\n")
    return path


class TestChunkManagerInit:
    """Tests for ChunkManager initialization."""

    def test_init_stores_config(self, tmp_path):
        """ChunkManager should store all initialization parameters."""
        config = Auto3DOptions(path="test.smi", k=1)
        input_path = Path(tmp_path / "input.smi")

        manager = ChunkManager(
            config=config,
            input_path=input_path,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        assert manager.config is config
        assert manager.input_path == input_path
        assert manager.input_format == "smi"
        assert manager.job_dir == tmp_path
        assert manager.workflow_logger is None


class TestCalculateMemoryAndChunks:
    """Tests for ChunkManager.calculate_memory_and_chunks()."""

    @pytest.mark.parametrize(
        ("memory", "gpu_idx", "use_gpu", "expected_memory_gb", "expected_num_jobs"),
        [
            # CPU path (memory=None, use_gpu=False): memory_gb comes from
            # available system memory; gpu_idx is irrelevant.
            (None, 0, False, 16, 1),
            (None, [0, 1], False, 16, 1),
            # GPU path (memory=None, use_gpu=True): memory_gb comes from
            # _gpu_free_memory_gb; num_jobs is 1 for a single index, one per
            # GPU for a list.
            (None, 0, True, 8, 1),
            (None, [0, 1], True, 8, 2),
            # Explicit --memory: memory_gb is that value regardless of
            # use_gpu/gpu_idx; num_jobs still reflects a GPU list, even
            # combined with an explicit memory -- the (8, [0, 1], True)
            # cell is pinned once here.
            (8, 0, False, 8, 1),
            (8, [0, 1], False, 8, 1),
            (8, 0, True, 8, 1),
            (8, [0, 1], True, 8, 2),
        ],
    )
    def test_memory_and_num_jobs_grid(
        self,
        monkeypatch,
        tmp_path,
        memory,
        gpu_idx,
        use_gpu,
        expected_memory_gb,
        expected_num_jobs,
    ):
        """The memory x gpu_idx x use_gpu grid, replacing five
        separate one-arm tests. Only the mock each cell's branch actually
        reaches is set up: explicit --memory cells need none at all, the GPU
        branch mocks _gpu_free_memory_gb, and the CPU branch mocks psutil
        (with both cgroup constants pointed at an absent path, so the result
        does not depend on this host's real cgroup limit, if any)."""
        config = Auto3DOptions(
            path="test.smi", k=1, memory=memory, use_gpu=use_gpu, gpu_idx=gpu_idx
        )
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "input.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        if memory is None and use_gpu:
            monkeypatch.setattr(
                Auto3D.orchestration.chunk_manager, "_gpu_free_memory_gb", lambda idx: 8
            )
        elif memory is None and not use_gpu:
            monkeypatch.setattr(
                Auto3D.orchestration.chunk_manager, "CGROUP_MEMORY_MAX_PATH", tmp_path / "absent"
            )
            monkeypatch.setattr(
                Auto3D.orchestration.chunk_manager, "CGROUP_V1_LIMIT_PATH", tmp_path / "absent-v1"
            )
            monkeypatch.setattr(
                Auto3D.orchestration.chunk_manager.psutil,
                "virtual_memory",
                lambda: MagicMock(total=64 * 1024**3, available=16 * 1024**3),
            )

        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()

        assert memory_gb == expected_memory_gb
        assert num_jobs == expected_num_jobs

    def test_nvidia_smi_fallback_with_gpu_list_still_returns_gpu_count(self, monkeypatch, tmp_path):
        """The nvidia-smi-unavailable fallback (a conservative 1 GB budget)
        must not affect num_jobs: num_jobs is computed independent of which
        branch supplies memory_gb, so a listed GPU still gets its own
        job even when memory falls back to the default."""
        config = Auto3DOptions(path="test.smi", k=1, use_gpu=True, gpu_idx=[0, 1])
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "input.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "_gpu_free_memory_gb", lambda idx: None
        )

        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()

        assert memory_gb == 1
        assert num_jobs == 2

    def test_cpu_memory_uses_available_not_total(self, monkeypatch, tmp_path, smi_input):
        """The CPU path must size chunks from *available* memory, not
        *total* -- total ignores every other process already resident, which
        can make chunk sizing (and the batchsize_atoms scaling derived from
        it) wildly optimistic on a shared box."""
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "CGROUP_MEMORY_MAX_PATH", tmp_path / "absent"
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "CGROUP_V1_LIMIT_PATH", tmp_path / "absent-v1"
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager.psutil,
            "virtual_memory",
            lambda: MagicMock(total=64 * 1024**3, available=8 * 1024**3),
        )
        manager = ChunkManager(
            config=Auto3DOptions(path=str(smi_input), k=1, use_gpu=False),
            input_path=smi_input,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        memory_gb, _, _ = manager.calculate_memory_and_chunks()
        assert memory_gb == 8

    def test_cpu_memory_is_clamped_by_the_cgroup_limit(self, monkeypatch, tmp_path, smi_input):
        """A cgroup v2 memory.max limit below the host's available
        memory must win -- this process may be confined to far less than
        `psutil` reports for the whole machine (a shared box, a container)."""
        limit = tmp_path / "memory.max"
        limit.write_text("4294967296\n")  # 4 GiB
        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "CGROUP_MEMORY_MAX_PATH", limit)
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager.psutil,
            "virtual_memory",
            lambda: MagicMock(total=64 * 1024**3, available=16 * 1024**3),
        )
        manager = ChunkManager(
            config=Auto3DOptions(path=str(smi_input), k=1, use_gpu=False),
            input_path=smi_input,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        memory_gb, _, _ = manager.calculate_memory_and_chunks()
        assert memory_gb == 4

    def test_cpu_memory_never_drops_below_one_gb(self, monkeypatch, tmp_path, smi_input):
        """R55: the CPU branch's memory_gb must floor at 1 GB, matching the
        GPU branch's own floor (`_gpu_free_memory_gb`'s `max(1, ...)` and the
        nvidia-smi-fallback's explicit `memory_gb = 1`) -- under 1 GiB
        available (or an equally tight cgroup limit), `int(available /
        1024**3)` truncates to 0, which would collapse chunk sizing (and the
        batchsize_atoms scaling derived from it) to its unscaled floor."""
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "CGROUP_MEMORY_MAX_PATH", tmp_path / "absent"
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "CGROUP_V1_LIMIT_PATH", tmp_path / "absent-v1"
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager.psutil,
            "virtual_memory",
            lambda: MagicMock(total=16 * 1024**3, available=int(0.5 * 1024**3)),
        )
        manager = ChunkManager(
            config=Auto3DOptions(path=str(smi_input), k=1, use_gpu=False),
            input_path=smi_input,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        memory_gb, _, _ = manager.calculate_memory_and_chunks()
        assert memory_gb == 1

    def test_chunk_size_includes_capacity_multiplier(self, tmp_path):
        """Chunk size should be memory_gb * capacity."""
        config = Auto3DOptions(path="test.smi", k=1, memory=4, capacity=100)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "input.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()

        assert chunk_size == 4 * 100  # 400


class TestGpuFreeMemoryGb:
    """Tests for chunk_manager._gpu_free_memory_gb.

    This helper exists specifically so ChunkManager never has to call
    torch.cuda.get_device_properties/mem_get_info from the parent process --
    both initialize a CUDA context (the former directly via
    torch.cuda._lazy_init, the latter via the CUDA runtime's implicit primary
    context creation). Every test here mocks shutil.which/subprocess.run so
    the real nvidia-smi binary is never invoked and no real GPU state is
    touched, on this box or any other.
    """

    def test_parses_nvidia_smi_output(self, monkeypatch):
        """A well-formed nvidia-smi CSV line is parsed to whole GB (floored).

        ``CUDA_VISIBLE_DEVICES`` is deleted rather than left alone: with it set,
        the index is translated (see the remapping tests below), so a test that
        inherited the developer's or CI runner's value would assert a different
        thing depending on where it ran.
        """
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        recorded = {}

        def fake_run(cmd, **kwargs):
            recorded["cmd"] = cmd
            return MagicMock(stdout="8191\n", returncode=0)

        monkeypatch.setattr(subprocess, "run", fake_run)

        result = _gpu_free_memory_gb(2)

        assert result == 7  # floor(8191 MiB / 1024)
        assert "-i" in recorded["cmd"] and "2" in recorded["cmd"]

    def test_cuda_visible_devices_index_is_translated(self, monkeypatch):
        """``gpu_idx`` is a CUDA-visible index; ``nvidia-smi -i`` is physical.

        Without the translation this reports a *different card's* free memory
        and sizes every chunk from it. Under ``CUDA_VISIBLE_DEVICES=4,5``,
        ``gpu_idx=1`` is physical GPU 5, so ``-i 5`` must be queried -- not
        ``-i 1``, which is a card CUDA cannot even see from this process.

        Shared multi-GPU machines are both where this variable is set and the
        only place the memory scaling matters, so the wrong-card case is the
        common case, not the exotic one.
        """
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        recorded = {}

        def fake_run(cmd, **kwargs):
            recorded["cmd"] = cmd
            return MagicMock(stdout="16384\n", returncode=0)

        monkeypatch.setattr(subprocess, "run", fake_run)

        assert _gpu_free_memory_gb(1) == 16
        assert recorded["cmd"][recorded["cmd"].index("-i") + 1] == "5"

    def test_uuid_entries_are_passed_through(self, monkeypatch):
        """``CUDA_VISIBLE_DEVICES`` may hold UUIDs, which ``-i`` also accepts."""
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        recorded = {}
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda cmd, **kw: (
                recorded.__setitem__("cmd", cmd),
                MagicMock(stdout="4096\n", returncode=0),
            )[1],
        )

        assert _gpu_free_memory_gb(1) == 4
        assert recorded["cmd"][recorded["cmd"].index("-i") + 1] == "GPU-bbb"

    def test_index_outside_cuda_visible_devices_declines_to_guess(self, monkeypatch):
        """A device CUDA cannot see returns None instead of another card's memory.

        Reporting some other GPU's free memory would be worse than falling back
        to the conservative default, because it looks like a successful
        measurement.
        """
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        called = []
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

        assert _gpu_free_memory_gb(7) is None
        assert not called, "nvidia-smi must not be invoked for an invisible device"

    def test_returns_none_when_nvidia_smi_missing(self, monkeypatch):
        """No nvidia-smi on PATH -> None, and subprocess.run is never called."""
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setattr(shutil, "which", lambda name: None)

        def fail_run(*a, **k):
            raise AssertionError("subprocess.run must not be called when nvidia-smi is not on PATH")

        monkeypatch.setattr(subprocess, "run", fail_run)

        assert _gpu_free_memory_gb(0) is None

    def test_returns_none_on_unparsable_output(self, monkeypatch):
        """Garbage/empty stdout is swallowed, not raised."""
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: MagicMock(stdout="not-a-number\n"))

        assert _gpu_free_memory_gb(0) is None

    def test_returns_none_when_subprocess_raises(self, monkeypatch):
        """A nonzero exit / timeout is swallowed, not propagated."""
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")

        def raising_run(*a, **k):
            raise subprocess.CalledProcessError(1, "nvidia-smi")

        monkeypatch.setattr(subprocess, "run", raising_run)

        assert _gpu_free_memory_gb(0) is None


class TestCalculateMemoryNeverTouchesCuda:
    """The parent process must never initialize a CUDA context just to
    size a chunk. torch.cuda.get_device_properties and torch.cuda.mem_get_info
    are poisoned to fail loudly if called at all, rather than silently
    succeeding against whatever real GPU state this box happens to have.
    """

    def test_gpu_path_never_calls_torch_cuda_query_functions(self, tmp_path, monkeypatch):
        import torch

        def _poison(*a, **k):
            raise AssertionError(
                "calculate_memory_and_chunks must not touch torch.cuda for a memory query"
            )

        monkeypatch.setattr(torch.cuda, "get_device_properties", _poison)
        monkeypatch.setattr(torch.cuda, "mem_get_info", _poison)
        # Delete CUDA_VISIBLE_DEVICES so gpu_idx=0 is a valid visible device.
        # Without this the test reads whatever the ambient environment happens
        # to hold: it passes in CI (unset) and on a plain workstation, but
        # CUDA_VISIBLE_DEVICES="" means *no* visible devices, so device 0 is
        # outside the visible set, _gpu_free_memory_gb correctly declines to
        # measure, and memory_gb falls back to 1 instead of the mocked 8. The
        # subject here is "does the GPU path avoid torch.cuda", not device
        # visibility, so the variable is pinned rather than inherited.
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        # Exercise the real nvidia-smi code path (not the "missing binary"
        # short-circuit) without touching the real subprocess or torch.cuda.
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: MagicMock(stdout="8192\n"))

        config = Auto3DOptions(path="test.smi", k=1, use_gpu=True, gpu_idx=0)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "input.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()
        assert memory_gb == 8

    def test_gpu_path_falls_back_without_cuda_when_nvidia_smi_absent(self, tmp_path, monkeypatch):
        """No nvidia-smi -> a conservative default, still with no CUDA touch."""
        import torch

        def _poison(*a, **k):
            raise AssertionError("must not touch torch.cuda")

        monkeypatch.setattr(torch.cuda, "get_device_properties", _poison)
        monkeypatch.setattr(torch.cuda, "mem_get_info", _poison)
        monkeypatch.setattr(shutil, "which", lambda name: None)

        config = Auto3DOptions(path="test.smi", k=1, use_gpu=True, gpu_idx=0)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "input.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()
        assert memory_gb == 1  # conservative fallback, not a crash


@pytest.mark.parametrize(
    "per_gb,memory_gb,expected",
    [(1024, 1, 1024), (1024, 4, 4096), (1024, 32, 16384), (20000, 1, 20000)],
)
def test_scaled_batchsize_atoms(per_gb, memory_gb, expected):
    """The scaling rule is a module-level function, not a ChunkManager detail.

    ``main()`` reaches it through ``prepare_chunks``, which is also where it
    used to be written inline; ``smiles2mols`` has no chunking step at all and
    so has to call the rule itself. One function, so the two entry points
    cannot drift apart again -- they had drifted 16x apart.
    """
    from Auto3D.orchestration.chunk_manager import scaled_batchsize_atoms

    assert scaled_batchsize_atoms(per_gb, memory_gb) == expected


class TestScaledBatchsizeAtomsClamp:
    """The memory multiplier must not scale batchsize_atoms without
    bound (a bare `batchsize_atoms * memory_gb` reaches 81,920 atoms/call on
    an 80 GB GPU at the documented default)."""

    def test_large_memory_is_clamped(self, tmp_path, monkeypatch):
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO ethanol\n")

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            use_gpu=True,
            gpu_idx=0,
            batchsize_atoms=1024,
        )
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        with patch.object(
            Auto3D.orchestration.chunk_manager, "_gpu_free_memory_gb", return_value=80
        ):
            manager.prepare_chunks()

        # Unclamped this would be 1024 * 80 = 81920.
        assert manager.scaled_batchsize_atoms == 1024 * 16

    def test_clamp_never_reduces_an_explicit_large_setting(self, tmp_path):
        """The clamp bounds the SCALING, not an explicit user choice already
        above the ceiling with no scaling in play (memory=1)."""
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO ethanol\n")

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=1,
            batchsize_atoms=20_000,
        )
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        manager.prepare_chunks()

        assert manager.scaled_batchsize_atoms == 20_000


class TestCeilingCommentCitesMeasurement:
    """The ceiling's comment must justify 1024 * 16 by the measurement
    that bounded it, not merely by restating that it equals some other
    wrapper's own default elsewhere in the codebase -- a coincidence of two
    numbers, not evidence either one is safe."""

    def test_ceiling_comment_cites_the_2026_10_09_measurement(self):
        source_path = Path(Auto3D.orchestration.chunk_manager.__file__)
        text = source_path.read_text()
        marker = "_MAX_SCALED_BATCHSIZE_ATOMS = 1024 * 16"
        before = text[: text.index(marker)]

        # The contiguous run of '#' comment lines immediately above the
        # constant -- not the whole file, which contains the phrase
        # "own default" in unrelated contexts (e.g. constructor docstrings).
        comment_lines: list[str] = []
        for line in reversed(before.splitlines()):
            if line.strip().startswith("#"):
                comment_lines.append(line)
            else:
                break
        comment_block = "\n".join(reversed(comment_lines))

        assert "2026-10-09" in comment_block
        assert "own default" not in comment_block


class TestCreateChunkFiles:
    """Tests for ChunkManager._create_chunk_files()."""

    def test_empty_chunks_skipped(self, tmp_path):
        """Empty chunks should be skipped."""
        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "test_encoded.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        # Single molecule distributed across 3 chunks
        records = [("CCO", "ethanol")]
        chunk_idxes = [[0], [], []]  # Only first chunk has data

        chunk_info = manager._create_chunk_files(records, chunk_idxes, 3)

        assert len(chunk_info) == 1
        assert "job1" in chunk_info[0][1]
        assert (tmp_path / "job1").exists()
        assert not (tmp_path / "job2").exists()

    def test_all_chunks_created_when_data_exists(self, tmp_path):
        """All chunks with data should be created."""
        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "test_encoded.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        # Three molecules, one per chunk
        records = [("CCO", "ethanol"), ("CCCO", "propanol"), ("CCCCO", "butanol")]
        chunk_idxes = [[0], [1], [2]]

        chunk_info = manager._create_chunk_files(records, chunk_idxes, 3)

        assert len(chunk_info) == 3
        assert (tmp_path / "job1").exists()
        assert (tmp_path / "job2").exists()
        assert (tmp_path / "job3").exists()

    def test_smi_format_creates_csv_files(self, tmp_path):
        """SMI format should create CSV chunk files."""
        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "test_encoded.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        records = [("CCO", "ethanol")]
        chunk_idxes = [[0]]

        chunk_info = manager._create_chunk_files(records, chunk_idxes, 1)

        chunk_path = Path(chunk_info[0][0])
        assert chunk_path.suffix == ".smi"
        assert chunk_path.exists()

    def test_sdf_format_creates_sdf_files(self, tmp_path):
        """SDF format should create SDF chunk files."""
        config = Auto3DOptions(path=str(tmp_path / "test.sdf"), k=1)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "test_encoded.sdf"),
            input_format="sdf",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        # SDF data is list of line lists
        sdf_data = [["mol1\n", "  data\n", "$$$$\n"]]
        chunk_idxes = [[0]]

        chunk_info = manager._create_chunk_files(sdf_data, chunk_idxes, 1)

        chunk_path = Path(chunk_info[0][0])
        assert chunk_path.suffix == ".sdf"
        assert chunk_path.exists()

    def test_returns_path_and_dir_tuples(self, tmp_path):
        """Should return list of (chunk_path, chunk_dir) tuples."""
        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1)
        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "test_encoded.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        records = [("CCO", "ethanol")]
        chunk_idxes = [[0]]

        chunk_info = manager._create_chunk_files(records, chunk_idxes, 1)

        assert len(chunk_info) == 1
        chunk_path, chunk_dir = chunk_info[0]
        assert Path(chunk_path).exists()
        assert Path(chunk_dir).is_dir()


class TestPrepareChunks:
    """Tests for ChunkManager.prepare_chunks()."""

    def test_prepare_chunks_reads_through_iter_smi_records(self, monkeypatch, tmp_path, smi_input):
        """The encoded `.smi` is read by `iter_smi_records`, the
        same parser `auto3d validate` and the run pipeline use, not by a
        second, independent pandas reader."""
        seen = []
        real = Auto3D.orchestration.chunk_manager.iter_smi_records

        def spy(path):
            seen.append(path)
            return real(path)

        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "iter_smi_records", spy)
        manager = ChunkManager(
            config=Auto3DOptions(path=str(smi_input), k=1, memory=1, capacity=1000, use_gpu=False),
            input_path=smi_input,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        manager.prepare_chunks()
        assert seen == [str(smi_input)]

    def test_prepares_smi_chunks(self, tmp_path):
        """Should prepare chunks for SMI input."""
        # Create input file
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO ethanol\nCCCO propanol\n")

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=1,
            capacity=10,  # Small capacity to ensure single chunk
        )
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        chunk_info = manager.prepare_chunks()

        assert len(chunk_info) >= 1
        # All paths should exist
        for path, dir_ in chunk_info:
            assert Path(path).exists()
            assert Path(dir_).is_dir()

    def test_prepare_chunks_does_not_mutate_config(self, tmp_path):
        """prepare_chunks must not mutate the caller's batchsize_atoms.

        The chunk-sizing logic scales batchsize_atoms by available memory; doing
        that in place on the shared config compounds the multiplier when main()
        is called twice with the same Auto3DOptions (OOM risk).
        """
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO ethanol\nCCCO propanol\n")

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=4,  # fixed memory => deterministic multiplier
            capacity=10,
            batchsize_atoms=1024,
        )
        original = config.batchsize_atoms

        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        manager.prepare_chunks()

        # The caller's config must be untouched, even after a memory-scaled run.
        assert config.batchsize_atoms == original

    def test_prepare_chunks_exposes_scaled_batchsize(self, tmp_path):
        """The memory-scaled batchsize must still be available for optimization."""
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO ethanol\nCCCO propanol\n")

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=4,
            capacity=10,
            batchsize_atoms=1024,
        )
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        manager.prepare_chunks()

        # batchsize scaled by the 4 GB memory budget.
        assert manager.scaled_batchsize_atoms == 1024 * 4


class TestChunkCountAtExactMultiples:
    """`data_size // chunk_size + 1` always adds a chunk, even when
    `data_size` divides `chunk_size` evenly -- the "+1" chunk gets no rows at
    all and is dropped by _create_chunk_files' empty-chunk skip, but it was
    still allocated and counted against num_jobs, one more job than the work
    needs."""

    def test_no_empty_trailing_chunk_at_exact_multiple(self, tmp_path):
        """400 records, chunk_size 200 (memory=1 * capacity=200): exactly 2
        chunks, not 3."""
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("".join(f"C m{i}\n" for i in range(400)))

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=1,
            capacity=200,
        )
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        chunk_info = manager.prepare_chunks()

        assert len(chunk_info) == 2


class TestRaggedSmiAndChunkSizeClamp:
    """FIX 6: ragged .smi reads and degenerate chunk_size must not crash."""

    def test_prepare_chunks_reads_ragged_smi(self, tmp_path):
        """A .smi line with an extra whitespace token must not crash the read.

        encode_ids tolerates extra columns, so prepare_chunks must too. The old
        pd.read_csv(sep=r"\\s+") raised 'Expected 2 fields, saw 3'.
        """
        input_file = tmp_path / "test_encoded.smi"
        # second line has 3 whitespace tokens.
        input_file.write_text("CCO ethanol\nCCCO propanol extra\n")

        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=1,
            capacity=10,
        )
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        chunk_info = manager.prepare_chunks()

        # Both molecules retained; only the first two columns are used.
        assert len(chunk_info) >= 1
        total_rows = 0
        for path, _ in chunk_info:
            total_rows += sum(1 for ln in Path(path).read_text().splitlines() if ln.strip())
        assert total_rows == 2

    def test_chunk_size_clamped_to_at_least_one(self, tmp_path):
        """When memory_gb*capacity < 1, chunk_size must clamp to >= 1.

        Otherwise data_size // chunk_size explodes num_chunks (or divides by 0).
        """
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO ethanol\nCCCO propanol\nCCCCO butanol\n")

        # memory=1 GB * capacity=0.0 -> raw chunk_size 0.0 (degenerate). capacity
        # is now bounds-checked (>= 1) at construction (Task 1, C10/M27 parity),
        # so the degenerate value is set directly on the field afterward --
        # Auto3DOptions is a plain mutable dataclass and only validates at
        # __init__ -- to still exercise ChunkManager's own defensive clamp
        # below for a value that reaches it by some other means.
        config = Auto3DOptions(
            path=str(tmp_path / "test.smi"),
            k=1,
            memory=1,
        )
        config.capacity = 0.0
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        # Must not raise ZeroDivisionError and must not explode num_chunks.
        chunk_info = manager.prepare_chunks()

        # With 3 molecules and a clamped chunk_size of 1, num_chunks stays sane
        # (no more than data_size + 1 jobs).
        assert 1 <= len(chunk_info) <= 4


class TestSmiParserCrossAgreement:
    """chunk_manager now reads an already-ID-encoded `.smi` file
    through ``iter_smi_records`` -- the same parser `auto3d validate` and the
    run pipeline use -- and writes each chunk through ``write_smi_records``,
    so there is exactly one reader and one writer for this format rather than
    a second, independent one here (chunk_manager calls this "encode_ids
    semantics" in prepare_chunks' docstring). These tests pin that the chunk
    file ``prepare_chunks`` writes and ``iter_smi_records`` read back agree,
    including on a `#`-prefixed line, which used to be a real, documented
    divergence before the pandas reader this class is named for was
    removed.
    """

    def test_prepare_chunks_agrees_with_iter_smi_records_on_well_formed_input(self, tmp_path):
        """Both the written chunk file and iter_smi_records must agree on the
        same (smiles, id) pairs, in the same order, from a well-formed
        encoded .smi file."""
        from Auto3D.foundation.utils.smi_io import iter_smi_records

        rows = [
            ("CCO", "0"),
            ("CCCO", "1"),
            ("c1ccccc1", "2"),
            ("C[C@H](O)F", "3"),
            ("CCN", "4"),
        ]
        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("".join(f"{smi} {mol_id}\n" for smi, mol_id in rows))

        # memory * capacity is chosen well above len(rows) so chunk_size never
        # forces a split: exactly one chunk, holding every row in original
        # order, so the chunk file's content is directly comparable to
        # iter_smi_records' output order (round-robin distribution across
        # multiple chunks would otherwise reorder rows relative to the input).
        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1, memory=1, capacity=1000)
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )

        chunk_info = manager.prepare_chunks()
        assert len(chunk_info) == 1, "test assumes no chunk splitting"

        chunk_path, _ = chunk_info[0]
        chunk_file_rows = [
            tuple(line.split())
            for line in Path(chunk_path).read_text().splitlines()
            if line.strip()
        ]
        iter_rows = [(smi, mol_id) for _line_no, smi, mol_id in iter_smi_records(str(input_file))]

        assert chunk_file_rows == rows
        assert iter_rows == rows
        assert chunk_file_rows == iter_rows

    def test_ragged_extra_column_agreement(self, tmp_path):
        """A trailing whitespace-separated column beyond SMILES+ID must be
        dropped identically by both the chunk file and iter_smi_records (both
        now go through iter_smi_records -- one directly, one by reading the
        chunk file back -- so the extra column cannot resurface in only one
        of them)."""
        from Auto3D.foundation.utils.smi_io import iter_smi_records

        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO 0 inline_comment_column\nCCCO 1\n")

        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1, memory=1, capacity=1000)
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        chunk_info = manager.prepare_chunks()
        assert len(chunk_info) == 1

        chunk_path, _ = chunk_info[0]
        chunk_file_rows = [
            tuple(line.split())
            for line in Path(chunk_path).read_text().splitlines()
            if line.strip()
        ]
        iter_rows = [(smi, mol_id) for _line_no, smi, mol_id in iter_smi_records(str(input_file))]

        assert chunk_file_rows == iter_rows == [("CCO", "0"), ("CCCO", "1")]

    def test_documented_divergence_comment_lines(self, tmp_path):
        """A '#'-prefixed line in the input is now skipped the same way by
        both: iter_smi_records treats it as a comment (matching
        cli.commands.validate, per M25), and chunk_manager reads the input
        through that same function before writing the chunk file, so a
        comment line in the ORIGINAL input never reaches the chunk file at
        all.

        This used to be a documented divergence (M59): the old pandas-based
        chunk reader had no `comment=` parameter and read a '#' line as a
        data row, while iter_smi_records skipped it. That divergence is gone
        now that chunk_manager has one reader, not two.
        """
        from Auto3D.foundation.utils.smi_io import iter_smi_records

        input_file = tmp_path / "test_encoded.smi"
        input_file.write_text("CCO 0\n# 1 2\nCCCO 3\n")

        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1, memory=1, capacity=1000)
        manager = ChunkManager(
            config=config,
            input_path=input_file,
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=None,
        )
        chunk_info = manager.prepare_chunks()
        chunk_path, _ = chunk_info[0]
        chunk_file_rows = [
            tuple(line.split())
            for line in Path(chunk_path).read_text().splitlines()
            if line.strip()
        ]
        iter_rows = [(smi, mol_id) for _line_no, smi, mol_id in iter_smi_records(str(input_file))]

        # Both skip the '#' line now: neither parser nor the written chunk
        # file ever sees it as data.
        assert chunk_file_rows == [("CCO", "0"), ("CCCO", "3")]
        assert iter_rows == [("CCO", "0"), ("CCCO", "3")]
        assert chunk_file_rows == iter_rows


class TestLogging:
    """Tests for ChunkManager logging."""

    def test_logs_to_workflow_logger(self, tmp_path):
        """Should log to workflow_logger when provided."""
        config = Auto3DOptions(path=str(tmp_path / "test.smi"), k=1)
        mock_logger = MagicMock()

        manager = ChunkManager(
            config=config,
            input_path=Path(tmp_path / "test_encoded.smi"),
            input_format="smi",
            job_dir=tmp_path,
            workflow_logger=mock_logger,
        )

        manager._log_info("Test message")

        mock_logger.info.assert_called_once_with("Test message")


class TestHpcCgroupMultiGpuAndCpuCap:
    """ARCH-5 regression tests for cgroup hierarchy walking, multi-GPU probing,
    negative/empty gpu_idx guards, and CPU-RAM capping of chunk_size."""

    def test_cgroup_v2_hierarchy_walks_ancestors_and_subtracts_current(self, tmp_path, monkeypatch):
        from Auto3D.orchestration.chunk_manager import _cgroup_memory_limit_bytes

        cg_root = tmp_path / "cgroup"
        job_dir = cg_root / "slurm" / "uid_1000" / "job_42"
        step_dir = job_dir / "step_0"
        step_dir.mkdir(parents=True)

        (cg_root / "memory.max").write_text("max\n")
        # Ancestor job cgroup has 16 GiB limit with 6 GiB used -> 10 GiB headroom.
        (job_dir / "memory.max").write_text(str(16 * 1024**3) + "\n")
        (job_dir / "memory.current").write_text(str(6 * 1024**3) + "\n")
        # Leaf step cgroup has 12 GiB limit with 1 GiB used -> 11 GiB headroom.
        (step_dir / "memory.max").write_text(str(12 * 1024**3) + "\n")
        (step_dir / "memory.current").write_text(str(1 * 1024**3) + "\n")

        proc_cg = tmp_path / "proc_cgroup"
        proc_cg.write_text("0::/slurm/uid_1000/job_42/step_0\n")

        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "PROC_SELF_CGROUP_PATH", proc_cg)
        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "CGROUP_FS_ROOT", cg_root)

        assert _cgroup_memory_limit_bytes() == 10 * 1024**3

    def test_cgroup_v1_hierarchy_walks_and_ignores_unlimited_sentinel(self, tmp_path, monkeypatch):
        from Auto3D.orchestration.chunk_manager import _cgroup_memory_limit_bytes

        cg_root = tmp_path / "cgroup"
        v1_job = cg_root / "memory" / "slurm" / "job_7"
        v1_step = v1_job / "step_0"
        v1_step.mkdir(parents=True)

        # Root has the classic v1 unlimited sentinel (PAGE_SIZE-aligned LLONG_MAX).
        (cg_root / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
        (v1_job / "memory.limit_in_bytes").write_text(str(8 * 1024**3) + "\n")
        (v1_job / "memory.usage_in_bytes").write_text(str(2 * 1024**3) + "\n")

        proc_cg = tmp_path / "proc_cgroup"
        proc_cg.write_text("4:memory:/slurm/job_7/step_0\n")

        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "PROC_SELF_CGROUP_PATH", proc_cg)
        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "CGROUP_FS_ROOT", cg_root)

        assert _cgroup_memory_limit_bytes() == 6 * 1024**3

    def test_gpu_free_memory_rejects_negative_index_without_indexing_cuda_visible_devices(
        self, monkeypatch
    ):
        from Auto3D.orchestration.chunk_manager import _gpu_free_memory_gb

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5")
        monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
        called = []
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: called.append(1))

        assert _gpu_free_memory_gb(-1) is None
        assert not called

    def test_multi_gpu_probes_all_devices_and_takes_minimum_vram(self, tmp_path, monkeypatch):
        probed = []
        vram_by_idx = {0: 40, 1: 12, 2: 24}

        def fake_probe(idx):
            probed.append(idx)
            return vram_by_idx[idx]

        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "_gpu_free_memory_gb", fake_probe)
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "CGROUP_MEMORY_MAX_PATH", tmp_path / "absent"
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "CGROUP_V1_LIMIT_PATH", tmp_path / "absent-v1"
        )
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager.psutil,
            "virtual_memory",
            lambda: MagicMock(total=128 * 1024**3, available=64 * 1024**3),
        )

        config = Auto3DOptions(path="test.smi", k=1, use_gpu=True, gpu_idx=[0, 1, 2])
        manager = ChunkManager(config, tmp_path / "in.smi", "smi", tmp_path)
        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()

        assert probed == [0, 1, 2]
        assert memory_gb == 12
        assert num_jobs == 3
        assert chunk_size == 12 * config.capacity

    def test_gpu_chunk_size_capped_by_host_cpu_ram(self, tmp_path, monkeypatch):
        """An 80 GB GPU on a 16 GB Slurm job must cap chunk_size by host CPU RAM
        while keeping GPU memory_gb=80 for GPU batch sizing."""
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager, "_gpu_free_memory_gb", lambda idx: 80
        )
        limit = tmp_path / "memory.max"
        limit.write_text(str(16 * 1024**3) + "\n")
        monkeypatch.setattr(Auto3D.orchestration.chunk_manager, "CGROUP_MEMORY_MAX_PATH", limit)
        monkeypatch.setattr(
            Auto3D.orchestration.chunk_manager.psutil,
            "virtual_memory",
            lambda: MagicMock(total=256 * 1024**3, available=128 * 1024**3),
        )

        config = Auto3DOptions(path="test.smi", k=1, use_gpu=True, gpu_idx=0, capacity=42)
        manager = ChunkManager(config, tmp_path / "in.smi", "smi", tmp_path)
        memory_gb, chunk_size, num_jobs = manager.calculate_memory_and_chunks()

        assert memory_gb == 80
        assert chunk_size == 16 * 42
        assert num_jobs == 1

    def test_chunk_manager_rejects_empty_and_negative_gpu_idx(self, tmp_path):
        from Auto3D.foundation.exceptions import ConfigurationError

        for bad_idx in ([], -1, [0, -2]):
            config = Auto3DOptions(path="test.smi", k=1, use_gpu=True, gpu_idx=0)
            config.gpu_idx = bad_idx
            manager = ChunkManager(config, tmp_path / "in.smi", "smi", tmp_path)
            with pytest.raises(ConfigurationError, match="gpu_idx"):
                manager.calculate_memory_and_chunks()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
