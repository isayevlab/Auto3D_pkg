"""Tests for Auto3D.orchestration.job_layout module."""

import shutil
from pathlib import Path

import pytest  # noqa: F401  (used by the __main__ guard below)

from Auto3D.orchestration.job_layout import create_chunk_meta_names, housekeeping

# Get the test files directory
TEST_DIR = Path(__file__).parent
FILES_DIR = TEST_DIR / "files"


class TestHousekeeping:
    """Tests for housekeeping function."""

    def test_moves_files_except_output(self, tmp_path):
        """Test that files are moved except for the output file."""
        job_dir = tmp_path / "job"
        job_dir.mkdir()

        verbose_folder = tmp_path / "verbose"
        verbose_folder.mkdir()

        # Create test files
        (job_dir / "meta1.txt").write_text("meta1")
        (job_dir / "meta2.txt").write_text("meta2")
        output_file = job_dir / "output.sdf"
        output_file.write_text("output")

        housekeeping(str(job_dir), str(verbose_folder), str(output_file))

        # Output should still be in job_dir
        assert output_file.exists()
        # Meta files should be moved
        assert (verbose_folder / "meta1.txt").exists()
        assert (verbose_folder / "meta2.txt").exists()


class TestCreateChunkMetaNames:
    """Tests for create_chunk_meta_names function."""

    def test_generates_expected_paths(self):
        """Test that all expected paths are generated."""
        result = create_chunk_meta_names("chunk1.smi", "/tmp/job")

        assert result["output"] == "/tmp/job/chunk1_3d.sdf"
        assert result["optimized_og"] == "/tmp/job/chunk1_3d0.sdf"
        assert result["output_taut"] == "/tmp/job/smi_taut.smi"
        assert result["smiles_enumerated"] == "/tmp/job/smiles_enumerated.smi"
        assert result["smiles_reduced"] == "/tmp/job/smiles_enumerated_reduced.smi"
        assert result["smiles_hashed"] == "/tmp/job/smiles_enumerated_hashed.smi"
        assert result["enumerated_sdf"] == "/tmp/job/smiles_enumerated.sdf"
        assert result["sorted_sdf"] == "/tmp/job/enumerated_sorted.sdf"
        assert result["housekeeping_folder"] == "/tmp/job/verbose"
        assert result["path"] == "chunk1.smi"
        assert result["dir"] == "/tmp/job"

    def test_handles_path_with_directory(self):
        """Test that paths with directories work correctly."""
        result = create_chunk_meta_names("/data/input/chunk1.smi", "/output/job")

        assert result["output"] == "/output/job/chunk1_3d.sdf"
        assert result["path"] == "/data/input/chunk1.smi"


class TestOptimizerWorkerIndices:
    """One optimizer process per GPU on GPU; a single worker otherwise.

    A CPU run with a list of gpu_idx must collapse to ONE worker (the index is
    unused on CPU) so N processes do not contend for the same cores / load the
    model N times. The spawn site and the isomer worker's sentinel count both
    derive from this, so they cannot drift.
    """

    def test_single_int_index(self):
        from Auto3D.orchestration.job_layout import optimizer_worker_indices

        assert optimizer_worker_indices(True, 0) == [0]
        assert optimizer_worker_indices(False, 2) == [2]

    def test_gpu_list_fans_out(self):
        from Auto3D.orchestration.job_layout import optimizer_worker_indices

        assert optimizer_worker_indices(True, [0, 1, 2]) == [0, 1, 2]

    def test_cpu_list_collapses_to_one(self):
        from Auto3D.orchestration.job_layout import optimizer_worker_indices

        assert optimizer_worker_indices(False, [0, 1]) == [0]

    def test_cpu_empty_list_is_safe(self):
        from Auto3D.orchestration.job_layout import optimizer_worker_indices

        assert optimizer_worker_indices(False, []) == [0]


class TestFileOpsIntegration:
    """Integration tests for the job-layout helpers."""

    def test_create_chunks_and_housekeeping_workflow(self, tmp_path):
        """Test a typical workflow using both job_layout functions."""
        # Create job directory structure
        job_dir = tmp_path / "job"
        job_dir.mkdir()

        # Create meta names
        meta = create_chunk_meta_names("input.smi", str(job_dir))

        # Verify structure
        assert "verbose" in meta["housekeeping_folder"]

        # Create verbose folder
        Path(meta["housekeeping_folder"]).mkdir()

        # Create some intermediate files
        Path(meta["smiles_enumerated"]).write_text("CCO mol1\n")
        Path(meta["output"]).write_text("fake sdf output")

        # Run housekeeping - should move enumerated but not output
        housekeeping(str(job_dir), meta["housekeeping_folder"], meta["output"])

        # Output should still exist
        assert Path(meta["output"]).exists()
        # Enumerated should be moved to verbose folder
        assert (Path(meta["housekeeping_folder"]) / "smiles_enumerated.smi").exists()


def test_housekeeping_sweep_is_per_file_robust(tmp_path, monkeypatch):
    """One unmovable file must not abandon the rest of the sweep.

    This guard used to live on a second loop that swept `oeomega_*` out of the
    *process working directory*; that loop is gone (it destroyed user files --
    see `TestHousekeepingStaysInsideTheJobDirectory` in tests/test_durability.py)
    and the OpenEye logfiles it collected now land inside the job directory,
    where this loop picks them up. The robustness property moved with them: a
    permission error, or a file that vanished under us, must leave a complete
    `verbose` folder minus that one file rather than a half-populated one plus
    a traceback out of `optim_rank_wrapper`'s blanket except.
    """
    import os

    from Auto3D.orchestration.job_layout import housekeeping

    job = tmp_path / "job"
    job.mkdir()
    dest = tmp_path / "verbose"
    dest.mkdir()

    # Two logfiles in the job directory; the FIRST one encountered (by
    # counter) will fail to move.
    (job / "oeomega_a.log").write_text("a")
    (job / "oeomega_b.log").write_text("b")

    real_move = __import__("shutil").move
    call_count = {"n": 0}

    def flaky_move(src, dst):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # Simulate the file having gone away underneath the sweep.
            if os.path.exists(src):
                os.remove(src)
            raise OSError("already gone")
        return real_move(src, dst)

    monkeypatch.setattr(shutil, "move", flaky_move)

    housekeeping(str(job), str(dest), str(job / "out.sdf"))  # must not raise

    # Exactly one of the two logfiles must have been successfully moved: the
    # sweep continued past the failure instead of stopping on it.
    moved = list(dest.glob("oeomega_*.log"))
    assert len(moved) == 1, f"Expected 1 moved file, got {[f.name for f in moved]}"


def test_housekeeping_skips_verbose_folder_and_compares_resolved_paths(tmp_path, caplog):
    """housekeeping must skip the destination folder itself without warning
    and preserve optimized_structures even when spelled via a non-canonical path."""
    import logging

    job = tmp_path / "job"
    job.mkdir()
    verbose = job / "verbose"
    verbose.mkdir()
    output = job / "output.sdf"
    output.write_text("ranked\n")
    (job / "intermediate.smi").write_text("CCO 0\n")

    non_canonical_output = str(job / "." / "output.sdf")
    with caplog.at_level(logging.WARNING, logger="Auto3D"):
        housekeeping(str(job), str(verbose), non_canonical_output)

    assert output.exists()
    assert (verbose / "intermediate.smi").exists()
    assert not any("Could not move" in r.message for r in caplog.records), caplog.text


def test_cleanup_intermediates_deletes_files_dirs_and_symlinks_preserving_output(tmp_path):
    """cleanup_intermediates directly removes non-output entries without following dir symlinks."""
    from Auto3D.orchestration.job_layout import cleanup_intermediates

    outside = tmp_path / "outside"
    outside.mkdir()
    precious = outside / "keep.txt"
    precious.write_text("keep\n")

    job = tmp_path / "job"
    job.mkdir()
    output = job / "chunk_3d.sdf"
    output.write_text("ranked\n")
    (job / "smiles_enumerated.smi").write_text("CCO 0\n")
    subdir = job / "rdk_tmp"
    subdir.mkdir()
    (subdir / "tmp.sdf").write_text("tmp\n")
    dir_link = job / "link_to_outside"
    dir_link.symlink_to(outside)

    cleanup_intermediates(str(job), str(job / "." / "chunk_3d.sdf"))

    assert sorted(p.name for p in job.iterdir()) == ["chunk_3d.sdf"]
    assert output.read_text() == "ranked\n"
    assert precious.read_text() == "keep\n"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
