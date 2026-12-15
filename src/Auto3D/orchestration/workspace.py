"""Job workspace layout, safe chunk planning, and intermediate archival/cleanup."""

from __future__ import annotations

import math
import shutil
import tarfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from Auto3D.foundation.config import Auto3DConfig
from Auto3D.foundation.exceptions import ConfigurationError, InputValidationError
from Auto3D.foundation.fs import atomic_write_path, is_same_path
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import detect_input_format, encode_ids
from Auto3D.io.sdf import read_source_ids, split_sdf_blocks
from Auto3D.io.smi import iter_smi_records, write_smi_records
from Auto3D.orchestration.resources import (
    ComputeBudget,
    CpuMemoryProbe,
    GpuProbe,
    plan_compute_budget,
)

logger = get_logger(__name__)

__all__ = [
    "ChunkPaths",
    "ChunkPlan",
    "ChunkPlanner",
    "ChunkWorkspace",
]


@dataclass(frozen=True, slots=True)
class ChunkPaths:
    """Canonical input, intermediate, and output paths inside one chunk directory."""

    chunk_dir: Path
    input_path: Path
    tautomer_path: Path
    isomer_sdf: Path
    optimized_sdf: Path
    ranked_sdf: Path

    @classmethod
    def for_chunk(cls, chunk_dir: Path, input_path: Path) -> ChunkPaths:
        """Build standard chunk artifact paths rooted strictly inside ``chunk_dir``."""
        return cls(
            chunk_dir=chunk_dir,
            input_path=input_path,
            tautomer_path=chunk_dir / "tautomers.smi",
            isomer_sdf=chunk_dir / "isomers.sdf",
            optimized_sdf=chunk_dir / "optimized.sdf",
            ranked_sdf=chunk_dir / "ranked.sdf",
        )


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    """Complete file-based execution plan created before workers start."""

    input_path: Path
    input_format: Literal["smi", "sdf"]
    job_dir: Path
    output_path: Path
    encoded_input_path: Path
    id_mapping: dict[str, int]
    expected_ids: tuple[str, ...]
    chunks: tuple[ChunkPaths, ...]
    budget: ComputeBudget


class ChunkWorkspace:
    """Manages post-stage cleanup or archival of files inside an owned chunk directory."""

    @staticmethod
    def archive_or_cleanup(chunk: ChunkPaths, *, keep_intermediates: bool) -> None:
        """Archive intermediates to ``intermediates.tar.gz`` or delete them directly.

        Never touches anything outside ``chunk.chunk_dir`` and always preserves
        ``chunk.ranked_sdf`` (compared via :func:`is_same_path`).
        """
        if not chunk.chunk_dir.is_dir():
            return

        if not keep_intermediates:
            for entry in chunk.chunk_dir.iterdir():
                if is_same_path(entry, chunk.ranked_sdf):
                    continue
                try:
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                except OSError:
                    logger.warning("Could not remove %s; leaving it in place.", entry)
            return

        staging_dir = chunk.chunk_dir / "intermediates"
        archive_path = chunk.chunk_dir / "intermediates.tar.gz"
        try:
            staging_dir.mkdir(exist_ok=True)
        except OSError as exc:
            logger.warning(
                "Could not create intermediates staging directory %s (%s); "
                "leaving intermediates in place.",
                staging_dir,
                exc,
            )
            return

        for entry in chunk.chunk_dir.iterdir():
            if (
                is_same_path(entry, staging_dir)
                or is_same_path(entry, chunk.ranked_sdf)
                or is_same_path(entry, archive_path)
            ):
                continue
            try:
                shutil.move(str(entry), str(staging_dir))
            except OSError:
                logger.warning(
                    "Could not move %s into %s; leaving it in place.", entry, staging_dir
                )

        try:
            with (
                atomic_write_path(archive_path, suffix=".tar.gz") as tmp_archive,
                tarfile.open(tmp_archive, "w:gz") as tar,
            ):
                tar.add(staging_dir, arcname=staging_dir.name)
        except (OSError, tarfile.TarError) as exc:
            logger.warning(
                "Could not archive intermediates to %s (%s); leaving %s in place.",
                archive_path,
                exc,
                staging_dir,
            )
        else:
            shutil.rmtree(staging_dir, ignore_errors=True)


class ChunkPlanner:
    """Creates an isolated job directory, encodes molecule IDs, and splits inputs round-robin."""

    def plan_file(
        self,
        input_path: Path,
        config: Auto3DConfig,
        *,
        output_path: Path | None = None,
        device_override: str | None = None,
        gpu_probe: GpuProbe | None = None,
        cpu_probe: CpuMemoryProbe | None = None,
    ) -> ChunkPlan:
        """Plan chunk files for ``input_path``, cleaning up ``job_dir`` if intake fails."""
        src = Path(input_path)
        if not src.exists():
            raise InputValidationError(f"Input file does not exist: {src}")
        if not src.is_file():
            raise InputValidationError(f"Input path is not a file: {src}")
        input_format = detect_input_format(src)

        src_resolved = src.resolve()
        budget = plan_compute_budget(
            config,
            device_override=device_override,
            gpu_probe=gpu_probe,
            cpu_probe=cpu_probe,
        )

        job_tag = config.job_name or datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        job_dir = src_resolved.parent / f"{src_resolved.stem}_{job_tag}"
        if job_dir.resolve().parent != src_resolved.parent.resolve():
            raise ConfigurationError(
                f"Invalid job_name {config.job_name!r}: job directory {job_dir} "
                f"escapes input directory {src_resolved.parent}."
            )

        resolved_output = (
            Path(output_path)
            if output_path is not None
            else job_dir / f"{src_resolved.stem}_out.sdf"
        )

        # Bare mkdir() without exist_ok guarantees job_dir is provably new and owned by this run.
        try:
            job_dir.mkdir()
        except FileExistsError:
            raise ConfigurationError(
                f"Job directory already exists: {job_dir}. Pick another job_name or remove it."
            ) from None

        try:
            encoded_input_path, id_mapping = encode_ids(src_resolved, job_dir)
            expected_ids = (
                tuple(id_mapping) if input_format == "smi" else tuple(read_source_ids(src_resolved))
            )
            chunks = self._split_into_chunks(
                encoded_input_path=encoded_input_path,
                input_format=input_format,
                job_dir=job_dir,
                budget=budget,
                source_path=src,
                n_encoded=len(id_mapping),
            )
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        return ChunkPlan(
            input_path=src_resolved,
            input_format=input_format,
            job_dir=job_dir,
            output_path=resolved_output,
            encoded_input_path=encoded_input_path,
            id_mapping=id_mapping,
            expected_ids=expected_ids,
            chunks=chunks,
            budget=budget,
        )

    def _split_into_chunks(
        self,
        *,
        encoded_input_path: Path,
        input_format: Literal["smi", "sdf"],
        job_dir: Path,
        budget: ComputeBudget,
        source_path: Path,
        n_encoded: int,
    ) -> tuple[ChunkPaths, ...]:
        if n_encoded == 0:
            raise InputValidationError(
                f"Input file {source_path} contains no molecules; there is nothing to process."
            )

        num_workers = len(budget.devices)
        num_chunks = max(math.ceil(n_encoded / budget.chunk_size), num_workers)
        logger.info("Available memory: %d GB (%s).", budget.memory_gb, budget.memory_source)

        chunks: list[ChunkPaths] = []
        stem = encoded_input_path.stem

        if input_format == "smi":
            records = [
                (rec.smiles, rec.name)
                for rec in iter_smi_records(encoded_input_path, on_malformed="skip")
            ]
            if not records:
                raise InputValidationError(
                    f"Input file {source_path} contains no molecules; there is nothing to process."
                )
            buckets: list[list[tuple[str, str]]] = [[] for _ in range(num_chunks)]
            for idx, rec in enumerate(records):
                buckets[idx % num_chunks].append(rec)
            non_empty = [bucket for bucket in buckets if bucket]
            logger.info("Dividing %d molecule(s) into %d job(s).", len(records), len(non_empty))
            for job_idx, bucket in enumerate(non_empty, start=1):
                chunk_dir = job_dir / f"job{job_idx}"
                chunk_dir.mkdir()
                chunk_input = chunk_dir / f"{stem}_{job_idx}.smi"
                write_smi_records(chunk_input, bucket)
                logger.info("Job%d: %d input(s).", job_idx, len(bucket))
                chunks.append(ChunkPaths.for_chunk(chunk_dir, chunk_input))
            return tuple(chunks)

        sdf_buckets = split_sdf_blocks(encoded_input_path, num_chunks)
        if not sdf_buckets:
            raise InputValidationError(
                f"Input file {source_path} contains no molecules; there is nothing to process."
            )
        logger.info("Dividing %d molecule(s) into %d job(s).", n_encoded, len(sdf_buckets))
        for job_idx, blocks in enumerate(sdf_buckets, start=1):
            chunk_dir = job_dir / f"job{job_idx}"
            chunk_dir.mkdir()
            chunk_input = chunk_dir / f"{stem}_{job_idx}.sdf"
            with atomic_write_path(chunk_input, suffix=".sdf") as tmp_path:
                tmp_path.write_text(
                    "".join(line for block in blocks for line in block),
                    encoding="utf-8",
                )
            logger.info("Job%d: %d input(s).", job_idx, len(blocks))
            chunks.append(ChunkPaths.for_chunk(chunk_dir, chunk_input))
        return tuple(chunks)
