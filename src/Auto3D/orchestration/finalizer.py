"""Standalone streaming output combination, reordering, ID decoding, and reconciliation."""

from __future__ import annotations

from pathlib import Path

from Auto3D.foundation.exceptions import OptimizationError
from Auto3D.foundation.fs import is_same_path
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import decode_ids
from Auto3D.io.results import ConformerResult, FailedRecord
from Auto3D.io.sdf import (
    SdfBoundaryTracker,
    count_sdf_output,
    reconcile_ids,
    reorder_sdf,
)
from Auto3D.orchestration.workspace import ChunkPlan

logger = get_logger(__name__)


def _format_duration(elapsed_seconds: float) -> str:
    total = max(0, int(elapsed_seconds))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours} hour(s) {minutes} minute(s) {seconds} second(s)"
    return f"{minutes} minute(s) {seconds} second(s)"


class OutputFinalizer:
    """Streams chunk outputs into one ordered, decoded SDF and reconciles missing inputs."""

    def finalize(
        self,
        plan: ChunkPlan,
        *,
        elapsed_seconds: float,
        strip_tautomers: bool,
        overwrite: bool = False,
    ) -> ConformerResult:
        """Combine chunk outputs, reorder, decode IDs atomically, count, and reconcile failures."""
        combined_path = self._stream_combine(plan)
        try:
            encoded_order = [
                str(plan.id_mapping[orig_id])
                for orig_id in plan.expected_ids
                if orig_id in plan.id_mapping
            ]
            reorder_sdf(combined_path, encoded_order)
            plan.output_path.parent.mkdir(parents=True, exist_ok=True)
            decoded_path = decode_ids(
                combined_path,
                plan.output_path,
                plan.id_mapping,
                overwrite=overwrite,
            )
        finally:
            combined_path.unlink(missing_ok=True)

        n_molecules, n_conformers = count_sdf_output(
            decoded_path,
            strip_tautomers=strip_tautomers,
        )
        missing_ids = reconcile_ids(
            plan.expected_ids,
            decoded_path,
            strip_tautomers=strip_tautomers,
        )
        failures = tuple(
            FailedRecord(id=mol_id, reason="no_conformers_produced") for mol_id in missing_ids
        )

        logger.info("Energy unit: Hartree if implicit.")
        logger.info("Program running time: %s", _format_duration(elapsed_seconds))
        logger.info("Output path: %s", decoded_path)
        if failures:
            logger.warning(
                "%d input molecule(s) produced no output: %s",
                len(failures),
                sorted(f.id for f in failures),
            )

        return ConformerResult(
            output_path=decoded_path,
            molecules=None,
            n_molecules=n_molecules,
            n_conformers=n_conformers,
            failures=failures,
            elapsed_seconds=elapsed_seconds,
            job_dir=plan.job_dir,
        )

    @staticmethod
    def _stream_combine(plan: ChunkPlan) -> Path:
        """Stream all existing chunk ``ranked_sdf`` files line-by-line into ``combined.sdf``."""
        output_files = [chunk.ranked_sdf for chunk in plan.chunks if chunk.ranked_sdf.is_file()]
        log_path = plan.job_dir / "Auto3D.log"

        if not output_files:
            raise OptimizationError(
                "No chunk produced a 3D structure output file, so no 3D structure converged. "
                f"See {log_path} for per-chunk diagnostics."
            )

        combined_path = plan.job_dir / "combined.sdf"
        if is_same_path(combined_path, plan.output_path):
            combined_path = plan.job_dir / ".combined.sdf"

        tracker = SdfBoundaryTracker()
        with combined_path.open("w", encoding="utf-8") as combined_fh:
            for file_path in output_files:
                tracker.reset()
                last_line = ""
                with file_path.open("r", encoding="utf-8", errors="replace") as chunk_fh:
                    for line in chunk_fh:
                        tracker.feed(line)
                        combined_fh.write(line)
                        last_line = line
                if last_line and not last_line.endswith("\n"):
                    combined_fh.write("\n")

        if tracker.terminators_seen == 0:
            combined_path.unlink(missing_ok=True)
            raise OptimizationError(
                "No 3D structure converged: chunk outputs contain zero complete SDF records. "
                f"See {log_path} for per-chunk diagnostics."
            )

        return combined_path
