"""RDKit tautomer enumeration backend with transition-graph stereochemistry policy."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from Auto3D.domain.tautomer_stereo import apply_tautomer_stereo_policy
from Auto3D.foundation.config import TautomerConfig
from Auto3D.foundation.events import EventSink, ItemProgressEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name
from Auto3D.io.smi import iter_smi_records, write_smi_records

logger = get_logger(__name__)


def _validate_rdkit_tautomer_options(config: TautomerConfig) -> None:
    """Reject unsupported backend-specific option keys for the RDKit tautomer backend."""
    if config.options:
        unknown = ", ".join(repr(k) for k in sorted(config.options))
        raise ConfigurationError(
            f"RDKit tautomer backend does not accept backend options; "
            f"unknown option key(s): {unknown}."
        )


def _emit_tautomer_progress(
    on_event: EventSink | None,
    *,
    completed: int,
    total: int,
    succeeded: int,
    failed: int,
    skipped: int = 0,
    current_id: str,
    detail: str = "",
) -> None:
    if on_event is None:
        return
    try:
        on_event(
            ItemProgressEvent(
                stage=StageId.TAUTOMERS,
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                skipped=skipped,
                current_id=current_id,
                detail=detail,
            )
        )
    except Exception:
        logger.debug("RDKit tautomer event sink raised; ignoring.", exc_info=True)


class RDKitTautomerBackend:
    """RDKit ``TautomerEnumerator`` backend preserving route-justified stereochemistry."""

    name: str = "rdkit"

    def preflight(self, config: TautomerConfig) -> None:
        """Validate RDKit tautomer backend options (RDKit itself is a core dependency)."""
        _validate_rdkit_tautomer_options(config)

    def enumerate(
        self,
        mol: Chem.Mol,
        config: TautomerConfig,
        *,
        name: str = "",
        expand_cleared_stereo: bool = False,
        on_event: EventSink | None = None,
    ) -> list[Chem.Mol]:
        """Enumerate tautomers of ``mol`` and apply Auto3D's stereo-preservation policy."""
        self.preflight(config)
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetRemoveSp3Stereo(False)
        enumerator.SetRemoveBondStereo(False)

        work = Chem.RemoveHs(mol)
        label = name.strip() or record_name(mol) or str(Chem.MolToSmiles(work))
        result = enumerator.Enumerate(work)
        if result.status != rdMolStandardize.TautomerEnumeratorStatus.Completed:
            logger.warning(
                "Tautomer enumeration for %r did not complete (status=%s, %d tautomers); "
                "results may be truncated.",
                label,
                result.status,
                len(result),
            )

        core_atoms = {int(idx) for idx in result.modifiedAtoms}
        try:
            tautomers = apply_tautomer_stereo_policy(
                work,
                list(result),
                core_atoms,
                name=label,
                expand_cleared_stereo=expand_cleared_stereo,
            )
        except ValueError as exc:
            logger.warning(
                "Skipping molecule %r: its tautomers do not share the input's atom indexing (%s).",
                label,
                exc,
            )
            _emit_tautomer_progress(
                on_event,
                completed=1,
                total=1,
                succeeded=0,
                failed=1,
                current_id=label,
                detail=f"atom indexing mismatch: {exc}",
            )
            return []

        _emit_tautomer_progress(
            on_event,
            completed=1,
            total=1,
            succeeded=1 if tautomers else 0,
            failed=0 if tautomers else 1,
            current_id=label,
            detail=f"{len(tautomers)} tautomer(s)",
        )
        return tautomers

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: TautomerConfig,
        *,
        expand_cleared_stereo: bool = False,
        on_event: EventSink | None = None,
    ) -> Path:
        """Read ``.smi`` input, enumerate tautomers, and write ``@tautN`` ``.smi`` atomically."""
        self.preflight(config)
        src = Path(input_path)
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        records = list(iter_smi_records(src, on_malformed="skip"))
        total = len(records)
        completed = 0
        succeeded = 0
        failed = 0
        skipped = 0

        output_records: list[tuple[str, str]] = []
        counters: dict[str, int] = defaultdict(int)
        used_ids: set[str] = set()

        for rec in records:
            mol = Chem.MolFromSmiles(rec.smiles)
            if mol is None:
                logger.warning(
                    "Skipping molecule %r (line %d): failed to parse %r.",
                    rec.name,
                    rec.line_no,
                    rec.smiles,
                )
                completed += 1
                skipped += 1
                _emit_tautomer_progress(
                    on_event,
                    completed=completed,
                    total=total,
                    succeeded=succeeded,
                    failed=failed,
                    skipped=skipped,
                    current_id=rec.name,
                    detail="failed to parse SMILES",
                )
                continue

            base = rec.name.strip()
            tautomers = self.enumerate(
                mol,
                config,
                name=base,
                expand_cleared_stereo=expand_cleared_stereo,
                on_event=None,
            )
            seen_smiles: set[str] = set()
            n_written = 0
            for taut in tautomers:
                smi = str(Chem.MolToSmiles(taut)).strip()
                if smi in seen_smiles:
                    continue
                seen_smiles.add(smi)
                counter = counters[base] + 1
                taut_id = f"{base}@taut{counter}"
                while taut_id in used_ids:
                    counter += 1
                    taut_id = f"{base}@taut{counter}"
                counters[base] = counter
                used_ids.add(taut_id)
                output_records.append((smi, taut_id))
                n_written += 1

            completed += 1
            if n_written > 0:
                succeeded += 1
                detail = f"{n_written} tautomer(s)"
            else:
                failed += 1
                detail = "no tautomers generated"
            _emit_tautomer_progress(
                on_event,
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                skipped=skipped,
                current_id=base,
                detail=detail,
            )

        return write_smi_records(dst, output_records)


__all__ = ["RDKitTautomerBackend"]
