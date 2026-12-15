"""Unified RDKit stereoisomer and ETKDGv3 conformer backend for SMILES, SDF, and in-memory mols."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from rdkit import Chem

from Auto3D.domain.embedding import embed_molecules, resolve_embedding_workers
from Auto3D.domain.properties import set_mol_id
from Auto3D.domain.stereo import (
    assign_pnictogen_tags,
    count_unspecified_stereo,
    enumerate_stereoisomers,
)
from Auto3D.foundation.config import IsomerConfig
from Auto3D.foundation.constants import DEFAULT_RMSD_TOL
from Auto3D.foundation.events import EventSink, ItemProgressEvent, RunEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import MolRecord, detect_input_format, has_dummy_atoms, record_name
from Auto3D.io.sdf import classify_sdf, write_sdf_atomic

logger = get_logger(__name__)


def _validate_rdkit_options(config: IsomerConfig) -> None:
    """Reject unsupported backend-specific option keys for the RDKit isomer backend."""
    if config.options:
        unknown = ", ".join(repr(k) for k in sorted(config.options))
        raise ConfigurationError(
            f"RDKit isomer backend does not accept backend options; "
            f"unknown option key(s): {unknown}."
        )


def _main_is_spawn_safe() -> bool:
    """Return True when ``__main__`` is backed by a real script file safe for ``spawn``."""
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    return isinstance(main_file, str) and os.path.isfile(main_file)


def _resolve_parallel(config: IsomerConfig, n_species: int) -> bool:
    """Resolve ``config.parallel`` (``True``/``False``/``'auto'``) to a concrete boolean."""
    if config.parallel is False:
        return False
    if config.parallel is True:
        return True
    if mp.current_process().daemon or not _main_is_spawn_safe():
        return False
    return (
        resolve_embedding_workers(
            config.parallel_workers,
            n_species,
            threads_per_worker=config.threads,
        )
        > 1
    )


def _extract_conformer(mol: Chem.Mol, conf_id: int, conf_name: str) -> Chem.Mol:
    """Return a standalone single-conformer copy of ``mol`` with normalized conformer ID 0."""
    single = Chem.Mol(mol, False, conf_id)
    single.GetConformer().SetId(0)
    single.SetProp("_Name", conf_name)
    set_mol_id(single, conf_name)
    return single


def _emit_isomer_event(on_event: EventSink | None, event: RunEvent) -> None:
    if on_event is None:
        return
    try:
        on_event(event)
    except Exception:
        logger.debug("RDKit isomer event sink raised; ignoring.", exc_info=True)


def _read_input_records(
    path: Path,
    *,
    on_event: EventSink | None = None,
) -> tuple[list[MolRecord], int]:
    """Read a ``.smi`` or ``.sdf`` input file into :class:`MolRecord` entries and skipped count."""
    fmt = detect_input_format(path)
    skipped_items: list[tuple[str, str]] = []
    records: list[MolRecord] = []

    if fmt == "smi":
        idx = 0
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    logger.warning(
                        "Skipping malformed SMILES line %d (expected 'SMILES ID'): %r",
                        line_no,
                        stripped,
                    )
                    skipped_items.append((f"line_{line_no}", "malformed SMILES line"))
                    continue
                smiles, rec_name = parts[0], parts[1]
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    logger.warning(
                        "Skipping molecule %r (line %d): failed to parse %r.",
                        rec_name,
                        line_no,
                        smiles,
                    )
                    skipped_items.append((rec_name, "failed to parse SMILES"))
                    continue
                mol.SetProp("_Name", rec_name)
                records.append(MolRecord(mol=mol, name=rec_name, index=idx))
                idx += 1
    else:
        classified = classify_sdf(path, keep=("implicit_hydrogens", "no_conformer"))
        for skipped in classified.skipped:
            logger.warning(
                "Skipping SDF record %d (%r): %s.",
                skipped.index,
                skipped.name,
                skipped.reason,
            )
            skipped_items.append((skipped.name or f"record_{skipped.index}", skipped.reason))
        records = classified.kept

    n_skipped = len(skipped_items)
    if on_event is not None and n_skipped > 0:
        total_read = len(records) + n_skipped
        for done_skipped, (item_id, reason) in enumerate(skipped_items, start=1):
            _emit_isomer_event(
                on_event,
                ItemProgressEvent(
                    stage=StageId.ISOMERS,
                    completed=done_skipped,
                    total=total_read,
                    succeeded=0,
                    failed=0,
                    skipped=done_skipped,
                    current_id=item_id,
                    detail=reason,
                ),
            )
    return records, n_skipped


class RDKitIsomerBackend:
    """In-memory-first RDKit stereoisomer enumeration and ETKDGv3 conformer backend."""

    name: str = "rdkit"

    def preflight(self, config: IsomerConfig) -> None:
        """Validate RDKit backend options (RDKit itself is a core dependency)."""
        _validate_rdkit_options(config)

    def _expand_species(
        self,
        records: Sequence[MolRecord],
        config: IsomerConfig,
    ) -> list[tuple[Chem.Mol, str]]:
        """Prepare ``(mol, '<species>_<isomer>')`` pairs for embedding."""
        species: list[tuple[Chem.Mol, str]] = []
        for rec in records:
            base_name = rec.name.strip() or record_name(rec.mol, fallback=f"mol_{rec.index}")
            if has_dummy_atoms(rec.mol):
                logger.warning(
                    "Skipping molecule %r: contains a dummy atom (atomic number 0).",
                    base_name,
                )
                continue

            mol = Chem.Mol(rec.mol)
            if mol.GetNumConformers() > 0 and mol.GetConformer().Is3D():
                assign_pnictogen_tags(mol)

            if config.enumerate_stereo:
                isomers = enumerate_stereoisomers(mol, name=base_name, remove_enantiomers=True)
                for iso_idx, isomer in enumerate(isomers):
                    species.append((isomer, f"{base_name}_{iso_idx}"))
            else:
                unspecified = count_unspecified_stereo(mol)
                if unspecified:
                    logger.warning(
                        "%r has %d unspecified stereo element(s) with stereoisomer enumeration "
                        "disabled; conformers may mix configurations.",
                        base_name,
                        unspecified,
                    )
                species.append((mol, f"{base_name}_0"))
        return species

    def _generate_iter(
        self,
        records: Sequence[MolRecord],
        config: IsomerConfig,
        *,
        rmsd_tol: float,
        on_event: EventSink | None,
    ) -> Iterator[MolRecord]:
        if not records:
            return

        if config.enumerate_stereo:
            logger.info("Enumerating stereoisomers and deduplicating enantiomers...")
        species = self._expand_species(records, config)
        if not species:
            return

        logger.info("Embedding 3D conformers for %d species...", len(species))
        use_parallel = _resolve_parallel(config, len(species))
        embedded = embed_molecules(
            species,
            max_confs=config.max_conformers,
            rmsd_tol=rmsd_tol,
            threads=config.threads,
            parallel=use_parallel,
            parallel_threshold=config.parallel_threshold,
            parallel_workers=config.parallel_workers,
            random_seed=config.random_seed,
            embed_timeout_s=config.embed_timeout_s,
            on_event=on_event,
        )
        for out_idx, (mol_h, conf_id, conf_name) in enumerate(embedded):
            single = _extract_conformer(mol_h, conf_id, conf_name)
            yield MolRecord(mol=single, name=conf_name, index=out_idx)

    def generate(
        self,
        records: Sequence[MolRecord],
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
        on_event: EventSink | None = None,
    ) -> Iterator[MolRecord]:
        """Enumerate stereoisomers and embed/clash-relieve 3D conformers in memory."""
        self.preflight(config)
        return self._generate_iter(records, config, rmsd_tol=rmsd_tol, on_event=on_event)

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
        on_event: EventSink | None = None,
    ) -> Path:
        """Read ``.smi`` or ``.sdf`` input, generate 3D conformers, and write SDF atomically."""
        self.preflight(config)
        src = Path(input_path)
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        records, n_read_skipped = _read_input_records(src, on_event=on_event)
        forwarded_event: EventSink | None = on_event
        if on_event is not None and n_read_skipped > 0:

            def _offset_event(ev: RunEvent) -> None:
                if isinstance(ev, ItemProgressEvent) and ev.stage is StageId.ISOMERS:
                    on_event(
                        ItemProgressEvent(
                            stage=ev.stage,
                            completed=ev.completed + n_read_skipped,
                            total=ev.total + n_read_skipped,
                            succeeded=ev.succeeded,
                            failed=ev.failed,
                            skipped=ev.skipped + n_read_skipped,
                            n_transition_states=ev.n_transition_states,
                            current_id=ev.current_id,
                            detail=ev.detail,
                        )
                    )
                else:
                    on_event(ev)

            forwarded_event = _offset_event
        return write_sdf_atomic(
            dst,
            (
                rec.mol
                for rec in self.generate(
                    records, config, rmsd_tol=rmsd_tol, on_event=forwarded_event
                )
            ),
        )


__all__ = ["RDKitIsomerBackend"]
