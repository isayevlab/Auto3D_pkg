"""RDKit SDF streaming, boundary tracking, chunking, reordering, and reconciliation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from rdkit import Chem

from Auto3D.foundation.fs import atomic_write_path
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import (
    UNPARSEABLE_RECORD_ID,
    ClassifiedRecords,
    SkipReason,
    classify_mols,
    detect_input_format,
    record_name,
    strip_taut_suffix,
)
from Auto3D.io.smi import iter_smi_records

logger = get_logger(__name__)


@contextmanager
def open_sdf(path: str | Path, *, remove_hs: bool = False) -> Iterator[Iterable[Chem.Mol | None]]:
    """Open an RDKit ``SDMolSupplier`` and deterministically release its file handle on exit.

    Yields an empty iterator for valid 0-byte SDF files so callers never crash with
    RDKit's ``OSError`` on empty inputs.
    """
    sdf_path = Path(path)
    if sdf_path.is_file() and sdf_path.stat().st_size == 0:
        yield iter(())
        return
    with Chem.SDMolSupplier(str(sdf_path), removeHs=remove_hs) as supplier:
        yield supplier


class SdfBoundaryTracker:
    """State machine detecting true ``$$$$`` record boundaries in SDF streams.

    Accepts ``$$$$`` as a record terminator only after ``M  END`` has closed the
    molblock AND the immediately preceding line is blank or ``M  END``, so a
    literal ``$$$$`` line inside an SD property value never splits a record.
    """

    __slots__ = ("_saw_m_end", "_ever_saw_m_end", "_prev_stripped", "_terminators_seen")

    def __init__(self) -> None:
        self._saw_m_end = False
        self._ever_saw_m_end = False
        self._prev_stripped: str | None = None
        self._terminators_seen = 0

    def reset(self) -> None:
        """Reset per-file boundary state before streaming a new SDF file."""
        self._saw_m_end = False
        self._prev_stripped = None

    @property
    def ever_saw_m_end(self) -> bool:
        """Whether any ``M  END`` line was observed across all fed lines."""
        return self._ever_saw_m_end

    @property
    def terminators_seen(self) -> int:
        """Total number of valid ``$$$$`` record boundaries accepted."""
        return self._terminators_seen

    def feed(self, line: str) -> bool:
        """Process one line; return True iff ``line`` terminates the current record."""
        stripped = line.strip()
        if stripped == "M  END":
            self._saw_m_end = True
            self._ever_saw_m_end = True
        is_boundary = (
            stripped == "$$$$" and self._saw_m_end and self._prev_stripped in ("", "M  END")
        )
        if is_boundary:
            self._saw_m_end = False
            self._terminators_seen += 1
        self._prev_stripped = stripped
        return is_boundary


def iter_sdf_raw_blocks(path: str | Path) -> Iterator[list[str]]:
    """Yield raw line blocks (one per record) from an SDF file using :class:`SdfBoundaryTracker`."""
    tracker = SdfBoundaryTracker()
    block: list[str] = []
    with Path(path).open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            block.append(line)
            if tracker.feed(line):
                yield block
                block = []

    if any(line.strip() for line in block):
        if not tracker.ever_saw_m_end:
            logger.warning(
                "SDF file %s contains no 'M  END' line, so no '$$$$' was accepted as a "
                "record terminator; keeping file as one unsplit block.",
                path,
            )
        else:
            logger.warning(
                "SDF file %s ends without a '$$$$' terminator; keeping trailing record.",
                path,
            )
        yield block


def split_sdf_blocks(path: str | Path, n_chunks: int) -> list[list[list[str]]]:
    """Distribute raw SDF blocks round-robin into up to ``n_chunks`` non-empty chunks."""
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}")
    buckets: list[list[list[str]]] = [[] for _ in range(n_chunks)]
    for idx, block in enumerate(iter_sdf_raw_blocks(path)):
        buckets[idx % n_chunks].append(block)
    return [bucket for bucket in buckets if bucket]


def classify_sdf(
    path: str | Path,
    *,
    keep: Collection[SkipReason] = (),
) -> ClassifiedRecords:
    """Read ``path`` once and partition its records into kept and skipped."""
    with open_sdf(path, remove_hs=False) as supplier:
        return classify_mols(supplier, keep=keep)


def write_sdf_atomic(path: str | Path, mols: Iterable[Chem.Mol]) -> Path:
    """Atomically write RDKit molecules to ``path`` via a sibling temporary file."""
    target = Path(path)
    with (
        atomic_write_path(target, suffix=".sdf") as tmp_path,
        Chem.SDWriter(str(tmp_path)) as writer,
    ):
        for mol in mols:
            writer.write(mol)
    return target


def reorder_sdf(sdf_path: str | Path, expected_ids: Sequence[str]) -> Path:
    """Atomically rewrite ``sdf_path`` ordered to match ``expected_ids``.

    Matches records by base ID (tautomer suffix stripped). Deduplicates repeated
    ``expected_ids`` and appends any unexpected output IDs at the end so no
    conformers are lost.
    """
    target = Path(sdf_path)
    id_mols: dict[str, list[Chem.Mol]] = defaultdict(list)
    discovery_order: list[str] = []

    with open_sdf(target, remove_hs=False) as supplier:
        for i, mol in enumerate(supplier):
            if mol is None:
                logger.warning("Skipping molecule at index %d: failed to parse", i)
                continue
            base_id = strip_taut_suffix(record_name(mol))
            if base_id not in id_mols:
                discovery_order.append(base_id)
            id_mols[base_id].append(mol)

    expected_set = set(expected_ids)
    ordered_ids = list(expected_ids)
    for mol_id in discovery_order:
        if mol_id not in expected_set:
            logger.warning(
                "Molecule ID %r in %s is absent from expected order; appending at end.",
                mol_id,
                target,
            )
            ordered_ids.append(mol_id)

    ordered_mols: list[Chem.Mol] = []
    written: set[str] = set()
    for mol_id in ordered_ids:
        if mol_id in written:
            continue
        written.add(mol_id)
        ordered_mols.extend(id_mols.get(mol_id, ()))

    return write_sdf_atomic(target, ordered_mols)


def read_source_ids(path: str | Path) -> list[str]:
    """Read expected molecule IDs in source order from a ``.smi`` or ``.sdf`` input file.

    Unparseable SDF records are retained as positional placeholders so
    reconciliation surfaces them as failures instead of silently omitting them.
    """
    fmt = detect_input_format(path)
    if fmt == "smi":
        return [rec.name for rec in iter_smi_records(path, on_malformed="skip")]

    ids: list[str] = []
    with open_sdf(path, remove_hs=False) as supplier:
        for i, mol in enumerate(supplier):
            if mol is None:
                logger.warning(
                    "Input SDF record at index %d could not be parsed; tracking as failure.",
                    i,
                )
                ids.append(UNPARSEABLE_RECORD_ID.format(index=i))
                continue
            ids.append(record_name(mol))
    return ids


def count_sdf_output(path: str | Path, *, strip_tautomers: bool = True) -> tuple[int, int]:
    """Return ``(n_unique_molecules, n_conformers)`` in ``path``, or ``(0, 0)`` if missing."""
    sdf_path = Path(path)
    if not sdf_path.exists():
        return (0, 0)

    ids: set[str] = set()
    n_conformers = 0
    with open_sdf(sdf_path, remove_hs=False) as supplier:
        for mol in supplier:
            if mol is None:
                continue
            n_conformers += 1
            name = record_name(mol)
            if strip_tautomers:
                name = strip_taut_suffix(name)
            ids.add(name)
    return (len(ids), n_conformers)


def reconcile_ids(
    expected_ids: Sequence[str],
    sdf_path: str | Path,
    *,
    strip_tautomers: bool = True,
) -> list[str]:
    """Return expected IDs absent from ``sdf_path`` in source order (deduplicated, O(N))."""
    present: set[str] = set()
    target = Path(sdf_path)
    if target.exists():
        with open_sdf(target, remove_hs=False) as supplier:
            for i, mol in enumerate(supplier):
                if mol is None:
                    logger.warning("Skipping output SDF record at index %d: failed to parse", i)
                    continue
                name = record_name(mol)
                if strip_tautomers:
                    name = strip_taut_suffix(name)
                present.add(name)

    missing: list[str] = []
    seen: set[str] = set()
    for mol_id in expected_ids:
        if mol_id not in present and mol_id not in seen:
            missing.append(mol_id)
            seen.add(mol_id)
    return missing
