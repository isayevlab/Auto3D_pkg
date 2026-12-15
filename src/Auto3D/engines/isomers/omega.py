"""OpenEye Omega/Flipper 3D stereoisomer and conformer generation backend."""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
import threading
from collections import defaultdict
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Final

from rdkit import Chem

from Auto3D.domain.properties import set_mol_id
from Auto3D.domain.stereo import deduplicate_enantiomers, enantiomer_key
from Auto3D.foundation.config import IsomerConfig
from Auto3D.foundation.constants import DEFAULT_RMSD_TOL
from Auto3D.foundation.events import EventSink, ItemProgressEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError, DependencyError
from Auto3D.foundation.fs import atomic_write_path
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import MolRecord, detect_input_format, record_name
from Auto3D.io.sdf import iter_sdf_raw_blocks, open_sdf, write_sdf_atomic
from Auto3D.io.smi import iter_smi_records, write_smi_records

logger = get_logger(__name__)

OMEGA_MODES: Final[frozenset[str]] = frozenset(
    {"classic", "dense", "pose", "rocs", "fast_rocs", "macrocycle"}
)
_ALLOWED_OMEGA_OPTIONS: Final[frozenset[str]] = frozenset({"omega_mode"})
_DEFAULT_MAX_CONFS: Final[int] = 1000
_TRAILING_ISOMER_INDEX_RE = re.compile(r"_\d+$")
_CHDIR_LOCK: Final[threading.Lock] = threading.Lock()


def _import_openeye() -> tuple[Any, Any]:
    """Import optional OpenEye ``oechem`` and ``oeomega`` modules on demand."""
    try:
        from openeye import oechem, oeomega
    except ImportError as exc:
        raise DependencyError(
            "Omega isomer backend requires OpenEye Toolkits, which are not installed.",
            package="openeye",
            install_hint="Install OpenEye Toolkits or use backend='rdkit'.",
        ) from exc
    return oechem, oeomega


def _validate_mode(mode: object) -> str:
    """Validate and normalize an Omega sampling mode."""
    if not isinstance(mode, str):
        choices = ", ".join(sorted(OMEGA_MODES))
        raise ConfigurationError(f"omega_mode must be one of {choices}, got {mode!r}.")
    normalized = mode.strip().lower()
    if normalized not in OMEGA_MODES:
        choices = ", ".join(sorted(OMEGA_MODES))
        raise ConfigurationError(f"omega_mode must be one of {choices}, got {mode!r}.")
    return normalized


def _resolve_omega_mode(config: IsomerConfig) -> str:
    """Validate ``config.options`` and return the normalized ``omega_mode``."""
    unknown = sorted(set(config.options) - _ALLOWED_OMEGA_OPTIONS)
    if unknown:
        keys = ", ".join(repr(k) for k in unknown)
        allowed = ", ".join(repr(k) for k in sorted(_ALLOWED_OMEGA_OPTIONS))
        raise ConfigurationError(
            f"Omega isomer backend received unknown option key(s): {keys}. "
            f"Allowed options: {allowed}."
        )
    raw_mode: object = config.options.get("omega_mode", "classic")
    return _validate_mode(raw_mode)


def _emit_isomer_progress(
    on_event: EventSink | None,
    *,
    completed: int,
    total: int,
    succeeded: int,
    failed: int,
    current_id: str,
    detail: str = "",
) -> None:
    if on_event is None:
        return
    try:
        on_event(
            ItemProgressEvent(
                stage=StageId.ISOMERS,
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                current_id=current_id,
                detail=detail,
            )
        )
    except Exception:
        logger.debug("Omega isomer event sink raised; ignoring.", exc_info=True)


def _build_omega(
    oechem: Any,
    oeomega: Any,
    mode: str,
    max_confs: int,
    rmsd_tol: float,
) -> Any:
    """Construct a configured ``OEOmega`` or ``OEMacrocycleOmega`` instance."""
    match mode:
        case "classic":
            omega_opts = oeomega.OEOmegaOptions()
        case "dense":
            omega_opts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_Dense)
        case "pose":
            omega_opts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_Pose)
        case "rocs":
            omega_opts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_ROCS)
        case "fast_rocs":
            omega_opts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_FastROCS)
        case "macrocycle":
            omega_opts = oeomega.OEMacrocycleOmegaOptions()
        case _:
            raise ConfigurationError(f"Unsupported omega_mode {mode!r}.")

    omega_opts.SetParameterVisibility(oechem.OEParamVisibility_Hidden)
    omega_opts.SetParameterVisibility("-rms", oechem.OEParamVisibility_Simple)
    omega_opts.SetParameterVisibility("-ewindow", oechem.OEParamVisibility_Simple)
    omega_opts.SetParameterVisibility("-maxconfs", oechem.OEParamVisibility_Simple)

    if mode == "macrocycle":
        omega_opts.SetIterCycleSize(1000)
        omega_opts.SetMaxIter(2000)
        omega_opts.SetMaxConfs(max_confs)
        omega_opts.SetEnergyWindow(999)
    else:
        if mode == "classic":
            omega_opts.SetRMSThreshold(rmsd_tol)
        omega_opts.SetStrictStereo(False)
        omega_opts.SetWarts(True)
        omega_opts.SetMaxConfs(max_confs)
        omega_opts.SetEnergyWindow(999)

    app_opts = oechem.OESimpleAppOptions(
        omega_opts,
        "Omega",
        oechem.OEFileStringType_Mol,
        oechem.OEFileStringType_Mol3D,
    )
    omega_opts.UpdateValues(app_opts)
    if mode == "macrocycle":
        return oeomega.OEMacrocycleOmega(omega_opts)
    return oeomega.OEOmega(omega_opts)


def _run_flipper(oechem: Any, oeomega: Any, input_abs: str, output_abs: str) -> None:
    """Enumerate stereoisomers with OpenEye Flipper, preserving ``<title>_<iso>`` naming."""
    ifs = oechem.oemolistream()
    ofs = oechem.oemolostream()
    if not ifs.open(input_abs):
        raise OSError(f"OpenEye failed to open input stream {input_abs!r}.")
    if not ofs.open(output_abs):
        ifs.close()
        raise OSError(f"OpenEye failed to open output stream {output_abs!r}.")

    flipper_opts = oeomega.OEFlipperOptions()
    flipper_opts.SetWarts(True)
    flipper_opts.SetMaxCenters(12)
    flipper_opts.SetEnumNitrogen(False)
    flipper_opts.SetEnumBridgehead(True)
    flipper_opts.SetEnumEZ(False)
    flipper_opts.SetEnumRS(False)
    try:
        for mol in ifs.GetOEMols():
            base_title = str(mol.GetTitle())
            for iso_idx, isomer in enumerate(oeomega.OEFlipper(mol.GetActive(), flipper_opts)):
                iso_mol = oechem.OEMol(isomer)
                iso_mol.SetTitle(f"{base_title}_{iso_idx}")
                oechem.OEWriteMolecule(ofs, iso_mol)
    finally:
        ofs.close()
        ifs.close()


def _deduplicate_enantiomers_smi(src_path: Path, dst_path: Path) -> None:
    """Drop enantiomeric SMILES duplicates per base species and re-index ``<base>_<iso>``."""
    groups: dict[str, list[str]] = defaultdict(list)
    for rec in iter_smi_records(src_path, on_malformed="skip"):
        base = rec.name.rsplit("_", 1)[0]
        groups[base].append(rec.smiles)

    reduced: list[tuple[str, str]] = []
    for base, smiles_list in groups.items():
        seen: set[tuple[str, ...]] = set()
        iso_idx = 0
        for smi in smiles_list:
            key = enantiomer_key(smi)
            if key in seen:
                continue
            seen.add(key)
            reduced.append((smi, f"{base}_{iso_idx}"))
            iso_idx += 1
    write_smi_records(dst_path, reduced)


def _deduplicate_enantiomers_sdf(src_path: Path, dst_path: Path) -> None:
    """Drop enantiomeric SDF duplicates per base species and re-index ``<base>_<iso>``."""
    groups: dict[str, list[Chem.Mol]] = defaultdict(list)
    with open_sdf(src_path, remove_hs=False) as supplier:
        for mol in supplier:
            if mol is None:
                continue
            base = record_name(mol).rsplit("_", 1)[0]
            groups[base].append(mol)

    reduced: list[Chem.Mol] = []
    for base, mols in groups.items():
        for iso_idx, kept in enumerate(deduplicate_enantiomers(mols)):
            kept.SetProp("_Name", f"{base}_{iso_idx}")
            reduced.append(kept)
    write_sdf_atomic(dst_path, reduced)


class OmegaIsomerBackend:
    """OpenEye Omega/Flipper stereoisomer and conformer backend."""

    name: str = "omega"

    def preflight(self, config: IsomerConfig) -> None:
        """Verify Omega options, OpenEye toolkit import, and license availability."""
        _resolve_omega_mode(config)
        _oechem, oeomega = _import_openeye()
        if not os.environ.get("OE_LICENSE", "").strip():
            raise DependencyError(
                "Omega isomer backend requires the OE_LICENSE environment variable.",
                package="openeye",
                install_hint=(
                    "Set OE_LICENSE to your OpenEye license file path, or use backend='rdkit'."
                ),
            )
        is_licensed = getattr(oeomega, "OEOmegaIsLicensed", None)
        if callable(is_licensed) and not is_licensed():
            raise DependencyError(
                "OpenEye Omega is not licensed (OEOmegaIsLicensed() returned False).",
                package="openeye",
                install_hint=(
                    "Verify that OE_LICENSE points to a valid, unexpired OpenEye Omega license, "
                    "or use backend='rdkit'."
                ),
            )

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
        on_event: EventSink | None = None,
    ) -> Path:
        """Run Flipper/Omega from ``input_path`` into ``output_path`` without polluting CWD."""
        self.preflight(config)
        oechem, oeomega = _import_openeye()

        src_abs = os.path.abspath(input_path)
        dst_abs = os.path.abspath(output_path)
        fmt = detect_input_format(src_abs)
        mode = _resolve_omega_mode(config)
        max_confs = _DEFAULT_MAX_CONFS if config.max_conformers is None else config.max_conformers
        work_dir = os.path.dirname(dst_abs) or "."
        os.makedirs(work_dir, exist_ok=True)

        with _CHDIR_LOCK, contextlib.chdir(work_dir):
            self._run_in_owned_cwd(
                oechem=oechem,
                oeomega=oeomega,
                src_abs=src_abs,
                dst_abs=dst_abs,
                work_dir=work_dir,
                fmt=fmt,
                mode=mode,
                max_confs=max_confs,
                rmsd_tol=rmsd_tol,
                enumerate_isomers=config.enumerate_stereo,
                on_event=on_event,
            )
        return Path(dst_abs)

    def _run_in_owned_cwd(
        self,
        *,
        oechem: Any,
        oeomega: Any,
        src_abs: str,
        dst_abs: str,
        work_dir: str,
        fmt: str,
        mode: str,
        max_confs: int,
        rmsd_tol: float,
        enumerate_isomers: bool,
        on_event: EventSink | None = None,
    ) -> None:
        omega = _build_omega(oechem, oeomega, mode, max_confs, rmsd_tol)
        with tempfile.TemporaryDirectory(dir=work_dir, prefix=".omega_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            if enumerate_isomers:
                logger.info("Enumerating stereoisomers with OpenEye Flipper...")
                flipped = tmp_root / f"flipped.{fmt}"
                reduced = tmp_root / f"reduced.{fmt}"
                _run_flipper(oechem, oeomega, src_abs, str(flipped))
                if fmt == "smi":
                    _deduplicate_enantiomers_smi(flipped, reduced)
                else:
                    _deduplicate_enantiomers_sdf(flipped, reduced)
                omega_source = str(reduced)
                needs_isomer_index = False
            else:
                omega_source = src_abs
                needs_isomer_index = True

            total = 0
            if on_event is not None:
                if fmt == "smi":
                    total = sum(1 for _ in iter_smi_records(omega_source, on_malformed="skip"))
                else:
                    total = sum(1 for _ in iter_sdf_raw_blocks(omega_source))

            completed = 0
            succeeded = 0
            failed = 0

            logger.info("Generating 3D conformers with OpenEye Omega (%s)...", mode)
            with atomic_write_path(dst_abs, suffix=".sdf") as tmp_out:
                ifs = oechem.oemolistream()
                ofs = oechem.oemolostream()
                if not ifs.open(omega_source):
                    raise OSError(f"OpenEye failed to open input stream {omega_source!r}.")
                if not ofs.open(str(tmp_out)):
                    ifs.close()
                    raise OSError(f"OpenEye failed to open output stream {str(tmp_out)!r}.")
                try:
                    for mol in ifs.GetOEMols():
                        title = str(mol.GetTitle())
                        if needs_isomer_index or not _TRAILING_ISOMER_INDEX_RE.search(title):
                            title = f"{title}_0"
                            mol.SetTitle(title)
                        ret_code = omega.Build(mol)
                        completed += 1
                        if ret_code == oeomega.OEOmegaReturnCode_Success:
                            n_confs = 0
                            for conf_idx, conf in enumerate(mol.GetConfs()):
                                conf.SetTitle(f"{title}_{conf_idx}")
                                n_confs += 1
                            oechem.OEWriteMolecule(ofs, mol)
                            succeeded += 1
                            _emit_isomer_progress(
                                on_event,
                                completed=completed,
                                total=max(total, completed),
                                succeeded=succeeded,
                                failed=failed,
                                current_id=title,
                                detail=f"{n_confs} conformer(s)",
                            )
                        else:
                            err_msg = str(oeomega.OEGetOmegaError(ret_code))
                            oechem.OEThrow.Warning(f"{title}: {err_msg}")
                            failed += 1
                            _emit_isomer_progress(
                                on_event,
                                completed=completed,
                                total=max(total, completed),
                                succeeded=succeeded,
                                failed=failed,
                                current_id=title,
                                detail=err_msg,
                            )
                finally:
                    ofs.close()
                    ifs.close()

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

        with tempfile.TemporaryDirectory(prefix="auto3d_omega_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            has_conformers = any(rec.mol.GetNumConformers() > 0 for rec in records)
            if has_conformers:
                in_path = tmp_root / "input.sdf"
                staged: list[Chem.Mol] = []
                for rec in records:
                    copy = Chem.Mol(rec.mol)
                    copy.SetProp(
                        "_Name",
                        rec.name.strip() or record_name(rec.mol, fallback=f"mol_{rec.index}"),
                    )
                    staged.append(copy)
                write_sdf_atomic(in_path, staged)
            else:
                in_path = tmp_root / "input.smi"
                smi_rows = [
                    (
                        str(Chem.MolToSmiles(rec.mol, isomericSmiles=True)),
                        rec.name.strip() or record_name(rec.mol, fallback=f"mol_{rec.index}"),
                    )
                    for rec in records
                ]
                write_smi_records(in_path, smi_rows)

            out_path = self.run_file(
                in_path,
                tmp_root / "output.sdf",
                config,
                rmsd_tol=rmsd_tol,
                on_event=on_event,
            )
            with open_sdf(out_path, remove_hs=False) as supplier:
                out_idx = 0
                for mol in supplier:
                    if mol is None:
                        continue
                    name = record_name(mol, fallback=f"mol_{out_idx}")
                    mol.SetProp("_Name", name)
                    set_mol_id(mol, name)
                    yield MolRecord(mol=mol, name=name, index=out_idx)
                    out_idx += 1

    def generate(
        self,
        records: Sequence[MolRecord],
        config: IsomerConfig,
        *,
        rmsd_tol: float = DEFAULT_RMSD_TOL,
        on_event: EventSink | None = None,
    ) -> Iterator[MolRecord]:
        """Generate 3D conformers for in-memory records via an isolated Omega staging directory."""
        self.preflight(config)
        return self._generate_iter(records, config, rmsd_tol=rmsd_tol, on_event=on_event)


__all__ = ["OMEGA_MODES", "OmegaIsomerBackend"]
