"""OpenEye OEChem/OEQuacPac tautomer enumeration backend."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Final

from rdkit import Chem

from Auto3D.foundation.config import TautomerConfig
from Auto3D.foundation.events import EventSink, ItemProgressEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError, DependencyError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.smi import hash_taut_smi, iter_smi_records, write_smi_records

logger = get_logger(__name__)

_ALLOWED_OECHEM_OPTIONS: Final[frozenset[str]] = frozenset({"pka_norm"})


def _import_openeye_tautomer() -> tuple[Any, Any]:
    """Import optional OpenEye ``oechem`` and ``oequacpac`` modules on demand."""
    try:
        from openeye import oechem, oequacpac
    except ImportError as exc:
        raise DependencyError(
            "OEChem tautomer backend requires OpenEye Toolkits, which are not installed.",
            package="openeye",
            install_hint="Install OpenEye Toolkits or use backend='rdkit'.",
        ) from exc
    return oechem, oequacpac


def _resolve_pka_norm(config: TautomerConfig) -> bool:
    """Validate ``config.options`` and return the boolean ``pka_norm`` flag."""
    unknown = sorted(set(config.options) - _ALLOWED_OECHEM_OPTIONS)
    if unknown:
        keys = ", ".join(repr(k) for k in unknown)
        allowed = ", ".join(repr(k) for k in sorted(_ALLOWED_OECHEM_OPTIONS))
        raise ConfigurationError(
            f"OEChem tautomer backend received unknown option key(s): {keys}. "
            f"Allowed options: {allowed}."
        )
    pka_norm: object = config.options.get("pka_norm", True)
    if not isinstance(pka_norm, bool):
        raise ConfigurationError(
            f"OEChem tautomer option 'pka_norm' must be a bool, got {pka_norm!r}."
        )
    return pka_norm


def _emit_tautomer_progress(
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
                stage=StageId.TAUTOMERS,
                completed=completed,
                total=total,
                succeeded=succeeded,
                failed=failed,
                current_id=current_id,
                detail=detail,
            )
        )
    except Exception:
        logger.debug("OEChem tautomer event sink raised; ignoring.", exc_info=True)


def _canonicalize_smiles(smiles: str) -> str | None:
    """Parse ``smiles`` with RDKit, strip removable explicit Hs, and return canonical SMILES."""
    rd_mol = Chem.MolFromSmiles(smiles)
    if rd_mol is None:
        return None
    clean = Chem.RemoveHs(rd_mol)
    return str(Chem.MolToSmiles(clean, isomericSmiles=True))


class OEChemTautomerBackend:
    """OpenEye ``OEGetReasonableTautomers`` backend with optional pH ~7.4 pKa normalization."""

    name: str = "oechem"

    def preflight(self, config: TautomerConfig) -> None:
        """Verify OEChem options, OpenEye toolkit import, and license availability."""
        _resolve_pka_norm(config)
        _oechem, oequacpac = _import_openeye_tautomer()
        if not os.environ.get("OE_LICENSE", "").strip():
            raise DependencyError(
                "OEChem tautomer backend requires the OE_LICENSE environment variable.",
                package="openeye",
                install_hint=(
                    "Set OE_LICENSE to your OpenEye license file path, or use backend='rdkit'."
                ),
            )
        is_licensed = getattr(oequacpac, "OEQuacPacIsLicensed", None)
        if callable(is_licensed) and not is_licensed():
            raise DependencyError(
                "OpenEye QuacPac is not licensed (OEQuacPacIsLicensed() returned False).",
                package="openeye",
                install_hint=(
                    "Verify that OE_LICENSE points to a valid, unexpired OpenEye QuacPac license, "
                    "or use backend='rdkit'."
                ),
            )

    def enumerate(
        self,
        mol: Chem.Mol,
        config: TautomerConfig,
        *,
        name: str = "",
        expand_cleared_stereo: bool = False,
        on_event: EventSink | None = None,
    ) -> list[Chem.Mol]:
        """Enumerate reasonable tautomers of ``mol`` via OEQuacPac."""
        self.preflight(config)
        pka_norm = _resolve_pka_norm(config)
        oechem, oequacpac = _import_openeye_tautomer()
        if expand_cleared_stereo:
            logger.warning(
                "The oechem tautomer backend applies no stereo policy; expand_cleared_stereo "
                "has no effect and OEChem outputs are returned unchanged."
            )

        work = Chem.RemoveHs(mol)
        input_smi = str(Chem.MolToSmiles(work, isomericSmiles=True))
        label = name.strip() or input_smi
        oe_mol = oechem.OEGraphMol()
        if not oechem.OESmilesToMol(oe_mol, input_smi):
            logger.warning("OEChem failed to parse %r (%r).", label, input_smi)
            _emit_tautomer_progress(
                on_event,
                completed=1,
                total=1,
                succeeded=0,
                failed=1,
                current_id=label,
                detail="OEChem failed to parse SMILES",
            )
            return []

        taut_opts = oequacpac.OETautomerOptions()
        oe_tautomers: list[tuple[str, Chem.Mol]] = []
        for taut in oequacpac.OEGetReasonableTautomers(oe_mol, taut_opts, pka_norm):
            taut_smi = str(oechem.OEMolToSmiles(taut))
            rd_mol = Chem.MolFromSmiles(taut_smi)
            if rd_mol is None:
                logger.warning("RDKit could not parse OEChem tautomer %r.", taut_smi)
                continue
            clean = Chem.RemoveHs(rd_mol)
            canonical = str(Chem.MolToSmiles(clean, isomericSmiles=True))
            oe_tautomers.append((canonical, clean))

        results: list[Chem.Mol] = []
        seen_smiles: set[str] = set()
        if oe_tautomers:
            if not pka_norm:
                seen_smiles.add(input_smi)
                results.append(Chem.Mol(work))
            for canonical, clean in oe_tautomers:
                if canonical in seen_smiles:
                    continue
                seen_smiles.add(canonical)
                results.append(clean)

        _emit_tautomer_progress(
            on_event,
            completed=1,
            total=1,
            succeeded=1 if results else 0,
            failed=0 if results else 1,
            current_id=label,
            detail=f"{len(results)} tautomer(s)" if results else "no tautomers generated",
        )
        return results

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: TautomerConfig,
        *,
        expand_cleared_stereo: bool = False,
        on_event: EventSink | None = None,
    ) -> Path:
        """Enumerate tautomers from ``input_path`` into an atomic ``@tautN`` ``.smi`` output."""
        self.preflight(config)
        pka_norm = _resolve_pka_norm(config)
        oechem, oequacpac = _import_openeye_tautomer()
        if expand_cleared_stereo:
            logger.warning(
                "The oechem tautomer backend applies no stereo policy; expand_cleared_stereo "
                "has no effect and OEChem outputs are written unchanged."
            )

        src = Path(input_path)
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        total = (
            sum(1 for _ in iter_smi_records(src, on_malformed="skip"))
            if on_event is not None
            else 0
        )
        completed = 0
        succeeded = 0
        failed = 0
        seen_by_name: dict[str, set[str]] = defaultdict(set)
        dedup_records: list[tuple[str, str]] = []

        with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".oetaut_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            raw_out = tmp_root / "raw.smi"

            ifs = oechem.oemolistream()
            ofs = oechem.oemolostream()
            if not ifs.open(str(src)):
                raise OSError(f"OpenEye failed to open input stream {str(src)!r}.")
            if not ofs.open(str(raw_out)):
                ifs.close()
                raise OSError(f"OpenEye failed to open output stream {str(raw_out)!r}.")
            taut_opts = oequacpac.OETautomerOptions()
            try:
                for mol in ifs.GetOEGraphMols():
                    raw_title = str(mol.GetTitle()).strip() if hasattr(mol, "GetTitle") else ""
                    mol_title = raw_title or f"mol_{completed}"
                    oe_tautomers: list[str] = []
                    for tautomer in oequacpac.OEGetReasonableTautomers(mol, taut_opts, pka_norm):
                        oechem.OEWriteMolecule(ofs, tautomer)
                        raw_taut_smi = str(oechem.OEMolToSmiles(tautomer))
                        canon_taut = _canonicalize_smiles(raw_taut_smi)
                        if canon_taut is None:
                            logger.warning(
                                "RDKit could not parse OEChem tautomer %r for %r.",
                                raw_taut_smi,
                                mol_title,
                            )
                            continue
                        oe_tautomers.append(canon_taut)

                    completed += 1
                    if not oe_tautomers:
                        failed += 1
                        detail = "no tautomers generated"
                    else:
                        candidates: list[str] = []
                        if not pka_norm:
                            raw_in_smi = str(oechem.OEMolToSmiles(mol))
                            canon_in = _canonicalize_smiles(raw_in_smi)
                            if canon_in is not None:
                                candidates.append(canon_in)
                            else:
                                logger.warning(
                                    "RDKit could not parse input molecule %r (%r).",
                                    mol_title,
                                    raw_in_smi,
                                )
                        candidates.extend(oe_tautomers)
                        mol_seen = seen_by_name[mol_title]
                        mol_unique = 0
                        for smi in candidates:
                            if smi in mol_seen:
                                continue
                            mol_seen.add(smi)
                            dedup_records.append((smi, mol_title))
                            mol_unique += 1
                        succeeded += 1
                        detail = f"{mol_unique} tautomer(s)"
                    _emit_tautomer_progress(
                        on_event,
                        completed=completed,
                        total=max(total, completed),
                        succeeded=succeeded,
                        failed=failed,
                        current_id=mol_title,
                        detail=detail,
                    )
            finally:
                ofs.close()
                ifs.close()

            dedup_out = tmp_root / "dedup.smi"
            write_smi_records(dedup_out, dedup_records)
            return hash_taut_smi(dedup_out, dst)


__all__ = ["OEChemTautomerBackend"]
