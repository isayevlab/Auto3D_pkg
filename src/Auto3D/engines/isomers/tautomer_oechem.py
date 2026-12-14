"""OpenEye OEChem/OEQuacPac tautomer enumeration backend."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Final

from rdkit import Chem

from Auto3D.foundation.config import TautomerConfig
from Auto3D.foundation.events import EventSink, ItemProgressEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError, DependencyError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.smi import combine_smi, hash_taut_smi, iter_smi_records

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


class OEChemTautomerBackend:
    """OpenEye ``OEGetReasonableTautomers`` backend with optional pH ~7.4 pKa normalization."""

    name: str = "oechem"

    def preflight(self, config: TautomerConfig) -> None:
        """Verify OEChem options, OpenEye toolkit import, and ``OE_LICENSE`` availability."""
        _resolve_pka_norm(config)
        _import_openeye_tautomer()
        if not os.environ.get("OE_LICENSE", "").strip():
            raise DependencyError(
                "OEChem tautomer backend requires the OE_LICENSE environment variable.",
                package="openeye",
                install_hint=(
                    "Set OE_LICENSE to your OpenEye license file path, or use backend='rdkit'."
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

        input_smi = str(Chem.MolToSmiles(mol, isomericSmiles=True))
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
        results: list[Chem.Mol] = []
        seen_smiles: set[str] = set()
        if not pka_norm:
            canonical_in = str(Chem.MolToSmiles(mol))
            seen_smiles.add(canonical_in)
            results.append(Chem.Mol(mol))

        for taut in oequacpac.OEGetReasonableTautomers(oe_mol, taut_opts, pka_norm):
            taut_smi = str(oechem.OEMolToSmiles(taut))
            rd_mol = Chem.MolFromSmiles(taut_smi)
            if rd_mol is None:
                logger.warning("RDKit could not parse OEChem tautomer %r.", taut_smi)
                continue
            canonical = str(Chem.MolToSmiles(rd_mol))
            if canonical in seen_smiles:
                continue
            seen_smiles.add(canonical)
            results.append(rd_mol)

        _emit_tautomer_progress(
            on_event,
            completed=1,
            total=1,
            succeeded=1 if results else 0,
            failed=0 if results else 1,
            current_id=label,
            detail=f"{len(results)} tautomer(s)",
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

        with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".oetaut_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            raw_out = tmp_root / "raw.smi"

            ifs = oechem.oemolistream()
            ofs = oechem.oemolostream()
            ifs.open(str(src))
            ofs.open(str(raw_out))
            taut_opts = oequacpac.OETautomerOptions()
            try:
                for mol in ifs.GetOEGraphMols():
                    mol_title = str(mol.GetTitle()) if hasattr(mol, "GetTitle") else ""
                    n_tauts = 0
                    for tautomer in oequacpac.OEGetReasonableTautomers(mol, taut_opts, pka_norm):
                        oechem.OEWriteMolecule(ofs, tautomer)
                        n_tauts += 1
                    completed += 1
                    if n_tauts > 0 or not pka_norm:
                        succeeded += 1
                        detail = f"{n_tauts} tautomer(s)"
                    else:
                        failed += 1
                        detail = "no tautomers generated"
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

            if not pka_norm:
                merged = tmp_root / "merged.smi"
                combine_smi([src, raw_out], merged)
                final_source = merged
            else:
                final_source = raw_out

            return hash_taut_smi(final_source, dst)


__all__ = ["OEChemTautomerBackend"]
