"""OpenEye OEChem/OEQuacPac tautomer enumeration backend."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from rdkit import Chem

from Auto3D.foundation.config import TautomerConfig
from Auto3D.foundation.exceptions import DependencyError
from Auto3D.foundation.logging import get_logger
from Auto3D.io.smi import combine_smi, hash_taut_smi

logger = get_logger(__name__)


def _import_openeye_tautomer() -> tuple[Any, Any]:
    """Import optional OpenEye ``oechem`` and ``oequacpac`` modules on demand."""
    try:
        from openeye import oechem, oequacpac
    except ImportError as exc:
        raise DependencyError(
            "OEChem tautomer backend requires OpenEye Toolkits, which are not installed.",
            package="openeye",
            install_hint="Install OpenEye Toolkits or use engine='rdkit'.",
        ) from exc
    return oechem, oequacpac


class OEChemTautomerBackend:
    """OpenEye ``OEGetReasonableTautomers`` backend with optional pH ~7.4 pKa normalization."""

    name: str = "oechem"

    def preflight(self, config: TautomerConfig) -> None:
        """Verify OpenEye toolkit import and ``OE_LICENSE`` availability."""
        del config
        _import_openeye_tautomer()
        if not os.environ.get("OE_LICENSE", "").strip():
            raise DependencyError(
                "OEChem tautomer backend requires the OE_LICENSE environment variable.",
                package="openeye",
                install_hint=(
                    "Set OE_LICENSE to your OpenEye license file path, or use engine='rdkit'."
                ),
            )

    def enumerate(
        self,
        mol: Chem.Mol,
        config: TautomerConfig,
        *,
        name: str = "",
        expand_cleared_stereo: bool = False,
    ) -> list[Chem.Mol]:
        """Enumerate reasonable tautomers of ``mol`` via OEQuacPac."""
        self.preflight(config)
        oechem, oequacpac = _import_openeye_tautomer()
        if expand_cleared_stereo:
            logger.warning(
                "The oechem tautomer backend applies no stereo policy; expand_cleared_stereo "
                "has no effect and OEChem outputs are returned unchanged."
            )

        input_smi = str(Chem.MolToSmiles(mol, isomericSmiles=True))
        oe_mol = oechem.OEGraphMol()
        if not oechem.OESmilesToMol(oe_mol, input_smi):
            logger.warning("OEChem failed to parse %r (%r).", name or input_smi, input_smi)
            return []

        taut_opts = oequacpac.OETautomerOptions()
        results: list[Chem.Mol] = []
        seen_smiles: set[str] = set()
        if not config.pka_norm:
            canonical_in = str(Chem.MolToSmiles(mol))
            seen_smiles.add(canonical_in)
            results.append(Chem.Mol(mol))

        for taut in oequacpac.OEGetReasonableTautomers(oe_mol, taut_opts, config.pka_norm):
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
        return results

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: TautomerConfig,
        *,
        expand_cleared_stereo: bool = False,
    ) -> Path:
        """Enumerate tautomers from ``input_path`` into an atomic ``@tautN`` ``.smi`` output."""
        self.preflight(config)
        oechem, oequacpac = _import_openeye_tautomer()
        if expand_cleared_stereo:
            logger.warning(
                "The oechem tautomer backend applies no stereo policy; expand_cleared_stereo "
                "has no effect and OEChem outputs are written unchanged."
            )

        src = Path(input_path)
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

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
                    for tautomer in oequacpac.OEGetReasonableTautomers(
                        mol, taut_opts, config.pka_norm
                    ):
                        oechem.OEWriteMolecule(ofs, tautomer)
            finally:
                ofs.close()
                ifs.close()

            if not config.pka_norm:
                merged = tmp_root / "merged.smi"
                combine_smi([src, raw_out], merged)
                final_source = merged
            else:
                final_source = raw_out

            return hash_taut_smi(final_source, dst)
