"""RDKit tautomer enumeration backend with transition-graph stereochemistry policy."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize

from Auto3D.domain.tautomer_stereo import apply_tautomer_stereo_policy
from Auto3D.foundation.config import TautomerConfig
from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name
from Auto3D.io.smi import iter_smi_records, write_smi_records

logger = get_logger(__name__)


class RDKitTautomerBackend:
    """RDKit ``TautomerEnumerator`` backend preserving route-justified stereochemistry."""

    name: str = "rdkit"

    def preflight(self, config: TautomerConfig) -> None:
        """Validate RDKit tautomer backend prerequisites (core dependency; always available)."""

    def enumerate(
        self,
        mol: Chem.Mol,
        config: TautomerConfig,
        *,
        name: str = "",
        expand_cleared_stereo: bool = False,
    ) -> list[Chem.Mol]:
        """Enumerate tautomers of ``mol`` and apply Auto3D's stereo-preservation policy."""
        del config  # RDKit TautomerEnumerator does not perform pKa normalization.
        enumerator = rdMolStandardize.TautomerEnumerator()
        enumerator.SetRemoveSp3Stereo(False)
        enumerator.SetRemoveBondStereo(False)

        label = name.strip() or record_name(mol) or str(Chem.MolToSmiles(mol))
        result = enumerator.Enumerate(mol)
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
            return apply_tautomer_stereo_policy(
                mol,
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
            return []

    def run_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        config: TautomerConfig,
        *,
        expand_cleared_stereo: bool = False,
    ) -> Path:
        """Read ``.smi`` input, enumerate tautomers, and write ``@tautN`` ``.smi`` atomically."""
        src = Path(input_path)
        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)

        output_records: list[tuple[str, str]] = []
        counters: dict[str, int] = defaultdict(int)
        used_ids: set[str] = set()

        for rec in iter_smi_records(src, on_malformed="skip"):
            mol = Chem.MolFromSmiles(rec.smiles)
            if mol is None:
                logger.warning(
                    "Skipping molecule %r (line %d): failed to parse %r.",
                    rec.name,
                    rec.line_no,
                    rec.smiles,
                )
                continue

            base = rec.name.strip()
            tautomers = self.enumerate(
                mol,
                config,
                name=base,
                expand_cleared_stereo=expand_cleared_stereo,
            )
            for taut in tautomers:
                smi = str(Chem.MolToSmiles(taut)).strip()
                counter = counters[base] + 1
                taut_id = f"{base}@taut{counter}"
                while taut_id in used_ids:
                    counter += 1
                    taut_id = f"{base}@taut{counter}"
                counters[base] = counter
                used_ids.add(taut_id)
                output_records.append((smi, taut_id))

        return write_smi_records(dst, output_records)
