"""``RDKitSdfIsomer``: stereoisomer enumeration for SDF input.

The engine the factory reaches for the registry name ``rdkit_sdf``, including via
the ``rdkit`` + ``input_format="sdf"`` auto-selection.
"""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)
from tqdm import tqdm

from Auto3D.domain.clash_relief import relieve_clash
from Auto3D.domain.conformer_budget import calculate_conformer_count
from Auto3D.domain.embedding import embed_with_retry
from Auto3D.domain.stereo_check import _assign_pnictogen_tags
from Auto3D.domain.stereochemistry import (
    count_unspecified_stereo as _count_unspecified_stereo,
)
from Auto3D.domain.stereochemistry import (
    enantiomer_key,
)
from Auto3D.foundation.constants import MAX_STEREOISOMERS
from Auto3D.foundation.utils.logging_config import get_logger, should_disable_progress_bars
from Auto3D.foundation.utils.sdf_io import classify_records

logger = get_logger(__name__)


class RDKitSdfIsomer:
    """Enumerate stereoisomers and conformers from an SDF file.

    Preserves specified stereo centers and enumerates unspecified ones, so each
    output species has one definite configuration. Enantiomeric pairs are
    reduced to one representative -- the same rule the SMILES path applies via
    ``remove_enantiomers`` -- since mirror images are exactly degenerate under
    any reflection-invariant potential. Conformers are named
    ``<name>_<isomer>_<conformer>`` uniformly, including when there is only one
    isomer, so this path's own output has one consistent shape to parse -- the
    same shape the SMILES path emits, with or without ``enumerate_isomers``.
    The isomer component is what
    :func:`Auto3D.domain.id_mapping.decode_ids` relies on to rebuild
    ``<original>_<isomer>_<conformer>`` IDs after the pipeline's numeric-ID
    encoding step; :class:`~Auto3D.domain.ranking.ConformerRanker` groups on the
    leading component only, so it is unaffected by the isomer index.

    Args:
        sdf: Path to input SDF file.
        enumerated_sdf: Path for output SDF file.
        max_confs: Maximum conformers per stereoisomer. None for dynamic.
        threshold: RMSD threshold for duplicate removal (Å).
        n_threads: Number of CPU threads for parallelization.
        enumerate_isomers: Whether to enumerate unspecified stereocenters. When False,
            a molecule with unspecified stereo is embedded as-is and its
            conformers are a mixture of configurations; a warning says so.
    """

    def __init__(
        self,
        sdf: str,
        enumerated_sdf: str,
        max_confs: int | None,
        threshold: float,
        n_threads: int,
        enumerate_isomers: bool = True,
    ) -> None:
        self.sdf = sdf
        self.enumerated_sdf = enumerated_sdf
        self.n_conformers = max_confs
        self.threshold = threshold
        self.n_threads = n_threads
        self.enumerate_isomers = enumerate_isomers

    @staticmethod
    def count_unspecified_stereo(mol: Chem.Mol) -> int:
        """Count stereo elements the input leaves unspecified.

        Thin alias for :func:`Auto3D.domain.stereochemistry.count_unspecified_stereo`,
        which owns the predicate so this path and ``check_smi_format`` cannot
        drift apart on what counts as unspecified.
        """
        return _count_unspecified_stereo(mol)

    def stereoisomers(self, mol: Chem.Mol, name: str) -> list[Chem.Mol]:
        """Return the distinct configurations to embed for one input record.

        A 3D SDF whose centers are all specified yields exactly one entry, so
        this is a no-op for that input; only unspecified centers enumerate.
        """
        if not self.enumerate_isomers:
            unspecified = self.count_unspecified_stereo(mol)
            if unspecified:
                logger.warning(
                    f"{name!r} has {unspecified} unspecified stereo element(s) "
                    "and stereoisomer enumeration is disabled, so its conformers "
                    "will be a mixture of configurations. Enable isomer "
                    "enumeration to get one consistent species per configuration."
                )
            return [mol]

        opts = StereoEnumerationOptions(
            unique=True, maxIsomers=MAX_STEREOISOMERS, onlyUnassigned=True
        )
        isomers = list(EnumerateStereoisomers(mol, options=opts))
        if len(isomers) >= MAX_STEREOISOMERS:
            logger.warning(
                f"Stereoisomer enumeration hit the cap of {MAX_STEREOISOMERS} "
                f"for {name!r}; results may be truncated."
            )
        # Mirror images are exactly degenerate under any reflection-invariant
        # potential, so optimizing both spends half the budget for nothing and
        # leaves top_k choosing between them on numerical noise. The SMILES
        # path drops them in remove_enantiomers; this is the same rule, applied
        # to the enumerated list directly. Geometric isomers are NOT affected:
        # a reflection cannot change E/Z, so cis and trans keep distinct keys.
        deduplicated: list[Chem.Mol] = []
        seen: set[tuple[str, ...]] = set()
        for isomer in isomers:
            key = enantiomer_key(Chem.MolToSmiles(isomer))
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(isomer)
        # EnumerateStereoisomers returns an empty sequence for a molecule it
        # cannot enumerate; embedding the input unchanged beats dropping it.
        return deduplicated or [mol]

    def run(self) -> str:
        """Enumerate stereoisomers and conformers into the output SDF file.

        Reads through the shared :func:`~Auto3D.foundation.utils.sdf_io.classify_records`
        policy rather than its own ``SDMolSupplier`` loop and inline
        ``has_dummy_atoms`` check: an implicit-hydrogen record (a heavy-atom
        skeleton) and a conformerless one are both still legitimate input
        here -- this method calls ``Chem.AddHs`` and embeds every record it
        keeps regardless of what hydrogens or coordinates the input carried
        -- so both reasons are passed in ``keep``. Only an unparseable record
        and a dummy-atom one (an R-group placeholder -- not a species
        any caller can process) are still skipped, each logged once by
        :meth:`~Auto3D.foundation.utils.sdf_io.ClassifiedRecords.log_skipped`.

        Returns:
            Path to the enumerated SDF file.
        """
        classified = classify_records(self.sdf, keep=("implicit_hydrogens", "no_conformer"))
        classified.log_skipped()
        with Chem.SDWriter(self.enumerated_sdf) as writer:
            for mol in tqdm(classified.kept, disable=should_disable_progress_bars()):
                name = mol.GetProp("_Name")
                # RDKit's SDF parser perceives 3D carbon/tetrahedral stereocenters
                # but clears/ignores pyramidal trivalent P(III)/As(III) centers.
                # Tagging them from the 3D conformer preserves specified pnictogen
                # stereocenters instead of re-enumerating both epimers.
                if mol.GetNumConformers() > 0 and mol.GetConformer().Is3D():
                    _assign_pnictogen_tags(mol)
                for isomer_idx, isomer in enumerate(self.stereoisomers(mol, name)):
                    mol2 = Chem.AddHs(isomer)
                    if self.n_conformers is None:
                        # calculate_conformer_count counts on the heavy-atom
                        # graph, so the SDF path agrees with the SMILES path
                        # whatever hydrogen state each one passes in; see
                        # `_embed_single` in Auto3D.domain.embedding. AddHs is
                        # idempotent for a mol that already carries explicit Hs
                        # (3D SDFs read with removeHs=False).
                        n_conformers = calculate_conformer_count(mol2)
                    else:
                        n_conformers = self.n_conformers
                    embed_with_retry(
                        mol2,
                        n_conformers=n_conformers,
                        n_threads=self.n_threads,
                        prune_rms_thresh=self.threshold,
                    )
                    if mol2.GetNumConformers() == 0:
                        logger.warning(
                            f"Stereoisomer {isomer_idx} of {name!r} produced no "
                            "conformers; ETKDG could not embed it. This species "
                            "is absent from the output."
                        )
                        continue
                    # Three name components (species _ isomer _ conformer) match
                    # the SMILES path, whose consumers group on the first one.
                    n_written = 0
                    for conf_idx, conf in enumerate(mol2.GetConformers()):
                        if relieve_clash(mol2, conf.GetId()):
                            conf_name = f"{name}_{isomer_idx}_{conf_idx}"
                            mol2.SetProp("_Name", conf_name)
                            mol2.SetProp("ID", conf_name)
                            writer.write(mol2, confId=conf.GetId())
                            n_written += 1
                    if n_written == 0:
                        logger.warning(
                            f"Stereoisomer {isomer_idx} of {name!r} produced no "
                            "conformers after clash relief; this species is "
                            "absent from the output."
                        )
        return self.enumerated_sdf
