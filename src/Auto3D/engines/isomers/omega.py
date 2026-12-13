"""OpenEye Omega/Flipper isomer generation.

The engine the factory reaches for the registry name ``omega`` -- hence the module
name, which matches the registry rather than the vendor package. A module named
``openeye.py`` importing ``from openeye import ...`` resolves correctly under
absolute imports but reads as a shadowing bug every time.

OpenEye is optional and unlisted as a dependency (detected at runtime), so the
import below is guarded and the names are used only at call time.
"""

from __future__ import annotations

import contextlib
import os
import re
from pathlib import Path

from tqdm import tqdm

from Auto3D.domain.stereochemistry import remove_enantiomers
from Auto3D.domain.stereochemistry_smiles import amend_configuration_w
from Auto3D.foundation.exceptions import ConfigurationError, FileFormatError
from Auto3D.foundation.utils.logging_config import get_logger, should_disable_progress_bars

try:
    from openeye import oechem, oeomega
except ImportError:
    pass

logger = get_logger(__name__)

#: Matches a title already carrying a trailing ``_<digits>`` isomer index:
#: the ``enumerate_isomers`` branch's premise is that
#: ``OEFlipperOptions.SetWarts(True)`` (below) always gives each enumerated
#: isomer one, by the time ``remove_enantiomers`` has rewritten the title a
#: second time -- but neither is re-verified anywhere downstream, so a
#: molecule that reaches the main loop without one would otherwise get only
#: a conformer index (one trailing integer group, not the two
#: ``species_id`` requires), silently reproducing the per-conformer-group
#: defect also fixed for the non-enumerating paths.
_TRAILING_ISOMER_INDEX_RE = re.compile(r"_\d+$")


def oe_flipper(input_f: str, out: str) -> None:
    """Enumerate stereoisomers using OpenEye Flipper."""
    ifs = oechem.oemolistream()
    ifs.open(input_f)
    ofs = oechem.oemolostream()
    ofs.open(out)

    flipperOpts = oeomega.OEFlipperOptions()
    flipperOpts.SetWarts(True)
    flipperOpts.SetMaxCenters(12)
    # Parity with RDKit / domain.stereo_check: trivalent amine nitrogens
    # invert freely at room temperature and are not enumerated as stereocenters.
    flipperOpts.SetEnumNitrogen(False)
    flipperOpts.SetEnumBridgehead(True)
    flipperOpts.SetEnumEZ(False)
    flipperOpts.SetEnumRS(False)
    try:
        for mol in ifs.GetOEMols():
            for enantiomer in oeomega.OEFlipper(mol.GetActive(), flipperOpts):
                enantiomer = oechem.OEMol(enantiomer)
                oechem.OEWriteMolecule(ofs, enantiomer)
    finally:
        ofs.close()
        ifs.close()


def oe_isomer(
    mode: str,
    input_f: str,
    smiles_enumerated: str,
    smiles_reduced: str,
    smiles_hashed: str,
    output: str,
    max_confs: int | None,
    threshold: float,
    enumerate_isomers: bool = True,
) -> int:
    """Generate R/S, cis/trans isomers and conformers using OpenEye Omega.

    The OpenEye toolkit's application-options machinery writes ``oeomega_*``
    and ``flipper_*`` logfiles into the **process working directory**, which
    for an ordinary ``cd ~/project && auto3d run mols.smi`` is the user's own
    directory. ``job_layout.housekeeping`` would otherwise sweep those names
    out of the cwd and into the run's ``verbose`` folder, which is tarred and
    then deleted -- destroying a user file named ``oeomega_settings.txt`` in
    the cwd. The fix is on this side rather than on the
    sweep's: the OpenEye section below runs with the working directory set to
    the directory this call already owns (``output``'s parent, i.e. the
    per-chunk directory Auto3D created for this job), so the logfiles land
    there and ``housekeeping`` collects them with the rest of the chunk's
    metadata.

    Every path argument is made absolute first, because a relative one would
    otherwise be resolved against that new working directory. The change is
    invisible to callers: the pipeline already passes absolute paths derived
    from ``create_chunk_meta_names``.

    Args:
        mode: Omega mode ('classic', 'macrocycle', 'dense', 'pose', 'rocs', 'fast_rocs').
        input_f: Path to input SMI or SDF file.
        smiles_enumerated: Path for enumerated stereoisomers.
        smiles_reduced: Path for reduced isomers (no enantiomers).
        smiles_hashed: Path for hashed SMILES IDs.
        output: Path for output SDF file. Its parent directory is where the
            OpenEye logfiles are written, and must exist.
        max_confs: Maximum conformers per molecule. None for default (1000).
        threshold: RMSD threshold for duplicate removal.
        enumerate_isomers: Whether to enumerate stereoisomers.

    Returns:
        0 on success.
    """
    input_f = os.path.abspath(input_f)
    smiles_enumerated = os.path.abspath(smiles_enumerated)
    smiles_reduced = os.path.abspath(smiles_reduced)
    smiles_hashed = os.path.abspath(smiles_hashed)
    output = os.path.abspath(output)

    with contextlib.chdir(os.path.dirname(output)):
        return _oe_isomer_in_owned_cwd(
            mode,
            input_f,
            smiles_enumerated,
            smiles_reduced,
            smiles_hashed,
            output,
            max_confs,
            threshold,
            enumerate_isomers,
        )


def _oe_isomer_in_owned_cwd(
    mode: str,
    input_f: str,
    smiles_enumerated: str,
    smiles_reduced: str,
    smiles_hashed: str,
    output: str,
    max_confs: int | None,
    threshold: float,
    enumerate_isomers: bool = True,
) -> int:
    """Body of :func:`oe_isomer`, run with the cwd set to a directory we own.

    Split out only so the ``chdir`` wrapper above stays readable; every path
    reaching this function is already absolute. Do not call it directly --
    doing so puts the OpenEye logfiles back in the caller's cwd.
    """
    input_format = Path(input_f).suffix[1:].strip().casefold()
    if max_confs is None:
        max_confs = 1000

    match mode:
        case "classic":
            omegaOpts = oeomega.OEOmegaOptions()
        case "dense":
            omegaOpts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_Dense)
        case "pose":
            omegaOpts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_Pose)
        case "rocs":
            omegaOpts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_ROCS)
        case "fast_rocs":
            omegaOpts = oeomega.OEOmegaOptions(oeomega.OEOmegaSampling_FastROCS)
        case "macrocycle":
            omegaOpts = oeomega.OEMacrocycleOmegaOptions()
        case _:
            raise ConfigurationError(
                "mode must be one of 'classic', 'dense', 'pose', 'rocs', 'fast_rocs', "
                f"'macrocycle', but received {mode!r}."
            )
    omegaOpts.SetParameterVisibility(oechem.OEParamVisibility_Hidden)
    omegaOpts.SetParameterVisibility("-rms", oechem.OEParamVisibility_Simple)
    omegaOpts.SetParameterVisibility("-ewindow", oechem.OEParamVisibility_Simple)
    omegaOpts.SetParameterVisibility("-maxconfs", oechem.OEParamVisibility_Simple)

    if mode == "macrocycle":
        omegaOpts.SetIterCycleSize(1000)
        omegaOpts.SetMaxIter(2000)
        omegaOpts.SetMaxConfs(max_confs)
        omegaOpts.SetEnergyWindow(999)
    else:
        # Only override RMS threshold in classic mode; dense/pose/rocs/fast_rocs
        # carry their own sampling-preset RMS semantics and must not be
        # clobbered with a hardcoded SetRMSRange or misdirected SetFixRMS.
        if mode == "classic":
            omegaOpts.SetRMSThreshold(threshold)
        omegaOpts.SetStrictStereo(False)
        omegaOpts.SetWarts(True)
        omegaOpts.SetMaxConfs(max_confs)
        omegaOpts.SetEnergyWindow(999)
    # dense, pose, rocs, fast_rocs modes use the default parameters from OEOMEGA:
    # https://docs.eyesopen.com/toolkits/python/omegatk/OEConfGenConstants/OEOmegaSampling.html
    opts = oechem.OESimpleAppOptions(
        omegaOpts, "Omega", oechem.OEFileStringType_Mol, oechem.OEFileStringType_Mol3D
    )

    omegaOpts.UpdateValues(opts)
    if mode == "macrocycle":
        omega = oeomega.OEMacrocycleOmega(omegaOpts)
    else:
        omega = oeomega.OEOmega(omegaOpts)
    if input_format == "smi":
        if enumerate_isomers:
            logger.info("Enumerating stereoisomers.")
            oe_flipper(input_f, smiles_enumerated)
            amend_configuration_w(smiles_enumerated)
            remove_enantiomers(smiles_enumerated, smiles_reduced)
            ifs = oechem.oemolistream()
            ifs.open(smiles_reduced)
            needs_isomer_index = False
        else:
            ifs = oechem.oemolistream()
            ifs.open(input_f)
            needs_isomer_index = True
    elif input_format == "sdf":
        if enumerate_isomers:
            logger.info("Enumerating stereoisomers.")
            flipped_sdf = str(Path(output).with_name(f"{Path(output).stem}_flipped.sdf"))
            oe_flipper(input_f, flipped_sdf)
            ifs = oechem.oemolistream()
            ifs.open(flipped_sdf)
            needs_isomer_index = False
        else:
            ifs = oechem.oemolistream()
            ifs.open(input_f)
            needs_isomer_index = True
    else:
        raise FileFormatError(
            f"Unsupported input format {input_format!r} for {input_f!r}; expected 'smi' or 'sdf'."
        )
    ofs = oechem.oemolostream()
    ofs.open(output)

    logger.info("Enumerating conformers.")
    try:
        for mol in tqdm(ifs.GetOEMols(), disable=should_disable_progress_bars()):
            # species_id's producer contract (domain.ranking) is
            # "<id>_<isomer>_<conformer>", two trailing integer groups appended
            # by every producer. A run with no enumeration --
            # enumerate_isomers=False on SMILES or SDF input -- has only one
            # isomer and so always needs an explicit "_0" appended
            # (needs_isomer_index True, unconditionally -- the input title may
            # itself end in digits for an unrelated reason, e.g. smiles2smi's
            # InChIKey-disambiguation suffix, so this is never skipped).
            # Flipper enumeration is supposed to supply the isomer index itself
            # (OEFlipperOptions.SetWarts above, reinforced by
            # remove_enantiomers's own re-indexing on the SMILES path), but
            # neither is re-verified here, so a title that reaches this point
            # WITHOUT one still gets "_0" -- checked, not assumed.
            if needs_isomer_index or not _TRAILING_ISOMER_INDEX_RE.search(mol.GetTitle()):
                mol.SetTitle(f"{mol.GetTitle()}_0")
            ret_code = omega.Build(mol)
            if ret_code == oeomega.OEOmegaReturnCode_Success:
                # The conformer index -- the contract's second component -- set
                # explicitly rather than left to Omega's own conformer warts
                # (SetWarts, above): those warts are armed only in the
                # non-macrocycle branch, so a macrocycle conformer had no
                # conformer index at all. Writing it here instead covers both
                # Omega variants (OEOmega and OEMacrocycleOmega) with the one
                # shared loop, regardless of which one built ``mol``.
                for i, conf in enumerate(mol.GetConfs()):
                    conf.SetTitle(f"{mol.GetTitle()}_{i}")
                oechem.OEWriteMolecule(ofs, mol)
            else:
                oechem.OEThrow.Warning(
                    "%s: %s" % (mol.GetTitle(), oeomega.OEGetOmegaError(ret_code))
                )
    finally:
        ofs.close()
        ifs.close()

    return 0
