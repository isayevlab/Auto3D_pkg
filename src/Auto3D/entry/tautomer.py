from __future__ import annotations

import math
import os
import re

import pandas as pd
from rdkit import Chem

from Auto3D.domain.convergence import (
    converged_or_unfiltered,
    thermo_succeeded_or_unfiltered,
)
from Auto3D.domain.energy import E_REL_KCAL_PROP, e_tot_hartree
from Auto3D.domain.multiplicity import resolve_multiplicity
from Auto3D.domain.stereo_check import formula_key
from Auto3D.entry.auto3D import main
from Auto3D.foundation.config import Auto3DOptions, require_selector
from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.utils.atomic_io import atomic_write_path
from Auto3D.foundation.utils.logging_config import get_logger
from Auto3D.foundation.utils.output_guard import check_output_overwrite
from Auto3D.foundation.utils.sdf_io import iter_conformer_records
from Auto3D.foundation.utils.smi_io import strip_taut_suffix

logger = get_logger(__name__)

__all__ = ["select_tautomers", "get_stable_tautomers"]

#: Extracts the ``@tautN`` tag from either ``id@tautN`` or
#: ``id@tautN_<isomer>_<conformer>`` before ``strip_taut_suffix`` removes it.
_TAUT_TAG_RE = re.compile(r"@taut\d+(?=(?:_\d+_\d+)?$)")


def _validate_tautomer_selector(k: int | None, window: float | None) -> None:
    """Validate tautomer selector bounds and mutual exclusivity up front.

    Rejects booleans, non-integer or ``< 1`` ``k``, non-finite or ``<= 0``
    ``window`` (checked via ``is not None`` so ``0.0`` and negative values
    raise a clear range error instead of falling through truthiness), both
    provided, and neither provided.
    """
    if isinstance(k, bool):
        raise ConfigurationError(f"tauto_k must be an integer >= 1 or None, got {k!r}")
    if isinstance(window, bool):
        raise ConfigurationError(f"tauto_window must be a positive number or None, got {window!r}")
    if k is not None and (not isinstance(k, int) or k < 1):
        raise ConfigurationError(f"tauto_k must be >= 1, got {k!r}")
    if window is not None and (
        not isinstance(window, (int, float)) or not math.isfinite(window) or window <= 0
    ):
        raise ConfigurationError(f"tauto_window must be > 0, got {window!r}")
    require_selector(k, window)


def _tautomer_identity(mol: Chem.Mol, raw_title: str) -> tuple[str, str]:
    """Return a distinct-tautomer key for a conformer record.

    Uses the pre-stripped ``@tautN`` suffix when present (both ``id@tautN`` and
    ``id@tautN_<isomer>_<conformer>``), otherwise falls back to canonical
    non-isomeric heavy-atom connectivity SMILES so conformers of one tautomer
    collapse to its lowest-energy representative before top-k/window slicing.
    """
    match = _TAUT_TAG_RE.search(raw_title)
    if match is not None:
        return ("tag", match.group(0))
    try:
        canon = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
    except (ValueError, RuntimeError):
        canon = Chem.MolToSmiles(mol, isomericSmiles=False)
    return ("smiles", canon)


def select_tautomers(
    sdf: str,
    k: int | None = None,
    window: float | None = None,
    *,
    overwrite: bool = False,
) -> str:
    """Select and write the top-k or E <= window distinct tautomers per input molecule.
    Only k or window needs to be specified, NOT both.

    sdf: main function output

    Output: the path of the low-energy tautomer 3D conformers

    Args:
        sdf: Path to the SDF this function reads, normally ``main()``'s output.
        k: Keep the top-k distinct tautomers per input molecule, applied
            independently within each ``(formula, formal charge, multiplicity)``
            partition of an id group (keeping the lowest-energy conformer of
            each distinct tautomer before slicing).
        window: Keep distinct tautomers within this kcal/mol window of the most
            stable one, applied independently within each
            ``(formula, formal charge, multiplicity)`` partition of an id group.
            Mutually exclusive with `k`.
        overwrite: Allow replacing an existing
            ``<dir(sdf)>/<stem>_top_tautomers.sdf``. Keyword-only, and
            defaults to False because that name is one Auto3D *derives* rather
            than one the caller chose: ``Chem.SDWriter`` truncates on open, so
            ``select_tautomers("/data/results.sdf", k=1)`` would otherwise
            silently replace an existing
            ``/data/results_top_tautomers.sdf`` with this call's selection.
            Auto3D's own routes are unaffected --
            ``get_stable_tautomers`` passes ``main()``'s output, which lives in
            a job directory created fresh for that run, and ``auto3d
            tautomers`` additionally gates its ``-o`` with
            ``check_output_overwrite`` -- so the default only ever fires for a
            direct API caller pointing at an occupied path.

    Note:
        Tautomers are ranked by the optimized NNP *electronic* energy (``E_tot``)
        only -- no zero-point energy or thermal/entropy correction. Tautomer
        equilibria (e.g. keto/enol, 2-pyridone/2-hydroxypyridine) are often
        decided by ZPE/entropy differences of 1-2 kcal/mol that can invert the
        electronic-energy ordering, so the "most stable" tautomer here is an
        electronic-energy estimate, not a free-energy one. Use the thermo module
        (Auto3D.entry.ASE.thermo) for a free-energy comparison when that matters.

    Raises:
        ConfigurationError: If both k and window are given, if neither is
            given, if k or window is a boolean or out of range (k < 1 or
            window <= 0), or if the derived output path exists and
            `overwrite` is False. ``auto3d tautomers`` already rejects the
            both-given case in ``execute_tautomers`` before calling this
            function, but ``select_tautomers``/``get_stable_tautomers`` are
            also public Python API entry points that can be called directly,
            bypassing that CLI-level guard."""
    logger.info("Begin to select stable tautomers based on their conformer energies...")
    results: list[Chem.Mol] = []
    # Validate up front before checking output paths or reading input records.
    _validate_tautomer_selector(k, window)

    # Resolved and gated up front, before the input is read and grouped:
    # refusing after all the work is done costs the user the run for nothing,
    # and the writer at the bottom replaces the destination atomically.
    folder = os.path.dirname(sdf)
    # splitext (not split(".")) so an input like 'mol.v2.sdf' keeps 'mol.v2'
    # instead of collapsing to 'mol' and risking output collisions.
    stem = os.path.splitext(os.path.basename(sdf))[0].strip()
    output_path = os.path.join(folder, stem + "_top_tautomers.sdf")
    check_output_overwrite(output_path, overwrite)

    # iter_conformer_records (Auto3D.foundation.utils.sdf_io) is one of the
    # two report-and-keep views over `classify_records`, and
    # `record_skip_reason` is the one statement of which records are
    # defective -- calc_spe and opt_geometry apply the identical guard for the
    # identical reason, through the other view,
    # `entry._run_setup.prepare_single_file_run`, rather than through this
    # function. Two of those reasons bite particularly hard here: a record
    # with implicit hydrogens is a heavy-atom skeleton, and one carrying a
    # dummy atom is an R-group placeholder; ranking either against
    # explicit-H tautomers by electronic energy would compare two different
    # species.
    mols: list[Chem.Mol] = []
    ids: list[str] = []
    energies_ha: list[float] = []
    taut_keys: list[tuple[str, str]] = []
    n_unconverged = 0
    n_bad_energy = 0

    for mol in iter_conformer_records(sdf):
        if not converged_or_unfiltered(mol) or not thermo_succeeded_or_unfiltered(mol):
            n_unconverged += 1
            continue
        try:
            energy_ha = e_tot_hartree(mol)
        except (KeyError, ValueError):
            n_bad_energy += 1
            continue
        if not math.isfinite(energy_ha):
            n_bad_energy += 1
            continue
        if mol.HasProp(E_REL_KCAL_PROP):
            mol.ClearProp(E_REL_KCAL_PROP)  # conformer-level energy, not tautomer-level

        raw_title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        # Tautomers of one input molecule are named "id@tautN"; strip_taut_suffix
        # is the single owner of that parse (Auto3D.foundation.utils.smi_io) --
        # splitting on a bare '@' by hand would also truncate a user ID that
        # legitimately contains '@' (an email-style ID, say).
        # .strip() FIRST, then strip_taut_suffix: the regex is end-anchored,
        # so trailing whitespace after a "@tautN" suffix would otherwise stop it
        # from matching at all.
        mols.append(mol)
        ids.append(strip_taut_suffix(raw_title))
        energies_ha.append(energy_ha)
        taut_keys.append(_tautomer_identity(mol, raw_title))

    if n_unconverged:
        logger.warning(
            "Skipped %d unconverged or failed record(s) during tautomer selection.",
            n_unconverged,
        )
    if n_bad_energy:
        logger.warning(
            "Skipped %d record(s) with missing or non-finite electronic energy during "
            "tautomer selection.",
            n_bad_energy,
        )

    df = pd.DataFrame({"id": ids, "energy": energies_ha, "taut_key": taut_keys, "mol": mols})
    for group_name, group in df.groupby("id", sort=False):
        group = group.sort_values(by="energy", kind="stable")

        # Partition by species identity BEFORE ranking: (formula, formal charge,
        # spin multiplicity). Two chemically different species can legitimately
        # share one base id (e.g. a pKa-normalized acid/conjugate-base pair, or
        # two spin states); ranking across that boundary by electronic energy is
        # not a tautomer-stability comparison. `formula_key` (not `species_key`)
        # keeps true constitutional-isomer tautomers in the same partition.
        partitions: dict[tuple[str, int, int], list[tuple[Chem.Mol, float, tuple[str, str]]]] = {}
        for mol, energy_ha, taut_key in zip(
            group["mol"], group["energy"], group["taut_key"], strict=True
        ):
            key = (
                formula_key(mol),
                Chem.GetFormalCharge(mol),
                resolve_multiplicity(mol, warn_open_shell=False),
            )
            partitions.setdefault(key, []).append((mol, energy_ha, taut_key))

        if len(partitions) > 1:
            logger.warning(
                "Tautomer group %r spans %d distinct species/formal-charge/multiplicity "
                "states; ranking each separately rather than cross-comparing "
                "their electronic energies.",
                group_name,
                len(partitions),
            )

        for partition_records in partitions.values():
            # Within one partition, collapse conformers of the same distinct
            # tautomer down to its lowest-energy conformer first (records are
            # already stably sorted ascending by energy), then apply top-k or
            # energy-window selection across distinct tautomers.
            best_by_tautomer: list[tuple[Chem.Mol, float]] = []
            seen_tautomers: set[tuple[str, str]] = set()
            for mol, energy_ha, taut_key in partition_records:
                if taut_key in seen_tautomers:
                    continue
                seen_tautomers.add(taut_key)
                best_by_tautomer.append((mol, energy_ha))

            ref_energy_ha = best_by_tautomer[0][1]
            out_mols: list[Chem.Mol] = []
            if k is not None:
                selected = best_by_tautomer[:k]
                for mol, energy_ha in selected:
                    e_rel = (energy_ha - ref_energy_ha) * HARTREE_TO_KCAL_PER_MOL
                    mol.SetProp("E_tautomer_relative(kcal/mol)", str(e_rel))
                    mol.SetProp("_Name", group_name)
                    out_mols.append(mol)
            else:
                # window is not None and > 0 here, guaranteed by up-front validation.
                assert window is not None
                boundary_tol = 2.0 * math.ulp(abs(ref_energy_ha)) * HARTREE_TO_KCAL_PER_MOL
                for mol, energy_ha in best_by_tautomer:
                    e_rel = (energy_ha - ref_energy_ha) * HARTREE_TO_KCAL_PER_MOL
                    if e_rel <= window + boundary_tol:
                        mol.SetProp("E_tautomer_relative(kcal/mol)", str(e_rel))
                        mol.SetProp("_Name", group_name)
                        out_mols.append(mol)
                    else:
                        break
            results += out_mols

    with (
        atomic_write_path(output_path, suffix=".sdf") as tmp_path,
        Chem.SDWriter(tmp_path) as w,
    ):
        for mol in results:
            w.write(mol)
    logger.info("Done.")
    logger.info("The stable tautomers are stored in: %s", output_path)
    return output_path


def get_stable_tautomers(
    args: Auto3DOptions, tauto_k: int | None = None, tauto_window: float | None = None
) -> str:
    """Get stable tautomers for input molecules.

    Generates low-energy conformers and selects the most stable distinct
    tautomers based on either top-k or energy window criteria.

    Args:
        args: Configuration options as an ``Auto3DOptions`` instance. A plain
            dict is *not* accepted: this forwards to :func:`Auto3D.entry.auto3D.main`,
            which reads attributes off the object.
        tauto_k: Keep the top-k distinct tautomers (mutually exclusive with
            tauto_window), applied independently within each
            ``(formula, formal charge, multiplicity)`` partition of an id group.
        tauto_window: Keep distinct tautomers within this energy window (kcal/mol)
            of the lowest energy tautomer (mutually exclusive with tauto_k),
            applied independently within each
            ``(formula, formal charge, multiplicity)`` partition of an id group.

    Returns:
        Path to the output SDF file containing stable tautomers.

    Example:
        >>> from Auto3D import Auto3DOptions
        >>> from Auto3D.entry.tautomer import get_stable_tautomers
        >>> args = Auto3DOptions(path="input.smi", k=1, enumerate_tautomer=True)
        >>> output = get_stable_tautomers(args, tauto_k=3)
    """
    # Validate selectors BEFORE launching main(args) so invalid tauto_k or
    # tauto_window fails immediately rather than after an expensive NNP run.
    _validate_tautomer_selector(tauto_k, tauto_window)
    if not args.enumerate_tautomer:
        logger.warning(
            "get_stable_tautomers was called with enumerate_tautomer=False; "
            "main() will not enumerate tautomers before tautomer selection."
        )
    out = main(args)
    out_tautomer = select_tautomers(out, tauto_k, tauto_window)
    return out_tautomer
