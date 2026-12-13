#!/usr/bin/env python
"""Auto3D's numeric molecule-ID encoding, and its inverse.

Pipeline policy rather than file I/O: the run replaces every user ID with a
dense integer index so that the chunking, isomer and optimizer stages can key
on something short and collision-free, then restores the original IDs on the
way out. Both halves must agree on the index space and on how a ``@tautN``
suffix survives it, which is why they live together and above
``Auto3D.foundation.utils`` -- ``utils`` is a leaf of generic helpers, and this is a
decision about how an Auto3D run is shaped.
"""

from __future__ import annotations

import os
from pathlib import Path

from rdkit import Chem

from Auto3D.foundation.exceptions import FileFormatError, InputValidationError
from Auto3D.foundation.utils.atomic_io import atomic_write_path
from Auto3D.foundation.utils.logging_config import get_logger
from Auto3D.foundation.utils.output_guard import check_output_overwrite
from Auto3D.foundation.utils.sdf_io import _managed_supplier
from Auto3D.foundation.utils.smi_io import iter_smi_records, strip_taut_suffix

logger = get_logger(__name__)


def encode_ids(
    path: str,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> tuple[str, dict[str, int]]:
    """Encode molecule IDs to numeric indices.

    For a .smi or .sdf file, replaces all molecule IDs with sequential
    integer indices and returns a mapping from original IDs to indices.

    The encoded file is named ``<stem>_encoded.<ext>``. That name is derived
    from the input, so it can collide with a file the user already owns:
    ``mols_encoded.smi`` sitting beside ``mols.smi`` is a perfectly ordinary
    thing for a user to have, and overwriting it without a word here (with
    ``WorkflowOrchestrator`` then ``unlink()``ing it at the end of the run)
    would destroy the file twice over. Two things prevent that:
    ``out_dir`` lets the caller redirect the encoded file somewhere it owns
    -- ``WorkflowOrchestrator`` passes its freshly created job directory --
    and the collision check below refuses to write over an existing file for
    every caller, including ones that take the default location.

    Args:
        path: Path to the input .smi or .sdf file.
        out_dir: Directory to write the encoded file into. Defaults to the
            input file's own directory.
        overwrite: Allow replacing an existing file at the encoded path.
            Keyword-only, defaults to False -- Auto3D derives this name, so it
            belongs to whoever already owns it; a caller who means to replace
            an existing file can say so.
            The keyword and its default match ``decode_ids`` and
            ``tautomer.select_tautomers``, and all three raise through the same
            ``utils.output_guard.check_output_overwrite``.

    Returns:
        Tuple containing:
        - Path to the new file with encoded IDs (adds '_encoded' suffix)
        - Dictionary mapping original IDs to their numeric indices

    Raises:
        FileFormatError: If the input file is neither .smi nor .sdf format.
        ConfigurationError: If a file already exists at the encoded path and
            `overwrite` is False.
        InputValidationError: If a molecule has a missing/blank ID or a
            duplicate ID is encountered.

    Example:
        >>> new_path, mapping = encode_ids("molecules.smi")
        >>> mapping
        {'mol_A': 0, 'mol_B': 1, 'mol_C': 2}
    """
    path_obj = Path(path).resolve()
    # casefold, not lower(): a chemically valid `mols.SDF` or `mols.SMI`
    # must not be refused the way `mols.xyz` is. The canonical lowercase
    # form is used from here on -- for the output filename below and for
    # every comparison in this function -- so a caller never has to handle
    # the input's original casing again.
    extension = path_obj.suffix[1:].casefold()
    # Checked up front rather than in a trailing `else`: the collision check
    # below must not be the thing that reports an unsupported extension.
    if extension not in ("smi", "sdf"):
        raise FileFormatError("The input file should be either smi or sdf")

    directory = Path(out_dir) if out_dir is not None else path_obj.parent
    new_path = directory / f"{path_obj.stem}_encoded.{extension}"
    check_output_overwrite(new_path, overwrite)

    if extension == "smi":
        new_data: list[str] = []
        mapping: dict[str, int] = {}
        # iter_smi_records raises InputValidationError on a <2-token line
        # (on_malformed="raise"). Duplicate-id detection stays here because the
        # helper does not dedup. Index by a dense record counter, not the file
        # line number: blank/skipped lines would otherwise leave gaps in the
        # index space, which is inconsistent with the dense positions the chunk
        # manager assumes downstream. The original file line_no is still used in
        # the error message so it points at the real offending line.
        for i, (line_no, smi, id) in enumerate(iter_smi_records(path, on_malformed="raise")):
            if id in mapping:
                raise InputValidationError(
                    f"Duplicate molecule ID {id!r} on line {line_no}. IDs must be unique."
                )
            mapping[id] = i
            new_data.append(f"{smi} {i}\n")
        with open(new_path, "w") as f:
            for line in new_data:
                f.write(line)
        return str(new_path), mapping

    else:  # "sdf" -- the only remaining possibility, checked above
        mapping = {}
        # Dense sequential counter incremented only for parseable mols,
        # matching the .smi branch so unparseable records never leave index gaps.
        encoded_idx = 0
        with (
            _managed_supplier(Chem.SDMolSupplier(path, removeHs=False)) as suppl,
            Chem.SDWriter(str(new_path)) as w,
        ):
            for i, mol in enumerate(suppl):
                if mol is None:
                    logger.warning("Skipping molecule at index %d: failed to parse", i)
                    continue
                id = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
                if not id:
                    raise InputValidationError(
                        f"Molecule at index {i} has a missing or blank name."
                    )
                if id in mapping:
                    raise InputValidationError(
                        f"Duplicate molecule name {id!r} at index {i}. Names must be unique."
                    )
                mapping[id] = encoded_idx
                mol.SetProp("_Name", str(encoded_idx))
                w.write(mol)
                encoded_idx += 1
        return str(new_path), mapping


def decode_ids(path: str, mapping: dict[str, int], *, overwrite: bool = False) -> str:
    """Decode numeric IDs back to original molecule IDs.

    For an SDF file with numeric IDs, restores the original IDs using
    the provided mapping dictionary.

    Args:
        path: Path to the input SDF file with encoded (numeric) IDs.
        mapping: Dictionary mapping original IDs to their numeric indices
                 (as returned by encode_ids).
        overwrite: Allow replacing an existing file at the decoded path.
            Keyword-only, defaults to False: ``<base>_out.<ext>`` is a name
            Auto3D derives from `path`, so an existing file there belongs to
            someone else, and ``Chem.SDWriter`` truncates on open.
            ``WorkflowOrchestrator`` calls this on the combined output inside a
            job directory it created with a bare ``mkdir()``, where the derived
            name is always free.

    Returns:
        Path to the new SDF file with decoded IDs (adds '_out' suffix).

    Raises:
        ConfigurationError: A file already exists at the decoded path and
            `overwrite` is False.

    Example:
        >>> mapping = {'mol_A': 0, 'mol_B': 1}
        >>> output_path = decode_ids("encoded_3d.sdf", mapping)
    """
    # Invert the mapping: index -> original_id
    inverse_mapping = {v: k for k, v in mapping.items()}
    path_obj = Path(path).resolve()
    extension = path_obj.suffix[1:]
    # Explicitly strip known pipeline suffixes instead of blindly slicing
    # `stem.split("_")[:-2]`, which turned "encoded_3d.sdf" into "_out.sdf".
    stem = path_obj.stem
    base_stem = stem
    for suffix in ("_encoded_out", "_encoded_3d", "_3d_encoded", "_3d", "_encoded"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            base_stem = stem[: -len(suffix)]
            break
    base_stem = base_stem or "decoded"
    new_stem = f"{base_stem}_out"
    new_path = path_obj.parent / (f"{new_stem}.{extension}" if extension else new_stem)
    # Before the supplier is opened, so a refusal costs nothing.
    check_output_overwrite(new_path, overwrite)

    # Stage through atomic_write_path so a mid-decode error never leaves a
    # truncated output file behind. LIFO context exit guarantees both SDWriter
    # and SDMolSupplier close before atomic_write_path performs `os.replace()`.
    with (
        atomic_write_path(new_path, suffix=".sdf") as tmp_path,
        _managed_supplier(Chem.SDMolSupplier(path, removeHs=False)) as suppl,
        Chem.SDWriter(tmp_path) as w,
    ):
        for i, mol in enumerate(suppl):
            if mol is None:
                logger.warning("Skipping molecule at index %d: failed to parse", i)
                continue
            name = mol.GetProp("_Name").strip()
            # strip_taut_suffix is the single owner of the "@tautN" parse:
            # its pattern -- "@taut" followed by at least one digit,
            # then everything after -- avoids treating the bare substring
            # anywhere in the id as the separator, the way this function's
            # own `"@taut" in name` / `name.split("@taut")` would (matching
            # e.g. "sample@tautonomy_1", which has no digit after "taut" and
            # is not a hashed suffix at all).
            base = strip_taut_suffix(name)
            if base != name:
                new_name = inverse_mapping[int(base)] + name[len(base) :]
            else:
                new_name = inverse_mapping[int(name)]
            mol.SetProp("_Name", new_name)

            if mol.HasProp("ID"):
                id_suffix = "_".join(mol.GetProp("ID").strip().split("_")[1:])
                new_id = f"{new_name}_{id_suffix}" if id_suffix else new_name
            else:
                logger.warning(
                    "Molecule %r at index %d has no 'ID' property; falling back to decoded name.",
                    new_name,
                    i,
                )
                new_id = new_name
            mol.SetProp("ID", new_id)

            w.write(mol)
    return str(new_path)
