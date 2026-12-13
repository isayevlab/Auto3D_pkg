"""Spin multiplicity resolution and electron-count parity checks."""

from __future__ import annotations

from rdkit import Chem
from rdkit.Chem import rdmolops

from Auto3D.foundation.logging import get_logger
from Auto3D.io.records import record_name

logger = get_logger(__name__)

_OPEN_SHELL_DRAWN_CLOSED = ("O=O", "S=S", "O=S")


def _canonical_closed_shell_open_shell() -> frozenset[str]:
    canonical: list[str] = []
    for smi in _OPEN_SHELL_DRAWN_CLOSED:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            canonical.append(str(Chem.MolToSmiles(mol)))
    return frozenset(canonical)


_OPEN_SHELL_DRAWN_CLOSED_CANONICAL: frozenset[str] = _canonical_closed_shell_open_shell()


def electron_count(mol: Chem.Mol) -> int:
    """Return total electron count (sum of atomic numbers + non-graph Hs - formal charge)."""
    total_z = sum(
        atom.GetAtomicNum() + atom.GetNumImplicitHs() + atom.GetNumExplicitHs()
        for atom in mol.GetAtoms()
    )
    return int(total_z) - int(rdmolops.GetFormalCharge(mol))


def drawn_closed_shell_but_open_shell(mol: Chem.Mol) -> bool:
    """Return True for known species (O2, S2, SO) whose closed-shell drawing hides an open shell."""
    try:
        canonical = str(Chem.MolToSmiles(Chem.RemoveHs(mol)))
    except (ValueError, RuntimeError):
        return False
    return canonical in _OPEN_SHELL_DRAWN_CLOSED_CANONICAL


def resolve_multiplicity(mol: Chem.Mol, *, warn_open_shell: bool = True) -> int:
    """Resolve spin multiplicity ``2S + 1`` from an explicit property or radical electrons.

    An explicit ``multiplicity`` property is parsed with Python ``int()`` and
    checked for bounds (``1 <= m <= n_electrons + 1``) and electron-count parity
    (``m % 2 != n_electrons % 2``). Any invalid property is cleared from ``mol``
    with a warning before falling back to ``n_radical + 1``.

    The derived fallback is unconditionally checked for electron-count parity
    (even when ``warn_open_shell=False``). Routine open-shell advisories (high-spin
    coupling assumption and known closed-shell-drawn triplet diatomics) are gated
    by ``warn_open_shell``.
    """
    if mol.HasProp("multiplicity"):
        try:
            value = int(mol.GetProp("multiplicity"))
        except (ValueError, TypeError):
            logger.warning(
                "Molecule %s has an unparseable 'multiplicity' property; "
                "deriving from radical electrons and clearing the property.",
                record_name(mol),
            )
            mol.ClearProp("multiplicity")
        else:
            n_electrons = electron_count(mol)
            max_multiplicity = n_electrons + 1
            if value < 1:
                logger.warning(
                    "Molecule %s has invalid 'multiplicity' (%d < 1); "
                    "deriving from radical electrons and clearing the property.",
                    record_name(mol),
                    value,
                )
                mol.ClearProp("multiplicity")
            elif value > max_multiplicity:
                logger.warning(
                    "Molecule %s has invalid 'multiplicity' (%d > %d for %d electrons); "
                    "deriving from radical electrons and clearing the property.",
                    record_name(mol),
                    value,
                    max_multiplicity,
                    n_electrons,
                )
                mol.ClearProp("multiplicity")
            elif value % 2 == n_electrons % 2:
                logger.warning(
                    "Molecule %s has invalid 'multiplicity' (%d): parity inconsistent "
                    "with %d electrons; deriving from radical electrons and clearing.",
                    record_name(mol),
                    value,
                    n_electrons,
                )
                mol.ClearProp("multiplicity")
            else:
                return value

    n_radical = sum(int(atom.GetNumRadicalElectrons()) for atom in mol.GetAtoms())
    multiplicity = n_radical + 1
    n_electrons = electron_count(mol)

    if multiplicity % 2 == n_electrons % 2:
        logger.warning(
            "Molecule %s: derived multiplicity (%d) has parity inconsistent with %d electrons; "
            "the drawing may hide an open shell. Set the 'multiplicity' property explicitly.",
            record_name(mol),
            multiplicity,
            n_electrons,
        )

    if n_radical > 0:
        if warn_open_shell:
            logger.warning(
                "Molecule %s: open-shell species (%d unpaired electron(s)); "
                "using high-spin multiplicity %d. Set 'multiplicity' to override.",
                record_name(mol),
                n_radical,
                multiplicity,
            )
    elif warn_open_shell and drawn_closed_shell_but_open_shell(mol):
        logger.warning(
            "%s matches a known open-shell ground-state species drawn closed-shell; "
            "multiplicity 1 is assumed. Set the 'multiplicity' property explicitly.",
            record_name(mol),
        )

    return multiplicity
