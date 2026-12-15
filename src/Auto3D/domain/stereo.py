"""3D/2D stereochemistry perception, identity keys, enantiomer dedup, and enumeration."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Final, TypeAlias

from rdkit import Chem
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)
from rdkit.Geometry import Point3D

from Auto3D.domain.properties import is_stereo_changed, set_stereo_changed
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

MAX_STEREOISOMERS: Final[int] = 65536

StereoDescriptors: TypeAlias = tuple[tuple[tuple[int, str], ...], tuple[tuple[int, str], ...]]

_PNICTOGEN_STEREOCENTERS: Final[frozenset[int]] = frozenset({15, 33})
_UNSPECIFIED_STEREO_STATES: Final[tuple[Chem.StereoSpecified, ...]] = (
    Chem.StereoSpecified.Unspecified,
    Chem.StereoSpecified.Unknown,
)


def assign_pnictogen_tags(mol: Chem.Mol, conf_id: int = -1) -> None:
    """Tag stereogenic pyramidal trivalent P(III)/As(III) centers from 3D geometry in place.

    Must be called AFTER ``Chem.AssignStereochemistryFrom3D`` (which clears tags on
    degree-3 P/As). Excludes aromatic, non-SP3, formally charged, radical, and
    four-coordinate P/As centers, and centers whose three neighbors do not carry
    distinct symmetry-aware canonical ranks (``breakTies=False``). Neighbors are
    ordered by bond order to match RDKit's CW/CCW reference convention.
    """
    if mol.GetNumConformers() == 0:
        return
    conformer = mol.GetConformer(conf_id)
    if not conformer.Is3D():
        return

    centers = [
        atom
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() in _PNICTOGEN_STEREOCENTERS
        and atom.GetDegree() == 3
        and atom.GetTotalNumHs() == 0
        and not atom.GetIsAromatic()
        and atom.GetHybridization() == Chem.HybridizationType.SP3
        and atom.GetFormalCharge() == 0
        and atom.GetNumRadicalElectrons() == 0
    ]
    if not centers:
        return

    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))

    for atom in centers:
        neighbors = [bond.GetOtherAtom(atom) for bond in atom.GetBonds()]
        if len({ranks[nb.GetIdx()] for nb in neighbors}) < len(neighbors):
            continue
        origin = conformer.GetAtomPosition(atom.GetIdx())
        first, second, third = (conformer.GetAtomPosition(nb.GetIdx()) - origin for nb in neighbors)
        volume = float(first.DotProduct(second.CrossProduct(third)))
        if not math.isfinite(volume) or abs(volume) < 1e-3:
            continue
        atom.SetChiralTag(
            Chem.ChiralType.CHI_TETRAHEDRAL_CW
            if volume < 0.0
            else Chem.ChiralType.CHI_TETRAHEDRAL_CCW
        )


def stereo_descriptors_from_3d(mol: Chem.Mol, conf_id: int = -1) -> StereoDescriptors:
    """Perceive tetrahedral chiral tags (including P(III)/As(III)) and double-bond stereo from 3D.

    Returns sorted ``((atom_idx, chiral_tag), ...)`` and ``((bond_idx, bond_stereo), ...)``.
    Indices are only meaningful across two readings of the same ``Chem.Mol`` object.
    """
    work = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(work, confId=conf_id)
    assign_pnictogen_tags(work, conf_id=conf_id)
    atoms = tuple(
        sorted(
            (atom.GetIdx(), str(atom.GetChiralTag()))
            for atom in work.GetAtoms()
            if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        )
    )
    bonds = tuple(
        sorted(
            (bond.GetIdx(), str(bond.GetStereo()))
            for bond in work.GetBonds()
            if bond.GetStereo() != Chem.BondStereo.STEREONONE
        )
    )
    return atoms, bonds


def species_key(mol: Chem.Mol) -> str:
    """Return a within-process canonical isomeric SMILES perceived from 3D coordinates."""
    probe = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(probe)
    assign_pnictogen_tags(probe)
    return str(Chem.MolToSmiles(probe))


def formula_key(mol: Chem.Mol) -> str:
    """Return a canonical element-composition string (e.g. ``'C3H6O1'``), charge-agnostic."""
    counts: Counter[str] = Counter()
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
        non_graph_hs = atom.GetNumImplicitHs() + atom.GetNumExplicitHs()
        if non_graph_hs:
            counts["H"] += non_graph_hs
    return "".join(f"{symbol}{counts[symbol]}" for symbol in sorted(counts))


def count_unspecified_stereo(mol: Chem.Mol) -> int:
    """Count unspecified/unknown tetrahedral and double-bond stereo elements in ``mol``."""
    return sum(
        1
        for element in Chem.FindPotentialStereo(mol)
        if element.specified in _UNSPECIFIED_STEREO_STATES
    )


def _mirror_image(mol: Chem.Mol) -> Chem.Mol:
    """Return a copy of ``mol`` with all tetrahedral chiral tags inverted (E/Z untouched)."""
    work = Chem.Mol(mol)
    for atom in work.GetAtoms():
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return work


def enantiomer_key(mol: Chem.Mol | str) -> tuple[str, ...]:
    """Return a canonical key shared by identical molecules and mirror-image enantiomers.

    Reflection inverts tetrahedral centers while leaving E/Z double-bond geometry
    unchanged, so geometric isomers always receive distinct keys.
    """
    if isinstance(mol, str):
        parsed = Chem.MolFromSmiles(mol)
        if parsed is None:
            return ("\x00unparseable", mol)
    else:
        has_bonded_h = any(a.GetAtomicNum() == 1 and a.GetDegree() > 0 for a in mol.GetAtoms())
        parsed = Chem.RemoveHs(mol) if has_bonded_h else mol
    canonical = str(Chem.MolToSmiles(parsed))
    mirrored = str(Chem.MolToSmiles(_mirror_image(parsed)))
    return tuple(sorted({canonical, mirrored}))


def deduplicate_enantiomers(mols: Sequence[Chem.Mol]) -> list[Chem.Mol]:
    """Keep the first representative of each enantiomeric equivalence class in input order."""
    kept: list[Chem.Mol] = []
    seen: set[tuple[str, ...]] = set()
    for mol in mols:
        key = enantiomer_key(mol)
        if key in seen:
            continue
        seen.add(key)
        kept.append(mol)
    return kept


def enumerate_stereoisomers(
    mol: Chem.Mol,
    *,
    name: str = "",
    remove_enantiomers: bool = True,
    max_isomers: int = MAX_STEREOISOMERS,
) -> list[Chem.Mol]:
    """Enumerate unspecified stereocenters/double bonds of ``mol``, optionally dropping enantiomers."""
    opts = StereoEnumerationOptions(unique=True, maxIsomers=max_isomers, onlyUnassigned=True)
    isomers: list[Chem.Mol] = list(EnumerateStereoisomers(mol, options=opts))
    if len(isomers) >= max_isomers:
        label = name or str(Chem.MolToSmiles(mol))
        logger.warning(
            "Stereoisomer enumeration hit the cap of %d for %r; results may be truncated.",
            max_isomers,
            label,
        )
    if remove_enantiomers:
        isomers = deduplicate_enantiomers(isomers)
    return isomers if isomers else [Chem.Mol(mol)]


def set_conformer_positions(
    mol: Chem.Mol,
    coords: Sequence[Sequence[float]],
    conf_id: int = -1,
) -> None:
    """Write ``coords`` (one xyz row per atom, in atom order) into ``mol``'s conformer in place."""
    conformer = mol.GetConformer(conf_id)
    for atom_idx in range(mol.GetNumAtoms()):
        xyz = coords[atom_idx]
        conformer.SetAtomPosition(atom_idx, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))


def apply_optimized_coords(
    mol: Chem.Mol,
    coords: Sequence[Sequence[float]],
    conf_id: int = -1,
) -> bool:
    """Overwrite conformer coordinates and stamp :attr:`PropertyKey.STEREO_CHANGED`."""
    before = stereo_descriptors_from_3d(mol, conf_id=conf_id)
    set_conformer_positions(mol, coords, conf_id=conf_id)
    preserved = stereo_descriptors_from_3d(mol, conf_id=conf_id) == before
    set_stereo_changed(mol, not preserved)
    return preserved


def stereo_preserved(mol: Chem.Mol) -> bool:
    """Return True unless ``mol`` explicitly carries ``stereo_changed=True``."""
    return not is_stereo_changed(mol)
