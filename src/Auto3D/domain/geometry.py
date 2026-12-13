"""3D geometric distance checks, UFF connectivity validation, and force-field clash relief."""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem import rdForceFieldHelpers

from Auto3D.domain.stereo import stereo_descriptors_from_3d
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

MIN_ATOM_DISTANCE: Final[float] = 0.9
MIN_BONDED_FRACTION: Final[float] = 0.6
MAX_BONDED_FRACTION: Final[float] = 1.25
MIN_NONBONDED_FRACTION: Final[float] = 1.1

#: UFF bond radii (Rappe et al., JACS 1992, Table 1) in Angstroms.
#: Largest ordinary-organic type per element (H_ rather than bridging H_b).
UFF_BOND_RADII: Final[dict[int, float]] = {
    1: 0.354,
    5: 0.838,
    6: 0.757,
    7: 0.700,
    8: 0.680,
    9: 0.668,
    14: 1.117,
    15: 1.101,
    16: 1.077,
    17: 1.044,
    32: 1.197,
    33: 1.211,
    34: 1.190,
    35: 1.192,
    51: 1.407,
    52: 1.386,
    53: 1.382,
}

_REPORTED_UNTABULATED_ELEMENTS: set[int] = set()


def reset_connectivity_warnings() -> None:
    """Clear per-process untabulated-element warning state (intended for tests)."""
    _REPORTED_UNTABULATED_ELEMENTS.clear()


def min_pairwise_distance(
    points: NDArray[np.float64],
    exclude: set[frozenset[int]] | None = None,
) -> float:
    """Return the minimum Euclidean distance (float64) among pairs in ``points`` not in ``exclude``.

    Returns ``inf`` when fewer than two points remain or every pair is excluded.
    """
    pts = np.asarray(points, dtype=np.float64)
    n = int(pts.shape[0])
    if n < 2:
        return float("inf")

    diff = pts[:, np.newaxis, :] - pts[np.newaxis, :, :]
    sq_dists = np.sum(diff * diff, axis=-1)
    upp_i, upp_j = np.triu_indices(n, k=1)
    upp_vals = sq_dists[upp_i, upp_j]

    if exclude:
        mask = np.zeros((n, n), dtype=bool)
        for pair in exclude:
            i, j = pair
            mask[i, j] = True
            mask[j, i] = True
        upp_vals = upp_vals[~mask[upp_i, upp_j]]
        if upp_vals.size == 0:
            return float("inf")

    return float(np.sqrt(np.min(upp_vals)))


def check_connectivity(mol: Chem.Mol, conf_id: int = -1) -> bool:
    """Validate 3D interatomic distances against UFF covalent-radius bounds.

    Flags non-finite coordinates, broken bonds (``> 1.25x`` reference length),
    collapsed bonds (``< 0.6x`` reference length), and newly formed non-bonded
    contacts (``< 1.1x`` reference length). Pairs involving elements outside
    :data:`UFF_BOND_RADII` are skipped with a once-per-element warning.
    """
    n = mol.GetNumAtoms()
    if n < 2:
        return True

    atomic_nums = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
    tabulated_indices: list[int] = []
    for idx, z in enumerate(atomic_nums):
        if z in UFF_BOND_RADII:
            tabulated_indices.append(idx)
        elif z not in _REPORTED_UNTABULATED_ELEMENTS:
            _REPORTED_UNTABULATED_ELEMENTS.add(z)
            logger.warning(
                "Element %s has no reference radius; connectivity checks skip pairs involving it.",
                Chem.GetPeriodicTable().GetElementSymbol(z),
            )

    m = len(tabulated_indices)
    if m < 2:
        return True

    positions = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)
    tab_pos = positions[tabulated_indices]
    if not np.all(np.isfinite(tab_pos)):
        return False

    diff = tab_pos[:, np.newaxis, :] - tab_pos[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))

    tab_radii = np.fromiter(
        (UFF_BOND_RADII[atomic_nums[i]] for i in tabulated_indices),
        dtype=np.float64,
        count=m,
    )
    ref_matrix = tab_radii[:, np.newaxis] + tab_radii[np.newaxis, :]

    orig_to_tab = {orig_idx: tab_idx for tab_idx, orig_idx in enumerate(tabulated_indices)}
    bonded = np.zeros((m, m), dtype=bool)
    for bond in mol.GetBonds():
        u = orig_to_tab.get(bond.GetBeginAtomIdx())
        v = orig_to_tab.get(bond.GetEndAtomIdx())
        if u is not None and v is not None:
            bonded[u, v] = True
            bonded[v, u] = True

    triu = np.triu(np.ones((m, m), dtype=bool), k=1)
    bonded_pairs = bonded & triu
    if np.any(bonded_pairs):
        bond_dists = dist_matrix[bonded_pairs]
        bond_refs = ref_matrix[bonded_pairs]
        if np.any(bond_dists > bond_refs * MAX_BONDED_FRACTION) or np.any(
            bond_dists < bond_refs * MIN_BONDED_FRACTION
        ):
            return False

    nonbonded_pairs = (~bonded) & triu
    if np.any(nonbonded_pairs):
        if np.any(
            dist_matrix[nonbonded_pairs] < ref_matrix[nonbonded_pairs] * MIN_NONBONDED_FRACTION
        ):
            return False

    return True


def _shortest_bonded_ratio(
    mol: Chem.Mol,
    positions: NDArray[np.float64],
    bonded_pairs: set[frozenset[int]],
) -> float:
    """Return minimum ``distance / (r_i + r_j)`` over tabulated bonded pairs, or ``inf``."""
    ratios: list[float] = []
    for pair in bonded_pairs:
        i, j = tuple(pair)
        r_i = UFF_BOND_RADII.get(mol.GetAtomWithIdx(i).GetAtomicNum())
        r_j = UFF_BOND_RADII.get(mol.GetAtomWithIdx(j).GetAtomicNum())
        if r_i is None or r_j is None:
            continue
        distance = float(np.linalg.norm(positions[i] - positions[j]))
        ratios.append(distance / (r_i + r_j))
    return min(ratios) if ratios else float("inf")


def relieve_clash(
    mol: Chem.Mol,
    conf_id: int,
    *,
    min_distance: float = MIN_ATOM_DISTANCE,
) -> bool:
    """Relax a clashing conformer in place (MMFF, UFF fallback) and verify geometry + stereo.

    A conformer passes when all non-bonded pairs are at least ``min_distance`` A apart
    AND every tabulated bonded pair is at least ``MIN_BONDED_FRACTION`` of its UFF
    reference length. If relaxation alters 3D stereochemistry, returns False.
    """
    bonded_pairs = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())) for b in mol.GetBonds()}

    def _survives(positions: NDArray[np.float64]) -> bool:
        return (
            bool(np.all(np.isfinite(positions)))
            and min_pairwise_distance(positions, exclude=bonded_pairs) >= min_distance
            and _shortest_bonded_ratio(mol, positions, bonded_pairs) >= MIN_BONDED_FRACTION
        )

    positions = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)
    if _survives(positions):
        return True

    before = stereo_descriptors_from_3d(mol, conf_id=conf_id)
    if rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
        rdForceFieldHelpers.MMFFOptimizeMolecule(mol, confId=conf_id)
    else:
        rdForceFieldHelpers.UFFOptimizeMolecule(mol, confId=conf_id)

    if stereo_descriptors_from_3d(mol, conf_id=conf_id) != before:
        logger.warning("Discarding a conformer whose stereochemistry changed during clash relief.")
        return False

    positions = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)
    return _survives(positions)
