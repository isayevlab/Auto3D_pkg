"""Tautomer stereochemistry preservation policy via transition-graph reachability."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Literal, TypeAlias

from rdkit import Chem
from rdkit.Chem import rdCIPLabeler
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)

from Auto3D.domain.stereo import MAX_STEREOISOMERS, enantiomer_key
from Auto3D.foundation.logging import get_logger

logger = get_logger(__name__)

_AtomSignature: TypeAlias = tuple[str, int, tuple[tuple[int, float], ...]]
_StereoClassKey: TypeAlias = int | tuple[int, int]
_StereoFingerprint: TypeAlias = Counter[tuple[_StereoClassKey, str]]
_AtomElementKey: TypeAlias = tuple[Literal["atom"], int]
_BondElementKey: TypeAlias = tuple[Literal["bond"], tuple[int, int]]
_StereoElementKey: TypeAlias = _AtomElementKey | _BondElementKey

_BOND_STEREO_TYPES = (
    Chem.StereoType.Bond_Double,
    Chem.StereoType.Bond_Atropisomer,
    Chem.StereoType.Bond_Cumulene_Even,
)


def _contradicts_reference_stereo(reference: Chem.Mol, tautomer: Chem.Mol) -> bool:
    """Return True if ``tautomer`` matches ``reference``'s constitution with different stereo."""
    if str(Chem.MolToSmiles(tautomer, isomericSmiles=False)) != str(
        Chem.MolToSmiles(reference, isomericSmiles=False)
    ):
        return False
    return str(Chem.MolToSmiles(tautomer)) != str(Chem.MolToSmiles(reference))


def _local_signatures(mol: Chem.Mol) -> list[_AtomSignature]:
    """Return per-atom ``(symbol, total_H, sorted((neighbor_idx, bond_order)))``."""
    signatures: list[_AtomSignature] = []
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        neighbors: list[tuple[int, float]] = []
        for nb in atom.GetNeighbors():
            nb_idx = nb.GetIdx()
            bond = mol.GetBondBetweenAtoms(idx, nb_idx)
            assert bond is not None
            neighbors.append((nb_idx, float(bond.GetBondTypeAsDouble())))
        neighbors.sort()
        signatures.append((atom.GetSymbol(), int(atom.GetTotalNumHs()), tuple(neighbors)))
    return signatures


def _components(mol: Chem.Mol, atoms: set[int]) -> list[set[int]]:
    """Return connected components of the subgraph of ``mol`` induced by ``atoms``."""
    remaining = set(atoms)
    components: list[set[int]] = []
    while remaining:
        start = remaining.pop()
        component = {start}
        frontier = [start]
        while frontier:
            current = frontier.pop()
            for nb in mol.GetAtomWithIdx(current).GetNeighbors():
                j = nb.GetIdx()
                if j in remaining:
                    remaining.discard(j)
                    component.add(j)
                    frontier.append(j)
        components.append(component)
    return components


def _connected_without(
    mol: Chem.Mol,
    source: set[int],
    target: set[int],
    allowed: set[int],
) -> bool:
    """Return True if a path from ``source`` to ``target`` exists within ``allowed``."""
    seen = set(source)
    frontier = list(source)
    while frontier:
        current = frontier.pop()
        if current in target:
            return True
        for nb in mol.GetAtomWithIdx(current).GetNeighbors():
            j = nb.GetIdx()
            if j in allowed and j not in seen:
                seen.add(j)
                frontier.append(j)
    return False


def _separates_shifted_regions(
    mol: Chem.Mol,
    pivot: set[int],
    delta: set[int],
    core: set[int],
    hydrogen_change: list[int],
) -> bool:
    """Return True when ``pivot`` separates a net H-gaining component from a net H-losing one."""
    components = _components(mol, delta)
    if len(components) < 2:
        return False
    allowed = (core | delta) - pivot
    net = [sum(hydrogen_change[j] for j in component) for component in components]
    for i, comp_a in enumerate(components):
        if net[i] == 0:
            continue
        for j in range(i + 1, len(components)):
            if net[j] == 0 or (net[i] > 0) == (net[j] > 0):
                continue
            if not _connected_without(mol, comp_a - pivot, components[j] - pivot, allowed):
                return True
    return False


def _destroyed_stereo(
    reference: Chem.Mol,
    tautomer: Chem.Mol,
    core: set[int],
) -> tuple[set[int], set[int]]:
    """Return ``(atom_indices, bond_indices)`` whose stereo was not justified by local shifts."""
    ref_sig = _local_signatures(reference)
    taut_sig = _local_signatures(tautomer)
    if len(ref_sig) != len(taut_sig):
        raise ValueError(
            f"tautomer atom count ({len(taut_sig)}) differs from reference ({len(ref_sig)})"
        )

    delta = {i for i, (r, t) in enumerate(zip(ref_sig, taut_sig, strict=True)) if r != t}
    hydrogen_change = [
        int(t.GetTotalNumHs()) - int(r.GetTotalNumHs())
        for r, t in zip(reference.GetAtoms(), tautomer.GetAtoms(), strict=True)
    ]

    atoms: set[int] = set()
    for atom in tautomer.GetAtoms():
        i = atom.GetIdx()
        if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED or i not in core:
            continue
        if i in delta or _separates_shifted_regions(tautomer, {i}, delta, core, hydrogen_change):
            atoms.add(i)

    bonds: set[int] = set()
    for bond in tautomer.GetBonds():
        if bond.GetStereo() == Chem.BondStereo.STEREONONE:
            continue
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        ref_bond = reference.GetBondBetweenAtoms(a, b)
        destroyed = (
            ref_bond is None
            or ref_bond.GetBondType() != bond.GetBondType()
            or a in delta
            or b in delta
        ) or (
            {a, b} <= core
            and _separates_shifted_regions(tautomer, {a, b}, delta, core, hydrogen_change)
        )
        if destroyed:
            bonds.add(bond.GetIdx())
    return atoms, bonds


def _clear_stereo(mol: Chem.Mol, atoms: set[int], bonds: set[int]) -> Chem.Mol:
    """Clear specified atom/bond stereo and re-perceive without collaterally wiping adjacent bonds.

    In conjugated systems (e.g. ``C/C=C/C=C/C``), clearing ``BondDir`` on single bonds
    incident to a cleared double bond can wipe an adjacent preserved double bond during
    ``AssignStereochemistry(..., force=True)``. Untouched double bonds are therefore
    snapshotted beforehand and restored if collaterally cleared.
    """
    work = Chem.Mol(mol)
    for i in atoms:
        work.GetAtomWithIdx(i).SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)

    preserved_bonds: list[tuple[int, Chem.BondStereo, list[int]]] = []
    if bonds:
        preserved_bonds = [
            (bond.GetIdx(), bond.GetStereo(), list(bond.GetStereoAtoms()))
            for bond in work.GetBonds()
            if bond.GetIdx() not in bonds and bond.GetStereo() != Chem.BondStereo.STEREONONE
        ]
        for b_idx in bonds:
            bond = work.GetBondWithIdx(b_idx)
            bond.SetStereo(Chem.BondStereo.STEREONONE)
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
                for nb_bond in atom.GetBonds():
                    nb_bond.SetBondDir(Chem.BondDir.NONE)

    Chem.AssignStereochemistry(work, cleanIt=True, force=True)

    if preserved_bonds:
        restored = False
        for b_idx, stereo, stereo_atoms in preserved_bonds:
            bond = work.GetBondWithIdx(b_idx)
            if bond.GetStereo() == Chem.BondStereo.STEREONONE:
                if len(stereo_atoms) == 2:
                    bond.SetStereoAtoms(stereo_atoms[0], stereo_atoms[1])
                bond.SetStereo(stereo)
                restored = True
        if restored:
            Chem.AssignStereochemistry(work, cleanIt=True, force=False)
    return work


def _bond_orders(mol: Chem.Mol) -> dict[tuple[int, int], float]:
    return {
        (
            min(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
            max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()),
        ): float(bond.GetBondTypeAsDouble())
        for bond in mol.GetBonds()
    }


def _build_tautomer_transition_graph(
    reference: Chem.Mol,
    tautomers: Sequence[Chem.Mol],
) -> tuple[int, list[set[int]], list[list[_AtomSignature]], list[_AtomSignature]]:
    """Build the undirected elementary 1-H prototropic transition graph.

    Two states share an edge when exactly one atom loses 1 H and one gains 1 H, at
    least one endpoint is a heteroatom (excluding C-to-C allylic shifts), and the
    endpoints are connected directly (1,2-shift) or via a connected changed/aromatic
    pi-bond subgraph covering all bonds whose order changed.
    """
    n_atoms = reference.GetNumAtoms()
    for taut in tautomers:
        if taut.GetNumAtoms() != n_atoms:
            raise ValueError(
                f"tautomer atom count ({taut.GetNumAtoms()}) differs from reference ({n_atoms})"
            )

    ref_sig = _local_signatures(reference)
    sigs = [_local_signatures(taut) for taut in tautomers]
    zs = [atom.GetAtomicNum() for atom in reference.GetAtoms()]

    hs_list = [[int(atom.GetTotalNumHs()) for atom in taut.GetAtoms()] for taut in tautomers]
    bs_list = [_bond_orders(taut) for taut in tautomers]
    ref_hs = [int(atom.GetTotalNumHs()) for atom in reference.GetAtoms()]
    ref_bs = _bond_orders(reference)

    ref_idx = next(
        (
            i
            for i, (hs, bs) in enumerate(zip(hs_list, bs_list, strict=True))
            if hs == ref_hs and bs == ref_bs
        ),
        None,
    )
    if ref_idx is None:
        ref_idx = len(tautomers)
        hs_list.append(ref_hs)
        bs_list.append(ref_bs)
        sigs.append(ref_sig)

    n_nodes = len(hs_list)
    aroms_list = [{edge for edge, order in bs.items() if order == 1.5} for bs in bs_list]
    changing_atoms = [k for k in range(n_atoms) if len({hs[k] for hs in hs_list}) > 1]
    all_bond_keys: set[tuple[int, int]] = set().union(*bs_list) if bs_list else set()
    changing_bonds = [e for e in all_bond_keys if len({bs.get(e) for bs in bs_list}) > 1]

    buckets: dict[tuple[int, ...], list[tuple[int, int]]] = defaultdict(list)
    for node_idx in range(n_nodes):
        ch_h = [hs_list[node_idx][k] for k in changing_atoms]
        for pos, atom_idx in enumerate(changing_atoms):
            if ch_h[pos] > 0:
                ch_h[pos] -= 1
                buckets[tuple(ch_h)].append((node_idx, atom_idx))
                ch_h[pos] += 1

    adj: list[set[int]] = [set() for _ in range(n_nodes)]
    for entries in buckets.values():
        m = len(entries)
        if m < 2:
            continue
        for p in range(m):
            i, u = entries[p]
            for q in range(p + 1, m):
                j, v = entries[q]
                if i == j or u == v or (zs[u] == 6 and zs[v] == 6) or j in adj[i]:
                    continue
                b1, b2 = bs_list[i], bs_list[j]
                changed = {e for e in changing_bonds if b1.get(e) != b2.get(e)}
                if not changed and reference.GetBondBetweenAtoms(u, v) is not None:
                    adj[i].add(j)
                    adj[j].add(i)
                    continue
                pi_edges = changed | aroms_list[i] | aroms_list[j]
                if not pi_edges:
                    continue
                pi_adj: dict[int, set[int]] = defaultdict(set)
                for a_idx, b_idx in pi_edges:
                    pi_adj[a_idx].add(b_idx)
                    pi_adj[b_idx].add(a_idx)
                if u not in pi_adj or v not in pi_adj:
                    continue
                seen = {u}
                stack = [u]
                while stack:
                    cur = stack.pop()
                    for nb in pi_adj[cur]:
                        if nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
                if v in seen and all(a_idx in seen and b_idx in seen for a_idx, b_idx in changed):
                    adj[i].add(j)
                    adj[j].add(i)

    return ref_idx, adj, sigs, ref_sig


def _apply_stereo_rules(
    reference: Chem.Mol,
    tautomers: Sequence[Chem.Mol],
    core: set[int],
) -> list[Chem.Mol]:
    """Clear unjustified stereo using local migration detection + 1-H transition reachability."""
    if not tautomers:
        return []

    ref_idx, adj, sigs, ref_sig = _build_tautomer_transition_graph(reference, tautomers)

    atom_reachable: dict[int, set[int]] = {}
    for atom in reference.GetAtoms():
        i = atom.GetIdx()
        if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED or i not in core:
            continue
        seen = {ref_idx}
        stack = [ref_idx]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb not in seen and sigs[nb][i] == ref_sig[i]:
                    seen.add(nb)
                    stack.append(nb)
        atom_reachable[i] = seen

    bond_reachable: dict[tuple[int, int], set[int]] = {}
    for bond in reference.GetBonds():
        if bond.GetStereo() == Chem.BondStereo.STEREONONE:
            continue
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if not ({u, v} <= core):
            continue
        bond_key = (min(u, v), max(u, v))
        btype = bond.GetBondType()
        seen = {ref_idx}
        stack = [ref_idx]
        while stack:
            cur = stack.pop()
            for nb in adj[cur]:
                if nb in seen:
                    continue
                nb_mol = reference if nb == ref_idx else tautomers[nb]
                nb_bond = nb_mol.GetBondBetweenAtoms(u, v)
                if (
                    nb_bond is not None
                    and nb_bond.GetBondType() == btype
                    and sigs[nb][u] == ref_sig[u]
                    and sigs[nb][v] == ref_sig[v]
                ):
                    seen.add(nb)
                    stack.append(nb)
        bond_reachable[bond_key] = seen

    cleaned: list[Chem.Mol] = []
    for idx, taut in enumerate(tautomers):
        atoms, bonds = _destroyed_stereo(reference, taut, core)
        for atom in taut.GetAtoms():
            i = atom.GetIdx()
            if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED or i not in core:
                continue
            if i not in atom_reachable or idx not in atom_reachable[i]:
                atoms.add(i)
        for bond in taut.GetBonds():
            if bond.GetStereo() == Chem.BondStereo.STEREONONE:
                continue
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bond_key = (min(u, v), max(u, v))
            if {u, v} <= core and (
                bond_key not in bond_reachable or idx not in bond_reachable[bond_key]
            ):
                bonds.add(bond.GetIdx())
        cleaned.append(_clear_stereo(taut, atoms, bonds) if (atoms or bonds) else taut)
    return cleaned


def _stereo_classes(mol: Chem.Mol) -> list[int]:
    """Return per-atom symmetry classes on the stereo-stripped graph (``breakTies=False``)."""
    stripped = Chem.Mol(mol)
    Chem.RemoveStereochemistry(stripped)
    return [int(rank) for rank in Chem.CanonicalRankAtoms(stripped, breakTies=False)]


def _stereo_fingerprint(mol: Chem.Mol) -> _StereoFingerprint | None:
    """Return multiset of ``(symmetry_class, CIP_code)`` over specified stereo elements."""
    classes = _stereo_classes(mol)
    labeled = Chem.Mol(mol)
    rdCIPLabeler.AssignCIPLabels(labeled)
    fingerprint: _StereoFingerprint = Counter()
    for atom in labeled.GetAtoms():
        if atom.HasProp("_CIPCode"):
            fingerprint[(classes[atom.GetIdx()], str(atom.GetProp("_CIPCode")))] += 1
        elif atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            logger.warning(
                "%s: stereocenter at atom %d has no CIP descriptor; keeping record unmerged.",
                Chem.MolToSmiles(mol),
                atom.GetIdx(),
            )
            return None
    for bond in labeled.GetBonds():
        if bond.HasProp("_CIPCode"):
            u_cls = classes[bond.GetBeginAtomIdx()]
            v_cls = classes[bond.GetEndAtomIdx()]
            key: tuple[int, int] = (u_cls, v_cls) if u_cls <= v_cls else (v_cls, u_cls)
            fingerprint[(key, str(bond.GetProp("_CIPCode")))] += 1
    return fingerprint


def _descriptors_by_class(fingerprint: _StereoFingerprint) -> dict[_StereoClassKey, Counter[str]]:
    by_class: dict[_StereoClassKey, Counter[str]] = defaultdict(Counter)
    for (stereo_class, code), count in fingerprint.items():
        by_class[stereo_class][code] += count
    return by_class


def _disagreeing_classes(fingerprints: Sequence[_StereoFingerprint]) -> set[_StereoClassKey]:
    by_class = [_descriptors_by_class(fp) for fp in fingerprints]
    all_classes: set[_StereoClassKey] = set().union(*(set(entry) for entry in by_class))
    return {
        stereo_class
        for stereo_class in all_classes
        if any(entry.get(stereo_class) != by_class[0].get(stereo_class) for entry in by_class)
    }


def _merge_one_constitution(
    label: str,
    comparable: Sequence[tuple[Chem.Mol, _StereoFingerprint]],
) -> Chem.Mol:
    """Collapse comparable records of one constitution into one representative."""
    survivors = [
        (mol, fp)
        for i, (mol, fp) in enumerate(comparable)
        if not any(
            j != i and fp != other and fp <= other for j, (_, other) in enumerate(comparable)
        )
    ]
    first = survivors[0][0]
    if len(survivors) == 1:
        return first

    disagreeing = _disagreeing_classes([fp for _, fp in survivors])
    if not disagreeing:
        return first

    keys = {enantiomer_key(mol) for mol, _ in survivors}
    differing = sum(
        count for (stereo_class, _), count in survivors[0][1].items() if stereo_class in disagreeing
    )
    if len(keys) == 1 and differing >= 2:
        logger.info(
            "%r: %d tautomer records of one constitution are coupled mirror images; keeping one.",
            label,
            len(survivors),
        )
        return first

    classes = _stereo_classes(first)
    atoms = {
        a.GetIdx()
        for a in first.GetAtoms()
        if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        and classes[a.GetIdx()] in disagreeing
    }
    bonds: set[int] = set()
    for b in first.GetBonds():
        if b.GetStereo() == Chem.BondStereo.STEREONONE:
            continue
        u_cls = classes[b.GetBeginAtomIdx()]
        v_cls = classes[b.GetEndAtomIdx()]
        pair_key: tuple[int, int] = (u_cls, v_cls) if u_cls <= v_cls else (v_cls, u_cls)
        if pair_key in disagreeing:
            bonds.add(b.GetIdx())

    logger.info(
        "%r: %d tautomer records of one constitution disagree on %d stereo element(s) "
        "(atom(s) %s); emitting those elements unspecified.",
        label,
        len(survivors),
        len(atoms) + len(bonds),
        sorted(atoms),
    )
    return _clear_stereo(first, atoms, bonds)


def _merge_same_constitution(mols: Sequence[Chem.Mol], label: str) -> list[Chem.Mol]:
    """Merge tautomers sharing one non-isomeric constitution via symmetry-aware CIP multisets."""
    groups: dict[str, list[Chem.Mol]] = defaultdict(list)
    for mol in mols:
        groups[str(Chem.MolToSmiles(mol, isomericSmiles=False))].append(mol)

    merged: list[Chem.Mol] = []
    for group_mols in groups.values():
        fingerprints = [_stereo_fingerprint(m) for m in group_mols]
        comparable = [
            (m, fp) for m, fp in zip(group_mols, fingerprints, strict=True) if fp is not None
        ]
        if comparable:
            merged.append(_merge_one_constitution(label, comparable))
        merged.extend(m for m, fp in zip(group_mols, fingerprints, strict=True) if fp is None)
    return merged


def _stereo_elements(mol: Chem.Mol) -> tuple[set[_StereoElementKey], set[_StereoElementKey]]:
    """Return ``(specified, unspecified)`` potential stereo elements keyed by atom indices."""
    specified: set[_StereoElementKey] = set()
    unspecified: set[_StereoElementKey] = set()
    for element in Chem.FindPotentialStereo(mol):
        key: _StereoElementKey
        if element.type in _BOND_STEREO_TYPES:
            bond = mol.GetBondWithIdx(element.centeredOn)
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            key = ("bond", (u, v) if u <= v else (v, u))
        else:
            key = ("atom", int(element.centeredOn))
        if element.specified == Chem.StereoSpecified.Specified:
            specified.add(key)
        else:
            unspecified.add(key)
    return specified, unspecified


def _expand_cleared(
    mol: Chem.Mol,
    *,
    keep_unspecified: set[_StereoElementKey] | None = None,
    name: str = "",
) -> list[Chem.Mol]:
    """Expand newly opened stereo elements while masking user-unspecified elements."""
    work = Chem.Mol(mol)
    mask_atoms: set[int] = set()
    mask_bonds: set[int] = set()

    if keep_unspecified:
        for element_key in keep_unspecified:
            if element_key[0] == "atom":
                atom_idx = element_key[1]
                atom = work.GetAtomWithIdx(atom_idx)
                if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                    atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
                    mask_atoms.add(atom_idx)
            else:
                u, v = element_key[1]
                bond = work.GetBondBetweenAtoms(u, v)
                if bond is not None and bond.GetStereo() in (
                    Chem.BondStereo.STEREONONE,
                    Chem.BondStereo.STEREOANY,
                ):
                    nbs_u = [
                        nb.GetIdx()
                        for nb in work.GetAtomWithIdx(u).GetNeighbors()
                        if nb.GetIdx() != v
                    ]
                    nbs_v = [
                        nb.GetIdx()
                        for nb in work.GetAtomWithIdx(v).GetNeighbors()
                        if nb.GetIdx() != u
                    ]
                    if nbs_u and nbs_v:
                        bond.SetStereoAtoms(nbs_u[0], nbs_v[0])
                        bond.SetStereo(Chem.BondStereo.STEREOE)
                        mask_bonds.add(bond.GetIdx())

    options = StereoEnumerationOptions(
        unique=True,
        maxIsomers=MAX_STEREOISOMERS,
        onlyUnassigned=True,
    )
    isomers: list[Chem.Mol] = list(EnumerateStereoisomers(work, options=options))
    if len(isomers) >= MAX_STEREOISOMERS:
        label = name or str(Chem.MolToSmiles(mol))
        logger.warning(
            "Stereoisomer expansion hit the cap of %d for %r; results may be truncated.",
            MAX_STEREOISOMERS,
            label,
        )

    by_key: dict[tuple[str, ...], Chem.Mol] = {}
    for isomer in isomers:
        if mask_atoms or mask_bonds:
            isomer = _clear_stereo(isomer, mask_atoms, mask_bonds)
        by_key.setdefault(enantiomer_key(isomer), isomer)
    return list(by_key.values())


def apply_tautomer_stereo_policy(
    reference: Chem.Mol,
    tautomers: Sequence[Chem.Mol],
    core_atoms: set[int],
    *,
    name: str = "",
    expand_cleared_stereo: bool = False,
) -> list[Chem.Mol]:
    """Apply Auto3D's stereo-preservation policy to enumerated tautomers of ``reference``.

    Clears stereo elements that are not justified by either local shift boundaries or
    1-H prototropic transition-graph reachability, drops tautomers contradicting the
    reference configuration on the reference constitution, merges same-constitution
    tautomers via symmetry-aware CIP multisets (retaining one representative of coupled
    mirror pairs), and optionally expands only newly opened stereo elements while
    preserving elements the input intentionally left unspecified.
    """
    if not tautomers:
        return []

    label = name or str(Chem.MolToSmiles(reference))
    cleaned = _apply_stereo_rules(reference, tautomers, core_atoms)
    kept = [taut for taut in cleaned if not _contradicts_reference_stereo(reference, taut)]
    merged = _merge_same_constitution(kept, label)

    ref_specified, ref_unspecified = _stereo_elements(reference)
    open_in_output: set[_StereoElementKey] = set()
    for taut in merged:
        open_in_output |= _stereo_elements(taut)[1]

    opened = ref_specified & open_in_output
    if opened:
        opened_atoms = sorted(el[1] for el in opened if el[0] == "atom")
        opened_bonds = sorted(el[1] for el in opened if el[0] == "bond")
        logger.info(
            "%r: %d stereo element(s) left unspecified by tautomer enumeration "
            "(atom(s) %s, double bond(s) %s).",
            label,
            len(opened),
            opened_atoms,
            opened_bonds,
        )

    if not expand_cleared_stereo:
        return merged

    expanded: list[Chem.Mol] = []
    warned = False
    for taut in merged:
        unspec = _stereo_elements(taut)[1]
        newly_open = unspec - ref_unspecified
        if not newly_open:
            expanded.append(taut)
            continue
        if not warned:
            warned = True
            logger.warning(
                "%r: stereoisomer enumeration is disabled, but tautomer enumeration opened "
                "stereo element(s); expanding opened element(s) with mirror pairs collapsed.",
                label,
            )
        user_open = unspec & ref_unspecified
        expanded.extend(_expand_cleared(taut, keep_unspecified=user_open, name=label))
    return expanded
