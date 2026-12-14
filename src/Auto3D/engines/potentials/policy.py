"""Capability-driven molecular compatibility checks and chemical advisories."""

from __future__ import annotations

from collections.abc import Iterable

from rdkit import Chem
from rdkit.Chem import rdmolops

from Auto3D.domain.multiplicity import electron_count
from Auto3D.engines.potentials.spec import PotentialSpec, format_elements
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.logging import get_logger
from Auto3D.foundation.properties import PropertyKey
from Auto3D.io.records import record_name
from Auto3D.io.results import ValidationIssue

logger = get_logger(__name__)

__all__ = [
    "check_molecule_compatibility",
    "is_open_shell",
    "is_zwitterion",
    "validate_molecules",
]


def _explicit_valid_multiplicity(mol: Chem.Mol) -> int | None:
    """Return a valid explicit ``multiplicity`` property without mutating ``mol``."""
    if not mol.HasProp(PropertyKey.MULTIPLICITY):
        return None
    try:
        value = int(mol.GetProp(PropertyKey.MULTIPLICITY))
    except (ValueError, TypeError):
        return None
    n_electrons = electron_count(mol)
    if value < 1 or value > n_electrons + 1 or value % 2 == n_electrons % 2:
        return None
    return value


def is_open_shell(mol: Chem.Mol) -> bool:
    """Return True if ``mol`` has radical electrons or a valid explicit ``multiplicity > 1``."""
    if any(atom.GetNumRadicalElectrons() > 0 for atom in mol.GetAtoms()):
        return True
    explicit = _explicit_valid_multiplicity(mol)
    return explicit is not None and explicit > 1


def is_zwitterion(mol: Chem.Mol) -> bool:
    """Return True for net-neutral molecules with non-adjacent separated formal charges.

    Excludes locally balanced dipolar bonds such as nitro, N-oxide, sulfoxide, azide,
    and diazo groups where opposite formal charges sit on directly bonded atoms.
    """
    if rdmolops.GetFormalCharge(mol) != 0:
        return False
    cations = [a for a in mol.GetAtoms() if a.GetFormalCharge() > 0]
    anions = [a for a in mol.GetAtoms() if a.GetFormalCharge() < 0]
    if not cations or not anions:
        return False
    free_cation = any(
        not any(nbr.GetFormalCharge() < 0 for nbr in atom.GetNeighbors()) for atom in cations
    )
    free_anion = any(
        not any(nbr.GetFormalCharge() > 0 for nbr in atom.GetNeighbors()) for atom in anions
    )
    return free_cation and free_anion


def check_molecule_compatibility(
    mols: Chem.Mol | Iterable[Chem.Mol],
    spec: PotentialSpec,
) -> list[ValidationIssue]:
    """Check ``mols`` against ``spec.capabilities`` without raising or emitting logs.

    Returns structured :class:`ValidationIssue` entries: ``severity="error"`` for
    hard capability violations (unsupported elements, formal charges, rejected open-shell
    species) and ``severity="warning"`` for chemical advisories (zwitterions on
    neutral-only potentials, open-shell species on single-channel potentials).
    """
    mol_list = [mols] if isinstance(mols, Chem.Mol) else list(mols)
    caps = spec.capabilities
    issues: list[ValidationIssue] = []

    for mol in mol_list:
        name = record_name(mol, fallback="<unnamed>")
        if caps.elements is not None:
            extra = {int(a.GetAtomicNum()) for a in mol.GetAtoms()} - caps.elements
            if extra:
                issues.append(
                    ValidationIssue(
                        line=None,
                        id=name,
                        reason=(
                            f"unsupported element(s) {format_elements(extra)} "
                            f"(supported: {format_elements(caps.elements)})"
                        ),
                        severity="error",
                    )
                )
        if not caps.supports_charge and rdmolops.GetFormalCharge(mol) != 0:
            issues.append(
                ValidationIssue(
                    line=None,
                    id=name,
                    reason=(f"nonzero formal charge ({spec.name} supports neutral molecules only)"),
                    severity="error",
                )
            )
        open_shell = is_open_shell(mol)
        if caps.reject_open_shell and open_shell:
            issues.append(
                ValidationIssue(
                    line=None,
                    id=name,
                    reason=(
                        f"open-shell / radical species ({spec.name} supports "
                        "closed-shell singlets only)"
                    ),
                    severity="error",
                )
            )
        if not caps.supports_charge and is_zwitterion(mol):
            issues.append(
                ValidationIssue(
                    line=None,
                    id=name,
                    reason=(
                        f"net-zero zwitterion on neutral-only potential {spec.name}; "
                        "consider 'aimnet2'"
                    ),
                    severity="warning",
                )
            )
        if not caps.reject_open_shell and not caps.supports_spin and open_shell:
            issues.append(
                ValidationIssue(
                    line=None,
                    id=name,
                    reason=(
                        f"open-shell species on single-channel potential {spec.name}; "
                        "select 'aimnet2-nse' for spin-aware evaluation"
                    ),
                    severity="warning",
                )
            )

    return issues


def validate_molecules(
    mols: Chem.Mol | Iterable[Chem.Mol],
    spec: PotentialSpec,
) -> None:
    """Validate that ``spec`` can represent every molecule in ``mols``.

    Enforces element coverage, charge support, and open-shell rejection strictly from
    ``spec.capabilities``. Emits at most one advisory warning per call for net-zero
    zwitterions on neutral-only potentials and for open-shell species on single-channel
    potentials.

    Raises:
        ConfigurationError: One or more molecules violate ``spec.capabilities``.
    """
    mol_list = [mols] if isinstance(mols, Chem.Mol) else list(mols)
    caps = spec.capabilities

    bad_element_mols: list[str] = []
    unsupported_z: set[int] = set()
    charged_mols: list[str] = []
    open_shell_mols: list[str] = []

    for mol in mol_list:
        name = record_name(mol, fallback="<unnamed>")
        if caps.elements is not None:
            extra = {int(a.GetAtomicNum()) for a in mol.GetAtoms()} - caps.elements
            if extra:
                bad_element_mols.append(name)
                unsupported_z.update(extra)
        if not caps.supports_charge and rdmolops.GetFormalCharge(mol) != 0:
            charged_mols.append(name)
        if caps.reject_open_shell and is_open_shell(mol):
            open_shell_mols.append(name)

    if bad_element_mols or charged_mols or open_shell_mols:
        reasons: list[str] = []
        if bad_element_mols and caps.elements is not None:
            reasons.append(
                f"unsupported element(s) {format_elements(unsupported_z)} in {bad_element_mols} "
                f"(supported: {format_elements(caps.elements)})"
            )
        if charged_mols:
            reasons.append(
                f"nonzero formal charge in {charged_mols} "
                f"({spec.name} supports neutral molecules only)"
            )
        if open_shell_mols:
            reasons.append(
                f"open-shell / radical species in {open_shell_mols} "
                f"({spec.name} supports closed-shell singlets only)"
            )
        raise ConfigurationError(
            f"Potential {spec.name!r} does not cover all input molecules: "
            + "; ".join(reasons)
            + "."
        )

    if not caps.supports_charge and any(is_zwitterion(mol) for mol in mol_list):
        logger.warning(
            "Net-zero zwitterion(s) detected for %s: neutral-only networks without a "
            "charge input extrapolate on separated formal charges; consider 'aimnet2'.",
            spec.name,
        )

    if (
        not caps.reject_open_shell
        and not caps.supports_spin
        and any(is_open_shell(mol) for mol in mol_list)
    ):
        logger.warning(
            "Open-shell species detected for %s: this single-channel potential evaluates "
            "open-shell molecules as closed-shell singlets; select 'aimnet2-nse' for "
            "spin-aware evaluation.",
            spec.name,
        )
