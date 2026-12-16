"""Typed immutable result dataclasses and ergonomic accessors for Auto3D 4.0 workflows."""

from __future__ import annotations

import html
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, Self, overload, runtime_checkable

from Auto3D.foundation.constants import (
    HARTREE_TO_EV,
    HARTREE_TO_KCAL_PER_MOL,
    HARTREE_TO_KJ_PER_MOL,
    R_KCAL_PER_MOL_K,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.events import ProgressEvent, StageId
from Auto3D.foundation.exceptions import InputValidationError, OptimizationError
from Auto3D.foundation.fs import check_output_overwrite
from Auto3D.foundation.properties import EnergyBasis, EnergyUnit, PropertyKey

if TYPE_CHECKING:
    from rdkit import Chem

_HARTREE_UNIT_SCALE: Final[dict[str, float]] = {
    "hartree": 1.0,
    "ev": HARTREE_TO_EV,
    "kcal/mol": HARTREE_TO_KCAL_PER_MOL,
    "kj/mol": HARTREE_TO_KJ_PER_MOL,
}

_EXTRA_FLOAT_KEYS: Final[tuple[PropertyKey, ...]] = (
    PropertyKey.H_HARTREE,
    PropertyKey.S_HARTREE_PER_K,
    PropertyKey.ZPE_HARTREE,
    PropertyKey.TAUTOMER_REL_KCAL_MOL,
    PropertyKey.TEMPERATURE_K,
    PropertyKey.PRESSURE_PA,
    PropertyKey.MAX_IMAGINARY_CM,
)
_EXTRA_INT_KEYS: Final[tuple[PropertyKey, ...]] = (
    PropertyKey.MULTIPLICITY,
    PropertyKey.SYMMETRY_NUMBER,
    PropertyKey.THERMO_VIB_MODES,
    PropertyKey.N_IMAGINARY_MODES,
    PropertyKey.N_INVERTED_IMAGINARY_MODES,
    PropertyKey.N_RAISED_MODES,
)
_EXTRA_BOOL_KEYS: Final[tuple[PropertyKey, ...]] = (
    PropertyKey.STEREO_CHANGED,
    PropertyKey.OSCILLATING,
    PropertyKey.IS_TRANSITION_STATE,
)
_EXTRA_STR_KEYS: Final[tuple[PropertyKey, ...]] = (
    PropertyKey.OPT_FAILED,
    PropertyKey.THERMO_MODEL,
    PropertyKey.THERMO_CONVENTION,
    PropertyKey.THERMO_STANDARD_STATE,
    PropertyKey.THERMO_LINEARITY,
    PropertyKey.THERMO_FAILED,
)


def _finite_float_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _rounded_elapsed(value: float) -> float:
    return round(value, 3) if math.isfinite(value) else value


def _resolve_unit_scale(unit: EnergyUnit | str) -> float:
    if not isinstance(unit, str):
        raise ValueError(
            f"Unsupported energy unit {unit!r}; expected one of 'hartree', 'ev', 'kcal/mol', 'kj/mol'."
        )
    key = unit.strip().lower()
    if key not in _HARTREE_UNIT_SCALE:
        raise ValueError(
            f"Unsupported energy unit {unit!r}; expected one of 'hartree', 'ev', 'kcal/mol', 'kj/mol'."
        )
    return _HARTREE_UNIT_SCALE[key]


def _resolve_basis(basis: EnergyBasis | str) -> EnergyBasis:
    if isinstance(basis, EnergyBasis):
        return basis
    if isinstance(basis, str):
        try:
            return EnergyBasis(basis.strip().lower())
        except ValueError:
            pass
    valid = ", ".join(b.value for b in EnergyBasis)
    raise ValueError(f"Unsupported energy basis {basis!r}; expected one of: {valid}.")


def _read_optional_float(mol: Chem.Mol, prop: PropertyKey) -> float | None:
    if not mol.HasProp(prop):
        return None
    try:
        value = float(mol.GetProp(prop))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _read_optional_int(mol: Chem.Mol, prop: PropertyKey) -> int | None:
    if not mol.HasProp(prop):
        return None
    try:
        return int(str(mol.GetProp(prop)).strip())
    except (TypeError, ValueError):
        return None


def _read_optional_bool(mol: Chem.Mol, prop: PropertyKey) -> bool | None:
    if not mol.HasProp(prop):
        return None
    raw = str(mol.GetProp(prop)).strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return None


def _read_optional_str(mol: Chem.Mol, prop: PropertyKey) -> str | None:
    if not mol.HasProp(prop):
        return None
    return str(mol.GetProp(prop)).strip()


def _mol_name(mol: Chem.Mol) -> str:
    if mol.HasProp("_Name"):
        return str(mol.GetProp("_Name")).strip()
    return ""


def _mol_group_key(mol: Chem.Mol, index: int) -> str:
    """Resolve the canonical molecule grouping ID without stripping user ID suffixes."""
    name = _mol_name(mol)
    if name:
        return name
    prop_id = _read_optional_str(mol, PropertyKey.ID) or ""
    if prop_id:
        return prop_id
    return f"mol_{index}"


@dataclass(frozen=True, slots=True)
class FailedRecord:
    """An input molecule or record that failed or was skipped during a pipeline stage."""

    id: str
    reason: str
    stage: str
    source_index: int | None = None
    smiles: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "reason": self.reason,
            "stage": self.stage,
            "source_index": self.source_index,
            "smiles": self.smiles,
        }


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One error or warning discovered while validating an input source."""

    line: int | None
    id: str | None
    reason: str
    severity: Literal["error", "warning"] = "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line,
            "id": self.id,
            "reason": self.reason,
            "severity": self.severity,
        }


@runtime_checkable
class ThermoRecordProtocol(Protocol):
    """Structural protocol satisfied by single-molecule thermochemistry records."""

    @property
    def mol(self) -> Chem.Mol: ...

    @property
    def terms(self) -> Any: ...

    @property
    def spectrum(self) -> Any: ...

    @property
    def projection(self) -> Any: ...

    @property
    def converged(self) -> bool: ...

    @property
    def failed_reason(self) -> str | None: ...


class _MolResultMixin:
    """Shared collection, energy-analysis, export, and rich display mixin for molecule results."""

    __slots__ = ()

    if TYPE_CHECKING:

        @property
        def output_path(self) -> Path | None: ...

        @property
        def molecules(self) -> tuple[Chem.Mol, ...] | None: ...

        @property
        def failures(self) -> tuple[FailedRecord, ...]: ...

        @property
        def elapsed_seconds(self) -> float: ...

        @property
        def potential(self) -> str | None: ...

    def _resolved_mols(self) -> tuple[Chem.Mol, ...]:
        """Return in-memory molecules, or lazily stream them from ``output_path``."""
        mols = self.molecules
        if mols is not None:
            return mols
        if self.output_path is not None and self.output_path.exists():
            from Auto3D.io.sdf import open_sdf

            with open_sdf(self.output_path, remove_hs=False) as supplier:
                return tuple(mol for mol in supplier if mol is not None)
        return ()

    def _mol_energy_hartree(
        self,
        index: int,
        mol: Chem.Mol,
        basis: EnergyBasis,
    ) -> float | None:
        prop = PropertyKey.G_HARTREE if basis is EnergyBasis.GIBBS else PropertyKey.E_HARTREE
        return _read_optional_float(mol, prop)

    def _grouped_indexed_mols(self) -> dict[str, list[tuple[int, Chem.Mol]]]:
        groups: dict[str, list[tuple[int, Chem.Mol]]] = {}
        for idx, mol in enumerate(self._resolved_mols()):
            key = _mol_group_key(mol, idx)
            groups.setdefault(key, []).append((idx, mol))
        return groups

    def __len__(self) -> int:
        return len(self._resolved_mols())

    def __iter__(self) -> Iterator[Chem.Mol]:
        return iter(self._resolved_mols())

    @overload
    def __getitem__(self, index: int) -> Chem.Mol: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[Chem.Mol, ...]: ...

    def __getitem__(self, index: int | slice) -> Chem.Mol | tuple[Chem.Mol, ...]:
        return self._resolved_mols()[index]

    def __bool__(self) -> bool:
        return len(self) > 0

    @property
    def ok(self) -> bool:
        """Return True when no failures were recorded."""
        return not self.failures

    def raise_for_failures(self) -> Self:
        """Raise :class:`OptimizationError` if any failures were recorded; return ``self`` otherwise."""
        if not self.failures:
            return self
        preview = "; ".join(f"{f.id} [{f.stage}]: {f.reason}" for f in self.failures[:5])
        if len(self.failures) > 5:
            preview += f"; ... and {len(self.failures) - 5} more"
        raise OptimizationError(
            f"{type(self).__name__} recorded {len(self.failures)} failure(s): {preview}"
        )

    def to_mols(self) -> list[Chem.Mol]:
        """Return molecules as a mutable list, loading from ``output_path`` when needed."""
        return list(self._resolved_mols())

    def to_sdf(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically write result molecules to ``path``."""
        from Auto3D.io.sdf import write_sdf_atomic

        target = Path(path)
        check_output_overwrite(target, overwrite=overwrite)
        return write_sdf_atomic(target, self._resolved_mols())

    def by_molecule(self) -> dict[str, tuple[Chem.Mol, ...]]:
        """Group result molecules by molecule ID in first-seen order."""
        return {
            mol_id: tuple(mol for _, mol in entries)
            for mol_id, entries in self._grouped_indexed_mols().items()
        }

    def energies(
        self,
        *,
        basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
        unit: EnergyUnit = "hartree",
    ) -> tuple[float | None, ...]:
        """Return per-record energies in ``unit`` for ``basis`` (``None`` where absent)."""
        resolved_basis = _resolve_basis(basis)
        scale = _resolve_unit_scale(unit)
        values: list[float | None] = []
        for idx, mol in enumerate(self._resolved_mols()):
            ha = self._mol_energy_hartree(idx, mol, resolved_basis)
            values.append(_finite_float_or_none(ha * scale) if ha is not None else None)
        return tuple(values)

    def relative_energies(
        self,
        *,
        basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
        unit: EnergyUnit = "kcal/mol",
    ) -> dict[str, tuple[float | None, ...]]:
        """Return per-molecule relative energies referenced to each molecule's minimum."""
        resolved_basis = _resolve_basis(basis)
        scale = _resolve_unit_scale(unit)
        out: dict[str, tuple[float | None, ...]] = {}
        for mol_id, entries in self._grouped_indexed_mols().items():
            raw = [self._mol_energy_hartree(idx, mol, resolved_basis) for idx, mol in entries]
            finite = [e for e in raw if e is not None]
            if not finite:
                out[mol_id] = tuple(None for _ in entries)
                continue
            e_min = min(finite)
            out[mol_id] = tuple(
                _finite_float_or_none((e - e_min) * scale) if e is not None else None for e in raw
            )
        return out

    def boltzmann_weights(
        self,
        *,
        temperature_k: float = STANDARD_TEMPERATURE_K,
        basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
    ) -> dict[str, tuple[float, ...]]:
        """Return normalized Boltzmann weights per molecule group at ``temperature_k``."""
        if (
            isinstance(temperature_k, bool)
            or not isinstance(temperature_k, (int, float))
            or not (math.isfinite(temperature_k) and temperature_k > 0.0)
        ):
            raise ValueError(
                f"temperature_k must be a finite positive number, got {temperature_k!r}"
            )

        resolved_basis = _resolve_basis(basis)
        kt_kcal = R_KCAL_PER_MOL_K * float(temperature_k)
        out: dict[str, tuple[float, ...]] = {}
        for mol_id, entries in self._grouped_indexed_mols().items():
            raw = [self._mol_energy_hartree(idx, mol, resolved_basis) for idx, mol in entries]
            finite = [e for e in raw if e is not None]
            if not finite:
                out[mol_id] = tuple(0.0 for _ in entries)
                continue
            e_min = min(finite)
            if kt_kcal <= 0.0:
                unnormalized = [1.0 if e == e_min else 0.0 for e in raw]
            else:
                unnormalized = [
                    math.exp(-((e - e_min) * HARTREE_TO_KCAL_PER_MOL) / kt_kcal)
                    if e is not None
                    else 0.0
                    for e in raw
                ]
            total = sum(unnormalized)
            out[mol_id] = tuple(w / total for w in unnormalized)
        return out

    def lowest_energy(
        self,
        mol_id: str | None = None,
        *,
        basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
    ) -> Chem.Mol:
        """Return the lowest-energy molecule overall (``mol_id=None``) or for ``mol_id``."""
        resolved_basis = _resolve_basis(basis)
        candidates: list[tuple[int, Chem.Mol]]
        if mol_id is not None:
            groups = self._grouped_indexed_mols()
            if mol_id not in groups:
                raise KeyError(mol_id)
            candidates = groups[mol_id]
        else:
            candidates = list(enumerate(self._resolved_mols()))
            if not candidates:
                raise ValueError(f"{type(self).__name__} contains no molecules.")

        scored: list[tuple[float, Chem.Mol]] = []
        for idx, mol in candidates:
            energy = self._mol_energy_hartree(idx, mol, resolved_basis)
            if energy is not None:
                scored.append((energy, mol))

        if not scored:
            scope = f"molecule {mol_id!r}" if mol_id is not None else type(self).__name__
            raise ValueError(
                f"No structure in {scope} has a finite {resolved_basis.value!r} energy."
            )
        return min(scored, key=lambda pair: pair[0])[1]

    def lowest_by_molecule(
        self,
        *,
        basis: EnergyBasis | Literal["electronic", "gibbs"] = EnergyBasis.ELECTRONIC,
    ) -> dict[str, Chem.Mol]:
        """Return a mapping of ``mol_id -> lowest-energy Mol`` for each group with finite energy."""
        resolved_basis = _resolve_basis(basis)
        best: dict[str, Chem.Mol] = {}
        for mol_id, entries in self._grouped_indexed_mols().items():
            scored = [
                (energy, mol)
                for idx, mol in entries
                if (energy := self._mol_energy_hartree(idx, mol, resolved_basis)) is not None
            ]
            if scored:
                best[mol_id] = min(scored, key=lambda pair: pair[0])[1]
        return best

    def to_records(self) -> list[dict[str, Any]]:
        """Return flat JSON-safe per-molecule property records using :class:`PropertyKey`."""
        records: list[dict[str, Any]] = []
        for idx, mol in enumerate(self._resolved_mols()):
            name = _mol_name(mol)
            prop_id = _read_optional_str(mol, PropertyKey.ID) or name
            e_ha = self._mol_energy_hartree(idx, mol, EnergyBasis.ELECTRONIC)
            g_ha = self._mol_energy_hartree(idx, mol, EnergyBasis.GIBBS)
            record: dict[str, Any] = {
                "index": idx,
                "name": name,
                PropertyKey.ID.value: prop_id,
                PropertyKey.E_HARTREE.value: e_ha,
                PropertyKey.E_REL_KCAL_MOL.value: _read_optional_float(
                    mol, PropertyKey.E_REL_KCAL_MOL
                ),
                PropertyKey.G_HARTREE.value: g_ha,
                PropertyKey.G_REL_KCAL_MOL.value: _read_optional_float(
                    mol, PropertyKey.G_REL_KCAL_MOL
                ),
                PropertyKey.CONVERGED.value: _read_optional_bool(mol, PropertyKey.CONVERGED),
                PropertyKey.FMAX_EV_A.value: _read_optional_float(mol, PropertyKey.FMAX_EV_A),
            }
            for fkey in _EXTRA_FLOAT_KEYS:
                if mol.HasProp(fkey):
                    record[fkey.value] = _read_optional_float(mol, fkey)
            for ikey in _EXTRA_INT_KEYS:
                if mol.HasProp(ikey):
                    record[ikey.value] = _read_optional_int(mol, ikey)
            for bkey in _EXTRA_BOOL_KEYS:
                if mol.HasProp(bkey):
                    record[bkey.value] = _read_optional_bool(mol, bkey)
            for skey in _EXTRA_STR_KEYS:
                if mol.HasProp(skey):
                    record[skey.value] = _read_optional_str(mol, skey)
            records.append(record)
        return records

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe metadata dictionary for this result."""
        raise NotImplementedError

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize :meth:`to_dict` to strict JSON (disallowing NaN/Infinity)."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def summary(self) -> str:
        """Return a concise one-line human-readable summary."""
        raise NotImplementedError

    def _repr_fields(self) -> list[tuple[str, Any]]:
        raise NotImplementedError

    def __repr__(self) -> str:
        parts = ", ".join(f"{k}={v!r}" for k, v in self._repr_fields())
        return f"{type(self).__name__}({parts})"

    def __rich__(self) -> Any:
        from rich.markup import escape as escape_markup
        from rich.panel import Panel
        from rich.table import Table

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", justify="right")
        grid.add_column()
        for label, value in self._repr_fields():
            grid.add_row(escape_markup(label), escape_markup(str(value)))
        border = "green" if self.ok else "yellow"
        return Panel(
            grid,
            title=escape_markup(type(self).__name__),
            subtitle=escape_markup(self.summary()),
            border_style=border,
        )

    def _repr_html_(self) -> str:
        title = html.escape(type(self).__name__)
        summary_text = html.escape(self.summary())
        rows = "".join(
            f"<tr><th style='text-align:left;padding:2px 8px'>{html.escape(label)}</th>"
            f"<td style='padding:2px 8px'>{html.escape(str(value))}</td></tr>"
            for label, value in self._repr_fields()
        )
        preview = ""
        if self.molecules is not None and self.molecules:
            recs = self.to_records()
            shown = recs[:10]
            body = "".join(
                "<tr>"
                f"<td style='padding:2px 6px'>{html.escape(str(r[PropertyKey.ID.value]))}</td>"
                f"<td style='padding:2px 6px'>{'' if r[PropertyKey.E_HARTREE.value] is None else f'{r[PropertyKey.E_HARTREE.value]:.6f}'}</td>"
                f"<td style='padding:2px 6px'>{'' if r[PropertyKey.E_REL_KCAL_MOL.value] is None else f'{r[PropertyKey.E_REL_KCAL_MOL.value]:.3f}'}</td>"
                f"<td style='padding:2px 6px'>{'' if r[PropertyKey.CONVERGED.value] is None else html.escape(str(r[PropertyKey.CONVERGED.value]))}</td>"
                "</tr>"
                for r in shown
            )
            more = (
                f"<p style='margin:4px 0 0'><em>... and {len(recs) - len(shown)} more</em></p>"
                if len(recs) > len(shown)
                else ""
            )
            preview = (
                "<table style='border-collapse:collapse;margin-top:6px'>"
                "<thead><tr>"
                "<th style='padding:2px 6px'>id</th>"
                "<th style='padding:2px 6px'>e_hartree</th>"
                "<th style='padding:2px 6px'>e_rel_kcal_mol</th>"
                "<th style='padding:2px 6px'>converged</th>"
                "</tr></thead>"
                f"<tbody>{body}</tbody></table>{more}"
            )
        return (
            f"<div><strong>{title}</strong> &mdash; {summary_text}"
            f"<table style='border-collapse:collapse;margin-top:4px'><tbody>{rows}</tbody></table>"
            f"{preview}</div>"
        )


@dataclass(frozen=True, slots=True, repr=False)
class ConformerResult(_MolResultMixin):
    """Output of conformer generation."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...] | None
    n_molecules: int
    n_conformers: int
    failures: tuple[FailedRecord, ...] = ()
    elapsed_seconds: float = 0.0
    job_dir: Path | None = None
    potential: str | None = None

    def _repr_fields(self) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [
            ("n_molecules", self.n_molecules),
            ("n_conformers", self.n_conformers),
            ("failures", len(self.failures)),
            ("elapsed_seconds", _rounded_elapsed(self.elapsed_seconds)),
        ]
        if self.potential is not None:
            fields.append(("potential", self.potential))
        if self.output_path is not None:
            fields.append(("output_path", self.output_path))
        if self.job_dir is not None:
            fields.append(("job_dir", self.job_dir))
        return fields

    def summary(self) -> str:
        pot = f" [{self.potential}]" if self.potential else ""
        return (
            f"ConformerResult{pot}: {self.n_conformers} conformer(s) for "
            f"{self.n_molecules} molecule(s), {len(self.failures)} failure(s) "
            f"({self.elapsed_seconds:.2f}s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": self.n_molecules,
            "n_conformers": self.n_conformers,
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": _finite_float_or_none(self.elapsed_seconds),
            "job_dir": str(self.job_dir) if self.job_dir is not None else None,
            "potential": self.potential,
        }


@dataclass(frozen=True, slots=True, repr=False)
class EnergyResult(_MolResultMixin):
    """Output of single-point energy evaluation."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    energies_hartree: tuple[float, ...]
    failures: tuple[FailedRecord, ...] = ()
    elapsed_seconds: float = 0.0
    potential: str | None = None

    def _mol_energy_hartree(
        self,
        index: int,
        mol: Chem.Mol,
        basis: EnergyBasis,
    ) -> float | None:
        from_prop = _MolResultMixin._mol_energy_hartree(self, index, mol, basis)
        if from_prop is not None:
            return from_prop
        if basis is EnergyBasis.ELECTRONIC and 0 <= index < len(self.energies_hartree):
            return _finite_float_or_none(self.energies_hartree[index])
        return None

    def _repr_fields(self) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [
            ("n_molecules", len(self.molecules)),
            ("failures", len(self.failures)),
            ("elapsed_seconds", _rounded_elapsed(self.elapsed_seconds)),
        ]
        if self.potential is not None:
            fields.append(("potential", self.potential))
        if self.output_path is not None:
            fields.append(("output_path", self.output_path))
        return fields

    def summary(self) -> str:
        pot = f" [{self.potential}]" if self.potential else ""
        return (
            f"EnergyResult{pot}: {len(self.molecules)} molecule(s) evaluated, "
            f"{len(self.failures)} failure(s) ({self.elapsed_seconds:.2f}s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": len(self.molecules),
            "energies_hartree": [_finite_float_or_none(e) for e in self.energies_hartree],
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": _finite_float_or_none(self.elapsed_seconds),
            "potential": self.potential,
        }


@dataclass(frozen=True, slots=True, repr=False)
class OptimizeResult(_MolResultMixin):
    """Output of standalone geometry optimization."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    n_converged: int
    n_failed: int
    failures: tuple[FailedRecord, ...] = ()
    elapsed_seconds: float = 0.0
    potential: str | None = None

    @property
    def converged(self) -> tuple[Chem.Mol, ...]:
        """Molecules marked as converged via :attr:`PropertyKey.CONVERGED`."""
        return tuple(
            mol for mol in self.molecules if _read_optional_bool(mol, PropertyKey.CONVERGED) is True
        )

    @property
    def unconverged(self) -> tuple[Chem.Mol, ...]:
        """Molecules not marked as converged via :attr:`PropertyKey.CONVERGED`."""
        return tuple(
            mol
            for mol in self.molecules
            if _read_optional_bool(mol, PropertyKey.CONVERGED) is not True
        )

    @property
    def energies_hartree(self) -> tuple[float | None, ...]:
        """Electronic energies in Hartree for each optimized molecule."""
        return self.energies(basis=EnergyBasis.ELECTRONIC, unit="hartree")

    @property
    def fmax_ev_a(self) -> tuple[float | None, ...]:
        """Final maximum atomic force norm (eV/Angstrom) for each molecule."""
        return tuple(_read_optional_float(mol, PropertyKey.FMAX_EV_A) for mol in self.molecules)

    def _repr_fields(self) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [
            ("n_molecules", len(self.molecules)),
            ("n_converged", self.n_converged),
            ("n_failed", self.n_failed),
            ("failures", len(self.failures)),
            ("elapsed_seconds", _rounded_elapsed(self.elapsed_seconds)),
        ]
        if self.potential is not None:
            fields.append(("potential", self.potential))
        if self.output_path is not None:
            fields.append(("output_path", self.output_path))
        return fields

    def summary(self) -> str:
        pot = f" [{self.potential}]" if self.potential else ""
        n_skipped = sum(1 for f in self.failures if f.stage == StageId.PREFLIGHT.value)
        skipped_part = f", {n_skipped} skipped" if n_skipped > 0 else ""
        return (
            f"OptimizeResult{pot}: {self.n_converged}/{len(self.molecules)} converged, "
            f"{self.n_failed} failed{skipped_part} ({self.elapsed_seconds:.2f}s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": len(self.molecules),
            "n_converged": self.n_converged,
            "n_failed": self.n_failed,
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": _finite_float_or_none(self.elapsed_seconds),
            "potential": self.potential,
        }


@dataclass(frozen=True, slots=True, repr=False)
class ThermoResult(_MolResultMixin):
    """Output of harmonic / quasi-harmonic thermochemistry calculation."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    records: tuple[ThermoRecordProtocol, ...]
    n_succeeded: int
    n_failed: int
    n_transition_states: int = 0
    failures: tuple[FailedRecord, ...] = ()
    elapsed_seconds: float = 0.0
    temperature_k: float | None = STANDARD_TEMPERATURE_K
    model: str = "truhlar"
    potential: str | None = None

    def _mol_energy_hartree(
        self,
        index: int,
        mol: Chem.Mol,
        basis: EnergyBasis,
    ) -> float | None:
        from_prop = _MolResultMixin._mol_energy_hartree(self, index, mol, basis)
        if from_prop is not None:
            return from_prop
        if 0 <= index < len(self.records):
            terms = self.records[index].terms
            if terms is not None:
                attr = "gibbs_hartree" if basis is EnergyBasis.GIBBS else "electronic_hartree"
                val = getattr(terms, attr, None)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    return _finite_float_or_none(float(val))
        return None

    def _term_series(self, term_attr: str, fallback_prop: PropertyKey) -> tuple[float | None, ...]:
        if self.records:
            out: list[float | None] = []
            for rec in self.records:
                if rec.terms is not None:
                    val = getattr(rec.terms, term_attr, None)
                    out.append(
                        _finite_float_or_none(float(val))
                        if isinstance(val, (int, float)) and not isinstance(val, bool)
                        else None
                    )
                else:
                    out.append(_read_optional_float(rec.mol, fallback_prop))
            return tuple(out)
        return tuple(_read_optional_float(mol, fallback_prop) for mol in self.molecules)

    @property
    def succeeded(self) -> tuple[ThermoRecordProtocol, ...]:
        """Thermochemistry records that completed cleanly without a failure reason."""
        return tuple(rec for rec in self.records if rec.failed_reason is None)

    @property
    def failed(self) -> tuple[ThermoRecordProtocol, ...]:
        """Thermochemistry records with a non-empty ``failed_reason``."""
        return tuple(rec for rec in self.records if rec.failed_reason is not None)

    @property
    def transition_states(self) -> tuple[ThermoRecordProtocol, ...]:
        """Thermochemistry records flagged as saddle points / transition states."""
        return tuple(
            rec
            for rec in self.records
            if (
                rec.spectrum is not None
                and bool(getattr(rec.spectrum, "is_transition_state", False))
            )
            or rec.failed_reason == "transition_state"
        )

    @property
    def gibbs_hartree(self) -> tuple[float | None, ...]:
        """Ideal-gas / qRRHO Gibbs free energy ``G(T, P)`` in Hartree per record."""
        return self._term_series("gibbs_hartree", PropertyKey.G_HARTREE)

    @property
    def enthalpies_hartree(self) -> tuple[float | None, ...]:
        """Ideal-gas enthalpy ``H(T)`` in Hartree per record."""
        return self._term_series("enthalpy_hartree", PropertyKey.H_HARTREE)

    @property
    def entropies_hartree_per_k(self) -> tuple[float | None, ...]:
        """Ideal-gas / qRRHO entropy ``S(T, P)`` in Hartree/K per record."""
        return self._term_series("entropy_hartree_per_k", PropertyKey.S_HARTREE_PER_K)

    @property
    def zpes_hartree(self) -> tuple[float | None, ...]:
        """Zero-point vibrational energy (ZPE) in Hartree per record."""
        return self._term_series("zpe_hartree", PropertyKey.ZPE_HARTREE)

    @property
    def frequencies_cm(self) -> tuple[tuple[float, ...] | None, ...]:
        """Projected vibrational wavenumbers (cm^-1, negative for imaginary modes) per record."""
        freqs: list[tuple[float, ...] | None] = []
        for rec in self.records:
            if rec.spectrum is None:
                freqs.append(None)
                continue
            raw = getattr(rec.spectrum, "raw_wavenumbers_cm", None)
            if raw is None:
                raw = getattr(rec.spectrum, "real_wavenumbers_cm", None)
            freqs.append(tuple(float(v) for v in raw) if raw is not None else None)
        return tuple(freqs)

    def _repr_fields(self) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [
            ("n_molecules", len(self.molecules)),
            ("n_succeeded", self.n_succeeded),
            ("n_failed", self.n_failed),
            ("n_transition_states", self.n_transition_states),
            ("temperature_k", self.temperature_k),
            ("model", self.model),
            ("failures", len(self.failures)),
            ("elapsed_seconds", _rounded_elapsed(self.elapsed_seconds)),
        ]
        if self.potential is not None:
            fields.append(("potential", self.potential))
        if self.output_path is not None:
            fields.append(("output_path", self.output_path))
        return fields

    def summary(self) -> str:
        pot = f" [{self.potential}]" if self.potential else ""
        temp_part = (
            f" at {self.temperature_k:g} K"
            if self.temperature_k is not None and math.isfinite(self.temperature_k)
            else ""
        )
        return (
            f"ThermoResult{pot}: {self.n_succeeded} succeeded, {self.n_failed} failed, "
            f"{self.n_transition_states} TS{temp_part} ({self.model}, "
            f"{self.elapsed_seconds:.2f}s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": len(self.molecules),
            "n_succeeded": self.n_succeeded,
            "n_failed": self.n_failed,
            "n_transition_states": self.n_transition_states,
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": _finite_float_or_none(self.elapsed_seconds),
            "temperature_k": _finite_float_or_none(self.temperature_k),
            "model": self.model,
            "potential": self.potential,
        }


@dataclass(frozen=True, slots=True, repr=False)
class TautomerResult(_MolResultMixin):
    """Output of tautomer enumeration and selection."""

    output_path: Path | None
    molecules: tuple[Chem.Mol, ...]
    n_molecules: int
    n_tautomers: int
    failures: tuple[FailedRecord, ...] = ()
    elapsed_seconds: float = 0.0
    job_dir: Path | None = None
    potential: str | None = None

    def _repr_fields(self) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [
            ("n_molecules", self.n_molecules),
            ("n_tautomers", self.n_tautomers),
            ("failures", len(self.failures)),
            ("elapsed_seconds", _rounded_elapsed(self.elapsed_seconds)),
        ]
        if self.potential is not None:
            fields.append(("potential", self.potential))
        if self.output_path is not None:
            fields.append(("output_path", self.output_path))
        if self.job_dir is not None:
            fields.append(("job_dir", self.job_dir))
        return fields

    def summary(self) -> str:
        pot = f" [{self.potential}]" if self.potential else ""
        return (
            f"TautomerResult{pot}: {self.n_tautomers} tautomer(s) for "
            f"{self.n_molecules} molecule(s), {len(self.failures)} failure(s) "
            f"({self.elapsed_seconds:.2f}s)"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "n_molecules": self.n_molecules,
            "n_tautomers": self.n_tautomers,
            "failures": [f.to_dict() for f in self.failures],
            "elapsed_seconds": _finite_float_or_none(self.elapsed_seconds),
            "job_dir": str(self.job_dir) if self.job_dir is not None else None,
            "potential": self.potential,
        }


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Aggregate result of validating an input file or record stream."""

    source: Path | str
    valid: bool
    n_records: int
    issues: tuple[ValidationIssue, ...] = ()

    def __bool__(self) -> bool:
        return self.valid

    def raise_if_invalid(self) -> Self:
        """Raise :class:`InputValidationError` when ``valid`` is False; return ``self`` otherwise."""
        if self.valid:
            return self
        preview = "; ".join(
            f"{f'line {issue.line}' if issue.line is not None else 'input'}"
            f"{f' ({issue.id})' if issue.id else ''}: {issue.reason}"
            for issue in self.issues[:5]
        )
        if len(self.issues) > 5:
            preview += f"; ... and {len(self.issues) - 5} more"
        raise InputValidationError(
            f"Validation failed for {self.source} ({len(self.issues)} issue(s)): {preview}"
        )

    def summary(self) -> str:
        status = "valid" if self.valid else "invalid"
        issue_text = f", {len(self.issues)} issue(s)" if self.issues else ""
        return (
            f"ValidationResult: {status} ({self.n_records} record(s){issue_text}) [{self.source}]"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "valid": self.valid,
            "n_records": self.n_records,
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def __rich__(self) -> Any:
        from rich.markup import escape as escape_markup
        from rich.panel import Panel
        from rich.table import Table

        if self.issues:
            table = Table(show_header=True, header_style="bold")
            table.add_column("Line", justify="right")
            table.add_column("ID")
            table.add_column("Severity")
            table.add_column("Reason")
            for issue in self.issues:
                sev_style = "red" if issue.severity == "error" else "yellow"
                table.add_row(
                    "-" if issue.line is None else str(issue.line),
                    escape_markup(issue.id) if issue.id else "-",
                    f"[{sev_style}]{escape_markup(issue.severity)}[/{sev_style}]",
                    escape_markup(issue.reason),
                )
            body: Any = table
        else:
            body = (
                f"[green]Valid[/green]: {self.n_records} record(s) in "
                f"{escape_markup(str(self.source))}"
            )

        border = "green" if self.valid else "red"
        return Panel(
            body,
            title="ValidationResult",
            subtitle=escape_markup(self.summary()),
            border_style=border,
        )

    def _repr_html_(self) -> str:
        status = "Valid" if self.valid else "Invalid"
        color = "#1a7f37" if self.valid else "#cf222e"
        header = (
            f"<div><strong style='color:{color}'>ValidationResult ({status})</strong> &mdash; "
            f"{self.n_records} record(s) in <code>{html.escape(str(self.source))}</code>"
        )
        if not self.issues:
            return f"{header}</div>"
        rows = "".join(
            "<tr>"
            f"<td style='padding:2px 6px'>{'' if i.line is None else i.line}</td>"
            f"<td style='padding:2px 6px'>{html.escape(i.id or '')}</td>"
            f"<td style='padding:2px 6px'>{html.escape(i.severity)}</td>"
            f"<td style='padding:2px 6px'>{html.escape(i.reason)}</td>"
            "</tr>"
            for i in self.issues[:20]
        )
        more = (
            f"<p style='margin:4px 0 0'><em>... and {len(self.issues) - 20} more</em></p>"
            if len(self.issues) > 20
            else ""
        )
        return (
            f"{header}<table style='border-collapse:collapse;margin-top:4px'>"
            "<thead><tr>"
            "<th style='padding:2px 6px'>line</th>"
            "<th style='padding:2px 6px'>id</th>"
            "<th style='padding:2px 6px'>severity</th>"
            "<th style='padding:2px 6px'>reason</th>"
            "</tr></thead>"
            f"<tbody>{rows}</tbody></table>{more}</div>"
        )


__all__ = [
    "ConformerResult",
    "EnergyResult",
    "FailedRecord",
    "OptimizeResult",
    "ProgressEvent",
    "TautomerResult",
    "ThermoRecordProtocol",
    "ThermoResult",
    "ValidationIssue",
    "ValidationResult",
]
