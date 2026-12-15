"""Shared Typer option types, zero-torch autocompletion, config parsers, and stdio helpers."""

from __future__ import annotations

import io
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal

import typer

from Auto3D.cli.output import document_stream
from Auto3D.cli.ui_mode import ProgressOptionMode
from Auto3D.foundation.exceptions import ConfigurationError, InputValidationError

if TYPE_CHECKING:
    from rdkit import Chem


class UnsetType:
    """Sentinel distinguishing an omitted CLI option from explicit ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<UNSET>"


UNSET: Final[UnsetType] = UnsetType()


# ---------------------------------------------------------------------------
# Zero-torch / zero-RDKit shell autocompletion callbacks
# ---------------------------------------------------------------------------


def _filter_completions(names: Sequence[str], incomplete: str) -> list[str]:
    prefix = incomplete.casefold()
    return [name for name in names if name.casefold().startswith(prefix)]


def potential_autocomplete(incomplete: str) -> list[str]:
    """Complete registered potential names without loading PyTorch."""
    try:
        from Auto3D.api.potentials import list_potentials

        names = [spec.name for spec in list_potentials()]
    except Exception:
        return []
    return _filter_completions(names, incomplete)


def optimizer_autocomplete(incomplete: str) -> list[str]:
    """Complete registered optimizer names without loading PyTorch."""
    try:
        from Auto3D.engines.batch_opt.steppers import list_optimizers

        names = list_optimizers()
    except Exception:
        return []
    return _filter_completions(names, incomplete)


def isomer_backend_autocomplete(incomplete: str) -> list[str]:
    """Complete registered isomer backend names without loading RDKit."""
    try:
        from Auto3D.engines.isomers.registry import list_isomer_backends

        names = list_isomer_backends()
    except Exception:
        return []
    return _filter_completions(names, incomplete)


def tautomer_backend_autocomplete(incomplete: str) -> list[str]:
    """Complete registered tautomer backend names without loading RDKit."""
    try:
        from Auto3D.engines.isomers.registry import list_tautomer_backends

        names = list_tautomer_backends()
    except Exception:
        return []
    return _filter_completions(names, incomplete)


def thermo_model_autocomplete(incomplete: str) -> list[str]:
    """Complete registered thermochemistry model names without loading PyTorch."""
    try:
        from Auto3D.engines.thermo.rrho import list_thermo_models

        names = list_thermo_models()
    except Exception:
        return []
    return _filter_completions(names, incomplete)


# ---------------------------------------------------------------------------
# Option parsers
# ---------------------------------------------------------------------------


def is_stdio_path(path: Path | None) -> bool:
    """Return True when ``path`` is the standard-stream sentinel ``'-'``."""
    return path is not None and str(path) == "-"


def parse_device_option(device: str) -> str | tuple[str, ...]:
    """Parse ``--device`` supporting ``auto|cpu|cuda|cuda:N`` or comma-separated GPU lists."""
    stripped = device.strip()
    if not stripped:
        raise ConfigurationError("device must not be empty.")
    if "," in stripped:
        parts = tuple(part.strip() for part in stripped.split(",") if part.strip())
        if not parts:
            raise ConfigurationError(f"Invalid empty device list {device!r}.")
        return parts
    return stripped


def parse_patience_option(value: str | None) -> int | None | UnsetType:
    """Parse ``--patience`` where ``0``/``none``/``off`` disables patience and ``None`` is unset."""
    if value is None:
        return UNSET
    norm = value.strip().lower()
    if norm in ("0", "none", "off", "false", "disable", "disabled"):
        return None
    try:
        parsed = int(norm)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid --patience value {value!r}; expected a positive integer or 'off'/'0'."
        ) from exc
    if parsed < 1:
        raise ConfigurationError(
            f"Invalid --patience value {value!r}; expected a positive integer or 'off'/'0'."
        )
    return parsed


def parse_parallel_embedding(value: str | None) -> bool | Literal["auto"] | None:
    """Parse ``--parallel-embedding`` accepting ``auto``, ``on``/``true``, or ``off``/``false``."""
    if value is None:
        return None
    norm = value.strip().lower()
    if norm == "auto":
        return "auto"
    if norm in ("on", "true", "1", "yes"):
        return True
    if norm in ("off", "false", "0", "no"):
        return False
    raise ConfigurationError(
        f"Invalid --parallel-embedding value {value!r}; expected 'auto', 'on', or 'off'."
    )


_OFFLINE_TRUTHY_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes", "on"})


def resolve_offline_flag(
    offline: bool | None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Resolve effective offline mode from CLI ``--offline`` and ``AUTO3D_OFFLINE`` env var."""
    if offline:
        return True
    environ = os.environ if env is None else env
    return environ.get("AUTO3D_OFFLINE", "").strip().lower() in _OFFLINE_TRUTHY_VALUES


def _build_set_value_loader() -> type[Any]:
    import yaml

    class _SetValueLoader(yaml.SafeLoader):
        """YAML SafeLoader without YAML 1.1 timestamp or yes/no/on/off bool coercions."""

    _SetValueLoader.yaml_implicit_resolvers = {
        key: [
            (tag, regexp)
            for tag, regexp in resolvers
            if tag not in ("tag:yaml.org,2002:bool", "tag:yaml.org,2002:timestamp")
        ]
        for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    _SetValueLoader.add_implicit_resolver(
        "tag:yaml.org,2002:bool",
        re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
        list("tTfF"),
    )
    return _SetValueLoader


def _deep_merge_override_dicts(
    target: dict[str, Any],
    incoming: dict[str, Any],
    *,
    path: str,
) -> None:
    """Recursively merge ``incoming`` into ``target``, rejecting scalar/mapping conflicts."""
    for key, val in incoming.items():
        if not isinstance(key, str):
            raise ConfigurationError(
                f"Invalid --set mapping key {key!r} under {path!r}: keys must be strings."
            )
        child_path = f"{path}.{key}"
        if key in target:
            existing = target[key]
            if isinstance(existing, dict) and isinstance(val, dict):
                _deep_merge_override_dicts(existing, val, path=child_path)
            elif isinstance(existing, dict) and not isinstance(val, dict):
                raise ConfigurationError(
                    f"Conflicting --set overrides at {child_path!r}: nested mapping cannot become scalar."
                )
            elif not isinstance(existing, dict) and isinstance(val, dict):
                raise ConfigurationError(
                    f"Conflicting --set overrides at {child_path!r}: scalar cannot hold nested keys."
                )
            else:
                target[key] = val
        elif isinstance(val, dict):
            child: dict[str, Any] = {}
            _deep_merge_override_dicts(child, val, path=child_path)
            target[key] = child
        else:
            target[key] = val


def parse_set_overrides(items: Sequence[str] | None) -> dict[str, Any]:
    """Parse repeatable ``--set key.subkey=val`` overrides into nested config dicts."""
    if not items:
        return {}

    import yaml

    loader_cls = _build_set_value_loader()
    root: dict[str, Any] = {}
    for raw in items:
        if "=" not in raw:
            raise ConfigurationError(
                f"Invalid --set override {raw!r}; expected 'key=value' or 'section.key=value'."
            )
        key_path, raw_val = raw.split("=", 1)
        parts = [seg.strip() for seg in key_path.split(".")]
        if not parts or any(not seg for seg in parts):
            raise ConfigurationError(
                f"Invalid --set key {key_path!r}; dotted key segments must be non-empty."
            )
        try:
            parsed_val = yaml.load(raw_val, Loader=loader_cls)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Failed to parse --set value for {key_path!r} ({raw_val!r}): {exc}"
            ) from exc

        cursor: dict[str, Any] = root
        for seg in parts[:-1]:
            existing = cursor.get(seg)
            if existing is None:
                child: dict[str, Any] = {}
                cursor[seg] = child
                cursor = child
            elif isinstance(existing, dict):
                cursor = existing
            else:
                raise ConfigurationError(
                    f"Conflicting --set overrides at {seg!r}: scalar cannot hold nested keys."
                )

        leaf = parts[-1]
        if leaf in cursor:
            existing = cursor[leaf]
            if isinstance(existing, dict) and isinstance(parsed_val, dict):
                _deep_merge_override_dicts(existing, parsed_val, path=key_path)
                continue
            if isinstance(existing, dict) and not isinstance(parsed_val, dict):
                raise ConfigurationError(
                    f"Conflicting --set overrides at {key_path!r}: nested mapping cannot become scalar."
                )
            if not isinstance(existing, dict) and isinstance(parsed_val, dict):
                raise ConfigurationError(
                    f"Conflicting --set overrides at {key_path!r}: scalar cannot hold nested keys."
                )
        if isinstance(parsed_val, dict):
            nested: dict[str, Any] = {}
            _deep_merge_override_dicts(nested, parsed_val, path=key_path)
            cursor[leaf] = nested
        else:
            cursor[leaf] = parsed_val

    return root


def validate_multiplicity(multiplicity: int) -> int:
    """Validate an explicit ``--multiplicity`` value (>= 1)."""
    if isinstance(multiplicity, bool) or not isinstance(multiplicity, int) or multiplicity < 1:
        raise ConfigurationError(f"--multiplicity must be an integer >= 1, got {multiplicity!r}.")
    return multiplicity


# ---------------------------------------------------------------------------
# Lazy RDKit stdin / stdout & multiplicity helpers
# ---------------------------------------------------------------------------


def read_stdin_input(fmt: Literal["auto", "smi", "sdf"] = "auto") -> list[Chem.Mol]:
    """Read molecules from ``sys.stdin`` as SMILES or SDF (lazy RDKit)."""
    text = sys.stdin.read()
    if not text.strip():
        raise InputValidationError("Standard input is empty; provide molecules on stdin.")

    effective_fmt: Literal["smi", "sdf"]
    if fmt == "auto":
        effective_fmt = "sdf" if ("M  END" in text or "$$$$" in text) else "smi"
    else:
        effective_fmt = fmt

    from rdkit import Chem
    from rdkit.Chem import inchi

    if effective_fmt == "sdf":
        data = text.encode("utf-8")
        supplier = Chem.ForwardSDMolSupplier(io.BytesIO(data), removeHs=False)
        mols: list[Chem.Mol] = []
        for idx, mol in enumerate(supplier):
            if mol is None:
                raise InputValidationError(f"Failed to parse SDF record #{idx + 1} from stdin.")
            mols.append(mol)
        if not mols:
            raise InputValidationError("No molecules found in SDF stream on stdin.")
        return mols

    parsed: list[Chem.Mol] = []
    seen_ids: set[str] = set()
    collision_counts: dict[str, int] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        smiles = parts[0]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise InputValidationError(
                f"Invalid SMILES on stdin line {line_no}: {smiles!r} could not be parsed by RDKit."
            )
        if len(parts) >= 2:
            mol_id = parts[1]
            if mol_id in seen_ids:
                raise InputValidationError(
                    f"Duplicate molecule ID {mol_id!r} on stdin line {line_no}."
                )
        else:
            base_id = inchi.MolToInchiKey(mol) or f"stdin_{line_no}"
            if base_id not in seen_ids:
                mol_id = base_id
                collision_counts[base_id] = 0
            else:
                suffix = collision_counts.get(base_id, 0) + 1
                while f"{base_id}_{suffix}" in seen_ids:
                    suffix += 1
                collision_counts[base_id] = suffix
                mol_id = f"{base_id}_{suffix}"
        seen_ids.add(mol_id)
        mol.SetProp("_Name", mol_id)
        parsed.append(mol)

    if not parsed:
        raise InputValidationError("No molecules found in SMILES stream on stdin.")
    return parsed


def write_mols_to_stdout_sdf(mols: Iterable[Chem.Mol]) -> None:
    """Serialize ``mols`` as an SDF stream directly to :func:`document_stream`."""
    from rdkit import Chem

    buf = io.StringIO()
    with Chem.SDWriter(buf) as writer:
        for mol in mols:
            writer.write(mol)
    stream = document_stream()
    stream.write(buf.getvalue())
    stream.flush()


def stamp_multiplicity_mols(mols: Sequence[Chem.Mol], multiplicity: int) -> list[Chem.Mol]:
    """Return copies of ``mols`` stamped with canonical ``PropertyKey.MULTIPLICITY``."""
    from rdkit import Chem

    from Auto3D.domain.properties import set_multiplicity_prop

    mult = validate_multiplicity(multiplicity)
    stamped: list[Chem.Mol] = []
    for mol in mols:
        copy = Chem.Mol(mol)
        set_multiplicity_prop(copy, mult)
        stamped.append(copy)
    return stamped


# ---------------------------------------------------------------------------
# Reusable Typer parameter type annotations (NO Click exists=True!)
# ---------------------------------------------------------------------------

OptionalInputFile = Annotated[
    Path | None,
    typer.Argument(
        help="Input file (.smi or .sdf), or '-' for stdin. Omit when using -s/--smiles.",
    ),
]
InputFile = Annotated[
    Path,
    typer.Argument(
        help="Input file (.smi or .sdf), or '-' for stdin.",
    ),
]
SdfInputFile = Annotated[
    Path,
    typer.Argument(
        help="Input 3D SDF file (.sdf), or '-' for stdin.",
    ),
]
OutputOption = Annotated[
    Path | None,
    typer.Option(
        "-o",
        "--output",
        help="Output SDF path, or '-' for stdout (default: derived from input).",
        rich_help_panel="Input & Output",
    ),
]
ForceOption = Annotated[
    bool,
    typer.Option(
        "-f",
        "--force",
        help="Overwrite an existing output file.",
        rich_help_panel="Input & Output",
    ),
]
PotentialOption = Annotated[
    str,
    typer.Option(
        "-p",
        "--potential",
        autocompletion=potential_autocomplete,
        help="Potential name (see 'auto3d potentials list') or custom PyTorch model path.",
        rich_help_panel="Potential & Compute",
    ),
]
OptPotentialOption = Annotated[
    str | None,
    typer.Option(
        "-p",
        "--potential",
        autocompletion=potential_autocomplete,
        help="Potential name (see 'auto3d potentials list') or custom model path (default: aimnet2).",
        rich_help_panel="Potential & Compute",
    ),
]
DeviceOption = Annotated[
    str,
    typer.Option(
        "-d",
        "--device",
        help="Compute device: auto, cpu, cuda, or cuda:N.",
        rich_help_panel="Potential & Compute",
    ),
]
OptDeviceOption = Annotated[
    str | None,
    typer.Option(
        "-d",
        "--device",
        help="Compute device: auto, cpu, cuda, cuda:N, or comma-separated cuda:N list (default: auto).",
        rich_help_panel="Potential & Compute",
    ),
]
BatchAtomsOption = Annotated[
    int | None,
    typer.Option(
        "--batch-atoms",
        help="Maximum atoms per optimization/evaluation batch.",
        rich_help_panel="Potential & Compute",
    ),
]
MultiplicityOption = Annotated[
    int | None,
    typer.Option(
        "--multiplicity",
        help="Override spin multiplicity (2S+1) for all input molecules.",
        rich_help_panel="Potential & Compute",
    ),
]
CompileOption = Annotated[
    bool,
    typer.Option(
        "--compile/--no-compile",
        help="Enable torch.compile acceleration where supported.",
        rich_help_panel="Potential & Compute",
    ),
]
AllowTf32Option = Annotated[
    bool,
    typer.Option(
        "--allow-tf32/--no-allow-tf32",
        help="Allow TF32 matrix math on Ampere+ GPUs.",
        rich_help_panel="Potential & Compute",
    ),
]
OfflineOption = Annotated[
    bool,
    typer.Option(
        "--offline",
        help="Disable network downloads; require verified local weight cache (also via AUTO3D_OFFLINE=1).",
        rich_help_panel="Potential & Compute",
    ),
]
ProgressOption = Annotated[
    ProgressOptionMode,
    typer.Option(
        "--progress",
        case_sensitive=False,
        help="Progress display mode: auto, on, or off.",
        rich_help_panel="Output & Diagnostics",
    ),
]
JsonOption = Annotated[
    bool,
    typer.Option(
        "--json",
        help="Emit strict JSON output to stdout.",
        rich_help_panel="Output & Diagnostics",
    ),
]
VerboseOption = Annotated[
    bool,
    typer.Option(
        "-v",
        "--verbose",
        help="Enable verbose logging and show tracebacks on error.",
        rich_help_panel="Output & Diagnostics",
    ),
]
QuietOption = Annotated[
    bool,
    typer.Option(
        "-q",
        "--quiet",
        help="Suppress non-error output.",
        rich_help_panel="Output & Diagnostics",
    ),
]


__all__ = [
    "AllowTf32Option",
    "BatchAtomsOption",
    "CompileOption",
    "DeviceOption",
    "ForceOption",
    "InputFile",
    "JsonOption",
    "MultiplicityOption",
    "OfflineOption",
    "OptDeviceOption",
    "OptPotentialOption",
    "OptionalInputFile",
    "OutputOption",
    "PotentialOption",
    "ProgressOption",
    "QuietOption",
    "SdfInputFile",
    "UNSET",
    "UnsetType",
    "VerboseOption",
    "is_stdio_path",
    "isomer_backend_autocomplete",
    "optimizer_autocomplete",
    "parse_device_option",
    "parse_parallel_embedding",
    "parse_patience_option",
    "parse_set_overrides",
    "potential_autocomplete",
    "read_stdin_input",
    "resolve_offline_flag",
    "stamp_multiplicity_mols",
    "tautomer_backend_autocomplete",
    "thermo_model_autocomplete",
    "validate_multiplicity",
    "write_mols_to_stdout_sdf",
]
