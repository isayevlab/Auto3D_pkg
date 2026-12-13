"""Immutable, strictly validated Pydantic v2 configuration models for Auto3D."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, TypeAlias

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)
from pydantic import ValidationError as PydanticValidationError

from Auto3D.foundation.constants import (
    DEFAULT_BATCH_ATOMS,
    DEFAULT_FORCE_TOL,
    DEFAULT_MAX_STEPS,
    DEFAULT_PATIENCE,
    DEFAULT_RMSD_TOL,
    DEFAULT_THERMO_FORCE_TOL,
    STANDARD_PRESSURE_PA,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.exceptions import ConfigurationError

_CUDA_INDEX_RE = re.compile(r"^cuda:(\d+)$")
_ISOMER_ENGINES = frozenset({"rdkit", "omega"})
_TAUTOMER_ENGINES = frozenset({"rdkit", "oechem"})


def _validate_strict_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"must be an integer, got {value!r}")
    return value


def _validate_finite_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"must be finite, got {value!r}")
    return result


StrictPositiveInt: TypeAlias = Annotated[int, BeforeValidator(_validate_strict_int), Field(ge=1)]
StrictNonNegInt: TypeAlias = Annotated[int, BeforeValidator(_validate_strict_int), Field(ge=0)]
FinitePositiveFloat: TypeAlias = Annotated[
    float, BeforeValidator(_validate_finite_float), Field(gt=0.0)
]
FiniteNonNegFloat: TypeAlias = Annotated[
    float, BeforeValidator(_validate_finite_float), Field(ge=0.0)
]


def _format_validation_error(exc: PydanticValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<config>"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def _assert_string_keys(obj: object, source: str | Path) -> None:
    if isinstance(obj, dict):
        bad = [repr(k) for k in obj if not isinstance(k, str)]
        if bad:
            raise ConfigurationError(
                f"{source} contains non-string config key(s): {', '.join(bad)}."
            )
        for v in obj.values():
            _assert_string_keys(v, source)
    elif isinstance(obj, list):
        for item in obj:
            _assert_string_keys(item, source)


class _ConfigModel(BaseModel):
    """Frozen, extra-forbidding base config converting Pydantic errors to ConfigurationError."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    if not TYPE_CHECKING:

        def __init__(self, /, **data: Any) -> None:
            try:
                super().__init__(**data)
            except PydanticValidationError as exc:
                raise ConfigurationError(_format_validation_error(exc)) from exc

    def with_overrides(self, **changes: Any) -> Self:
        """Return a validated copy with ``changes`` applied."""
        data = self.model_dump()
        data.update(changes)
        return type(self)(**data)


class SelectionConfig(_ConfigModel):
    """Conformer selection strategy (mutually exclusive ``k`` or ``window``) and RMSD dedup."""

    k: StrictPositiveInt | None = None
    window: FiniteNonNegFloat | None = None
    rmsd_tol: FinitePositiveFloat = DEFAULT_RMSD_TOL

    @model_validator(mode="after")
    def _check_exclusive_selectors(self) -> Self:
        if self.k is not None and self.window is not None:
            raise ValueError(
                f"Only one of k or window may be specified, got k={self.k!r}, window={self.window!r}"
            )
        return self

    def require(self) -> None:
        """Raise :class:`ConfigurationError` unless exactly one of ``k`` or ``window`` is set."""
        if self.k is None and self.window is None:
            raise ConfigurationError("Either selection.k or selection.window must be specified.")

    def with_overrides(self, **changes: Any) -> Self:
        """Apply updates with smart selector substitution (setting ``k`` clears ``window``)."""
        data = self.model_dump()
        setting_k = "k" in changes and changes["k"] is not None
        setting_window = "window" in changes and changes["window"] is not None
        if setting_k and not setting_window and "window" not in changes:
            data["window"] = None
        elif setting_window and not setting_k and "k" not in changes:
            data["k"] = None
        data.update(changes)
        return type(self)(**data)


class IsomerConfig(_ConfigModel):
    """3D isomer and conformer embedding settings."""

    engine: str = "rdkit"
    enumerate: bool = True
    max_confs: StrictPositiveInt | None = None
    threads: StrictPositiveInt = 4
    omega_mode: str = "classic"
    parallel: StrictBool | Literal["auto"] = "auto"
    parallel_workers: StrictPositiveInt | None = None
    parallel_threshold: StrictPositiveInt = 10

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in _ISOMER_ENGINES:
            choices = ", ".join(sorted(_ISOMER_ENGINES))
            raise ValueError(f"must be one of {choices}, got {value!r}")
        return normalized

    @field_validator("omega_mode")
    @classmethod
    def _normalize_omega_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("omega_mode must not be empty")
        return normalized


class TautomerConfig(_ConfigModel):
    """Tautomer enumeration settings."""

    enumerate: bool = False
    engine: str = "rdkit"
    pka_norm: bool = True

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in _TAUTOMER_ENGINES:
            choices = ", ".join(sorted(_TAUTOMER_ENGINES))
            raise ValueError(f"must be one of {choices}, got {value!r}")
        return normalized


class OptimizationConfig(_ConfigModel):
    """Geometry optimization stopping criteria and batching parameters."""

    max_steps: StrictPositiveInt = DEFAULT_MAX_STEPS
    force_tol: FinitePositiveFloat = DEFAULT_FORCE_TOL
    patience: StrictPositiveInt | None = DEFAULT_PATIENCE
    batch_atoms: StrictPositiveInt | None = None
    optimizer: str = "fire"
    fire_preset: str = "auto3d"

    @field_validator("optimizer", "fire_preset")
    @classmethod
    def _normalize_nonempty(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("must not be empty")
        return normalized


def _validate_cuda_entry(item: object) -> str:
    if isinstance(item, bool) or not isinstance(item, str):
        raise ValueError(f"device entries must be 'cuda:N' strings, got {item!r}")
    normalized = item.strip().lower()
    match = _CUDA_INDEX_RE.fullmatch(normalized)
    if match is None:
        raise ValueError(f"device entries must be 'cuda:N' (N >= 0), got {item!r}")
    return f"cuda:{int(match.group(1))}"


class ComputeConfig(_ConfigModel):
    """Hardware device selection, memory sizing, and execution mode."""

    device: str | tuple[str, ...] = "auto"
    memory_gb: StrictPositiveInt | None = None
    capacity_per_gb: StrictPositiveInt = 42
    batch_atoms_per_gb: StrictPositiveInt = DEFAULT_BATCH_ATOMS
    allow_tf32: bool = False
    compile_model: bool | None = None
    execution: Literal["auto", "inprocess", "multiprocess"] = "auto"

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, value: object) -> str | tuple[str, ...]:
        if isinstance(value, bool):
            raise ValueError(f"device must be a string or sequence of 'cuda:N', got {value!r}")
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in ("auto", "cpu", "cuda"):
                return normalized
            match = _CUDA_INDEX_RE.fullmatch(normalized)
            if match is not None:
                return f"cuda:{int(match.group(1))}"
            raise ValueError(
                f"device must be 'auto', 'cpu', 'cuda', or 'cuda:N' (N >= 0), got {value!r}"
            )
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError("device sequence must not be empty")
            return tuple(_validate_cuda_entry(item) for item in value)
        raise ValueError(
            f"device must be a device string or non-empty sequence of 'cuda:N', got {value!r}"
        )


class ThermoConfig(_ConfigModel):
    """Ideal-gas and quasi-harmonic thermochemistry calculation settings."""

    temperature: FinitePositiveFloat = STANDARD_TEMPERATURE_K
    pressure_pa: FinitePositiveFloat = STANDARD_PRESSURE_PA
    force_tol: FinitePositiveFloat = DEFAULT_THERMO_FORCE_TOL
    max_steps: StrictPositiveInt = DEFAULT_MAX_STEPS
    imag_cutoff_cm: FinitePositiveFloat = 50.0
    thermo_model: str = "truhlar"
    low_freq_cutoff_cm: FiniteNonNegFloat = 100.0
    relative_gibbs: bool = False

    @field_validator("thermo_model")
    @classmethod
    def _normalize_thermo_model(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("thermo_model must not be empty")
        return normalized


_PRESET_OVERRIDES: dict[str, dict[str, Any]] = {
    "quick": {
        "selection": {"k": 1},
        "optimization": {"max_steps": 500, "patience": 100},
    },
    "balanced": {
        "selection": {"k": 5},
        "optimization": {"max_steps": 2000},
    },
    "thorough": {
        "selection": {"k": 10},
        "optimization": {"max_steps": 5000},
    },
}


class Auto3DConfig(_ConfigModel):
    """Top-level immutable configuration for Auto3D conformer generation."""

    engine: str = "aimnet2"
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    isomers: IsomerConfig = Field(default_factory=IsomerConfig)
    tautomers: TautomerConfig = Field(default_factory=TautomerConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    job_name: str = ""
    keep_intermediates: bool = False

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("engine must not be empty")
        return stripped

    @field_validator("job_name")
    @classmethod
    def _validate_job_name(cls, value: str) -> str:
        if value == "":
            return value
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError(f"job_name must not contain control characters, got {value!r}")
        if any(part == ".." for part in value.replace("\\", "/").split("/")):
            raise ValueError(f"job_name must not contain '..' traversal components, got {value!r}")
        if "/" in value or "\\" in value:
            raise ValueError(f"job_name must not contain path separators, got {value!r}")
        return value

    @classmethod
    def preset(cls, name: str) -> Auto3DConfig:
        """Build a named preset configuration (``quick``, ``balanced``, or ``thorough``)."""
        key = name.strip().lower()
        if key not in _PRESET_OVERRIDES:
            available = ", ".join(sorted(_PRESET_OVERRIDES))
            raise ConfigurationError(f"Unknown preset {name!r}. Available: {available}.")
        return cls().with_overrides(**_PRESET_OVERRIDES[key])

    @classmethod
    def from_yaml(cls, path: str | Path) -> Auto3DConfig:
        """Load and validate an :class:`Auto3DConfig` from a YAML mapping file."""
        import yaml

        yaml_path = Path(path)
        try:
            raw = yaml_path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw)
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigurationError(f"Failed to load YAML config {yaml_path}: {exc}") from exc

        if data is None:
            raise ConfigurationError(f"{yaml_path} is empty; expected a YAML mapping.")
        if not isinstance(data, dict):
            raise ConfigurationError(
                f"{yaml_path} must contain a YAML mapping, got {type(data).__name__}."
            )
        _assert_string_keys(data, yaml_path)
        return cls(**data)

    def to_yaml(self) -> str:
        """Serialize this configuration to a safe-loadable YAML string."""
        import yaml

        return str(yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False))

    def with_overrides(self, **changes: Any) -> Self:
        """Return a validated copy supporting nested dict updates and selector substitution."""
        updated: dict[str, Any] = {name: getattr(self, name) for name in type(self).model_fields}
        for key, value in changes.items():
            current = updated.get(key)
            if isinstance(current, _ConfigModel) and isinstance(value, dict):
                if not all(isinstance(k, str) for k in value):
                    raise ConfigurationError(f"{key} override keys must all be strings.")
                updated[key] = current.with_overrides(**value)
            else:
                updated[key] = value
        return type(self)(**updated)
