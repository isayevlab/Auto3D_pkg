"""Immutable, strictly validated Pydantic v2 configuration models for Auto3D 4.0."""

from __future__ import annotations

import json
import math
import re
import tomllib
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Self, TypeAlias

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
    DEFAULT_EMBED_TIMEOUT_S,
    DEFAULT_FORCE_TOL,
    DEFAULT_IMAG_CUTOFF_CM,
    DEFAULT_LOW_FREQ_CUTOFF_CM,
    DEFAULT_MAX_STEPS,
    DEFAULT_PATIENCE,
    DEFAULT_RANDOM_SEED,
    DEFAULT_RMSD_TOL,
    DEFAULT_THERMO_FORCE_TOL,
    STANDARD_PRESSURE_PA,
    STANDARD_TEMPERATURE_K,
)
from Auto3D.foundation.exceptions import ConfigurationError, OutputExistsError
from Auto3D.foundation.fs import atomic_write_path

_CUDA_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"^cuda:(\d+)$")


class Preset(StrEnum):
    """Named Auto3D configuration presets."""

    QUICK = "quick"
    BALANCED = "balanced"
    THOROUGH = "thorough"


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


StrictInt: TypeAlias = Annotated[int, BeforeValidator(_validate_strict_int)]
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
    if isinstance(obj, Mapping):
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


def _coerce_device_like(value: object) -> object:
    """Convert duck-typed device objects (e.g. ``torch.device``) to strings without importing torch."""
    if not isinstance(value, (bool, str, list, tuple, type)) and isinstance(
        getattr(value, "type", None), str
    ):
        return str(value)
    return value


def _validate_cuda_entry(item: object) -> str:
    coerced = _coerce_device_like(item)
    if isinstance(coerced, bool) or not isinstance(coerced, str):
        raise ValueError(f"device entries must be 'cuda:N' strings, got {item!r}")
    normalized = coerced.strip().lower()
    match = _CUDA_INDEX_RE.fullmatch(normalized)
    if match is None:
        raise ValueError(f"device entries must be 'cuda:N' (N >= 0), got {item!r}")
    return f"cuda:{int(match.group(1))}"


class _ConfigModel(BaseModel):
    """Frozen, extra-forbidding base config converting Pydantic errors to ConfigurationError."""

    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)

    if not TYPE_CHECKING:

        def __init__(self, /, **data: Any) -> None:
            try:
                super().__init__(**data)
            except PydanticValidationError as exc:
                raise ConfigurationError(_format_validation_error(exc)) from exc

        @classmethod
        def model_validate(cls, obj: Any, **kwargs: Any) -> Self:
            try:
                return super().model_validate(obj, **kwargs)
            except PydanticValidationError as exc:
                raise ConfigurationError(_format_validation_error(exc)) from exc

        @classmethod
        def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> Self:
            try:
                return super().model_validate_json(json_data, **kwargs)
            except PydanticValidationError as exc:
                raise ConfigurationError(_format_validation_error(exc)) from exc

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Return a validated copy, routing ``update`` through :meth:`with_overrides`."""
        if update is not None:
            if not all(isinstance(k, str) for k in update):
                raise ConfigurationError("model_copy update keys must all be strings.")
            copied = self.with_overrides(**dict(update))
            return BaseModel.model_copy(copied, deep=True) if deep else copied
        return super().model_copy(deep=deep)

    def with_overrides(self, **changes: Any) -> Self:
        """Return a validated copy, recursively merging nested config mappings."""
        updated: dict[str, Any] = {name: getattr(self, name) for name in type(self).model_fields}
        for key, value in changes.items():
            current = updated.get(key)
            if isinstance(current, _ConfigModel) and isinstance(value, Mapping):
                if not all(isinstance(k, str) for k in value):
                    raise ConfigurationError(f"{key} override keys must all be strings.")
                updated[key] = current.with_overrides(**dict(value))
            else:
                updated[key] = value
        return type(self)(**updated)

    @classmethod
    def validate_partial(cls, data: Mapping[str, Any]) -> Self:
        """Validate a partial mapping of config keys against this model's schema."""
        if not isinstance(data, Mapping):
            raise ConfigurationError(f"Config data must be a mapping, got {type(data).__name__}.")
        raw = dict(data)
        _assert_string_keys(raw, "<partial config>")
        return cls(**raw)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return the JSON Schema dictionary for this configuration model."""
        return cls.model_json_schema()

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load and validate a configuration from a YAML mapping file."""
        import yaml

        yaml_path = Path(path)
        try:
            raw = yaml_path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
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

    @classmethod
    def from_json(cls, path: str | Path) -> Self:
        """Load and validate a configuration from a JSON object file."""
        json_path = Path(path)
        try:
            raw = json_path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ConfigurationError(f"Failed to load JSON config {json_path}: {exc}") from exc

        if not isinstance(data, dict):
            raise ConfigurationError(
                f"{json_path} must contain a JSON object, got {type(data).__name__}."
            )
        _assert_string_keys(data, json_path)
        return cls(**data)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this configuration to a JSON string."""
        return json.dumps(self.model_dump(mode="json"), indent=indent, allow_nan=False)

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        """Load and validate a configuration from a TOML file using stdlib :mod:`tomllib`."""
        toml_path = Path(path)
        try:
            raw = toml_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigurationError(f"Failed to read TOML config {toml_path}: {exc}") from exc

        if not raw.strip():
            raise ConfigurationError(f"{toml_path} is empty; expected a TOML table.")
        try:
            data = tomllib.loads(raw)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigurationError(f"Failed to parse TOML config {toml_path}: {exc}") from exc

        _assert_string_keys(data, toml_path)
        return cls(**data)

    @classmethod
    def from_file(cls, path: str | Path) -> Self:
        """Load and validate a configuration from ``.yaml``, ``.yml``, ``.json``, or ``.toml``."""
        cfg_path = Path(path)
        suffix = cfg_path.suffix.casefold()
        if suffix in (".yaml", ".yml"):
            return cls.from_yaml(cfg_path)
        if suffix == ".json":
            return cls.from_json(cfg_path)
        if suffix == ".toml":
            return cls.from_toml(cfg_path)
        raise ConfigurationError(
            f"Unsupported config file extension {cfg_path.suffix!r} for {cfg_path}; "
            "expected .yaml, .yml, .json, or .toml."
        )

    def to_file(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically write this configuration to ``.yaml``, ``.yml``, or ``.json``."""
        target = Path(path)
        suffix = target.suffix.casefold()
        if suffix in (".yaml", ".yml"):
            content = self.to_yaml()
        elif suffix == ".json":
            content = self.to_json() + "\n"
        else:
            raise ConfigurationError(
                f"Unsupported config output extension {target.suffix!r} for {target}; "
                "expected .yaml, .yml, or .json."
            )

        if not overwrite and (target.exists() or target.is_symlink()):
            raise OutputExistsError(target)

        with atomic_write_path(target, suffix=suffix) as tmp_path:
            tmp_path.write_text(content, encoding="utf-8")
        return target


class SelectionConfig(_ConfigModel):
    """Conformer selection strategy (mutually exclusive ``top_k`` or ``window_kcal_mol``)."""

    top_k: StrictPositiveInt | None = 1
    window_kcal_mol: FiniteNonNegFloat | None = None
    rmsd_tol: FinitePositiveFloat = DEFAULT_RMSD_TOL

    @model_validator(mode="before")
    @classmethod
    def _default_top_k_when_window_given(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            has_window = "window_kcal_mol" in data and data["window_kcal_mol"] is not None
            if has_window and "top_k" not in data:
                return {**data, "top_k": None}
        return data

    @model_validator(mode="after")
    def _check_exclusive_selectors(self) -> Self:
        if self.top_k is not None and self.window_kcal_mol is not None:
            raise ValueError(
                "Only one of top_k or window_kcal_mol may be specified, "
                f"got top_k={self.top_k!r}, window_kcal_mol={self.window_kcal_mol!r}"
            )
        if self.top_k is None and self.window_kcal_mol is None:
            raise ValueError("Either top_k or window_kcal_mol must be specified.")
        return self

    def with_overrides(self, **changes: Any) -> Self:
        """Apply updates with smart selector substitution (setting one clears the other)."""
        data = self.model_dump()
        setting_top_k = "top_k" in changes and changes["top_k"] is not None
        setting_window = "window_kcal_mol" in changes and changes["window_kcal_mol"] is not None
        if setting_top_k and not setting_window and "window_kcal_mol" not in changes:
            data["window_kcal_mol"] = None
        elif setting_window and not setting_top_k and "top_k" not in changes:
            data["top_k"] = None
        data.update(changes)
        return type(self)(**data)


class IsomerConfig(_ConfigModel):
    """3D isomer and conformer embedding settings."""

    backend: str = "rdkit"
    enumerate_stereo: bool = True
    max_conformers: StrictPositiveInt | None = None
    threads: StrictPositiveInt = 4
    parallel: StrictBool | Literal["auto"] = "auto"
    parallel_workers: StrictPositiveInt | None = None
    parallel_threshold: StrictPositiveInt = 10
    random_seed: StrictInt = DEFAULT_RANDOM_SEED
    embed_timeout_s: StrictPositiveInt = DEFAULT_EMBED_TIMEOUT_S
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backend")
    @classmethod
    def _normalize_backend(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("backend must not be empty")
        return normalized


class TautomerConfig(_ConfigModel):
    """Tautomer enumeration settings."""

    enabled: bool = False
    backend: str = "rdkit"
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("backend")
    @classmethod
    def _normalize_backend(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("backend must not be empty")
        return normalized


class OptimizationConfig(_ConfigModel):
    """Geometry optimization stopping criteria and batching parameters."""

    optimizer: str = "fire"
    options: dict[str, Any] = Field(default_factory=dict)
    max_steps: StrictPositiveInt = DEFAULT_MAX_STEPS
    force_tol: FinitePositiveFloat = DEFAULT_FORCE_TOL
    patience: StrictPositiveInt | None = DEFAULT_PATIENCE
    batch_atoms: StrictPositiveInt | None = None

    @field_validator("optimizer")
    @classmethod
    def _normalize_optimizer(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("optimizer must not be empty")
        return normalized


class ThermoConfig(_ConfigModel):
    """Ideal-gas and quasi-harmonic thermochemistry calculation settings."""

    model: str = "truhlar"
    model_options: dict[str, Any] = Field(default_factory=dict)
    temperature_k: FinitePositiveFloat = STANDARD_TEMPERATURE_K
    pressure_pa: FinitePositiveFloat = STANDARD_PRESSURE_PA
    low_freq_cutoff_cm: FiniteNonNegFloat = DEFAULT_LOW_FREQ_CUTOFF_CM
    imag_cutoff_cm: FinitePositiveFloat = DEFAULT_IMAG_CUTOFF_CM
    force_tol: FinitePositiveFloat = DEFAULT_THERMO_FORCE_TOL
    max_steps: StrictNonNegInt = DEFAULT_MAX_STEPS
    relative_gibbs: bool = False

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str) -> str:
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("model must not be empty")
        return normalized


class ComputeConfig(_ConfigModel):
    """Hardware device selection, memory sizing, determinism, and execution mode."""

    device: str | tuple[str, ...] = "auto"
    memory_gb: StrictPositiveInt | None = None
    batch_atoms_per_gb: StrictPositiveInt = DEFAULT_BATCH_ATOMS
    molecules_per_gb: StrictPositiveInt = 42
    execution: Literal["auto", "inprocess", "multiprocess"] = "auto"
    allow_tf32: bool = False
    compile_model: bool = False
    deterministic: bool | None = None
    random_seed: (
        Annotated[int, BeforeValidator(_validate_strict_int), Field(ge=0, lt=2**32)] | None
    ) = None
    offline: bool = False

    @field_validator("device", mode="before")
    @classmethod
    def _validate_device(cls, value: object) -> str | tuple[str, ...]:
        coerced = _coerce_device_like(value)
        if isinstance(coerced, bool):
            raise ValueError(f"device must be a string or sequence of 'cuda:N', got {value!r}")
        if isinstance(coerced, str):
            normalized = coerced.strip().lower()
            if normalized in ("auto", "cpu", "cuda"):
                return normalized
            match = _CUDA_INDEX_RE.fullmatch(normalized)
            if match is not None:
                return f"cuda:{int(match.group(1))}"
            raise ValueError(
                f"device must be 'auto', 'cpu', 'cuda', or 'cuda:N' (N >= 0), got {value!r}"
            )
        if isinstance(coerced, (list, tuple)):
            if not coerced:
                raise ValueError("device sequence must not be empty")
            return tuple(_validate_cuda_entry(item) for item in coerced)
        raise ValueError(
            f"device must be a device string or non-empty sequence of 'cuda:N', got {value!r}"
        )


_PRESET_OVERRIDES: Final[dict[Preset, dict[str, Any]]] = {
    Preset.QUICK: {
        "selection": {"top_k": 1},
        "optimization": {"max_steps": 1000, "force_tol": 0.02},
    },
    Preset.BALANCED: {
        "selection": {"top_k": 5},
    },
    Preset.THOROUGH: {
        "selection": {"window_kcal_mol": 5.0},
        "optimization": {"max_steps": 5000, "force_tol": 0.005},
    },
}


class Auto3DConfig(_ConfigModel):
    """Top-level immutable configuration for Auto3D workflows."""

    potential: str = "aimnet2"
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    isomers: IsomerConfig = Field(default_factory=IsomerConfig)
    tautomers: TautomerConfig = Field(default_factory=TautomerConfig)
    optimization: OptimizationConfig = Field(default_factory=OptimizationConfig)
    thermo: ThermoConfig = Field(default_factory=ThermoConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    job_name: str | None = None
    keep_intermediates: bool = False

    @field_validator("potential")
    @classmethod
    def _validate_potential(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("potential must not be empty")
        return stripped

    @field_validator("job_name")
    @classmethod
    def _validate_job_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("job_name must not be empty when specified")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError(f"job_name must not contain control characters, got {value!r}")
        if "/" in value or "\\" in value:
            raise ValueError(f"job_name must not contain path separators, got {value!r}")
        if stripped in (".", "..") or any(
            part == ".." for part in value.replace("\\", "/").split("/")
        ):
            raise ValueError(f"job_name must not contain '..' traversal components, got {value!r}")
        return stripped

    @classmethod
    def preset(cls, name: Preset | str, /, **overrides: Any) -> Self:
        """Build a named preset configuration (``quick``, ``balanced``, or ``thorough``)."""
        if not isinstance(name, str):
            available = ", ".join(p.value for p in Preset)
            raise ConfigurationError(f"Unknown preset {name!r}. Available: {available}.")
        key_str = name.strip().lower()
        try:
            preset_key = Preset(key_str)
        except ValueError as exc:
            available = ", ".join(p.value for p in Preset)
            raise ConfigurationError(f"Unknown preset {name!r}. Available: {available}.") from exc

        cfg = cls().with_overrides(**_PRESET_OVERRIDES[preset_key])
        if overrides:
            return cfg.with_overrides(**overrides)
        return cfg


__all__ = [
    "Auto3DConfig",
    "ComputeConfig",
    "FiniteNonNegFloat",
    "FinitePositiveFloat",
    "IsomerConfig",
    "OptimizationConfig",
    "Preset",
    "SelectionConfig",
    "StrictInt",
    "StrictNonNegInt",
    "StrictPositiveInt",
    "TautomerConfig",
    "ThermoConfig",
]
