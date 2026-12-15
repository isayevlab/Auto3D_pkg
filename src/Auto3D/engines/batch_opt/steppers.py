"""Pluggable per-molecule geometry step optimizers (FIRE and zero-torch registry).

Pure stdlib + ``foundation`` at module import time: ``torch`` is imported lazily
inside :class:`FIRE` methods so inspecting :data:`STEPPER_REGISTRY` or calling
:func:`list_optimizers` never loads PyTorch.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeAlias, runtime_checkable

from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.registry import Registry

if TYPE_CHECKING:
    import torch

__all__ = [
    "FIRE",
    "FIRE_PRESETS",
    "STEPPER_REGISTRY",
    "FireParams",
    "StepOptimizer",
    "StepperFactory",
    "create_stepper",
    "list_optimizers",
    "register_optimizer",
    "unregister_optimizer",
]


def _validate_positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"FIRE option {name!r} must be a finite number, got {value!r}.")
    fval = float(value)
    if not (math.isfinite(fval) and fval > 0.0):
        raise ConfigurationError(f"FIRE option {name!r} must be finite and > 0, got {value!r}.")
    return fval


def _validate_bounded_float(
    name: str,
    value: object,
    *,
    low: float,
    high: float,
    low_inclusive: bool = False,
    high_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigurationError(f"FIRE option {name!r} must be a finite number, got {value!r}.")
    fval = float(value)
    low_ok = fval >= low if low_inclusive else fval > low
    high_ok = fval <= high if high_inclusive else fval < high
    if not (math.isfinite(fval) and low_ok and high_ok):
        low_br = "[" if low_inclusive else "("
        high_br = "]" if high_inclusive else ")"
        raise ConfigurationError(
            f"FIRE option {name!r} must be in {low_br}{low}, {high}{high_br}, got {value!r}."
        )
    return fval


@dataclass(frozen=True, slots=True)
class FireParams:
    """Adaptation and step-limit parameters for symplectic-Euler FIRE."""

    dt_max: float = 0.1
    dt_init: float = 0.1
    maxstep: float = 0.1
    finc: float = 1.5
    fdec: float = 0.7
    astart: float = 0.1
    fa: float = 0.99
    n_min: int = 5
    skip_first_progress_test: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "dt_max", _validate_positive_float("dt_max", self.dt_max))
        object.__setattr__(self, "dt_init", _validate_positive_float("dt_init", self.dt_init))
        object.__setattr__(self, "maxstep", _validate_positive_float("maxstep", self.maxstep))
        if isinstance(self.finc, bool) or not isinstance(self.finc, (int, float)):
            raise ConfigurationError(
                f"FIRE option 'finc' must be a finite number >= 1.0, got {self.finc!r}."
            )
        finc_val = float(self.finc)
        if not (math.isfinite(finc_val) and finc_val >= 1.0):
            raise ConfigurationError(
                f"FIRE option 'finc' must be finite and >= 1.0, got {self.finc!r}."
            )
        object.__setattr__(self, "finc", finc_val)
        object.__setattr__(
            self,
            "fdec",
            _validate_bounded_float("fdec", self.fdec, low=0.0, high=1.0),
        )
        object.__setattr__(
            self,
            "astart",
            _validate_bounded_float("astart", self.astart, low=0.0, high=1.0, low_inclusive=True),
        )
        object.__setattr__(
            self,
            "fa",
            _validate_bounded_float("fa", self.fa, low=0.0, high=1.0),
        )
        if isinstance(self.n_min, bool) or not isinstance(self.n_min, int) or self.n_min < 0:
            raise ConfigurationError(
                f"FIRE option 'n_min' must be a non-negative integer, got {self.n_min!r}."
            )
        if not isinstance(self.skip_first_progress_test, bool):
            raise ConfigurationError(
                "FIRE option 'skip_first_progress_test' must be a boolean, "
                f"got {self.skip_first_progress_test!r}."
            )


_FIRE_PARAM_FIELDS: Final[frozenset[str]] = frozenset(f.name for f in fields(FireParams))

FIRE_PRESETS: Final[dict[str, FireParams]] = {
    "auto3d": FireParams(
        dt_max=0.1,
        dt_init=0.1,
        maxstep=0.1,
        finc=1.5,
        fdec=0.7,
        astart=0.1,
        fa=0.99,
        n_min=5,
        skip_first_progress_test=False,
    ),
    "bitzek2006": FireParams(
        dt_max=1.0,
        dt_init=0.1,
        maxstep=0.2,
        finc=1.1,
        fdec=0.5,
        astart=0.1,
        fa=0.99,
        n_min=5,
        skip_first_progress_test=True,
    ),
}


@runtime_checkable
class StepOptimizer(Protocol):
    """Protocol implemented by batched per-molecule coordinate steppers."""

    def step(self, coords: torch.Tensor, forces: torch.Tensor) -> torch.Tensor: ...

    def retain(self, active_idx: torch.Tensor) -> None: ...


StepperFactory: TypeAlias = Callable[["torch.Tensor"], StepOptimizer]

_NORM_EPS: Final[float] = 1e-30


class FIRE:
    """Per-molecule independent symplectic-Euler FIRE (Bitzek et al., PRL 2006)."""

    def __init__(self, coords: torch.Tensor, params: FireParams | None = None) -> None:
        import torch

        p = FIRE_PRESETS["auto3d"] if params is None else params
        self.params: FireParams = p
        batch_size = int(coords.shape[0])
        device = coords.device
        dtype = coords.dtype

        self.v: torch.Tensor = torch.zeros_like(coords)
        self.Nsteps: torch.Tensor = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.dt: torch.Tensor = torch.full((batch_size,), p.dt_init, dtype=dtype, device=device)
        self.a: torch.Tensor = torch.full((batch_size,), p.astart, dtype=dtype, device=device)
        self.first_step: torch.Tensor = torch.ones(batch_size, dtype=torch.bool, device=device)

    def step(self, coords: torch.Tensor, forces: torch.Tensor) -> torch.Tensor:
        """Advance coordinates one symplectic-Euler FIRE step with per-molecule adaptation."""
        import torch

        p = self.params
        vf = (forces * self.v).flatten(-2, -1).sum(-1)
        progressing = vf > 0.0
        speedup = progressing & (self.Nsteps > p.n_min)

        a3 = self.a.unsqueeze(-1).unsqueeze(-1)
        v_norm = torch.linalg.vector_norm(
            self.v.flatten(-2, -1), ord=2, dim=-1, keepdim=True
        ).unsqueeze(-1)
        f_norm = torch.linalg.vector_norm(
            forces.flatten(-2, -1), ord=2, dim=-1, keepdim=True
        ).unsqueeze(-1)
        v_mixed = (1.0 - a3) * self.v + a3 * v_norm * forces / f_norm.clamp_min(_NORM_EPS)

        prog3 = progressing.unsqueeze(-1).unsqueeze(-1)
        self.v = torch.where(prog3, v_mixed, torch.zeros_like(self.v))

        dt_speedup = (self.dt * p.finc).clamp(max=p.dt_max)
        dt_prog = torch.where(speedup, dt_speedup, self.dt)
        dt_new = torch.where(progressing, dt_prog, self.dt * p.fdec)

        a_prog = torch.where(speedup, self.a * p.fa, self.a)
        a_new = torch.where(progressing, a_prog, torch.full_like(self.a, p.astart))

        nsteps_new = torch.where(progressing, self.Nsteps + 1, torch.zeros_like(self.Nsteps))

        if p.skip_first_progress_test:
            self.dt = torch.where(self.first_step, self.dt, dt_new)
            self.a = torch.where(self.first_step, self.a, a_new)
            self.Nsteps = torch.where(self.first_step, self.Nsteps, nsteps_new)
            self.first_step = torch.zeros_like(self.first_step)
        else:
            self.dt = dt_new
            self.a = a_new
            self.Nsteps = nsteps_new

        dt3 = self.dt.unsqueeze(-1).unsqueeze(-1)
        self.v = self.v + dt3 * forces
        dr = dt3 * self.v

        norm_dr: torch.Tensor = torch.linalg.vector_norm(
            dr.flatten(-2, -1), ord=2, dim=-1, keepdim=True
        ).unsqueeze(-1)
        dr = dr * (p.maxstep / norm_dr.clamp_min(_NORM_EPS)).clamp(max=1.0)
        next_coords: torch.Tensor = coords + dr
        return next_coords

    def retain(self, active_idx: torch.Tensor) -> None:
        """Subset internal state to ``active_idx`` via sync-free ``index_select``."""
        import torch

        if active_idx.dtype != torch.long:
            raise ValueError(
                "FIRE.retain expects an int64 index tensor (torch.long), not a boolean mask."
            )
        self.v = self.v.index_select(0, active_idx)
        self.Nsteps = self.Nsteps.index_select(0, active_idx)
        self.dt = self.dt.index_select(0, active_idx)
        self.a = self.a.index_select(0, active_idx)
        self.first_step = self.first_step.index_select(0, active_idx)

    @classmethod
    def factory(cls, preset: str = "auto3d", **options: Any) -> StepperFactory:
        """Build a :data:`StepperFactory` from a :data:`FIRE_PRESETS` entry and field overrides."""
        if not isinstance(preset, str):
            available = ", ".join(sorted(FIRE_PRESETS))
            raise ConfigurationError(f"Unknown FIRE preset {preset!r}. Available: {available}.")
        key = preset.strip().lower()
        if key not in FIRE_PRESETS:
            available = ", ".join(sorted(FIRE_PRESETS))
            raise ConfigurationError(f"Unknown FIRE preset {preset!r}. Available: {available}.")

        unknown = sorted(set(options) - _FIRE_PARAM_FIELDS)
        if unknown:
            valid = ", ".join(sorted(("preset", *_FIRE_PARAM_FIELDS)))
            bad_keys = ", ".join(repr(k) for k in unknown)
            raise ConfigurationError(f"Unknown FIRE option(s): {bad_keys}. Valid options: {valid}.")

        params = replace(FIRE_PRESETS[key], **options) if options else FIRE_PRESETS[key]
        return _FireFactory(params=params, fire_cls=cls)


@dataclass(frozen=True, slots=True)
class _FireFactory:
    """Picklable :data:`StepperFactory` constructing :class:`FIRE` instances."""

    params: FireParams
    fire_cls: type[FIRE] = FIRE

    def __call__(self, coords: torch.Tensor) -> StepOptimizer:
        return self.fire_cls(coords, self.params)


STEPPER_REGISTRY: Registry[Callable[..., StepperFactory], str] = Registry(
    "optimizer",
    case_insensitive=True,
    entry_point_group="auto3d.optimizers",
)


def register_optimizer(
    name: str,
    factory: Callable[..., StepperFactory],
    *,
    aliases: tuple[str, ...] = (),
    meta: str | None = None,
    replace: bool = False,
) -> None:
    """Register a stepper factory builder under ``name``."""
    STEPPER_REGISTRY.register(
        name,
        factory,
        "" if meta is None else meta,
        aliases=aliases,
        replace=replace,
    )


def unregister_optimizer(name: str) -> bool:
    """Remove an optimizer (and its aliases) from :data:`STEPPER_REGISTRY`."""
    return STEPPER_REGISTRY.unregister(name)


def list_optimizers() -> list[str]:
    """Return canonical names of all registered optimizers sorted alphabetically."""
    return STEPPER_REGISTRY.names()


def create_stepper(name: str, **options: Any) -> StepperFactory:
    """Resolve an optimizer by ``name`` and return a configured :data:`StepperFactory`."""
    if not isinstance(name, str) or not name.strip():
        available = ", ".join(repr(n) for n in STEPPER_REGISTRY.names())
        raise ConfigurationError(f"Unknown optimizer {name!r}. Available: {available}.")
    builder = STEPPER_REGISTRY.resolve(name.strip())
    try:
        sig = inspect.signature(builder)
    except (TypeError, ValueError):
        return builder(**options)
    try:
        bound = sig.bind(**options)
    except TypeError as exc:
        raise ConfigurationError(f"Invalid options for optimizer {name!r}: {exc}") from exc
    return builder(*bound.args, **bound.kwargs)


register_optimizer(
    "fire",
    FIRE.factory,
    meta="Symplectic-Euler FIRE optimizer with per-molecule adaptive time stepping",
)
