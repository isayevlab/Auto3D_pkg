"""Pluggable per-molecule geometry step optimizers (FIRE and registry)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol, TypeAlias

import torch

from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.foundation.registry import Registry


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


class StepOptimizer(Protocol):
    """Protocol implemented by batched per-molecule coordinate steppers."""

    def step(self, coords: torch.Tensor, forces: torch.Tensor) -> torch.Tensor: ...

    def retain(self, active_idx: torch.Tensor) -> None: ...


StepperFactory: TypeAlias = Callable[[torch.Tensor], StepOptimizer]

_NORM_EPS: Final[float] = 1e-30


class FIRE:
    """Per-molecule independent symplectic-Euler FIRE (Bitzek et al., PRL 2006)."""

    def __init__(self, coords: torch.Tensor, params: FireParams | None = None) -> None:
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
    def factory(cls, preset: str = "auto3d") -> StepperFactory:
        """Build a :data:`StepperFactory` configured from a named :data:`FIRE_PRESETS` entry."""
        key = preset.strip().lower()
        if key not in FIRE_PRESETS:
            available = ", ".join(sorted(FIRE_PRESETS))
            raise ConfigurationError(f"Unknown FIRE preset {preset!r}. Available: {available}.")
        params = FIRE_PRESETS[key]

        def _build(coords: torch.Tensor) -> StepOptimizer:
            return cls(coords, params)

        return _build


STEPPER_REGISTRY: Registry[Callable[..., StepperFactory], str] = Registry(
    "optimizer",
    case_insensitive=True,
    entry_point_group="auto3d.optimizers",
)


def register_stepper(
    name: str,
    factory_builder: Callable[..., StepperFactory],
    *,
    description: str = "",
    aliases: tuple[str, ...] = (),
) -> None:
    """Register a stepper factory builder under ``name``."""
    STEPPER_REGISTRY.register(name, factory_builder, description, aliases=aliases)


def create_stepper_factory(name: str, *, preset: str = "auto3d") -> StepperFactory:
    """Resolve an optimizer by ``name`` and return a configured :data:`StepperFactory`."""
    builder = STEPPER_REGISTRY.resolve(name)
    params = inspect.signature(builder).parameters
    accepts_preset = "preset" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_preset:
        return builder(preset=preset)
    return builder()


register_stepper(
    "fire",
    FIRE.factory,
    description="Symplectic-Euler FIRE optimizer with per-molecule adaptive time stepping",
)
