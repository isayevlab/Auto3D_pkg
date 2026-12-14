"""Batched geometry optimization engine: steppers, OOM/NaN evaluator, loop, and drivers.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.engines.batch_opt`` or
the optimizer registry never eagerly loads PyTorch, NumPy, or RDKit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Steppers & Registry (zero-torch)
    "FIRE",
    "FIRE_PRESETS",
    "FireParams",
    "STEPPER_REGISTRY",
    "StepOptimizer",
    "StepperFactory",
    "create_stepper",
    "list_optimizers",
    "register_optimizer",
    "unregister_optimizer",
    # Evaluator
    "BatchedEvaluator",
    "is_oom_error",
    # Optimization Loop
    "BatchResult",
    "OptimizationState",
    "optimize_batch",
    # Drivers
    "DEFAULT_BUCKET_MAX_COUNT",
    "DEFAULT_BUCKET_SIZE_FACTOR",
    "make_size_buckets",
    "optimize_mols",
    "optimize_sdf",
    "single_point_mols",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Steppers & Registry
    "FIRE": ("Auto3D.engines.batch_opt.steppers", "FIRE"),
    "FIRE_PRESETS": ("Auto3D.engines.batch_opt.steppers", "FIRE_PRESETS"),
    "FireParams": ("Auto3D.engines.batch_opt.steppers", "FireParams"),
    "STEPPER_REGISTRY": ("Auto3D.engines.batch_opt.steppers", "STEPPER_REGISTRY"),
    "StepOptimizer": ("Auto3D.engines.batch_opt.steppers", "StepOptimizer"),
    "StepperFactory": ("Auto3D.engines.batch_opt.steppers", "StepperFactory"),
    "create_stepper": ("Auto3D.engines.batch_opt.steppers", "create_stepper"),
    "list_optimizers": ("Auto3D.engines.batch_opt.steppers", "list_optimizers"),
    "register_optimizer": ("Auto3D.engines.batch_opt.steppers", "register_optimizer"),
    "unregister_optimizer": ("Auto3D.engines.batch_opt.steppers", "unregister_optimizer"),
    # Evaluator
    "BatchedEvaluator": ("Auto3D.engines.batch_opt.evaluator", "BatchedEvaluator"),
    "is_oom_error": ("Auto3D.engines.batch_opt.evaluator", "is_oom_error"),
    # Optimization Loop
    "BatchResult": ("Auto3D.engines.batch_opt.engine", "BatchResult"),
    "OptimizationState": ("Auto3D.engines.batch_opt.engine", "OptimizationState"),
    "optimize_batch": ("Auto3D.engines.batch_opt.engine", "optimize_batch"),
    # Drivers
    "DEFAULT_BUCKET_MAX_COUNT": ("Auto3D.engines.batch_opt.driver", "DEFAULT_BUCKET_MAX_COUNT"),
    "DEFAULT_BUCKET_SIZE_FACTOR": (
        "Auto3D.engines.batch_opt.driver",
        "DEFAULT_BUCKET_SIZE_FACTOR",
    ),
    "make_size_buckets": ("Auto3D.engines.batch_opt.driver", "make_size_buckets"),
    "optimize_mols": ("Auto3D.engines.batch_opt.driver", "optimize_mols"),
    "optimize_sdf": ("Auto3D.engines.batch_opt.driver", "optimize_sdf"),
    "single_point_mols": ("Auto3D.engines.batch_opt.driver", "single_point_mols"),
}

if TYPE_CHECKING:
    from Auto3D.engines.batch_opt.driver import (
        DEFAULT_BUCKET_MAX_COUNT as DEFAULT_BUCKET_MAX_COUNT,
    )
    from Auto3D.engines.batch_opt.driver import (
        DEFAULT_BUCKET_SIZE_FACTOR as DEFAULT_BUCKET_SIZE_FACTOR,
    )
    from Auto3D.engines.batch_opt.driver import make_size_buckets as make_size_buckets
    from Auto3D.engines.batch_opt.driver import optimize_mols as optimize_mols
    from Auto3D.engines.batch_opt.driver import optimize_sdf as optimize_sdf
    from Auto3D.engines.batch_opt.driver import single_point_mols as single_point_mols
    from Auto3D.engines.batch_opt.engine import BatchResult as BatchResult
    from Auto3D.engines.batch_opt.engine import OptimizationState as OptimizationState
    from Auto3D.engines.batch_opt.engine import optimize_batch as optimize_batch
    from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator as BatchedEvaluator
    from Auto3D.engines.batch_opt.evaluator import is_oom_error as is_oom_error
    from Auto3D.engines.batch_opt.steppers import FIRE as FIRE
    from Auto3D.engines.batch_opt.steppers import FIRE_PRESETS as FIRE_PRESETS
    from Auto3D.engines.batch_opt.steppers import STEPPER_REGISTRY as STEPPER_REGISTRY
    from Auto3D.engines.batch_opt.steppers import FireParams as FireParams
    from Auto3D.engines.batch_opt.steppers import StepOptimizer as StepOptimizer
    from Auto3D.engines.batch_opt.steppers import StepperFactory as StepperFactory
    from Auto3D.engines.batch_opt.steppers import create_stepper as create_stepper
    from Auto3D.engines.batch_opt.steppers import list_optimizers as list_optimizers
    from Auto3D.engines.batch_opt.steppers import register_optimizer as register_optimizer
    from Auto3D.engines.batch_opt.steppers import unregister_optimizer as unregister_optimizer
else:

    def __getattr__(name: str) -> Any:
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            return getattr(importlib.import_module(module_name), attr)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    import types

    submodules = {
        name
        for name, obj in globals().items()
        if not name.startswith("_") and isinstance(obj, types.ModuleType)
    }
    return sorted(set(__all__) | submodules)
