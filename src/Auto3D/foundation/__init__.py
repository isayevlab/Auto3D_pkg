"""Foundation layer (L0): stdlib and Pydantic primitives for Auto3D.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.foundation`` or
pure-stdlib submodules (such as ``process``, ``constants``, ``events``, or
``properties``) never eagerly loads Pydantic, PyYAML, or heavier packages.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Config
    "Auto3DConfig",
    "ComputeConfig",
    "IsomerConfig",
    "OptimizationConfig",
    "Preset",
    "SelectionConfig",
    "TautomerConfig",
    "ThermoConfig",
    # Properties
    "EnergyBasis",
    "EnergyUnit",
    "PropertyKey",
    # Events
    "AdvisoryEvent",
    "EventBus",
    "EventSink",
    "ItemProgressEvent",
    "ProgressEvent",
    "RunEvent",
    "RunStartedEvent",
    "StageEvent",
    "StageId",
    "StageStatus",
    "WorkerStatusEvent",
    # Exceptions
    "Auto3DError",
    "ConfigurationError",
    "DependencyError",
    "FileFormatError",
    "GPUError",
    "InputValidationError",
    "NumericalError",
    "OptimizationError",
    "OutputExistsError",
    "PotentialError",
    "PotentialLoadError",
    # Registry
    "Entry",
    "Registry",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Auto3DConfig": ("Auto3D.foundation.config", "Auto3DConfig"),
    "ComputeConfig": ("Auto3D.foundation.config", "ComputeConfig"),
    "IsomerConfig": ("Auto3D.foundation.config", "IsomerConfig"),
    "OptimizationConfig": ("Auto3D.foundation.config", "OptimizationConfig"),
    "Preset": ("Auto3D.foundation.config", "Preset"),
    "SelectionConfig": ("Auto3D.foundation.config", "SelectionConfig"),
    "TautomerConfig": ("Auto3D.foundation.config", "TautomerConfig"),
    "ThermoConfig": ("Auto3D.foundation.config", "ThermoConfig"),
    "EnergyBasis": ("Auto3D.foundation.properties", "EnergyBasis"),
    "EnergyUnit": ("Auto3D.foundation.properties", "EnergyUnit"),
    "PropertyKey": ("Auto3D.foundation.properties", "PropertyKey"),
    "AdvisoryEvent": ("Auto3D.foundation.events", "AdvisoryEvent"),
    "EventBus": ("Auto3D.foundation.events", "EventBus"),
    "EventSink": ("Auto3D.foundation.events", "EventSink"),
    "ItemProgressEvent": ("Auto3D.foundation.events", "ItemProgressEvent"),
    "ProgressEvent": ("Auto3D.foundation.events", "ProgressEvent"),
    "RunEvent": ("Auto3D.foundation.events", "RunEvent"),
    "RunStartedEvent": ("Auto3D.foundation.events", "RunStartedEvent"),
    "StageEvent": ("Auto3D.foundation.events", "StageEvent"),
    "StageId": ("Auto3D.foundation.events", "StageId"),
    "StageStatus": ("Auto3D.foundation.events", "StageStatus"),
    "WorkerStatusEvent": ("Auto3D.foundation.events", "WorkerStatusEvent"),
    "Auto3DError": ("Auto3D.foundation.exceptions", "Auto3DError"),
    "ConfigurationError": ("Auto3D.foundation.exceptions", "ConfigurationError"),
    "DependencyError": ("Auto3D.foundation.exceptions", "DependencyError"),
    "FileFormatError": ("Auto3D.foundation.exceptions", "FileFormatError"),
    "GPUError": ("Auto3D.foundation.exceptions", "GPUError"),
    "InputValidationError": ("Auto3D.foundation.exceptions", "InputValidationError"),
    "NumericalError": ("Auto3D.foundation.exceptions", "NumericalError"),
    "OptimizationError": ("Auto3D.foundation.exceptions", "OptimizationError"),
    "OutputExistsError": ("Auto3D.foundation.exceptions", "OutputExistsError"),
    "PotentialError": ("Auto3D.foundation.exceptions", "PotentialError"),
    "PotentialLoadError": ("Auto3D.foundation.exceptions", "PotentialLoadError"),
    "Entry": ("Auto3D.foundation.registry", "Entry"),
    "Registry": ("Auto3D.foundation.registry", "Registry"),
}

if TYPE_CHECKING:
    from Auto3D.foundation.config import (
        Auto3DConfig as Auto3DConfig,
    )
    from Auto3D.foundation.config import (
        ComputeConfig as ComputeConfig,
    )
    from Auto3D.foundation.config import (
        IsomerConfig as IsomerConfig,
    )
    from Auto3D.foundation.config import (
        OptimizationConfig as OptimizationConfig,
    )
    from Auto3D.foundation.config import (
        Preset as Preset,
    )
    from Auto3D.foundation.config import (
        SelectionConfig as SelectionConfig,
    )
    from Auto3D.foundation.config import (
        TautomerConfig as TautomerConfig,
    )
    from Auto3D.foundation.config import (
        ThermoConfig as ThermoConfig,
    )
    from Auto3D.foundation.events import (
        AdvisoryEvent as AdvisoryEvent,
    )
    from Auto3D.foundation.events import (
        EventBus as EventBus,
    )
    from Auto3D.foundation.events import (
        EventSink as EventSink,
    )
    from Auto3D.foundation.events import (
        ItemProgressEvent as ItemProgressEvent,
    )
    from Auto3D.foundation.events import (
        ProgressEvent as ProgressEvent,
    )
    from Auto3D.foundation.events import (
        RunEvent as RunEvent,
    )
    from Auto3D.foundation.events import (
        RunStartedEvent as RunStartedEvent,
    )
    from Auto3D.foundation.events import (
        StageEvent as StageEvent,
    )
    from Auto3D.foundation.events import (
        StageId as StageId,
    )
    from Auto3D.foundation.events import (
        StageStatus as StageStatus,
    )
    from Auto3D.foundation.events import (
        WorkerStatusEvent as WorkerStatusEvent,
    )
    from Auto3D.foundation.exceptions import (
        Auto3DError as Auto3DError,
    )
    from Auto3D.foundation.exceptions import (
        ConfigurationError as ConfigurationError,
    )
    from Auto3D.foundation.exceptions import (
        DependencyError as DependencyError,
    )
    from Auto3D.foundation.exceptions import (
        FileFormatError as FileFormatError,
    )
    from Auto3D.foundation.exceptions import (
        GPUError as GPUError,
    )
    from Auto3D.foundation.exceptions import (
        InputValidationError as InputValidationError,
    )
    from Auto3D.foundation.exceptions import (
        NumericalError as NumericalError,
    )
    from Auto3D.foundation.exceptions import (
        OptimizationError as OptimizationError,
    )
    from Auto3D.foundation.exceptions import (
        OutputExistsError as OutputExistsError,
    )
    from Auto3D.foundation.exceptions import (
        PotentialError as PotentialError,
    )
    from Auto3D.foundation.exceptions import (
        PotentialLoadError as PotentialLoadError,
    )
    from Auto3D.foundation.properties import (
        EnergyBasis as EnergyBasis,
    )
    from Auto3D.foundation.properties import (
        EnergyUnit as EnergyUnit,
    )
    from Auto3D.foundation.properties import (
        PropertyKey as PropertyKey,
    )
    from Auto3D.foundation.registry import (
        Entry as Entry,
    )
    from Auto3D.foundation.registry import (
        Registry as Registry,
    )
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
