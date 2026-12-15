"""Auto3D — automatic generation of low-energy 3D molecular conformers.

Pure stdlib at import time; all public symbols resolve lazily and cache via PEP 562
``__getattr__`` while remaining strictly typed for PEP 561 type checkers.
"""

from typing import TYPE_CHECKING
from typing import Any as _Any


def _detect_version() -> str:
    """Return the installed Auto3D distribution version, or ``'unknown'``."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(__name__)
    except PackageNotFoundError:
        return "unknown"


__version__: str = _detect_version()

__all__ = [
    "__version__",
    # Workflows
    "generate_conformers",
    "optimize_geometry",
    "compute_energy",
    "compute_thermo",
    "generate_tautomers",
    "select_tautomers",
    "enumerate_tautomers",
    "rank_conformers",
    "validate_input",
    # Potentials
    "load_potential",
    "list_potentials",
    "get_potential_info",
    "fetch_potential",
    "test_potential",
    "clear_potential_cache",
    # Config & Enums
    "Auto3DConfig",
    "Preset",
    "SelectionConfig",
    "IsomerConfig",
    "TautomerConfig",
    "OptimizationConfig",
    "ThermoConfig",
    "ComputeConfig",
    "EnergyBasis",
    "PropertyKey",
    # Results & Events
    "ConformerResult",
    "EnergyResult",
    "OptimizeResult",
    "ThermoResult",
    "MolThermoResult",
    "TautomerResult",
    "ValidationResult",
    "ValidationIssue",
    "FailedRecord",
    "StageId",
    "StageStatus",
    "ProgressEvent",
    "RunStartedEvent",
    "StageEvent",
    "ItemProgressEvent",
    "WorkerStatusEvent",
    "AdvisoryEvent",
    "EventBus",
    # Exceptions
    "Auto3DError",
    "ConfigurationError",
    "InputValidationError",
    "OutputExistsError",
    "FileFormatError",
    "DependencyError",
    "GPUError",
    "PotentialError",
    "PotentialLoadError",
    "NumericalError",
    "OptimizationError",
]

_LAZY_API: dict[str, tuple[str, str]] = {
    # Workflows
    "generate_conformers": ("Auto3D.api.conformers", "generate_conformers"),
    "optimize_geometry": ("Auto3D.api.optimize", "optimize_geometry"),
    "compute_energy": ("Auto3D.api.energy", "compute_energy"),
    "compute_thermo": ("Auto3D.api.thermo", "compute_thermo"),
    "generate_tautomers": ("Auto3D.api.tautomers", "generate_tautomers"),
    "select_tautomers": ("Auto3D.api.tautomers", "select_tautomers"),
    "enumerate_tautomers": ("Auto3D.api.tautomers", "enumerate_tautomers"),
    "rank_conformers": ("Auto3D.api.ranking", "rank_conformers"),
    "validate_input": ("Auto3D.api.validation", "validate_input"),
    # Potentials
    "load_potential": ("Auto3D.api.potentials", "load_potential"),
    "list_potentials": ("Auto3D.api.potentials", "list_potentials"),
    "get_potential_info": ("Auto3D.api.potentials", "get_potential_info"),
    "fetch_potential": ("Auto3D.api.potentials", "fetch_potential"),
    "test_potential": ("Auto3D.api.potentials", "test_potential"),
    "clear_potential_cache": ("Auto3D.api.potentials", "clear_potential_cache"),
    # Config & Enums
    "Auto3DConfig": ("Auto3D.foundation.config", "Auto3DConfig"),
    "Preset": ("Auto3D.foundation.config", "Preset"),
    "SelectionConfig": ("Auto3D.foundation.config", "SelectionConfig"),
    "IsomerConfig": ("Auto3D.foundation.config", "IsomerConfig"),
    "TautomerConfig": ("Auto3D.foundation.config", "TautomerConfig"),
    "OptimizationConfig": ("Auto3D.foundation.config", "OptimizationConfig"),
    "ThermoConfig": ("Auto3D.foundation.config", "ThermoConfig"),
    "ComputeConfig": ("Auto3D.foundation.config", "ComputeConfig"),
    "EnergyBasis": ("Auto3D.foundation.properties", "EnergyBasis"),
    "PropertyKey": ("Auto3D.foundation.properties", "PropertyKey"),
    # Results & Events
    "ConformerResult": ("Auto3D.io.results", "ConformerResult"),
    "EnergyResult": ("Auto3D.io.results", "EnergyResult"),
    "OptimizeResult": ("Auto3D.io.results", "OptimizeResult"),
    "ThermoResult": ("Auto3D.io.results", "ThermoResult"),
    "MolThermoResult": ("Auto3D.engines.thermo.runner", "MolThermoResult"),
    "TautomerResult": ("Auto3D.io.results", "TautomerResult"),
    "ValidationResult": ("Auto3D.io.results", "ValidationResult"),
    "ValidationIssue": ("Auto3D.io.results", "ValidationIssue"),
    "FailedRecord": ("Auto3D.io.results", "FailedRecord"),
    "StageId": ("Auto3D.foundation.events", "StageId"),
    "StageStatus": ("Auto3D.foundation.events", "StageStatus"),
    "ProgressEvent": ("Auto3D.foundation.events", "ProgressEvent"),
    "RunStartedEvent": ("Auto3D.foundation.events", "RunStartedEvent"),
    "StageEvent": ("Auto3D.foundation.events", "StageEvent"),
    "ItemProgressEvent": ("Auto3D.foundation.events", "ItemProgressEvent"),
    "WorkerStatusEvent": ("Auto3D.foundation.events", "WorkerStatusEvent"),
    "AdvisoryEvent": ("Auto3D.foundation.events", "AdvisoryEvent"),
    "EventBus": ("Auto3D.foundation.events", "EventBus"),
    # Exceptions
    "Auto3DError": ("Auto3D.foundation.exceptions", "Auto3DError"),
    "ConfigurationError": ("Auto3D.foundation.exceptions", "ConfigurationError"),
    "InputValidationError": ("Auto3D.foundation.exceptions", "InputValidationError"),
    "OutputExistsError": ("Auto3D.foundation.exceptions", "OutputExistsError"),
    "FileFormatError": ("Auto3D.foundation.exceptions", "FileFormatError"),
    "DependencyError": ("Auto3D.foundation.exceptions", "DependencyError"),
    "GPUError": ("Auto3D.foundation.exceptions", "GPUError"),
    "PotentialError": ("Auto3D.foundation.exceptions", "PotentialError"),
    "PotentialLoadError": ("Auto3D.foundation.exceptions", "PotentialLoadError"),
    "NumericalError": ("Auto3D.foundation.exceptions", "NumericalError"),
    "OptimizationError": ("Auto3D.foundation.exceptions", "OptimizationError"),
}


if TYPE_CHECKING:
    from Auto3D.api.conformers import generate_conformers as generate_conformers
    from Auto3D.api.energy import compute_energy as compute_energy
    from Auto3D.api.optimize import optimize_geometry as optimize_geometry
    from Auto3D.api.potentials import clear_potential_cache as clear_potential_cache
    from Auto3D.api.potentials import fetch_potential as fetch_potential
    from Auto3D.api.potentials import get_potential_info as get_potential_info
    from Auto3D.api.potentials import list_potentials as list_potentials
    from Auto3D.api.potentials import load_potential as load_potential
    from Auto3D.api.potentials import test_potential as test_potential
    from Auto3D.api.ranking import rank_conformers as rank_conformers
    from Auto3D.api.tautomers import enumerate_tautomers as enumerate_tautomers
    from Auto3D.api.tautomers import generate_tautomers as generate_tautomers
    from Auto3D.api.tautomers import select_tautomers as select_tautomers
    from Auto3D.api.thermo import compute_thermo as compute_thermo
    from Auto3D.api.validation import validate_input as validate_input
    from Auto3D.engines.thermo.runner import MolThermoResult as MolThermoResult
    from Auto3D.foundation.config import Auto3DConfig as Auto3DConfig
    from Auto3D.foundation.config import ComputeConfig as ComputeConfig
    from Auto3D.foundation.config import IsomerConfig as IsomerConfig
    from Auto3D.foundation.config import OptimizationConfig as OptimizationConfig
    from Auto3D.foundation.config import Preset as Preset
    from Auto3D.foundation.config import SelectionConfig as SelectionConfig
    from Auto3D.foundation.config import TautomerConfig as TautomerConfig
    from Auto3D.foundation.config import ThermoConfig as ThermoConfig
    from Auto3D.foundation.events import AdvisoryEvent as AdvisoryEvent
    from Auto3D.foundation.events import EventBus as EventBus
    from Auto3D.foundation.events import ItemProgressEvent as ItemProgressEvent
    from Auto3D.foundation.events import ProgressEvent as ProgressEvent
    from Auto3D.foundation.events import RunStartedEvent as RunStartedEvent
    from Auto3D.foundation.events import StageEvent as StageEvent
    from Auto3D.foundation.events import StageId as StageId
    from Auto3D.foundation.events import StageStatus as StageStatus
    from Auto3D.foundation.events import WorkerStatusEvent as WorkerStatusEvent
    from Auto3D.foundation.exceptions import Auto3DError as Auto3DError
    from Auto3D.foundation.exceptions import ConfigurationError as ConfigurationError
    from Auto3D.foundation.exceptions import DependencyError as DependencyError
    from Auto3D.foundation.exceptions import FileFormatError as FileFormatError
    from Auto3D.foundation.exceptions import GPUError as GPUError
    from Auto3D.foundation.exceptions import InputValidationError as InputValidationError
    from Auto3D.foundation.exceptions import NumericalError as NumericalError
    from Auto3D.foundation.exceptions import OptimizationError as OptimizationError
    from Auto3D.foundation.exceptions import OutputExistsError as OutputExistsError
    from Auto3D.foundation.exceptions import PotentialError as PotentialError
    from Auto3D.foundation.exceptions import PotentialLoadError as PotentialLoadError
    from Auto3D.foundation.properties import EnergyBasis as EnergyBasis
    from Auto3D.foundation.properties import PropertyKey as PropertyKey
    from Auto3D.io.results import ConformerResult as ConformerResult
    from Auto3D.io.results import EnergyResult as EnergyResult
    from Auto3D.io.results import FailedRecord as FailedRecord
    from Auto3D.io.results import OptimizeResult as OptimizeResult
    from Auto3D.io.results import TautomerResult as TautomerResult
    from Auto3D.io.results import ThermoResult as ThermoResult
    from Auto3D.io.results import ValidationIssue as ValidationIssue
    from Auto3D.io.results import ValidationResult as ValidationResult
else:

    def __getattr__(name: str) -> _Any:
        """Lazily resolve and cache public symbols from ``_LAZY_API``."""
        target = _LAZY_API.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            value = getattr(importlib.import_module(module_name), attr)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Return sorted public exports plus any already-imported child submodules."""
    import types

    submodules = {
        name
        for name, obj in globals().items()
        if not name.startswith("_") and isinstance(obj, types.ModuleType)
    }
    return sorted(set(__all__) | submodules)
