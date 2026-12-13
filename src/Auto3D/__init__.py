"""Auto3D — automatic generation of low-energy 3D molecular conformers.

Pure stdlib at import time; all public symbols resolve lazily via PEP 562
``__getattr__`` while remaining statically typed for PEP 561 type checkers.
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
    # Core APIs
    "generate_conformers",
    "compute_energy",
    "optimize_geometry",
    "compute_thermo",
    "generate_tautomers",
    "select_tautomers",
    "validate_input",
    "load_model",
    "list_models",
    "get_model_info",
    "clear_model_cache",
    "register_potential",
    "register_family",
    # Configs
    "Auto3DConfig",
    "SelectionConfig",
    "IsomerConfig",
    "TautomerConfig",
    "OptimizationConfig",
    "ComputeConfig",
    "ThermoConfig",
    # Results & Events
    "FailedRecord",
    "ConformerResult",
    "EnergyResult",
    "OptimizeResult",
    "ThermoResult",
    "MolThermoResult",
    "TautomerResult",
    "ValidationResult",
    "ProgressEvent",
    # Protocols & Specs
    "Potential",
    "BackendSpec",
    "Capabilities",
    "BackendDisplay",
    "DependencySpec",
    "CustomModule",
    "StepOptimizer",
    "IsomerBackend",
    "TautomerBackend",
    "ThermoModel",
    "ConformerFilter",
    # Exceptions
    "Auto3DError",
    "ConfigurationError",
    "InputValidationError",
    "FileFormatError",
    "DependencyError",
    "GPUError",
    "ModelError",
    "ModelLoadError",
    "NumericalError",
    "OptimizationError",
    "OutputExistsError",
]

_LAZY_API: dict[str, tuple[str, str]] = {
    # Core APIs
    "generate_conformers": ("Auto3D.api.conformers", "generate_conformers"),
    "compute_energy": ("Auto3D.api.energy", "compute_energy"),
    "optimize_geometry": ("Auto3D.api.optimize", "optimize_geometry"),
    "compute_thermo": ("Auto3D.api.thermo", "compute_thermo"),
    "generate_tautomers": ("Auto3D.api.tautomers", "generate_tautomers"),
    "select_tautomers": ("Auto3D.api.tautomers", "select_tautomers"),
    "validate_input": ("Auto3D.domain.validation", "validate_input"),
    "load_model": ("Auto3D.api.models", "load_model"),
    "list_models": ("Auto3D.api.models", "list_models"),
    "get_model_info": ("Auto3D.api.models", "get_model_info"),
    "clear_model_cache": ("Auto3D.api.models", "clear_model_cache"),
    "register_potential": ("Auto3D.api.models", "register_potential"),
    "register_family": ("Auto3D.api.models", "register_family"),
    # Configs
    "Auto3DConfig": ("Auto3D.foundation.config", "Auto3DConfig"),
    "SelectionConfig": ("Auto3D.foundation.config", "SelectionConfig"),
    "IsomerConfig": ("Auto3D.foundation.config", "IsomerConfig"),
    "TautomerConfig": ("Auto3D.foundation.config", "TautomerConfig"),
    "OptimizationConfig": ("Auto3D.foundation.config", "OptimizationConfig"),
    "ComputeConfig": ("Auto3D.foundation.config", "ComputeConfig"),
    "ThermoConfig": ("Auto3D.foundation.config", "ThermoConfig"),
    # Results & Events
    "FailedRecord": ("Auto3D.io.results", "FailedRecord"),
    "ConformerResult": ("Auto3D.io.results", "ConformerResult"),
    "EnergyResult": ("Auto3D.io.results", "EnergyResult"),
    "OptimizeResult": ("Auto3D.io.results", "OptimizeResult"),
    "ThermoResult": ("Auto3D.io.results", "ThermoResult"),
    "MolThermoResult": ("Auto3D.engines.thermo.runner", "MolThermoResult"),
    "TautomerResult": ("Auto3D.io.results", "TautomerResult"),
    "ValidationResult": ("Auto3D.io.results", "ValidationResult"),
    "ProgressEvent": ("Auto3D.io.results", "ProgressEvent"),
    # Protocols & Specs
    "Potential": ("Auto3D.engines.potentials.protocol", "Potential"),
    "BackendSpec": ("Auto3D.engines.potentials.spec", "BackendSpec"),
    "Capabilities": ("Auto3D.engines.potentials.spec", "Capabilities"),
    "BackendDisplay": ("Auto3D.engines.potentials.spec", "BackendDisplay"),
    "DependencySpec": ("Auto3D.engines.potentials.spec", "DependencySpec"),
    "CustomModule": ("Auto3D.engines.potentials.backends.custom", "CustomModule"),
    "StepOptimizer": ("Auto3D.engines.batch_opt.steppers", "StepOptimizer"),
    "IsomerBackend": ("Auto3D.engines.isomers.protocols", "IsomerBackend"),
    "TautomerBackend": ("Auto3D.engines.isomers.protocols", "TautomerBackend"),
    "ThermoModel": ("Auto3D.engines.thermo.rrho", "ThermoModel"),
    "ConformerFilter": ("Auto3D.domain.filtering", "ConformerFilter"),
    # Exceptions
    "Auto3DError": ("Auto3D.foundation.exceptions", "Auto3DError"),
    "ConfigurationError": ("Auto3D.foundation.exceptions", "ConfigurationError"),
    "InputValidationError": ("Auto3D.foundation.exceptions", "InputValidationError"),
    "FileFormatError": ("Auto3D.foundation.exceptions", "FileFormatError"),
    "DependencyError": ("Auto3D.foundation.exceptions", "DependencyError"),
    "GPUError": ("Auto3D.foundation.exceptions", "GPUError"),
    "ModelError": ("Auto3D.foundation.exceptions", "ModelError"),
    "ModelLoadError": ("Auto3D.foundation.exceptions", "ModelLoadError"),
    "NumericalError": ("Auto3D.foundation.exceptions", "NumericalError"),
    "OptimizationError": ("Auto3D.foundation.exceptions", "OptimizationError"),
    "OutputExistsError": ("Auto3D.foundation.exceptions", "OutputExistsError"),
}


if TYPE_CHECKING:
    from Auto3D.api.conformers import generate_conformers as generate_conformers
    from Auto3D.api.energy import compute_energy as compute_energy
    from Auto3D.api.models import clear_model_cache as clear_model_cache
    from Auto3D.api.models import get_model_info as get_model_info
    from Auto3D.api.models import list_models as list_models
    from Auto3D.api.models import load_model as load_model
    from Auto3D.api.models import register_family as register_family
    from Auto3D.api.models import register_potential as register_potential
    from Auto3D.api.optimize import optimize_geometry as optimize_geometry
    from Auto3D.api.tautomers import generate_tautomers as generate_tautomers
    from Auto3D.api.tautomers import select_tautomers as select_tautomers
    from Auto3D.api.thermo import compute_thermo as compute_thermo
    from Auto3D.domain.filtering import ConformerFilter as ConformerFilter
    from Auto3D.domain.validation import validate_input as validate_input
    from Auto3D.engines.batch_opt.steppers import StepOptimizer as StepOptimizer
    from Auto3D.engines.isomers.protocols import IsomerBackend as IsomerBackend
    from Auto3D.engines.isomers.protocols import TautomerBackend as TautomerBackend
    from Auto3D.engines.potentials.backends.custom import CustomModule as CustomModule
    from Auto3D.engines.potentials.protocol import Potential as Potential
    from Auto3D.engines.potentials.spec import BackendDisplay as BackendDisplay
    from Auto3D.engines.potentials.spec import BackendSpec as BackendSpec
    from Auto3D.engines.potentials.spec import Capabilities as Capabilities
    from Auto3D.engines.potentials.spec import DependencySpec as DependencySpec
    from Auto3D.engines.thermo.rrho import ThermoModel as ThermoModel
    from Auto3D.engines.thermo.runner import MolThermoResult as MolThermoResult
    from Auto3D.foundation.config import Auto3DConfig as Auto3DConfig
    from Auto3D.foundation.config import ComputeConfig as ComputeConfig
    from Auto3D.foundation.config import IsomerConfig as IsomerConfig
    from Auto3D.foundation.config import OptimizationConfig as OptimizationConfig
    from Auto3D.foundation.config import SelectionConfig as SelectionConfig
    from Auto3D.foundation.config import TautomerConfig as TautomerConfig
    from Auto3D.foundation.config import ThermoConfig as ThermoConfig
    from Auto3D.foundation.exceptions import Auto3DError as Auto3DError
    from Auto3D.foundation.exceptions import ConfigurationError as ConfigurationError
    from Auto3D.foundation.exceptions import DependencyError as DependencyError
    from Auto3D.foundation.exceptions import FileFormatError as FileFormatError
    from Auto3D.foundation.exceptions import GPUError as GPUError
    from Auto3D.foundation.exceptions import InputValidationError as InputValidationError
    from Auto3D.foundation.exceptions import ModelError as ModelError
    from Auto3D.foundation.exceptions import ModelLoadError as ModelLoadError
    from Auto3D.foundation.exceptions import NumericalError as NumericalError
    from Auto3D.foundation.exceptions import OptimizationError as OptimizationError
    from Auto3D.foundation.exceptions import OutputExistsError as OutputExistsError
    from Auto3D.io.results import ConformerResult as ConformerResult
    from Auto3D.io.results import EnergyResult as EnergyResult
    from Auto3D.io.results import FailedRecord as FailedRecord
    from Auto3D.io.results import OptimizeResult as OptimizeResult
    from Auto3D.io.results import ProgressEvent as ProgressEvent
    from Auto3D.io.results import TautomerResult as TautomerResult
    from Auto3D.io.results import ThermoResult as ThermoResult
    from Auto3D.io.results import ValidationResult as ValidationResult
else:

    def __getattr__(name: str) -> _Any:
        """Lazily resolve public symbols from ``_LAZY_API`` without caching in ``globals()``."""
        target = _LAZY_API.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            return getattr(importlib.import_module(module_name), attr)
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
