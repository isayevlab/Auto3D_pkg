"""Plugin SDK for extending Auto3D 4.0 (potentials, optimizers, isomers, tautomers, thermo, filters).

Pure stdlib at import time; all protocols, specs, base classes, built-in implementations,
and registrars resolve lazily and cache via PEP 562 ``__getattr__`` while remaining
strictly typed for PEP 561 type checkers.
"""

from typing import TYPE_CHECKING
from typing import Any as _Any

__all__ = [
    # Potentials
    "Potential",
    "BaseAutogradPotential",
    "MolecularBatch",
    "RaggedBatch",
    "PotentialSpec",
    "PotentialFamily",
    "Capabilities",
    "PotentialDisplay",
    "DependencySpec",
    "CacheStatus",
    "CustomModule",
    # Optimizers
    "StepOptimizer",
    "FireParams",
    "FIRE",
    "FIRE_PRESETS",
    "StepperFactory",
    # Isomers & Tautomers
    "IsomerBackend",
    "TautomerBackend",
    # Thermochemistry & Relaxers
    "ThermoModel",
    "ThermoTerms",
    "VibrationSpectrum",
    "Projection",
    "RRHOModel",
    "TruhlarQRRHOModel",
    "GrimmeQRRHOModel",
    "SingleMolRelaxer",
    "NativeBFGSRelaxer",
    "NoOpRelaxer",
    "RelaxResult",
    # Filtering & Ranking
    "ConformerFilter",
    "RMSDConformerFilter",
    "FilterResult",
    "DropReason",
    "TopK",
    "EnergyWindow",
    # Records & Generic Registry
    "MolRecord",
    "Entry",
    "Registry",
    # Registrars & Discovery
    "register_potential",
    "unregister_potential",
    "register_potential_family",
    "unregister_potential_family",
    "list_potentials",
    "register_optimizer",
    "unregister_optimizer",
    "list_optimizers",
    "register_isomer_backend",
    "unregister_isomer_backend",
    "list_isomer_backends",
    "register_tautomer_backend",
    "unregister_tautomer_backend",
    "list_tautomer_backends",
    "register_thermo_model",
    "unregister_thermo_model",
    "list_thermo_models",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Potentials
    "Potential": ("Auto3D.engines.potentials.protocol", "Potential"),
    "BaseAutogradPotential": ("Auto3D.engines.potentials.protocol", "BaseAutogradPotential"),
    "MolecularBatch": ("Auto3D.engines.potentials.batch", "MolecularBatch"),
    "RaggedBatch": ("Auto3D.engines.potentials.batch", "RaggedBatch"),
    "PotentialSpec": ("Auto3D.engines.potentials.spec", "PotentialSpec"),
    "PotentialFamily": ("Auto3D.engines.potentials.spec", "PotentialFamily"),
    "Capabilities": ("Auto3D.engines.potentials.spec", "Capabilities"),
    "PotentialDisplay": ("Auto3D.engines.potentials.spec", "PotentialDisplay"),
    "DependencySpec": ("Auto3D.engines.potentials.spec", "DependencySpec"),
    "CacheStatus": ("Auto3D.engines.potentials.spec", "CacheStatus"),
    "CustomModule": ("Auto3D.engines.potentials.backends.custom", "CustomModule"),
    # Optimizers
    "StepOptimizer": ("Auto3D.engines.batch_opt.steppers", "StepOptimizer"),
    "FireParams": ("Auto3D.engines.batch_opt.steppers", "FireParams"),
    "FIRE": ("Auto3D.engines.batch_opt.steppers", "FIRE"),
    "FIRE_PRESETS": ("Auto3D.engines.batch_opt.steppers", "FIRE_PRESETS"),
    "StepperFactory": ("Auto3D.engines.batch_opt.steppers", "StepperFactory"),
    # Isomers & Tautomers
    "IsomerBackend": ("Auto3D.engines.isomers.protocols", "IsomerBackend"),
    "TautomerBackend": ("Auto3D.engines.isomers.protocols", "TautomerBackend"),
    # Thermochemistry & Relaxers
    "ThermoModel": ("Auto3D.engines.thermo.rrho", "ThermoModel"),
    "ThermoTerms": ("Auto3D.engines.thermo.rrho", "ThermoTerms"),
    "VibrationSpectrum": ("Auto3D.engines.thermo.vibrations", "VibrationSpectrum"),
    "Projection": ("Auto3D.engines.thermo.vibrations", "Projection"),
    "RRHOModel": ("Auto3D.engines.thermo.rrho", "RRHOModel"),
    "TruhlarQRRHOModel": ("Auto3D.engines.thermo.rrho", "TruhlarQRRHOModel"),
    "GrimmeQRRHOModel": ("Auto3D.engines.thermo.rrho", "GrimmeQRRHOModel"),
    "SingleMolRelaxer": ("Auto3D.engines.thermo.relaxer", "SingleMolRelaxer"),
    "NativeBFGSRelaxer": ("Auto3D.engines.thermo.relaxer", "NativeBFGSRelaxer"),
    "NoOpRelaxer": ("Auto3D.engines.thermo.relaxer", "NoOpRelaxer"),
    "RelaxResult": ("Auto3D.engines.thermo.relaxer", "RelaxResult"),
    # Filtering & Ranking
    "ConformerFilter": ("Auto3D.domain.filtering", "ConformerFilter"),
    "RMSDConformerFilter": ("Auto3D.domain.filtering", "RMSDConformerFilter"),
    "FilterResult": ("Auto3D.domain.filtering", "FilterResult"),
    "DropReason": ("Auto3D.domain.filtering", "DropReason"),
    "TopK": ("Auto3D.domain.ranking", "TopK"),
    "EnergyWindow": ("Auto3D.domain.ranking", "EnergyWindow"),
    # Records & Generic Registry
    "MolRecord": ("Auto3D.io.records", "MolRecord"),
    "Entry": ("Auto3D.foundation.registry", "Entry"),
    "Registry": ("Auto3D.foundation.registry", "Registry"),
    # Registrars & Discovery
    "register_potential": ("Auto3D.engines.potentials.registry", "register_potential"),
    "unregister_potential": ("Auto3D.engines.potentials.registry", "unregister_potential"),
    "register_potential_family": (
        "Auto3D.engines.potentials.registry",
        "register_potential_family",
    ),
    "list_potentials": ("Auto3D.api.potentials", "list_potentials"),
    "register_optimizer": ("Auto3D.engines.batch_opt.steppers", "register_optimizer"),
    "unregister_optimizer": ("Auto3D.engines.batch_opt.steppers", "unregister_optimizer"),
    "list_optimizers": ("Auto3D.engines.batch_opt.steppers", "list_optimizers"),
    "register_isomer_backend": ("Auto3D.engines.isomers.registry", "register_isomer_backend"),
    "unregister_isomer_backend": ("Auto3D.engines.isomers.registry", "unregister_isomer_backend"),
    "list_isomer_backends": ("Auto3D.engines.isomers.registry", "list_isomer_backends"),
    "register_tautomer_backend": ("Auto3D.engines.isomers.registry", "register_tautomer_backend"),
    "unregister_tautomer_backend": (
        "Auto3D.engines.isomers.registry",
        "unregister_tautomer_backend",
    ),
    "list_tautomer_backends": ("Auto3D.engines.isomers.registry", "list_tautomer_backends"),
    "register_thermo_model": ("Auto3D.engines.thermo.rrho", "register_thermo_model"),
    "unregister_thermo_model": ("Auto3D.engines.thermo.rrho", "unregister_thermo_model"),
    "list_thermo_models": ("Auto3D.engines.thermo.rrho", "list_thermo_models"),
}

if TYPE_CHECKING:
    from Auto3D.api.potentials import list_potentials as list_potentials
    from Auto3D.domain.filtering import ConformerFilter as ConformerFilter
    from Auto3D.domain.filtering import DropReason as DropReason
    from Auto3D.domain.filtering import FilterResult as FilterResult
    from Auto3D.domain.filtering import RMSDConformerFilter as RMSDConformerFilter
    from Auto3D.domain.ranking import EnergyWindow as EnergyWindow
    from Auto3D.domain.ranking import TopK as TopK
    from Auto3D.engines.batch_opt.steppers import FIRE as FIRE
    from Auto3D.engines.batch_opt.steppers import FIRE_PRESETS as FIRE_PRESETS
    from Auto3D.engines.batch_opt.steppers import FireParams as FireParams
    from Auto3D.engines.batch_opt.steppers import StepOptimizer as StepOptimizer
    from Auto3D.engines.batch_opt.steppers import StepperFactory as StepperFactory
    from Auto3D.engines.batch_opt.steppers import list_optimizers as list_optimizers
    from Auto3D.engines.batch_opt.steppers import register_optimizer as register_optimizer
    from Auto3D.engines.batch_opt.steppers import unregister_optimizer as unregister_optimizer
    from Auto3D.engines.isomers.protocols import IsomerBackend as IsomerBackend
    from Auto3D.engines.isomers.protocols import TautomerBackend as TautomerBackend
    from Auto3D.engines.isomers.registry import list_isomer_backends as list_isomer_backends
    from Auto3D.engines.isomers.registry import list_tautomer_backends as list_tautomer_backends
    from Auto3D.engines.isomers.registry import register_isomer_backend as register_isomer_backend
    from Auto3D.engines.isomers.registry import (
        register_tautomer_backend as register_tautomer_backend,
    )
    from Auto3D.engines.isomers.registry import (
        unregister_isomer_backend as unregister_isomer_backend,
    )
    from Auto3D.engines.isomers.registry import (
        unregister_tautomer_backend as unregister_tautomer_backend,
    )
    from Auto3D.engines.potentials.backends.custom import CustomModule as CustomModule
    from Auto3D.engines.potentials.batch import MolecularBatch as MolecularBatch
    from Auto3D.engines.potentials.batch import RaggedBatch as RaggedBatch
    from Auto3D.engines.potentials.protocol import BaseAutogradPotential as BaseAutogradPotential
    from Auto3D.engines.potentials.protocol import Potential as Potential
    from Auto3D.engines.potentials.registry import register_potential as register_potential
    from Auto3D.engines.potentials.registry import (
        register_potential_family as register_potential_family,
    )
    from Auto3D.engines.potentials.registry import unregister_potential as unregister_potential
    from Auto3D.engines.potentials.spec import CacheStatus as CacheStatus
    from Auto3D.engines.potentials.spec import Capabilities as Capabilities
    from Auto3D.engines.potentials.spec import DependencySpec as DependencySpec
    from Auto3D.engines.potentials.spec import PotentialDisplay as PotentialDisplay
    from Auto3D.engines.potentials.spec import PotentialFamily as PotentialFamily
    from Auto3D.engines.potentials.spec import PotentialSpec as PotentialSpec
    from Auto3D.engines.thermo.relaxer import NativeBFGSRelaxer as NativeBFGSRelaxer
    from Auto3D.engines.thermo.relaxer import NoOpRelaxer as NoOpRelaxer
    from Auto3D.engines.thermo.relaxer import RelaxResult as RelaxResult
    from Auto3D.engines.thermo.relaxer import SingleMolRelaxer as SingleMolRelaxer
    from Auto3D.engines.thermo.rrho import GrimmeQRRHOModel as GrimmeQRRHOModel
    from Auto3D.engines.thermo.rrho import RRHOModel as RRHOModel
    from Auto3D.engines.thermo.rrho import ThermoModel as ThermoModel
    from Auto3D.engines.thermo.rrho import ThermoTerms as ThermoTerms
    from Auto3D.engines.thermo.rrho import TruhlarQRRHOModel as TruhlarQRRHOModel
    from Auto3D.engines.thermo.rrho import list_thermo_models as list_thermo_models
    from Auto3D.engines.thermo.rrho import register_thermo_model as register_thermo_model
    from Auto3D.engines.thermo.rrho import unregister_thermo_model as unregister_thermo_model
    from Auto3D.engines.thermo.vibrations import Projection as Projection
    from Auto3D.engines.thermo.vibrations import VibrationSpectrum as VibrationSpectrum
    from Auto3D.foundation.registry import Entry as Entry
    from Auto3D.foundation.registry import Registry as Registry
    from Auto3D.io.records import MolRecord as MolRecord
else:

    def __getattr__(name: str) -> _Any:
        """Lazily resolve and cache plugin SDK symbols."""
        target = _LAZY_EXPORTS.get(name)
        if target is not None:
            import importlib

            module_name, attr = target
            value = getattr(importlib.import_module(module_name), attr)
            globals()[name] = value
            return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def unregister_potential_family(prefix: str) -> bool:
    """Unregister a dynamic :class:`PotentialFamily` by ``prefix`` from the default registry."""
    from Auto3D.engines.potentials import registry as _pot_registry

    fn = getattr(_pot_registry, "unregister_potential_family", None)
    if callable(fn):
        return bool(fn(prefix))
    return _pot_registry.POTENTIALS.unregister_family(prefix)


def __dir__() -> list[str]:
    """Return sorted public plugin SDK exports."""
    return sorted(__all__)
