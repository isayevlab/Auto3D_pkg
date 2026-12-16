"""Engines layer (L3): PyTorch potentials, optimization, isomer generation, and thermochemistry.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.engines`` never eagerly
loads PyTorch, RDKit, NumPy, or optional backends such as ASE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # Torch configuration & device resolution
    "TorchConfig",
    "apply_torch_config",
    "resolve_devices",
    "resolve_single_device",
    # Potentials
    "POTENTIALS",
    "BaseAutogradPotential",
    "CacheStatus",
    "Capabilities",
    "CustomModule",
    "DependencySpec",
    "MolecularBatch",
    "Potential",
    "PotentialDisplay",
    "PotentialFamily",
    "PotentialRegistry",
    "PotentialSpec",
    "RaggedBatch",
    "ResolvedPotential",
    "check_molecule_compatibility",
    "clear_potential_cache",
    "create_potential",
    "get_potential_info",
    "list_potentials",
    "potential_cache_status",
    "preflight_potential",
    "register_potential",
    "register_potential_family",
    "resolve_potential",
    "unregister_potential",
    "unregister_potential_family",
    "validate_molecules",
    # Thermochemistry
    "THERMO_MODELS",
    "GrimmeQRRHOModel",
    "MolThermoResult",
    "MolecularGeometry",
    "NativeBFGSRelaxer",
    "NoOpRelaxer",
    "Projection",
    "RRHOModel",
    "RelaxResult",
    "SingleMolRelaxer",
    "ThermoModel",
    "ThermoTerms",
    "TruhlarQRRHOModel",
    "VibrationSpectrum",
    "analyze_spectrum",
    "compute_hessian",
    "compute_mol_thermo",
    "compute_thermo_mols",
    "create_thermo_model",
    "list_thermo_models",
    "load_hessian_potential",
    "project_hessian",
    "register_thermo_model",
    "unregister_thermo_model",
    # Protocols from isomer / batch_opt engines
    "IsomerBackend",
    "StepOptimizer",
    "StepperFactory",
    "TautomerBackend",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Torch configuration
    "TorchConfig": ("Auto3D.engines.torch_config", "TorchConfig"),
    "apply_torch_config": ("Auto3D.engines.torch_config", "apply_torch_config"),
    "resolve_devices": ("Auto3D.engines.torch_config", "resolve_devices"),
    "resolve_single_device": ("Auto3D.engines.torch_config", "resolve_single_device"),
    # Potentials
    "POTENTIALS": ("Auto3D.engines.potentials.registry", "POTENTIALS"),
    "BaseAutogradPotential": ("Auto3D.engines.potentials.protocol", "BaseAutogradPotential"),
    "CacheStatus": ("Auto3D.engines.potentials.spec", "CacheStatus"),
    "Capabilities": ("Auto3D.engines.potentials.spec", "Capabilities"),
    "CustomModule": ("Auto3D.engines.potentials.backends.custom", "CustomModule"),
    "DependencySpec": ("Auto3D.engines.potentials.spec", "DependencySpec"),
    "MolecularBatch": ("Auto3D.engines.potentials.batch", "MolecularBatch"),
    "Potential": ("Auto3D.engines.potentials.protocol", "Potential"),
    "PotentialDisplay": ("Auto3D.engines.potentials.spec", "PotentialDisplay"),
    "PotentialFamily": ("Auto3D.engines.potentials.spec", "PotentialFamily"),
    "PotentialRegistry": ("Auto3D.engines.potentials.registry", "PotentialRegistry"),
    "PotentialSpec": ("Auto3D.engines.potentials.spec", "PotentialSpec"),
    "RaggedBatch": ("Auto3D.engines.potentials.batch", "RaggedBatch"),
    "ResolvedPotential": ("Auto3D.engines.potentials.spec", "ResolvedPotential"),
    "check_molecule_compatibility": (
        "Auto3D.engines.potentials.policy",
        "check_molecule_compatibility",
    ),
    "clear_potential_cache": ("Auto3D.engines.potentials.registry", "clear_potential_cache"),
    "create_potential": ("Auto3D.engines.potentials.registry", "create_potential"),
    "get_potential_info": ("Auto3D.engines.potentials.registry", "get_potential_info"),
    "list_potentials": ("Auto3D.engines.potentials.registry", "list_potentials"),
    "potential_cache_status": ("Auto3D.engines.potentials.registry", "potential_cache_status"),
    "preflight_potential": ("Auto3D.engines.potentials.registry", "preflight_potential"),
    "register_potential": ("Auto3D.engines.potentials.registry", "register_potential"),
    "register_potential_family": (
        "Auto3D.engines.potentials.registry",
        "register_potential_family",
    ),
    "resolve_potential": ("Auto3D.engines.potentials.registry", "resolve_potential"),
    "unregister_potential": ("Auto3D.engines.potentials.registry", "unregister_potential"),
    "unregister_potential_family": (
        "Auto3D.engines.potentials.registry",
        "unregister_potential_family",
    ),
    "validate_molecules": ("Auto3D.engines.potentials.policy", "validate_molecules"),
    # Thermochemistry
    "THERMO_MODELS": ("Auto3D.engines.thermo.rrho", "THERMO_MODELS"),
    "GrimmeQRRHOModel": ("Auto3D.engines.thermo.rrho", "GrimmeQRRHOModel"),
    "MolThermoResult": ("Auto3D.engines.thermo.runner", "MolThermoResult"),
    "MolecularGeometry": ("Auto3D.engines.thermo.properties", "MolecularGeometry"),
    "NativeBFGSRelaxer": ("Auto3D.engines.thermo.relaxer", "NativeBFGSRelaxer"),
    "NoOpRelaxer": ("Auto3D.engines.thermo.relaxer", "NoOpRelaxer"),
    "Projection": ("Auto3D.engines.thermo.vibrations", "Projection"),
    "RRHOModel": ("Auto3D.engines.thermo.rrho", "RRHOModel"),
    "RelaxResult": ("Auto3D.engines.thermo.relaxer", "RelaxResult"),
    "SingleMolRelaxer": ("Auto3D.engines.thermo.relaxer", "SingleMolRelaxer"),
    "ThermoModel": ("Auto3D.engines.thermo.rrho", "ThermoModel"),
    "ThermoTerms": ("Auto3D.engines.thermo.rrho", "ThermoTerms"),
    "TruhlarQRRHOModel": ("Auto3D.engines.thermo.rrho", "TruhlarQRRHOModel"),
    "VibrationSpectrum": ("Auto3D.engines.thermo.vibrations", "VibrationSpectrum"),
    "analyze_spectrum": ("Auto3D.engines.thermo.vibrations", "analyze_spectrum"),
    "compute_hessian": ("Auto3D.engines.thermo.hessian", "compute_hessian"),
    "compute_mol_thermo": ("Auto3D.engines.thermo.runner", "compute_mol_thermo"),
    "compute_thermo_mols": ("Auto3D.engines.thermo.runner", "compute_thermo_mols"),
    "create_thermo_model": ("Auto3D.engines.thermo.rrho", "create_thermo_model"),
    "list_thermo_models": ("Auto3D.engines.thermo.rrho", "list_thermo_models"),
    "load_hessian_potential": ("Auto3D.engines.thermo.hessian", "load_hessian_potential"),
    "project_hessian": ("Auto3D.engines.thermo.vibrations", "project_hessian"),
    "register_thermo_model": ("Auto3D.engines.thermo.rrho", "register_thermo_model"),
    "unregister_thermo_model": ("Auto3D.engines.thermo.rrho", "unregister_thermo_model"),
    # Protocols
    "IsomerBackend": ("Auto3D.engines.isomers.protocols", "IsomerBackend"),
    "StepOptimizer": ("Auto3D.engines.batch_opt.steppers", "StepOptimizer"),
    "StepperFactory": ("Auto3D.engines.batch_opt.steppers", "StepperFactory"),
    "TautomerBackend": ("Auto3D.engines.isomers.protocols", "TautomerBackend"),
}

if TYPE_CHECKING:
    from Auto3D.engines.batch_opt.steppers import StepOptimizer as StepOptimizer
    from Auto3D.engines.batch_opt.steppers import StepperFactory as StepperFactory
    from Auto3D.engines.isomers.protocols import IsomerBackend as IsomerBackend
    from Auto3D.engines.isomers.protocols import TautomerBackend as TautomerBackend
    from Auto3D.engines.potentials.backends.custom import CustomModule as CustomModule
    from Auto3D.engines.potentials.batch import MolecularBatch as MolecularBatch
    from Auto3D.engines.potentials.batch import RaggedBatch as RaggedBatch
    from Auto3D.engines.potentials.policy import (
        check_molecule_compatibility as check_molecule_compatibility,
    )
    from Auto3D.engines.potentials.policy import validate_molecules as validate_molecules
    from Auto3D.engines.potentials.protocol import BaseAutogradPotential as BaseAutogradPotential
    from Auto3D.engines.potentials.protocol import Potential as Potential
    from Auto3D.engines.potentials.registry import POTENTIALS as POTENTIALS
    from Auto3D.engines.potentials.registry import PotentialRegistry as PotentialRegistry
    from Auto3D.engines.potentials.registry import clear_potential_cache as clear_potential_cache
    from Auto3D.engines.potentials.registry import create_potential as create_potential
    from Auto3D.engines.potentials.registry import get_potential_info as get_potential_info
    from Auto3D.engines.potentials.registry import list_potentials as list_potentials
    from Auto3D.engines.potentials.registry import (
        potential_cache_status as potential_cache_status,
    )
    from Auto3D.engines.potentials.registry import preflight_potential as preflight_potential
    from Auto3D.engines.potentials.registry import register_potential as register_potential
    from Auto3D.engines.potentials.registry import (
        register_potential_family as register_potential_family,
    )
    from Auto3D.engines.potentials.registry import resolve_potential as resolve_potential
    from Auto3D.engines.potentials.registry import unregister_potential as unregister_potential
    from Auto3D.engines.potentials.registry import (
        unregister_potential_family as unregister_potential_family,
    )
    from Auto3D.engines.potentials.spec import CacheStatus as CacheStatus
    from Auto3D.engines.potentials.spec import Capabilities as Capabilities
    from Auto3D.engines.potentials.spec import DependencySpec as DependencySpec
    from Auto3D.engines.potentials.spec import PotentialDisplay as PotentialDisplay
    from Auto3D.engines.potentials.spec import PotentialFamily as PotentialFamily
    from Auto3D.engines.potentials.spec import PotentialSpec as PotentialSpec
    from Auto3D.engines.potentials.spec import ResolvedPotential as ResolvedPotential
    from Auto3D.engines.thermo.hessian import compute_hessian as compute_hessian
    from Auto3D.engines.thermo.hessian import load_hessian_potential as load_hessian_potential
    from Auto3D.engines.thermo.properties import MolecularGeometry as MolecularGeometry
    from Auto3D.engines.thermo.relaxer import NativeBFGSRelaxer as NativeBFGSRelaxer
    from Auto3D.engines.thermo.relaxer import NoOpRelaxer as NoOpRelaxer
    from Auto3D.engines.thermo.relaxer import RelaxResult as RelaxResult
    from Auto3D.engines.thermo.relaxer import SingleMolRelaxer as SingleMolRelaxer
    from Auto3D.engines.thermo.rrho import THERMO_MODELS as THERMO_MODELS
    from Auto3D.engines.thermo.rrho import GrimmeQRRHOModel as GrimmeQRRHOModel
    from Auto3D.engines.thermo.rrho import RRHOModel as RRHOModel
    from Auto3D.engines.thermo.rrho import ThermoModel as ThermoModel
    from Auto3D.engines.thermo.rrho import ThermoTerms as ThermoTerms
    from Auto3D.engines.thermo.rrho import TruhlarQRRHOModel as TruhlarQRRHOModel
    from Auto3D.engines.thermo.rrho import create_thermo_model as create_thermo_model
    from Auto3D.engines.thermo.rrho import list_thermo_models as list_thermo_models
    from Auto3D.engines.thermo.rrho import register_thermo_model as register_thermo_model
    from Auto3D.engines.thermo.rrho import unregister_thermo_model as unregister_thermo_model
    from Auto3D.engines.thermo.runner import MolThermoResult as MolThermoResult
    from Auto3D.engines.thermo.runner import compute_mol_thermo as compute_mol_thermo
    from Auto3D.engines.thermo.runner import compute_thermo_mols as compute_thermo_mols
    from Auto3D.engines.thermo.vibrations import Projection as Projection
    from Auto3D.engines.thermo.vibrations import VibrationSpectrum as VibrationSpectrum
    from Auto3D.engines.thermo.vibrations import analyze_spectrum as analyze_spectrum
    from Auto3D.engines.thermo.vibrations import project_hessian as project_hessian
    from Auto3D.engines.torch_config import TorchConfig as TorchConfig
    from Auto3D.engines.torch_config import apply_torch_config as apply_torch_config
    from Auto3D.engines.torch_config import resolve_devices as resolve_devices
    from Auto3D.engines.torch_config import resolve_single_device as resolve_single_device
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
