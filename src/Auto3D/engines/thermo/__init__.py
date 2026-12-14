"""Thermochemistry engine (L3): pure-NumPy/CODATA vibrations and ideal-gas/qRRHO stat mech.

Uses PEP 562 lazy attribute loading so importing ``Auto3D.engines.thermo`` or the
``rrho`` model registry never eagerly loads PyTorch, RDKit, NumPy, or ASE.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    # RRHO / qRRHO statistical mechanics & plugin registry
    "DEFAULT_GRIMME_ALPHA",
    "DEFAULT_GRIMME_B_AV_KG_M2",
    "DEFAULT_LOW_FREQ_CUTOFF_CM",
    "GrimmeQRRHOModel",
    "RRHOModel",
    "THERMO_MODELS",
    "ThermoModel",
    "ThermoTerms",
    "TruhlarQRRHOModel",
    "create_thermo_model",
    "list_thermo_models",
    "register_thermo_model",
    "unregister_thermo_model",
    # Molecular properties, masses, inertia, symmetry
    "CALLER_SUPPLIED_MASSES",
    "GeometryClass",
    "ISOTOPE_LABELED_MASSES",
    "LINEARITY_MAX_PERP_ANGSTROM",
    "LINEARITY_MOMENT_RATIO",
    "MAX_SYMMETRY_NUMBER",
    "MOST_ABUNDANT_MASSES",
    "MassConvention",
    "MolecularGeometry",
    "STANDARD_ATOMIC_WEIGHTS",
    "SymmetryWarningState",
    "classify_geometry",
    "classify_mass_convention",
    "geometry_from_mol",
    "inertia_tensor_and_moments",
    "masses_from_mol",
    "symmetry_number_from_mol",
    # Eckart/Sayvetz projection & vibrational spectrum analysis
    "BENT_QUASILINEAR",
    "BENT_RECLASSIFIED",
    "CLASSICAL_ROTOR_FLOOR_AMU_A2_K",
    "DEFAULT_IMAG_CUTOFF_CM",
    "IMAGINARY_MODE_CUTOFF_CM",
    "LINEARITY_MARGINAL_RATIO",
    "LINEAR_AXIS_ROTATION_GATE",
    "PROJECTION_RESIDUAL_FRACTION",
    "Projection",
    "VibrationSpectrum",
    "analyze_spectrum",
    "n_vibrational_modes",
    "project_hessian",
    # Single-molecule relaxers
    "DEFAULT_BFGS_ALPHA",
    "DEFAULT_BFGS_MAXSTEP",
    "NativeBFGSRelaxer",
    "NoOpRelaxer",
    "RelaxResult",
    "SingleMolRelaxer",
    # Hessian evaluation
    "compute_hessian",
    "load_hessian_potential",
    # Runner
    "MolThermoResult",
    "TRANSITION_STATE_FAILURE",
    "compute_mol_thermo",
    "compute_thermo_mols",
    # Optional ASE interoperability bridge
    "ASEBFGSRelaxer",
    "Auto3DCalculator",
    "mol_to_atoms",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # RRHO / qRRHO
    "DEFAULT_GRIMME_ALPHA": ("Auto3D.engines.thermo.rrho", "DEFAULT_GRIMME_ALPHA"),
    "DEFAULT_GRIMME_B_AV_KG_M2": ("Auto3D.engines.thermo.rrho", "DEFAULT_GRIMME_B_AV_KG_M2"),
    "DEFAULT_LOW_FREQ_CUTOFF_CM": ("Auto3D.engines.thermo.rrho", "DEFAULT_LOW_FREQ_CUTOFF_CM"),
    "GrimmeQRRHOModel": ("Auto3D.engines.thermo.rrho", "GrimmeQRRHOModel"),
    "RRHOModel": ("Auto3D.engines.thermo.rrho", "RRHOModel"),
    "THERMO_MODELS": ("Auto3D.engines.thermo.rrho", "THERMO_MODELS"),
    "ThermoModel": ("Auto3D.engines.thermo.rrho", "ThermoModel"),
    "ThermoTerms": ("Auto3D.engines.thermo.rrho", "ThermoTerms"),
    "TruhlarQRRHOModel": ("Auto3D.engines.thermo.rrho", "TruhlarQRRHOModel"),
    "create_thermo_model": ("Auto3D.engines.thermo.rrho", "create_thermo_model"),
    "list_thermo_models": ("Auto3D.engines.thermo.rrho", "list_thermo_models"),
    "register_thermo_model": ("Auto3D.engines.thermo.rrho", "register_thermo_model"),
    "unregister_thermo_model": ("Auto3D.engines.thermo.rrho", "unregister_thermo_model"),
    # Molecular properties
    "CALLER_SUPPLIED_MASSES": ("Auto3D.engines.thermo.properties", "CALLER_SUPPLIED_MASSES"),
    "GeometryClass": ("Auto3D.engines.thermo.properties", "GeometryClass"),
    "ISOTOPE_LABELED_MASSES": ("Auto3D.engines.thermo.properties", "ISOTOPE_LABELED_MASSES"),
    "LINEARITY_MAX_PERP_ANGSTROM": (
        "Auto3D.engines.thermo.properties",
        "LINEARITY_MAX_PERP_ANGSTROM",
    ),
    "LINEARITY_MOMENT_RATIO": ("Auto3D.engines.thermo.properties", "LINEARITY_MOMENT_RATIO"),
    "MAX_SYMMETRY_NUMBER": ("Auto3D.engines.thermo.properties", "MAX_SYMMETRY_NUMBER"),
    "MOST_ABUNDANT_MASSES": ("Auto3D.engines.thermo.properties", "MOST_ABUNDANT_MASSES"),
    "MassConvention": ("Auto3D.engines.thermo.properties", "MassConvention"),
    "MolecularGeometry": ("Auto3D.engines.thermo.properties", "MolecularGeometry"),
    "STANDARD_ATOMIC_WEIGHTS": ("Auto3D.engines.thermo.properties", "STANDARD_ATOMIC_WEIGHTS"),
    "SymmetryWarningState": ("Auto3D.engines.thermo.properties", "SymmetryWarningState"),
    "classify_geometry": ("Auto3D.engines.thermo.properties", "classify_geometry"),
    "classify_mass_convention": ("Auto3D.engines.thermo.properties", "classify_mass_convention"),
    "geometry_from_mol": ("Auto3D.engines.thermo.properties", "geometry_from_mol"),
    "inertia_tensor_and_moments": (
        "Auto3D.engines.thermo.properties",
        "inertia_tensor_and_moments",
    ),
    "masses_from_mol": ("Auto3D.engines.thermo.properties", "masses_from_mol"),
    "symmetry_number_from_mol": ("Auto3D.engines.thermo.properties", "symmetry_number_from_mol"),
    # Vibrations
    "BENT_QUASILINEAR": ("Auto3D.engines.thermo.vibrations", "BENT_QUASILINEAR"),
    "BENT_RECLASSIFIED": ("Auto3D.engines.thermo.vibrations", "BENT_RECLASSIFIED"),
    "CLASSICAL_ROTOR_FLOOR_AMU_A2_K": (
        "Auto3D.engines.thermo.vibrations",
        "CLASSICAL_ROTOR_FLOOR_AMU_A2_K",
    ),
    "DEFAULT_IMAG_CUTOFF_CM": ("Auto3D.engines.thermo.vibrations", "DEFAULT_IMAG_CUTOFF_CM"),
    "IMAGINARY_MODE_CUTOFF_CM": ("Auto3D.engines.thermo.vibrations", "IMAGINARY_MODE_CUTOFF_CM"),
    "LINEARITY_MARGINAL_RATIO": ("Auto3D.engines.thermo.vibrations", "LINEARITY_MARGINAL_RATIO"),
    "LINEAR_AXIS_ROTATION_GATE": ("Auto3D.engines.thermo.vibrations", "LINEAR_AXIS_ROTATION_GATE"),
    "PROJECTION_RESIDUAL_FRACTION": (
        "Auto3D.engines.thermo.vibrations",
        "PROJECTION_RESIDUAL_FRACTION",
    ),
    "Projection": ("Auto3D.engines.thermo.vibrations", "Projection"),
    "VibrationSpectrum": ("Auto3D.engines.thermo.vibrations", "VibrationSpectrum"),
    "analyze_spectrum": ("Auto3D.engines.thermo.vibrations", "analyze_spectrum"),
    "n_vibrational_modes": ("Auto3D.engines.thermo.vibrations", "n_vibrational_modes"),
    "project_hessian": ("Auto3D.engines.thermo.vibrations", "project_hessian"),
    # Relaxers
    "DEFAULT_BFGS_ALPHA": ("Auto3D.engines.thermo.relaxer", "DEFAULT_BFGS_ALPHA"),
    "DEFAULT_BFGS_MAXSTEP": ("Auto3D.engines.thermo.relaxer", "DEFAULT_BFGS_MAXSTEP"),
    "NativeBFGSRelaxer": ("Auto3D.engines.thermo.relaxer", "NativeBFGSRelaxer"),
    "NoOpRelaxer": ("Auto3D.engines.thermo.relaxer", "NoOpRelaxer"),
    "RelaxResult": ("Auto3D.engines.thermo.relaxer", "RelaxResult"),
    "SingleMolRelaxer": ("Auto3D.engines.thermo.relaxer", "SingleMolRelaxer"),
    # Hessian
    "compute_hessian": ("Auto3D.engines.thermo.hessian", "compute_hessian"),
    "load_hessian_potential": ("Auto3D.engines.thermo.hessian", "load_hessian_potential"),
    # Runner
    "MolThermoResult": ("Auto3D.engines.thermo.runner", "MolThermoResult"),
    "TRANSITION_STATE_FAILURE": ("Auto3D.engines.thermo.runner", "TRANSITION_STATE_FAILURE"),
    "compute_mol_thermo": ("Auto3D.engines.thermo.runner", "compute_mol_thermo"),
    "compute_thermo_mols": ("Auto3D.engines.thermo.runner", "compute_thermo_mols"),
    # Optional ASE bridge
    "ASEBFGSRelaxer": ("Auto3D.engines.thermo.ase_bridge", "ASEBFGSRelaxer"),
    "Auto3DCalculator": ("Auto3D.engines.thermo.ase_bridge", "Auto3DCalculator"),
    "mol_to_atoms": ("Auto3D.engines.thermo.ase_bridge", "mol_to_atoms"),
}

if TYPE_CHECKING:
    from Auto3D.engines.thermo.ase_bridge import ASEBFGSRelaxer as ASEBFGSRelaxer
    from Auto3D.engines.thermo.ase_bridge import Auto3DCalculator as Auto3DCalculator
    from Auto3D.engines.thermo.ase_bridge import mol_to_atoms as mol_to_atoms
    from Auto3D.engines.thermo.hessian import compute_hessian as compute_hessian
    from Auto3D.engines.thermo.hessian import load_hessian_potential as load_hessian_potential
    from Auto3D.engines.thermo.properties import CALLER_SUPPLIED_MASSES as CALLER_SUPPLIED_MASSES
    from Auto3D.engines.thermo.properties import ISOTOPE_LABELED_MASSES as ISOTOPE_LABELED_MASSES
    from Auto3D.engines.thermo.properties import (
        LINEARITY_MAX_PERP_ANGSTROM as LINEARITY_MAX_PERP_ANGSTROM,
    )
    from Auto3D.engines.thermo.properties import LINEARITY_MOMENT_RATIO as LINEARITY_MOMENT_RATIO
    from Auto3D.engines.thermo.properties import MAX_SYMMETRY_NUMBER as MAX_SYMMETRY_NUMBER
    from Auto3D.engines.thermo.properties import MOST_ABUNDANT_MASSES as MOST_ABUNDANT_MASSES
    from Auto3D.engines.thermo.properties import STANDARD_ATOMIC_WEIGHTS as STANDARD_ATOMIC_WEIGHTS
    from Auto3D.engines.thermo.properties import GeometryClass as GeometryClass
    from Auto3D.engines.thermo.properties import MassConvention as MassConvention
    from Auto3D.engines.thermo.properties import MolecularGeometry as MolecularGeometry
    from Auto3D.engines.thermo.properties import SymmetryWarningState as SymmetryWarningState
    from Auto3D.engines.thermo.properties import classify_geometry as classify_geometry
    from Auto3D.engines.thermo.properties import (
        classify_mass_convention as classify_mass_convention,
    )
    from Auto3D.engines.thermo.properties import geometry_from_mol as geometry_from_mol
    from Auto3D.engines.thermo.properties import (
        inertia_tensor_and_moments as inertia_tensor_and_moments,
    )
    from Auto3D.engines.thermo.properties import masses_from_mol as masses_from_mol
    from Auto3D.engines.thermo.properties import (
        symmetry_number_from_mol as symmetry_number_from_mol,
    )
    from Auto3D.engines.thermo.relaxer import DEFAULT_BFGS_ALPHA as DEFAULT_BFGS_ALPHA
    from Auto3D.engines.thermo.relaxer import DEFAULT_BFGS_MAXSTEP as DEFAULT_BFGS_MAXSTEP
    from Auto3D.engines.thermo.relaxer import NativeBFGSRelaxer as NativeBFGSRelaxer
    from Auto3D.engines.thermo.relaxer import NoOpRelaxer as NoOpRelaxer
    from Auto3D.engines.thermo.relaxer import RelaxResult as RelaxResult
    from Auto3D.engines.thermo.relaxer import SingleMolRelaxer as SingleMolRelaxer
    from Auto3D.engines.thermo.rrho import DEFAULT_GRIMME_ALPHA as DEFAULT_GRIMME_ALPHA
    from Auto3D.engines.thermo.rrho import DEFAULT_GRIMME_B_AV_KG_M2 as DEFAULT_GRIMME_B_AV_KG_M2
    from Auto3D.engines.thermo.rrho import (
        DEFAULT_LOW_FREQ_CUTOFF_CM as DEFAULT_LOW_FREQ_CUTOFF_CM,
    )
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
    from Auto3D.engines.thermo.runner import TRANSITION_STATE_FAILURE as TRANSITION_STATE_FAILURE
    from Auto3D.engines.thermo.runner import MolThermoResult as MolThermoResult
    from Auto3D.engines.thermo.runner import compute_mol_thermo as compute_mol_thermo
    from Auto3D.engines.thermo.runner import compute_thermo_mols as compute_thermo_mols
    from Auto3D.engines.thermo.vibrations import BENT_QUASILINEAR as BENT_QUASILINEAR
    from Auto3D.engines.thermo.vibrations import BENT_RECLASSIFIED as BENT_RECLASSIFIED
    from Auto3D.engines.thermo.vibrations import (
        CLASSICAL_ROTOR_FLOOR_AMU_A2_K as CLASSICAL_ROTOR_FLOOR_AMU_A2_K,
    )
    from Auto3D.engines.thermo.vibrations import DEFAULT_IMAG_CUTOFF_CM as DEFAULT_IMAG_CUTOFF_CM
    from Auto3D.engines.thermo.vibrations import (
        IMAGINARY_MODE_CUTOFF_CM as IMAGINARY_MODE_CUTOFF_CM,
    )
    from Auto3D.engines.thermo.vibrations import (
        LINEAR_AXIS_ROTATION_GATE as LINEAR_AXIS_ROTATION_GATE,
    )
    from Auto3D.engines.thermo.vibrations import (
        LINEARITY_MARGINAL_RATIO as LINEARITY_MARGINAL_RATIO,
    )
    from Auto3D.engines.thermo.vibrations import (
        PROJECTION_RESIDUAL_FRACTION as PROJECTION_RESIDUAL_FRACTION,
    )
    from Auto3D.engines.thermo.vibrations import Projection as Projection
    from Auto3D.engines.thermo.vibrations import VibrationSpectrum as VibrationSpectrum
    from Auto3D.engines.thermo.vibrations import analyze_spectrum as analyze_spectrum
    from Auto3D.engines.thermo.vibrations import n_vibrational_modes as n_vibrational_modes
    from Auto3D.engines.thermo.vibrations import project_hessian as project_hessian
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
