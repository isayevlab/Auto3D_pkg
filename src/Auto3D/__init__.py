"""
Auto3D - Automatic generation of low-energy 3D molecular conformers.

This package provides tools for generating 3D conformers from SMILES/SDF files
using neural network potentials (AIMNet2, ANI2x, ANI2xt).
"""

from typing import TYPE_CHECKING, Any


def _detect_version() -> str:
    """Read the installed distribution version, or "unknown" if not installed.

    The ``importlib.metadata`` import lives inside this function on purpose: at
    module level it would put ``version`` and ``PackageNotFoundError`` into the
    package namespace, where they are reachable as ``Auto3D.version`` and
    ``Auto3D.PackageNotFoundError`` -- two names this package never meant to
    export. See ``tests/test_import_boundaries.py``.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(__name__)
    except PackageNotFoundError:
        return "unknown"


__version__ = _detect_version()

# NOTE: this module imports nothing but the standard library, and that is a
# tested property, not an accident (tests/test_import_boundaries.py). Importing
# the package root is the cost every consumer pays unconditionally -- `auto3d
# --help`, a build script reading `__version__`, a tool that merely lists
# installed distributions -- and none of them need torch or rdkit.
#
# Each optional dependency is checked where it is load-bearing and where
# its result is actually used, not here:
#   * openeye  -> isomers/omega.py and isomers/tautomers.py (names used at
#                 call time) and pipeline/input_checks.py (raises
#                 DependencyError with a hint)
#   * torchani -> pipeline/input_checks.py (same) and models/ani2xt.py
#   * ANI2xt   -> constructed only through model_factory / models.adapter
# Do not add a probe here. A dependency is checked where it is needed.

__all__ = [
    "__version__",
    # Core API
    "main",
    "generate_conformers",  # canonical alias for main()
    "smiles2mols",
    # Configuration
    "Auto3DOptions",
    "OptimizationConfig",
    # Model creation
    "create_model",
    "ModelFactory",
    # Property calculators
    "calc_spe",
    "opt_geometry",
    "calc_thermo",
    # Tautomers
    "get_stable_tautomers",
    "select_tautomers",
    # Progress reporting
    "ProgressEvent",
]

# name -> (module, attribute) for lazy public-API imports. generate_conformers is
# the canonical, self-describing alias for main(); main stays for back-compat.
_LAZY_API: dict[str, tuple[str, str]] = {
    "main": ("Auto3D.entry.auto3D", "main"),
    "generate_conformers": ("Auto3D.entry.auto3D", "main"),
    "smiles2mols": ("Auto3D.entry.auto3D", "smiles2mols"),
    "Auto3DOptions": ("Auto3D.foundation.config", "Auto3DOptions"),
    "OptimizationConfig": ("Auto3D.foundation.config", "OptimizationConfig"),
    "create_model": ("Auto3D.engines.model_factory", "create_model"),
    "ModelFactory": ("Auto3D.engines.model_factory", "ModelFactory"),
    "calc_spe": ("Auto3D.entry.SPE", "calc_spe"),
    "opt_geometry": ("Auto3D.entry.ASE.geometry", "opt_geometry"),
    "calc_thermo": ("Auto3D.entry.ASE.thermo", "calc_thermo"),
    "get_stable_tautomers": ("Auto3D.entry.tautomer", "get_stable_tautomers"),
    "select_tautomers": ("Auto3D.entry.tautomer", "select_tautomers"),
    "ProgressEvent": ("Auto3D.orchestration.workflow_workers", "ProgressEvent"),
}


if TYPE_CHECKING:
    from Auto3D.engines.model_factory import ModelFactory as ModelFactory
    from Auto3D.engines.model_factory import create_model as create_model
    from Auto3D.entry.ASE.geometry import opt_geometry as opt_geometry
    from Auto3D.entry.ASE.thermo import calc_thermo as calc_thermo
    from Auto3D.entry.auto3D import main as generate_conformers
    from Auto3D.entry.auto3D import main as main
    from Auto3D.entry.auto3D import smiles2mols as smiles2mols
    from Auto3D.entry.SPE import calc_spe as calc_spe
    from Auto3D.entry.tautomer import get_stable_tautomers as get_stable_tautomers
    from Auto3D.entry.tautomer import select_tautomers as select_tautomers
    from Auto3D.foundation.config import Auto3DOptions as Auto3DOptions
    from Auto3D.foundation.config import OptimizationConfig as OptimizationConfig
    from Auto3D.orchestration.workflow_workers import ProgressEvent as ProgressEvent
else:
    # Lazy imports for public API
    def __getattr__(name: str) -> Any:
        """Lazy import for public API functions (see _LAZY_API).

        Design constraint, not a missed optimization: this **must not** cache the
        resolved object into ``globals()``. Caching would turn every access after
        the first into a snapshot, i.e. exactly the import-time binding that makes
        ``from X import y`` capture a stub -- a test that touches ``Auto3D.main``
        and then patches ``Auto3D.entry.auto3D.main`` would patch nothing, report
        success, and fail somewhere else entirely (the mechanism written up at
        length in ``tests/test_lazy_torchani_import.py``). After the first access
        ``import_module`` is a ``sys.modules`` dict lookup, so a cache buys nothing
        measurable. Pinned by
        ``test_import_boundaries.py::test_getattr_does_not_cache_resolved_attributes``.
        """
        if name in _LAZY_API:
            import importlib

            module_name, attr = _LAZY_API[name]
            return getattr(importlib.import_module(module_name), attr)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


del TYPE_CHECKING, Any


def __dir__() -> list[str]:
    """Report the public API alongside whatever is genuinely present.

    PEP 562 requires this to accompany ``__getattr__``: a module-level
    ``__getattr__`` resolves names that are not in ``globals()``, and the
    default ``dir()`` only sees ``globals()`` -- so without this, ``"main" in
    dir(Auto3D)`` was False and neither tab-completion nor introspection could
    find the public API.

    The union (rather than ``sorted(__all__)``) matters because ``__dir__``
    replaces the default entirely: imported submodules become real attributes
    of the package, so ``Auto3D.presentation.cli`` after ``import Auto3D.presentation.cli`` must stay
    visible.
    """
    return sorted(set(globals()) | set(__all__))
