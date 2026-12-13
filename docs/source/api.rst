API Reference
=============

This page documents the public API of Auto3D 4.0.

All symbols exported by ``Auto3D.__all__`` (except the ``__version__`` metadata
string) are listed below at their canonical 4.0 module paths and are also
importable directly from the top-level ``Auto3D`` package via PEP 562 lazy
resolution (zero torch/RDKit import overhead on bare ``import Auto3D``).

Core Functions
--------------

Conformer generation, single-point energies, geometry optimization,
thermochemistry, tautomer analysis, and input validation:

.. autosummary::
   :toctree: generated

   Auto3D.api.conformers.generate_conformers
   Auto3D.api.energy.compute_energy
   Auto3D.api.optimize.optimize_geometry
   Auto3D.api.thermo.compute_thermo
   Auto3D.api.tautomers.generate_tautomers
   Auto3D.api.tautomers.select_tautomers
   Auto3D.domain.validation.validate_input

Model Discovery, Loading, and Registration
------------------------------------------

Inspect, load, cache, and register neural network potentials:

.. autosummary::
   :toctree: generated

   Auto3D.api.models.load_model
   Auto3D.api.models.list_models
   Auto3D.api.models.get_model_info
   Auto3D.api.models.clear_model_cache
   Auto3D.api.models.register_potential
   Auto3D.api.models.register_family

Configuration
-------------

Frozen, strictly validated Pydantic v2 configuration models
(``extra="forbid"``):

.. autosummary::
   :toctree: generated

   Auto3D.foundation.config.Auto3DConfig
   Auto3D.foundation.config.SelectionConfig
   Auto3D.foundation.config.IsomerConfig
   Auto3D.foundation.config.TautomerConfig
   Auto3D.foundation.config.OptimizationConfig
   Auto3D.foundation.config.ComputeConfig
   Auto3D.foundation.config.ThermoConfig

Results and Progress Events
---------------------------

Immutable result dataclasses returned by the public API functions:

.. autosummary::
   :toctree: generated

   Auto3D.io.results.FailedRecord
   Auto3D.io.results.ConformerResult
   Auto3D.io.results.EnergyResult
   Auto3D.io.results.OptimizeResult
   Auto3D.io.results.ThermoResult
   Auto3D.engines.thermo.runner.MolThermoResult
   Auto3D.io.results.TautomerResult
   Auto3D.io.results.ValidationResult
   Auto3D.io.results.ValidationIssue
   Auto3D.io.results.ProgressEvent

Protocols, Specs, and Extension Points
--------------------------------------

Structural protocols and metadata descriptors for neural network potentials,
custom modules, optimizers, isomer/tautomer backends, thermochemistry models,
and conformer filters:

.. autosummary::
   :toctree: generated

   Auto3D.engines.potentials.protocol.Potential
   Auto3D.engines.potentials.spec.BackendSpec
   Auto3D.engines.potentials.spec.BackendFamily
   Auto3D.engines.potentials.spec.Capabilities
   Auto3D.engines.potentials.spec.BackendDisplay
   Auto3D.engines.potentials.spec.DependencySpec
   Auto3D.engines.potentials.batch.MolecularBatch
   Auto3D.engines.potentials.backends.custom.CustomModule
   Auto3D.engines.batch_opt.steppers.StepOptimizer
   Auto3D.engines.isomers.protocols.IsomerBackend
   Auto3D.engines.isomers.protocols.TautomerBackend
   Auto3D.engines.thermo.rrho.ThermoModel
   Auto3D.engines.thermo.rrho.RRHOModel
   Auto3D.engines.thermo.rrho.TruhlarQRRHOModel
   Auto3D.engines.thermo.rrho.GrimmeQRRHOModel
   Auto3D.engines.thermo.rrho.ThermoTerms
   Auto3D.domain.filtering.ConformerFilter

Plugin Registry Helpers
-----------------------

Additional programmatic registration entry points (each registry also
discovers ``importlib.metadata`` entry points automatically):

.. autosummary::
   :toctree: generated

   Auto3D.engines.batch_opt.steppers.register_stepper
   Auto3D.engines.isomers.registry.register_isomer_backend
   Auto3D.engines.isomers.registry.register_tautomer_backend

Optional ASE Bridge
-------------------

Available when ``Auto3D[ase]`` is installed (native thermochemistry does not
require ASE):

.. autosummary::
   :toctree: generated

   Auto3D.engines.thermo.ase_bridge.Auto3DCalculator
   Auto3D.engines.thermo.ase_bridge.ASEBFGSRelaxer
   Auto3D.engines.thermo.ase_bridge.mol_to_atoms

Exceptions
----------

Domain exception hierarchy (mapped directly to CLI exit codes):

.. autosummary::
   :toctree: generated

   Auto3D.foundation.exceptions.Auto3DError
   Auto3D.foundation.exceptions.ConfigurationError
   Auto3D.foundation.exceptions.InputValidationError
   Auto3D.foundation.exceptions.OutputExistsError
   Auto3D.foundation.exceptions.FileFormatError
   Auto3D.foundation.exceptions.DependencyError
   Auto3D.foundation.exceptions.GPUError
   Auto3D.foundation.exceptions.ModelError
   Auto3D.foundation.exceptions.ModelLoadError
   Auto3D.foundation.exceptions.NumericalError
   Auto3D.foundation.exceptions.OptimizationError
