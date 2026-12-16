Python API Reference
====================

Auto3D exposes a clean, strictly typed (PEP 561), lazily imported (PEP 562)
Python API divided into four surfaces:

1. **``Auto3D``** — top-level end-user workflows, potential management,
   configuration models, typed results, events, and exceptions (``Auto3D.__version__``
   reports the installed version string).
2. **``Auto3D.plugins``** — extensibility and plugin-authoring SDK (protocols,
   specs, built-in implementations, generic registries, and registrars).
3. **``Auto3D.ase``** — optional ASE interoperability bridge (requires
   ``Auto3D[ase]``).
4. **``Auto3D.domain.analysis``** — SDF ensemble loading, Boltzmann statistics,
   filtering, RMSD comparison, and CSV/SDF export helpers.

Top-Level End-User API (``Auto3D``)
-----------------------------------

.. py:module:: Auto3D

Workflows
~~~~~~~~~

.. currentmodule:: Auto3D

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   generate_conformers
   optimize_geometry
   compute_energy
   compute_thermo
   generate_tautomers
   select_tautomers
   enumerate_tautomers
   rank_conformers
   validate_input

Potentials
~~~~~~~~~~

.. currentmodule:: Auto3D

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   load_potential
   list_potentials
   get_potential_info
   fetch_potential
   test_potential
   clear_potential_cache

Configuration & Enums
~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   Auto3DConfig
   Preset
   SelectionConfig
   IsomerConfig
   TautomerConfig
   OptimizationConfig
   ThermoConfig
   ComputeConfig
   EnergyBasis
   PropertyKey

Results & Telemetry Events
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ConformerResult
   EnergyResult
   OptimizeResult
   ThermoResult
   MolThermoResult
   TautomerResult
   ValidationResult
   ValidationIssue
   FailedRecord
   StageId
   StageStatus
   ProgressEvent
   RunStartedEvent
   StageEvent
   ItemProgressEvent
   WorkerStatusEvent
   AdvisoryEvent
   EventBus

Exceptions
~~~~~~~~~~

.. currentmodule:: Auto3D

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   Auto3DError
   ConfigurationError
   InputValidationError
   OutputExistsError
   FileFormatError
   DependencyError
   GPUError
   PotentialError
   PotentialLoadError
   NumericalError
   OptimizationError

Plugin & Extensibility SDK (``Auto3D.plugins``)
-----------------------------------------------

.. py:module:: Auto3D.plugins

All protocols, descriptors, built-in engine implementations, and registrars for
extending Auto3D live in :mod:`Auto3D.plugins` (pure stdlib at import time).

Potentials
~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   Potential
   BaseAutogradPotential
   MolecularBatch
   RaggedBatch
   PotentialSpec
   PotentialFamily
   Capabilities
   PotentialDisplay
   DependencySpec
   CacheStatus
   CustomModule

Optimizers
~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   StepOptimizer
   FireParams
   FIRE

.. py:data:: FIRE_PRESETS
   :type: dict[str, FireParams]

   Built-in :class:`FireParams` presets mapping ``"auto3d"`` and
   ``"bitzek2006"`` to their symplectic-Euler FIRE parameter sets.

.. py:data:: StepperFactory
   :type: Callable[[torch.Tensor], StepOptimizer]

   Type alias for callables that construct a :class:`StepOptimizer` from an
   initial batched coordinate tensor ``(B, N, 3)``.

Isomers & Tautomers
~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   IsomerBackend
   TautomerBackend

Thermochemistry & Relaxers
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ThermoModel
   ThermoTerms
   VibrationSpectrum
   Projection
   RRHOModel
   TruhlarQRRHOModel
   GrimmeQRRHOModel
   SingleMolRelaxer
   NativeBFGSRelaxer
   NoOpRelaxer
   RelaxResult

Filtering & Ranking
~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ConformerFilter
   RMSDConformerFilter
   FilterResult
   DropReason
   TopK
   EnergyWindow

Records & Generic Registry
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   MolRecord
   Entry
   Registry

Registrars & Discovery
~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: Auto3D.plugins

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   register_potential
   unregister_potential
   register_potential_family
   unregister_potential_family
   list_potentials
   register_optimizer
   unregister_optimizer
   list_optimizers
   register_isomer_backend
   unregister_isomer_backend
   list_isomer_backends
   register_tautomer_backend
   unregister_tautomer_backend
   list_tautomer_backends
   register_thermo_model
   unregister_thermo_model
   list_thermo_models

Optional ASE Interoperability (``Auto3D.ase``)
----------------------------------------------

.. py:module:: Auto3D.ase

Requires ``pip install "Auto3D[ase]>=4.0"``. Native thermochemistry in Auto3D
does not depend on ASE.

.. currentmodule:: Auto3D.ase

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   Auto3DCalculator
   ASEBFGSRelaxer
   mol_to_atoms

Conformer & Boltzmann Analysis (``Auto3D.domain.analysis``)
-----------------------------------------------------------

.. py:module:: Auto3D.domain.analysis

Pure-RDKit analysis utilities backing ``auto3d inspect`` and programmatic
Boltzmann ensemble filtering/export (zero PyTorch).

.. currentmodule:: Auto3D.domain.analysis

.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ConformerRecord
   MoleculeGroup
   SdfDataset
   load_sdf_dataset
   filter_dataset
   boltzmann_weights_from_energies
   effective_conformer_count
   compute_group_rmsds
   export_dataset_sdf
   export_dataset_csv
