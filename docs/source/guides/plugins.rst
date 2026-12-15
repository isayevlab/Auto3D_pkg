Extending Auto3D with Plugins
=============================

Auto3D 4.0 exposes a dedicated, lazy-loaded plugin SDK at :mod:`Auto3D.plugins`
and discovers third-party extensions automatically via standard Python
``importlib.metadata`` entry points across five subsystems. Importing
:mod:`Auto3D.plugins` or listing registered plugins never imports PyTorch or
RDKit.

Entry-Point Groups and Payload Contracts
----------------------------------------

Auto3D discovers plugins lazily the first time a registry is queried (for
example via ``auto3d plugins``, ``auto3d potentials list``, or running a
workflow). Each entry-point group accepts either a direct object or a registrar
callable ``register(registry)``:

.. list-table::
   :header-rows: 1
   :widths: 20 26 24 30

   * - Entry-point group
     - Subsystem
     - Direct object payload
     - Registrar callable signature
   * - ``auto3d.potentials``
     - Neural network potentials
     - :class:`~Auto3D.plugins.PotentialSpec` or
       :class:`~Auto3D.plugins.PotentialFamily` instance
     - ``fn(potential_registry)`` calling ``registry.register(spec)`` /
       ``registry.register_family(family)`` or returning a spec/family
   * - ``auto3d.optimizers``
     - Batched geometry steppers
     - :class:`~Auto3D.plugins.Entry` ``[Callable[..., StepperFactory], str]``
     - ``fn(registry)`` calling ``registry.register(name, builder, meta=...)`` or
       returning an :class:`~Auto3D.plugins.Entry`
   * - ``auto3d.isomers``
     - 3D isomer/conformer backends
     - :class:`~Auto3D.plugins.Entry` ``[IsomerBackendFactory, str | None]``
     - ``fn(registry)`` calling ``registry.register(name, cls_or_factory, meta=...)``
       or returning an :class:`~Auto3D.plugins.Entry`
   * - ``auto3d.tautomers``
     - Tautomer enumeration backends
     - :class:`~Auto3D.plugins.Entry` ``[TautomerBackendFactory, str | None]``
     - ``fn(registry)`` calling ``registry.register(name, cls_or_factory, meta=...)``
       or returning an :class:`~Auto3D.plugins.Entry`
   * - ``auto3d.thermo``
     - RRHO / qRRHO thermo models
     - :class:`~Auto3D.plugins.Entry` ``[Callable[..., ThermoModel], str]``
     - ``fn(registry)`` calling ``registry.register(name, factory, meta=...)`` or
       returning an :class:`~Auto3D.plugins.Entry`

.. note::

   Notice the exact distinction: ``auto3d.potentials`` uses the dedicated
   :class:`~Auto3D.plugins.PotentialSpec` and
   :class:`~Auto3D.plugins.PotentialFamily` descriptors (which carry
   :class:`~Auto3D.plugins.Capabilities`, :class:`~Auto3D.plugins.PotentialDisplay`,
   :class:`~Auto3D.plugins.DependencySpec`, and zero-torch cache/preflight
   hooks). The other four groups (``optimizers``, ``isomers``, ``tautomers``,
   ``thermo``) use the generic typed :class:`~Auto3D.plugins.Registry` and
   :class:`~Auto3D.plugins.Entry` containers.

Programmatic Registration
-------------------------

For scripts, notebooks, and tests, register or unregister backends in memory
using the helpers exported from :mod:`Auto3D.plugins`:

- Potentials: ``register_potential``, ``unregister_potential``,
  ``register_potential_family``, ``unregister_potential_family``,
  ``list_potentials``
- Optimizers: ``register_optimizer``, ``unregister_optimizer``,
  ``list_optimizers``
- Isomer backends: ``register_isomer_backend``, ``unregister_isomer_backend``,
  ``list_isomer_backends``
- Tautomer backends: ``register_tautomer_backend``,
  ``unregister_tautomer_backend``, ``list_tautomer_backends``
- Thermochemistry models: ``register_thermo_model``,
  ``unregister_thermo_model``, ``list_thermo_models``

Runtime Dependency Injection
----------------------------

You can also inject custom components directly into a single call without
touching global registries:

- **``conformer_filter``** (:class:`~Auto3D.plugins.ConformerFilter`): passed
  to :func:`~Auto3D.generate_conformers` or :func:`~Auto3D.rank_conformers` to
  replace or wrap :class:`~Auto3D.plugins.RMSDConformerFilter`.
- **``stepper_factory``** (:data:`~Auto3D.plugins.StepperFactory`): passed to
  :func:`~Auto3D.generate_conformers` or :func:`~Auto3D.optimize_geometry` to
  supply a custom :class:`~Auto3D.plugins.StepOptimizer`.
- **``relaxer``** (:class:`~Auto3D.plugins.SingleMolRelaxer`): passed to
  :func:`~Auto3D.compute_thermo` to replace :class:`~Auto3D.plugins.NativeBFGSRelaxer`
  or :class:`~Auto3D.plugins.NoOpRelaxer`.
- **``thermo_model``** (:class:`~Auto3D.plugins.ThermoModel`): passed directly
  to :func:`~Auto3D.compute_thermo(..., model=my_model)`.
- **``potential``** (:class:`~Auto3D.plugins.Potential`): pass a live potential
  instance to ``generate_conformers``, ``optimize_geometry``,
  ``compute_energy``, or ``compute_thermo``.

.. code-block:: python

   from collections.abc import Sequence
   from dataclasses import dataclass
   from rdkit import Chem
   from Auto3D import EnergyBasis, generate_conformers
   from Auto3D.plugins import DropReason, FilterResult, RMSDConformerFilter


   @dataclass(frozen=True)
   class StrictEnergyCapFilter:
       """Wrap RMSDConformerFilter with an extra post-dedup conformer cap."""

       max_keep: int = 10
       rmsd_tol: float = 0.3

       def filter(
           self,
           mols: Sequence[Chem.Mol | None],
           *,
           basis: EnergyBasis = EnergyBasis.ELECTRONIC,
       ) -> FilterResult:
           base = RMSDConformerFilter(rmsd_tol=self.rmsd_tol).filter(mols, basis=basis)
           kept = base.kept[: self.max_keep]
           dropped = dict(base.dropped)
           overflow = len(base.kept) - len(kept)
           if overflow:
               dropped[DropReason.ENERGY_WINDOW] = dropped.get(DropReason.ENERGY_WINDOW, 0) + overflow
           return FilterResult(kept=kept, dropped=dropped)


   result = generate_conformers(
       "CCCCCC",
       top_k=5,
       conformer_filter=StrictEnergyCapFilter(max_keep=8),
   )

Complete Third-Party Plugin Template
------------------------------------

The template below packages a custom potential and a custom thermochemistry
model into an installable Python distribution that Auto3D discovers
automatically.

**1. ``pyproject.toml``**

.. code-block:: toml

   [build-system]
   requires = ["setuptools>=61.0"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "auto3d-acme-plugin"
   version = "0.1.0"
   requires-python = ">=3.11"
   dependencies = ["Auto3D>=4.0"]

   [project.entry-points."auto3d.potentials"]
   acme-nnp = "auto3d_acme.potential:ACME_SPEC"

   [project.entry-points."auto3d.thermo"]
   acme-qrrho = "auto3d_acme.thermo:ACME_THERMO_ENTRY"

**2. ``src/auto3d_acme/potential.py`` (zero-torch at import time)**

Keep heavy imports (``torch``) inside the loader function so ``auto3d potentials
list`` and ``auto3d plugins`` remain instant:

.. code-block:: python

   from __future__ import annotations

   from typing import Any
   from Auto3D.plugins import (
       CacheStatus,
       Capabilities,
       PotentialDisplay,
       PotentialSpec,
   )


   def _load_acme(name: str, device: Any, *, compile_model: bool = False) -> Any:
       import torch
       import torch.nn as nn
       from Auto3D.plugins import BaseAutogradPotential, MolecularBatch

       class _AcmeNet(nn.Module):
           def forward(self, coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
               return 0.01 * ((coords * mask.unsqueeze(-1)) ** 2).sum(dim=(1, 2))

       class _AcmePotential(BaseAutogradPotential):
           def _energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
               return self._model(batch.coords, batch.atom_mask)

       return _AcmePotential(ACME_SPEC, _AcmeNet().to(device), device, compile_model=compile_model)


   ACME_SPEC = PotentialSpec(
       name="acme-nnp",
       loader=_load_acme,
       capabilities=Capabilities(
           elements=frozenset({1, 6, 7, 8}),
           supports_charge=False,
           supports_spin=False,
           supports_fp64=True,
           has_analytic_hessian=False,
           coord_pad=0.0,
           species_pad=-1,
       ),
       display=PotentialDisplay(
           title="ACME-NNP",
           description="Example third-party neural network potential plugin.",
           networks_per_step="1",
       ),
       aliases=("acme",),
       cache_checker=lambda _name: CacheStatus(cached=True, detail="built-in plugin weights"),
   )

**3. ``src/auto3d_acme/thermo.py``**

.. code-block:: python

   from __future__ import annotations

   from Auto3D.plugins import Entry, GrimmeQRRHOModel, ThermoModel


   def build_acme_qrrho(*, low_freq_cutoff_cm: float = 50.0, alpha: float = 4.0) -> ThermoModel:
       return GrimmeQRRHOModel(cutoff_cm=low_freq_cutoff_cm, alpha=alpha)


   ACME_THERMO_ENTRY = Entry(
       name="acme-qrrho",
       value=build_acme_qrrho,
       meta="ACME low-cutoff Grimme qRRHO model",
   )

**4. ``tests/test_plugin.py``**

.. code-block:: python

   from Auto3D import compute_thermo, generate_conformers, test_potential
   from Auto3D.plugins import (
       list_potentials,
       list_thermo_models,
       register_potential,
       register_thermo_model,
       unregister_potential,
       unregister_thermo_model,
   )
   from auto3d_acme.potential import ACME_SPEC
   from auto3d_acme.thermo import build_acme_qrrho


   def test_acme_potential_and_thermo():
       register_potential(ACME_SPEC, replace=True)
       register_thermo_model("acme-qrrho", build_acme_qrrho, replace=True)
       try:
           assert any(spec.name == "acme-nnp" for spec in list_potentials())
           assert "acme-qrrho" in list_thermo_models()

           smoke = test_potential("acme-nnp", device="cpu")
           assert smoke["canonical_name"] == "acme-nnp"

           confs = generate_conformers("C", potential="acme-nnp", device="cpu", top_k=1)
           thermo = compute_thermo(
               confs.to_mols(),
               potential="acme-nnp",
               model="acme-qrrho",
               device="cpu",
           )
           assert thermo.n_succeeded == 1
       finally:
           unregister_potential("acme-nnp")
           unregister_thermo_model("acme-qrrho")

**5. Install and verify discovery**

.. code-block:: console

   pip install -e .
   auto3d plugins
   auto3d potentials info acme-nnp --periodic-table
   auto3d potentials test acme-nnp --device cpu
