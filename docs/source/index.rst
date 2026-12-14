Auto3D 4.0 Documentation
========================

**Auto3D** generates low-energy 3D molecular conformers, single-point energies,
optimized geometries, tautomer ensembles, and ideal-gas RRHO/qRRHO
thermochemistry directly from SMILES strings, RDKit molecules, or SDF files.
Powered by neural network potentials (AIMNet2 by default, including open-shell
``aimnet2-nse`` and palladium ``aimnet2-pd``, plus optional TorchANI
``ani2x``/``ani2xt`` and custom PyTorch potentials), Auto3D scales from a single
inline SMILES in Python to multi-GPU HPC virtual screening libraries.

.. grid:: 1 2 3 3
   :gutter: 3

   .. grid-item-card:: Installation
      :link: installation
      :link-type: doc

      Install Auto3D with ``pip``, ``uv``, or ``conda-forge``, add optional
      extras, and verify your setup with ``auto3d doctor``.

   .. grid-item-card:: Quickstart
      :link: quickstart
      :link-type: doc

      Run your first conformer search in 5 minutes with side-by-side Python and
      CLI examples, presets, Boltzmann weights, and ``auto3d inspect``.

   .. grid-item-card:: Python API
      :link: reference/api
      :link-type: doc

      Typed, lazy-loaded ``Auto3D`` workflows, immutable Pydantic configs,
      ergonomic result objects, and conformer analysis utilities.

   .. grid-item-card:: CLI & TUI
      :link: reference/cli
      :link-type: doc

      Full ``auto3d`` CLI reference, RFC-8259 ``--json`` envelopes, stdio
      piping, live Rich dashboard, and the optional Textual TUI workbench.

   .. grid-item-card:: Thermochemistry
      :link: guides/thermochemistry
      :link-type: doc

      Native ASE-free CODATA 2018 RRHO, Truhlar qRRHO, and Grimme (2012) qRRHO
      free energies, Hessians, saddle diagnostics, and Gibbs re-ranking.

   .. grid-item-card:: Plugins & Custom Potentials
      :link: guides/plugins
      :link-type: doc

      Extend Auto3D via ``Auto3D.plugins`` and 5 ``importlib.metadata``
      entry-point groups, or run your own PyTorch potentials.

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Guides

   guides/workflows
   guides/thermochemistry
   guides/chemistry
   guides/custom_potentials
   guides/plugins
   guides/hpc
   guides/integrations
   guides/troubleshooting
   guides/conda_build

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   example/quickstart
   example/single_point_energy
   example/geometry_optimization
   example/thermodynamic_calculation
   example/tautomer_analysis
   example/open_shell_and_organometallics
   example/custom_potentials_and_plugins
   example/boltzmann_populations
   example/reaction_thermodynamics
   example/stereochemistry_and_strain
   example/drug_discovery_and_descriptors
   example/performance_and_integrations

.. toctree::
   :maxdepth: 2
   :caption: Reference

   reference/cli
   reference/tui
   reference/configuration
   reference/api
   reference/architecture
   reference/citation
