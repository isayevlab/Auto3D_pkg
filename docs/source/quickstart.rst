Quickstart
==========

Generate low-energy 3D conformers, compute Boltzmann populations, and inspect
ensembles in five minutes using either the Python API or the ``auto3d`` CLI.

1. Single Molecule from SMILES
------------------------------

Pass a bare SMILES string directly in Python (in-memory, zero temporary files)
or use ``-s/--smiles`` on the CLI.

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from Auto3D import generate_conformers

         result = generate_conformers("CCO", top_k=3)
         print(result.summary())

         # Boltzmann populations at 298.15 K
         weights = result.boltzmann_weights(temperature_k=298.15)
         for mol_id, probs in weights.items():
             print(mol_id, [round(p, 3) for p in probs])

         # Write structures atomically to SDF
         result.to_sdf("ethanol_conformers.sdf", overwrite=True)

   .. tab-item:: CLI

      .. code-block:: console

         auto3d run -s "CCO" -k 3 -o ethanol_conformers.sdf
         auto3d inspect ethanol_conformers.sdf

2. Batch Processing from a SMILES File
--------------------------------------

Create a whitespace-delimited ``mols.smi`` file with ``SMILES ID`` columns:

.. code-block:: text

   CC(=O)Oc1ccccc1C(=O)O aspirin
   CC(C)Cc1ccc(C(C)C(=O)O)cc1 ibuprofen
   CN1C=NC2=C1C(=O)N(C(=O)N2C)C caffeine

Validate the input against the target potential before running, then generate
conformers using a built-in configuration preset (``quick``, ``balanced``, or
``thorough``):

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path
         from Auto3D import Auto3DConfig, generate_conformers, validate_input

         smi_path = Path("mols.smi")

         # Fast preflight check (zero PyTorch import)
         validate_input(smi_path, potential="aimnet2").raise_if_invalid()

         # Presets:
         #   "quick":    top_k=1, max_steps=1000, force_tol=0.02
         #   "balanced": top_k=5 (keeps defaults max_steps=2000, force_tol=0.01)
         #   "thorough": window_kcal_mol=5.0, max_steps=5000, force_tol=0.005
         config = Auto3DConfig.preset("balanced", potential="aimnet2")
         result = generate_conformers(smi_path, config=config, output="mols_out.sdf", overwrite=True)

         best_by_mol = result.lowest_by_molecule()
         for mol_id, mol in best_by_mol.items():
             e_ha = float(mol.GetProp("e_hartree"))
             print(f"{mol_id}: {e_ha:.6f} Ha")

   .. tab-item:: CLI

      .. code-block:: console

         auto3d validate mols.smi -p aimnet2
         auto3d run mols.smi --preset balanced -p aimnet2 -o mols_out.sdf

.. important::

   In Python, ``Path("mols.smi")`` always reads a file on disk, while a bare
   ``str`` (like ``"CCO"``) is always parsed as a single SMILES string. Always
   read 3D SDF files back with ``Chem.SDMolSupplier(..., removeHs=False)`` so
   explicit hydrogens are preserved.

3. Inspect Ensembles and Export Data
------------------------------------

``auto3d inspect`` groups conformers by molecule, calculates Boltzmann weights
and Shannon effective conformer counts (:math:`N_{\text{eff}}`), renders 2D
Unicode Braille structures, and exports filtered CSV/TSV/SDF/JSON tables:

.. tab-set::

   .. tab-item:: CLI

      .. code-block:: console

         # Multi-molecule overview table
         auto3d inspect mols_out.sdf

         # Detailed single-molecule view with Boltzmann bars, RMSD, and 2D structure
         auto3d inspect mols_out.sdf --mol ibuprofen

         # Export top conformers covering 95% Boltzmann weight to CSV
         auto3d inspect mols_out.sdf --boltzmann-cutoff 0.95 --export top95.csv

         # Launch the optional interactive Textual workbench (Auto3D[tui])
         auto3d tui mols_out.sdf

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path
         from Auto3D.domain.analysis import (
             export_dataset_csv,
             filter_dataset,
             load_sdf_dataset,
         )

         dataset = load_sdf_dataset(Path("mols_out.sdf"))
         for group in dataset.groups:
             # n_eff and energy_span_kcal_mol may be None if a group lacks finite energies
             n_eff_str = f"{group.n_eff:.2f}" if group.n_eff is not None else "n/a"
             span_str = (
                 f"{group.energy_span_kcal_mol:.2f} kcal/mol"
                 if group.energy_span_kcal_mol is not None
                 else "n/a"
             )
             print(
                 f"{group.mol_id}: {len(group.records)} confs, "
                 f"N_eff={n_eff_str}, span={span_str}"
             )

         top95 = filter_dataset(dataset, boltzmann_cutoff=0.95)
         export_dataset_csv(top95, Path("top95.csv"), overwrite=True)

4. Compute Free Energies (Native ASE-Free Thermochemistry)
----------------------------------------------------------

Evaluate ideal-gas Truhlar qRRHO Gibbs free energies, enthalpies, entropies,
and harmonic zero-point energies directly from your 3D SDF—without installing
ASE:

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path
         from Auto3D import EnergyBasis, compute_thermo, rank_conformers

         thermo = compute_thermo(
             Path("mols_out.sdf"),
             potential="aimnet2",
             model="truhlar",
             temperature_k=298.15,
             relative_gibbs=True,
             output="mols_G.sdf",
             overwrite=True,
         )
         gibbs_ranked = rank_conformers(
             thermo,
             window_kcal_mol=3.0,
             basis=EnergyBasis.GIBBS,
             overwrite=True,
         )
         print(gibbs_ranked.summary())

   .. tab-item:: CLI

      .. code-block:: console

         auto3d thermo mols_out.sdf -p aimnet2 --model truhlar -T 298.15 --relative-gibbs -o mols_G.sdf
         auto3d inspect mols_G.sdf --basis gibbs

Next Steps
----------

- :doc:`guides/workflows` — deep dive into input types, configs, presets, events, and ranking
- :doc:`guides/thermochemistry` — RRHO/qRRHO models, Hessians, saddle diagnostics, and ASE interop
- :doc:`guides/chemistry` — stereochemistry, tautomers, radicals, and Pd organometallics
- :doc:`reference/cli` — complete CLI command, JSON schema, and exit code reference
- :doc:`reference/tui` — live Rich dashboard, ``auto3d inspect``, and the interactive Textual TUI
