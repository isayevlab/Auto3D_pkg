Drug Discovery Workflows
========================

This guide covers using Auto3D 4.0 in drug discovery pipelines, including
compound library processing, tautomer enumeration, stereoisomer handling,
docking preparation, and MD setup.

.. note::

   ``output.sdf`` in downstream snippets below stands for the path Auto3D wrote
   (``result.output_path`` in Python, or ``-o output.sdf`` / ``<stem>_*/<stem>_out.sdf``
   on the CLI). Always read 3D SDF files with ``removeHs=False``.

CLI Quick Reference
-------------------

.. code:: console

   # Virtual screening (single-model ANI over neutral organics)
   auto3d run library.smi --k 1 --engine ANI2xt

   # Hit expansion (multiple conformers with AIMNet2)
   auto3d run hits.smi --k 10 --engine aimnet2

   # Lead optimization with tautomer ranking
   auto3d tautomers leads.smi --k 3 --engine ANI2xt

   # Energy window selection
   auto3d run input.smi --window 5.0

   # Multi-GPU throughput
   auto3d run large_library.smi --k 1 --device cuda:0,cuda:1,cuda:2,cuda:3

   # Validate input before running
   auto3d validate library.smi

Processing Compound Libraries
-----------------------------

Large-Scale Virtual Screening
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: console

   auto3d run compound_library.smi --k 1 --engine ANI2xt --device cuda:0,cuda:1,cuda:2,cuda:3

Or with a reusable YAML configuration:

.. code:: yaml

   # screening.yaml
   engine: ANI2xt
   selection:
     k: 1
   compute:
     device: [cuda:0, cuda:1, cuda:2, cuda:3]
     memory_gb: 64
     capacity_per_gb: 50

.. code:: console

   auto3d run compound_library.smi -c screening.yaml

Python API:

.. code:: python

   from Auto3D import Auto3DConfig, ComputeConfig, SelectionConfig, generate_conformers

   if __name__ == "__main__":
       config = Auto3DConfig(
           engine="ANI2xt",
           selection=SelectionConfig(k=1),
           compute=ComputeConfig(
               device=("cuda:0", "cuda:1", "cuda:2", "cuda:3"),
               memory_gb=64,
               capacity_per_gb=50,
           ),
       )
       result = generate_conformers("compound_library.smi", config=config)

Hit Expansion
~~~~~~~~~~~~~

.. code:: console

   auto3d run hits.smi --k 10 --engine aimnet2 --rmsd-tol 0.5

.. code:: python

   from Auto3D import Auto3DConfig, IsomerConfig, SelectionConfig, generate_conformers

   config = Auto3DConfig(
       engine="aimnet2",
       selection=SelectionConfig(k=10, rmsd_tol=0.5),
       isomers=IsomerConfig(enumerate=True),
   )
   result = generate_conformers("hits.smi", config=config)

Tautomer Analysis
-----------------

Use ``auto3d tautomers`` or :func:`~Auto3D.api.tautomers.generate_tautomers` to
enumerate tautomers, optimize 3D conformers, and select the lowest-energy
distinct tautomers per input molecule:

.. code:: console

   auto3d tautomers drug_candidates.smi --k 3 --engine aimnet2
   # Or keep all tautomers within 2.5 kcal/mol:
   auto3d tautomers drug_candidates.smi --window 2.5 --engine aimnet2

.. code:: python

   from Auto3D import Auto3DConfig, IsomerConfig, OptimizationConfig, generate_tautomers

   config = Auto3DConfig(
       engine="aimnet2",
       isomers=IsomerConfig(max_confs=20),
       optimization=OptimizationConfig(patience=300),
   )
   result = generate_tautomers("drug_candidates.smi", k=3, config=config)

   for mol in result.molecules:
       name = mol.GetProp("_Name")
       rel_e = mol.GetProp("E_tautomer_relative(kcal/mol)")
       print(f"{name}: {rel_e} kcal/mol")

Stereoisomer Handling
---------------------

Auto3D enumerates unspecified tetrahedral stereocenters and double-bond
geometries by default, while preserving explicitly defined stereochemistry:

.. code:: console

   # Default: enumerate unspecified stereocenters and double bonds
   auto3d run input.smi --k 1

   # Keep input stereochemistry as-is without enumeration
   auto3d run input.smi --k 1 --no-enumerate-isomers

   # Use OpenEye Omega (requires OE_LICENSE)
   auto3d run input.smi --k 1 --isomer-engine omega

.. code:: python

   from Auto3D import Auto3DConfig, IsomerConfig, SelectionConfig, generate_conformers

   config = Auto3DConfig(
       selection=SelectionConfig(k=1),
       isomers=IsomerConfig(enumerate=True, engine="rdkit"),
   )
   result = generate_conformers("input.smi", config=config)

Energy-Based Filtering
----------------------

.. code:: console

   auto3d run input.smi --window 3.0 --engine aimnet2

.. code:: python

   from Auto3D import generate_conformers

   result = generate_conformers("input.smi", window=3.0, engine="aimnet2")

Integration with Docking
------------------------

AutoDock Vina
~~~~~~~~~~~~~

.. code:: console

   auto3d run ligands.smi --k 5 -o ligands_3d.sdf

.. code:: python

   import subprocess
   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("ligands_3d.sdf", removeHs=False))
   for i, mol in enumerate(mols):
       name = mol.GetProp("_Name")
       pdb_file = f"{name}_{i}.pdb"
       pdbqt_file = f"{name}_{i}.pdbqt"
       Chem.MolToPDBFile(mol, pdb_file)
       subprocess.run(["obabel", pdb_file, "-O", pdbqt_file, "-p", "7.4"], check=True)

Schrodinger Glide
~~~~~~~~~~~~~~~~~

.. code:: console

   auto3d run ligands.smi --k 10 -o ligands_glide.sdf

Import ``ligands_glide.sdf`` directly into Maestro for Glide docking.

Integration with MD Simulations
-------------------------------

.. code:: console

   auto3d config init -p thorough -o md_prep.yaml
   auto3d run ligand.smi -c md_prep.yaml --k 1 --force-tol 0.005 -o ligand_3d.sdf

.. code:: python

   from rdkit import Chem

   mol = next(Chem.SDMolSupplier("ligand_3d.sdf", removeHs=False))
   Chem.MolToPDBFile(mol, "ligand.pdb")
   # Parametrize with OpenFF / ACPYPE / Antechamber from ligand.pdb or mol

Quality Control
---------------

.. code:: python

   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("output.sdf", removeHs=False))
   conformers: dict[str, list[Chem.Mol]] = {}
   for mol in mols:
       mol_id = mol.GetProp("_Name").split("@")[0]
       conformers.setdefault(mol_id, []).append(mol)

   for mol_id, conf_list in conformers.items():
       energies = [float(m.GetProp("E_tot")) for m in conf_list]
       e_range = (max(energies) - min(energies)) * 627.509474
       print(f"{mol_id}: {len(conf_list)} conformers, {e_range:.2f} kcal/mol range")
