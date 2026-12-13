Integration with Other Tools
============================

This guide shows how to connect Auto3D 4.0 outputs with molecular dynamics,
docking, machine learning, visualization, quantum chemistry, ASE, and workflow
managers. Always read 3D SDF outputs with ``removeHs=False`` so explicit
hydrogens are preserved.

CLI Quick Reference
-------------------

.. code:: console

   # Explicit output path simplifies downstream pipelines
   auto3d run input.smi --k 1 -o conformers.sdf

   # Tighter convergence for MD preparation
   auto3d run ligand.smi --k 1 --force-tol 0.005 --max-steps 5000 -o ligand_3d.sdf

   # Multiple conformers for docking
   auto3d run ligands.smi --k 5 -o ligands_3d.sdf

   # Diverse conformers for ML datasets
   auto3d run molecules.smi --window 5.0 -o ml_conformers.sdf

Molecular Dynamics
------------------

GROMACS (via ACPYPE)
~~~~~~~~~~~~~~~~~~~~

.. code:: console

   auto3d run ligand.smi --k 1 --force-tol 0.005 -o ligand_3d.sdf

.. code:: python

   from rdkit import Chem

   mol = next(Chem.SDMolSupplier("ligand_3d.sdf", removeHs=False))
   Chem.MolToMolFile(mol, "ligand.mol")

.. code:: console

   acpype -i ligand.mol -c bcc -n 0

OpenMM (via OpenFF)
~~~~~~~~~~~~~~~~~~~

.. code:: python

   from Auto3D import generate_conformers
   from openff.toolkit import Molecule
   from openff.toolkit.typing.engines.smirnoff import ForceField

   res = generate_conformers(["CC(=O)Oc1ccccc1C(=O)O"], k=1)
   mol = res.to_mols()[0]

   offmol = Molecule.from_rdkit(mol)
   ff = ForceField("openff-2.0.0.offxml")
   topology = offmol.to_topology()
   system = ff.create_openmm_system(topology)

AMBER (Antechamber)
~~~~~~~~~~~~~~~~~~~

.. code:: python

   from rdkit import Chem

   mol = next(Chem.SDMolSupplier("ligand_3d.sdf", removeHs=False))
   Chem.MolToPDBFile(mol, "ligand.pdb")

.. code:: console

   antechamber -i ligand.pdb -fi pdb -o ligand.mol2 -fo mol2 -c bcc -s 2
   parmchk2 -i ligand.mol2 -f mol2 -o ligand.frcmod

Molecular Docking
-----------------

AutoDock Vina
~~~~~~~~~~~~~

.. code:: console

   auto3d run ligands.smi --k 5 -o ligands_3d.sdf

.. code:: python

   import subprocess
   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("ligands_3d.sdf", removeHs=False))
   for i, mol in enumerate(mols):
       pdb = f"ligand_{i}.pdb"
       pdbqt = f"ligand_{i}.pdbqt"
       Chem.MolToPDBFile(mol, pdb)
       subprocess.run(["obabel", pdb, "-O", pdbqt, "-p", "7.4"], check=True)

Glide (Schrodinger) and GOLD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: console

   auto3d run ligands.smi --k 10 -o ligands_3d.sdf

Import ``ligands_3d.sdf`` directly into Maestro for Glide docking, or convert
to MOL2 for GOLD with OpenBabel (``obabel ligands_3d.sdf -O ligands.mol2``).

ASE Interoperability (Optional ``Auto3D[ase]``)
-----------------------------------------------

Install ``Auto3D[ase]`` to expose any Auto3D :class:`~Auto3D.engines.potentials.protocol.Potential`
as an ASE ``Calculator`` for ASE MD, NEB, or custom workflows:

.. code:: python

   from Auto3D import generate_conformers, load_model
   from Auto3D.engines.thermo.ase_bridge import Auto3DCalculator, mol_to_atoms

   mol = generate_conformers(["CCO"], k=1, device="cpu").to_mols()[0]
   atoms = mol_to_atoms(mol)
   potential = load_model("aimnet2", device="cpu")
   atoms.calc = Auto3DCalculator(potential, charge=0, multiplicity=1)

   print("Energy (eV):", atoms.get_potential_energy())
   print("Max force (eV/A):", abs(atoms.get_forces()).max())

Machine Learning Datasets
-------------------------

.. code:: python

   import json
   import numpy as np
   from rdkit import Chem

   mols = list(Chem.SDMolSupplier("ml_conformers.sdf", removeHs=False))
   dataset = []
   for mol in mols:
       conf = mol.GetConformer()
       coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
       dataset.append(
           {
               "name": mol.GetProp("_Name"),
               "smiles": Chem.MolToSmiles(mol),
               "atomic_numbers": [atom.GetAtomicNum() for atom in mol.GetAtoms()],
               "coordinates": coords.tolist(),
               "energy_hartree": float(mol.GetProp("E_tot")),
           }
       )

   with open("conformer_dataset.json", "w", encoding="utf-8") as fh:
       json.dump(dataset, fh)

Visualization
-------------

py3Dmol (Jupyter)
~~~~~~~~~~~~~~~~~

.. code:: python

   import py3Dmol
   from rdkit import Chem
   from Auto3D import generate_conformers

   mol = generate_conformers(["CCO"], k=1, device="cpu").to_mols()[0]
   view = py3Dmol.view(width=400, height=300)
   view.addModel(Chem.MolToMolBlock(mol), "sdf")
   view.setStyle({"stick": {}})
   view.zoomTo()
   view.show()

Cheminformatics (RDKit 3D Descriptors)
--------------------------------------

.. code:: python

   from rdkit import Chem
   from rdkit.Chem import Descriptors3D

   for mol in Chem.SDMolSupplier("conformers.sdf", removeHs=False):
       if mol is None:
           continue
       rgyr = Descriptors3D.RadiusOfGyration(mol)
       asph = Descriptors3D.Asphericity(mol)
       print(f"{mol.GetProp('_Name')}: Rgyr={rgyr:.2f}, Asphericity={asph:.2f}")

Quantum Chemistry Input Export
------------------------------

ORCA Input
~~~~~~~~~~

.. code:: python

   from rdkit import Chem

   mol = next(Chem.SDMolSupplier("conformers.sdf", removeHs=False))
   conf = mol.GetConformer()
   charge = Chem.GetFormalCharge(mol)

   with open("molecule.inp", "w", encoding="utf-8") as fh:
       fh.write("! wB97X-D3 def2-TZVP Opt\n\n")
       fh.write(f"* xyz {charge} 1\n")
       for atom in mol.GetAtoms():
           pos = conf.GetAtomPosition(atom.GetIdx())
           fh.write(f"{atom.GetSymbol():2s} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}\n")
       fh.write("*\n")

Workflow Managers
-----------------

Snakemake
~~~~~~~~~

.. code:: text

   rule generate_conformers:
       input: "{molecule}.smi"
       output: "{molecule}_3d.sdf"
       shell:
           "auto3d validate {input} && auto3d run {input} --k 5 -o {output}"

Nextflow
~~~~~~~~

.. code:: groovy

   process generate_conformers {
       input:
       path smiles_file

       output:
       path "*_3d.sdf"

       script:
       """
       auto3d validate ${smiles_file}
       auto3d run ${smiles_file} --k 5 -o ${smiles_file.baseName}_3d.sdf
       """
   }
