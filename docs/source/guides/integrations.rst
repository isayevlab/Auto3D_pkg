Ecosystem Integrations
======================

This guide shows how to connect Auto3D 4.0 to molecular docking, molecular
dynamics, quantum chemistry packages, ASE, machine learning pipelines, and
workflow managers. Always read Auto3D 3D SDF outputs with ``removeHs=False``
so explicit hydrogens are preserved.

Molecular Docking
-----------------

AutoDock Vina
~~~~~~~~~~~~~

.. code-block:: console

   auto3d run ligands.smi -k 5 -o ligands_3d.sdf

.. code-block:: python

   import subprocess
   from rdkit import Chem

   for idx, mol in enumerate(Chem.SDMolSupplier("ligands_3d.sdf", removeHs=False)):
       if mol is None:
           continue
       name = mol.GetProp("_Name")
       pdb = f"{name}_{idx}.pdb"
       pdbqt = f"{name}_{idx}.pdbqt"
       Chem.MolToPDBFile(mol, pdb)
       # Omit `-p 7.4` so OpenBabel preserves Auto3D's optimized explicit-H coordinates;
       # assign desired protonation states before conformer generation.
       subprocess.run(["obabel", pdb, "-O", pdbqt], check=True)

Schrödinger Glide and CCDC GOLD
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: console

   # Diverse conformers ready for Maestro / Glide SDF import
   auto3d run ligands.smi -k 10 --rmsd-tol 0.5 -o ligands_glide.sdf

   # Convert to MOL2 for GOLD with OpenBabel
   obabel ligands_glide.sdf -O ligands_gold.mol2

Molecular Dynamics Preparation
------------------------------

GROMACS (via ACPYPE)
~~~~~~~~~~~~~~~~~~~~

.. code-block:: console

   auto3d run ligand.smi --preset thorough -k 1 -o ligand_3d.sdf

.. code-block:: python

   from rdkit import Chem

   mol = next(Chem.SDMolSupplier("ligand_3d.sdf", removeHs=False))
   Chem.MolToMolFile(mol, "ligand.mol")

.. code-block:: console

   # `-n 0` assumes a neutral ligand; pass `-n <formal_charge>` for ions
   acpype -i ligand.mol -c bcc -n 0

OpenMM (via OpenFF)
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from openff.toolkit import Molecule
   from openff.toolkit.typing.engines.smirnoff import ForceField
   from Auto3D import generate_conformers

   res = generate_conformers("CC(=O)Oc1ccccc1C(=O)O", top_k=1)
   mol = res.lowest_energy()

   offmol = Molecule.from_rdkit(mol)
   ff = ForceField("openff-2.0.0.offxml")
   system = ff.create_openmm_system(offmol.to_topology())

AMBER (Antechamber)
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rdkit import Chem

   mol = next(Chem.SDMolSupplier("ligand_3d.sdf", removeHs=False))
   Chem.MolToPDBFile(mol, "ligand.pdb")

.. code-block:: console

   antechamber -i ligand.pdb -fi pdb -o ligand.mol2 -fo mol2 -c bcc -s 2
   parmchk2 -i ligand.mol2 -f mol2 -o ligand.frcmod

Quantum Chemistry Input Export
------------------------------

Export low-energy 3D conformers directly into ORCA, Gaussian, or Psi4 input
decks, propagating both formal charge and spin multiplicity:

ORCA
~~~~

.. code-block:: python

   from rdkit import Chem
   from Auto3D import PropertyKey

   mol = next(Chem.SDMolSupplier("conformers.sdf", removeHs=False))
   conf = mol.GetConformer()
   charge = Chem.GetFormalCharge(mol)
   mult = (
       int(mol.GetProp(PropertyKey.MULTIPLICITY))
       if mol.HasProp(PropertyKey.MULTIPLICITY)
       else sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) + 1
   )

   with open("molecule.inp", "w", encoding="utf-8") as fh:
       fh.write("! wB97X-D3 def2-TZVP Opt Freq\n\n")
       fh.write(f"* xyz {charge} {mult}\n")
       for atom in mol.GetAtoms():
           pos = conf.GetAtomPosition(atom.GetIdx())
           fh.write(f"{atom.GetSymbol():2s} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}\n")
       fh.write("*\n")

Gaussian
~~~~~~~~

.. code-block:: python

   from rdkit import Chem
   from Auto3D import PropertyKey

   mol = next(Chem.SDMolSupplier("conformers.sdf", removeHs=False))
   conf = mol.GetConformer()
   charge = Chem.GetFormalCharge(mol)
   mult = (
       int(mol.GetProp(PropertyKey.MULTIPLICITY))
       if mol.HasProp(PropertyKey.MULTIPLICITY)
       else sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) + 1
   )

   with open("molecule.gjf", "w", encoding="utf-8") as fh:
       fh.write("%nprocshared=8\n%mem=16GB\n")
       fh.write("#p wB97XD/def2TZVP Opt Freq\n\n")
       fh.write(f"{mol.GetProp('_Name')}\n\n{charge} {mult}\n")
       for atom in mol.GetAtoms():
           pos = conf.GetAtomPosition(atom.GetIdx())
           fh.write(f"{atom.GetSymbol():2s} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}\n")
       fh.write("\n")

Psi4
~~~~

.. code-block:: python

   import psi4
   from rdkit import Chem
   from Auto3D import PropertyKey

   mol = next(Chem.SDMolSupplier("conformers.sdf", removeHs=False))
   conf = mol.GetConformer()
   charge = Chem.GetFormalCharge(mol)
   mult = (
       int(mol.GetProp(PropertyKey.MULTIPLICITY))
       if mol.HasProp(PropertyKey.MULTIPLICITY)
       else sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()) + 1
   )

   lines = [f"{charge} {mult}"]
   for atom in mol.GetAtoms():
       pos = conf.GetAtomPosition(atom.GetIdx())
       lines.append(f"{atom.GetSymbol():2s} {pos.x:12.6f} {pos.y:12.6f} {pos.z:12.6f}")
   psi4_mol = psi4.geometry("\n".join(lines))
   energy = psi4.energy("wb97x-d/def2-tzvp", molecule=psi4_mol)

Optional ASE Interoperability (``Auto3D[ase]``)
-----------------------------------------------

Install ``pip install "Auto3D[ase]>=4.0"`` to wrap any Auto3D
:class:`~Auto3D.plugins.Potential` as an ASE ``Calculator`` for ASE molecular
dynamics, NEB, or custom workflows (or use :class:`~Auto3D.ase.ASEBFGSRelaxer`
from :mod:`Auto3D.ase` for ASE-backed BFGS stationary-point relaxation in
:func:`~Auto3D.compute_thermo`):

.. code-block:: python

   import numpy as np
   from Auto3D import generate_conformers, load_potential
   from Auto3D.ase import ASEBFGSRelaxer, Auto3DCalculator, mol_to_atoms

   mol = generate_conformers("CCO", top_k=1, device="cpu").lowest_energy()
   atoms = mol_to_atoms(mol)
   potential = load_potential("aimnet2", device="cpu")
   atoms.calc = Auto3DCalculator(potential, charge=0, multiplicity=1)

   print("Energy (eV):", atoms.get_potential_energy())
   print("Max force (eV/A):", np.linalg.norm(atoms.get_forces(), axis=1).max())

Machine Learning Datasets and 3D Descriptors
--------------------------------------------

Read canonical :class:`~Auto3D.PropertyKey` tags directly from result objects
or SDF files:

.. code-block:: python

   import json
   import numpy as np
   from rdkit import Chem
   from rdkit.Chem import Descriptors3D
   from Auto3D import PropertyKey

   dataset = []
   for mol in Chem.SDMolSupplier("conformers.sdf", removeHs=False):
       if mol is None:
           continue
       conf = mol.GetConformer()
       coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
       dataset.append(
           {
               "name": mol.GetProp("_Name"),
               "id": mol.GetProp(PropertyKey.ID),
               "atomic_numbers": [a.GetAtomicNum() for a in mol.GetAtoms()],
               "coordinates": coords.tolist(),
               "e_hartree": float(mol.GetProp(PropertyKey.E_HARTREE)),
               "rgyr": float(Descriptors3D.RadiusOfGyration(mol)),
           }
       )

   with open("conformer_dataset.json", "w", encoding="utf-8") as fh:
       json.dump(dataset, fh, indent=2)

Zero-Boilerplate Exports, Notebooks, and Rich Rendering
-------------------------------------------------------

For tabular ML/BI pipelines and interactive exploration, Auto3D provides
built-in exports and display hooks without custom SDF parsing:

- **CLI export**: ``auto3d inspect out.sdf --export data.csv`` (also supports
  ``.tsv``, ``.sdf``, and ``.json``) writes canonical :class:`~Auto3D.PropertyKey`
  columns directly from any Auto3D SDF.
- **Python result exports**: every workflow result exposes
  ``result.to_records()`` (flat JSON-safe dicts ready for ``pandas.DataFrame``),
  ``result.to_json()`` (structured metadata JSON), and ``result.to_sdf(...)``
  (atomic SDF writer).
- **Jupyter and Rich terminals**: result objects implement ``_repr_html_()``
  for rich HTML summary tables in Jupyter notebooks and ``__rich__()`` for
  formatted console tables with ``rich.print(result)``.

Unix Pipelines, Snakemake, and Nextflow
---------------------------------------

Core structure-producing Auto3D CLI commands support standard-stream piping
(``-`` for stdin and ``-o -`` for stdout SDF, while
``auto3d tautomers enumerate -o -`` streams SMILES rather than SDF; read-only
commands ``auto3d inspect`` and ``auto3d validate`` accept ``-`` on stdin
without ``-o -``), as well as strict RFC-8259 ``--json`` envelopes (with
third-party stdout chatter quarantined to stderr):

**Unix pipes**

.. code-block:: console

   # Stream SMILES -> 3D conformers -> single-point re-scoring -> Boltzmann inspection
   printf "CCO ethanol\nCCCO propanol\n" \
       | auto3d run - -k 3 -o - \
       | auto3d energy - -p aimnet2-2025 -o - \
       | auto3d inspect - --json

**Snakemake**

.. code-block:: python

   rule generate_conformers:
       input:
           "{batch}.smi"
       output:
           sdf="{batch}_3d.sdf",
           meta="{batch}_run.json",
       shell:
           """
           auto3d validate {input} -p aimnet2
           auto3d run {input} -k 5 -p aimnet2 -o {output.sdf} --json > {output.meta}
           """

**Nextflow**

.. code-block:: groovy

   process GENERATE_CONFORMERS {
       input:
       path smiles_file

       output:
       path "${smiles_file.baseName}_3d.sdf", emit: sdf
       path "${smiles_file.baseName}_meta.json", emit: meta

       script:
       """
       auto3d validate ${smiles_file} -p aimnet2
       auto3d run ${smiles_file} -k 5 -p aimnet2 \
           -o ${smiles_file.baseName}_3d.sdf \
           --json > ${smiles_file.baseName}_meta.json
       """
   }
