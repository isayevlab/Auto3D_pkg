Chemistry Workflows
===================

This guide covers Auto3D's stereochemistry preservation, tautomer ensembles,
open-shell radicals and triplets, palladium organometallic catalysis, and
drug-discovery screening pipelines.

Stereochemistry Preservation and Enumeration
--------------------------------------------

**Unspecified stereocenters and double bonds**

By default (``IsomerConfig(enumerate_stereo=True)``), Auto3D enumerates
unspecified tetrahedral stereocenters (R/S) and unspecified double-bond
geometries (E/Z) while preserving all explicitly assigned stereocenters.
Mirror-image enantiomers are deduplicated before 3D optimization, whereas
diastereomers and E/Z geometric isomers are retained as distinct species.

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from Auto3D import Auto3DConfig, IsomerConfig, generate_conformers

         # Enumerate unspecified stereocenters (default)
         res_enum = generate_conformers("CC(O)C(=O)O", top_k=3)

         # Keep input stereochemistry strictly as drawn
         cfg_no_enum = Auto3DConfig(isomers=IsomerConfig(enumerate_stereo=False))
         res_fixed = generate_conformers("C[C@H](O)C(=O)O", config=cfg_no_enum, top_k=3)

   .. tab-item:: CLI

      .. code-block:: console

         auto3d run input.smi --enumerate-stereo -k 3
         auto3d run input.smi --no-enumerate-stereo -k 3

**Pyramidal trivalent P(III) and As(III) centers**

Because RDKit's ``AssignStereochemistryFrom3D`` clears chiral tags on
three-coordinate phosphorus and arsenic, Auto3D perceives and tracks pyramidal
trivalent P(III) and As(III) centers with three distinct neighbors from 3D
signed tetrahedral volumes. Both stereochemistry validation and RMSD
deduplication preserve distinct pyramidal P(III)/As(III) invertomers.

**Post-optimization chirality and connectivity gating**

After neural-network geometry optimization (and after stationary-point
relaxation in thermochemistry), Auto3D runs two independent geometric checks:
it compares final 3D stereochemical descriptors against the pre-optimization
geometry, and it validates final 3D interatomic distances against UFF
covalent-radius bounds for the molecule's bond graph (elements absent from
``UFF_BOND_RADII``, such as ``Pd``, have their pairs skipped with a warning):

- Conformers whose tetrahedral (including P(III)/As(III)) or double-bond
  stereochemistry inverted are stamped with ``stereo_changed=True`` (parsed
  case-insensitively on read; serialized as JSON ``true`` in ``--json`` and
  ``.json`` exports) and dropped automatically during conformer ranking.
- Conformers with broken or newly formed covalent bonds are likewise excluded
  from ranked ensembles.
- Because ``auto3d run`` already drops flagged structures from its ranked
  output SDF, ``auto3d inspect <file.sdf> --failed-only`` and
  ``--exclude-stereo-changed`` apply to unranked outputs such as
  ``auto3d optimize``, ``auto3d thermo``, or ``optimized.sdf`` archived inside
  ``intermediates.tar.gz`` when running with ``--keep-intermediates``.

Tautomer Workflows
------------------

Auto3D provides three complementary tautomer operations across Python and the
CLI:

1. **2D tautomer enumeration (zero PyTorch)**:
   :func:`~Auto3D.enumerate_tautomers` / ``auto3d tautomers enumerate``
   enumerates tautomers without 3D embedding or loading PyTorch, returning
   ``@tautN``-named records.
2. **End-to-end 3D tautomer generation & ranking**:
   :func:`~Auto3D.generate_tautomers` / ``auto3d tautomers generate``
   enumerates tautomers, generates and optimizes 3D conformers for each
   tautomer, and selects the lowest-energy distinct tautomers per input
   molecule.
3. **Post-hoc tautomer selection (electronic or Gibbs)**:
   :func:`~Auto3D.select_tautomers` / ``auto3d tautomers select`` collapses
   conformers of each distinct tautomer to its lowest-energy representative
   under ``basis="electronic"`` (``e_hartree``) or ``basis="gibbs"``
   (``g_hartree``), slicing by ``top_k`` or ``window_kcal_mol`` and stamping
   ``tautomer_rel_kcal_mol``.

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from Auto3D import (
             Auto3DConfig,
             EnergyBasis,
             SelectionConfig,
             TautomerConfig,
             compute_thermo,
             enumerate_tautomers,
             generate_conformers,
             generate_tautomers,
             select_tautomers,
         )

         # 1. Fast 2D tautomer enumeration (no PyTorch)
         taut_records = enumerate_tautomers({"pyridone": "Oc1ccccn1"})
         print(f"Enumerated {len(taut_records)} tautomers")

         # 2. End-to-end 3D tautomer ranking on electronic energy
         taut_res = generate_tautomers(
             {"pyridone": "Oc1ccccn1"},
             top_k=3,
             potential="aimnet2",
         )
         for mol in taut_res:
             print(mol.GetProp("id"), mol.GetProp("tautomer_rel_kcal_mol"), "kcal/mol")

         # 3. Gibbs free-energy tautomer ranking
         cfg = Auto3DConfig(
             tautomers=TautomerConfig(enabled=True),
             selection=SelectionConfig(top_k=3),
         )
         confs = generate_conformers({"pyridone": "Oc1ccccn1"}, config=cfg)
         thermo = compute_thermo(confs.to_mols(), potential="aimnet2")
         gibbs_tauts = select_tautomers(
             thermo,
             window_kcal_mol=3.0,
             basis=EnergyBasis.GIBBS,
         )

   .. tab-item:: CLI

      .. code-block:: console

         # 2D enumeration only
         auto3d tautomers enumerate -s "Oc1ccccn1"

         # Full 3D tautomer generation & electronic selection
         auto3d tautomers generate candidates.smi -k 3 -p aimnet2 -o top_tauts.sdf

         # Select tautomers from a thermochemistry SDF using Gibbs free energy
         auto3d tautomers select conformers_G.sdf --basis gibbs -w 3.0 -o gibbs_tauts.sdf

**Tautomer stereochemistry policy and backends**

The default ``rdkit`` tautomer backend applies Auto3D's transition-graph
stereochemistry policy, retaining stereocenters not touched by proton transfer
while properly handling centers whose hybridization changes during
tautomerization. If commercial OpenEye Toolkits (and a valid ``OE_LICENSE``)
are available, you can select ``backend="oechem"``. By default, ``oechem``
enables pH ~7.4 pKa normalization (pass ``TautomerConfig(backend="oechem",
options={"pka_norm": False})`` to disable it) and does not apply Auto3D's
transition-graph stereochemistry preservation policy.

Open-Shell Radicals, Diradicals, and Triplets
---------------------------------------------

Use the spin-aware ``aimnet2-nse`` potential (``capabilities.supports_spin=True``)
for organic radicals, radical ions, carbenes, and triplet states across
conformer generation, single-point energies, geometry optimization, and
thermochemistry.

Auto3D resolves spin multiplicity (:math:`2S + 1`) per molecule in two ways:

1. **Automatic radical perception**: from RDKit unpaired radical electrons
   (``sum(atom.GetNumRadicalElectrons()) + 1``, assuming high-spin coupling).
2. **Explicit override**: via the canonical SDF property ``multiplicity``
   (:attr:`~Auto3D.PropertyKey.MULTIPLICITY`) in Python or ``--multiplicity`` on
   the CLI. Explicit values are checked for bounds
   (:math:`1 \le m \le N_e + 1`) and electron-count parity
   (:math:`m \bmod 2 \ne N_e \bmod 2`).

.. important::

   Always set ``multiplicity`` explicitly for open-shell species drawn in
   closed-shell valence form (such as triplet dioxygen ``O=O`` or triplet
   carbenes) and for open-shell singlet diradicals. Auto3D logs an advisory when
   it encounters closed-shell-drawn triplet diatomics (``O=O``, ``S=S``,
   ``O=S``). Open-shell handling on non-spin potentials depends on the backend:
   ``ani2x`` and ``ani2xt`` reject open-shell molecules with
   :class:`~Auto3D.ConfigurationError`, whereas single-channel AIMNet2
   potentials (``aimnet2``, ``aimnet2-2025``, ``aimnet2-pd``) log a warning and
   evaluate them as closed-shell singlets.

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from rdkit import Chem
         from Auto3D import PropertyKey, compute_thermo, generate_conformers

         # Doublet radical perceived automatically from SMILES
         tempo = generate_conformers(
             {"tempo": "CC1(C)CCCC(C)(C)N1[O]"},
             potential="aimnet2-nse",
             top_k=3,
         )

         # Explicit triplet state on closed-shell-drawn O2
         o2 = Chem.MolFromSmiles("O=O")
         o2.SetProp("_Name", "triplet_O2")
         o2.SetProp(PropertyKey.MULTIPLICITY, "3")
         o2_conf = generate_conformers(o2, potential="aimnet2-nse", top_k=1)
         o2_thermo = compute_thermo(o2_conf.to_mols(), potential="aimnet2-nse")

   .. tab-item:: CLI

      .. code-block:: console

         auto3d run -s "CC1(C)CCCC(C)(C)N1[O]" -p aimnet2-nse -k 3 -o tempo.sdf
         auto3d run -s "O=O" -p aimnet2-nse --multiplicity 3 -k 1 -o o2_triplet.sdf

Palladium Organometallic Complexes
----------------------------------

Use ``aimnet2-pd`` for palladium-catalyzed cross-coupling intermediates,
phosphino-Pd complexes, and catalytic cycles. ``aimnet2-pd`` covers 14 elements
(``H, B, C, N, O, F, Si, P, S, Cl, Se, Br, Pd, I``—replacing ``As`` with ``Pd``
relative to standard ``aimnet2``), supports net-charged complexes, and provides
analytic Hessians for thermochemistry:

.. code-block:: console

   auto3d potentials info aimnet2-pd --periodic-table
   auto3d validate pd_complexes.sdf -p aimnet2-pd --require-3d
   auto3d optimize pd_complexes.sdf -p aimnet2-pd --force-tol 0.005 -o pd_opt.sdf
   auto3d thermo pd_opt.sdf -p aimnet2-pd --model grimme -o pd_thermo.sdf

.. note::

   For transition-metal coordination complexes where RDKit's 2D-to-3D ETKDG
   embedding may not reflect the desired coordination geometry (e.g., square
   planar Pd(II)), supply initial 3D coordinates in an ``.sdf`` file with
   explicit hydrogens and optimize directly with :func:`~Auto3D.optimize_geometry`
   / ``auto3d optimize`` or evaluate thermochemistry with
   :func:`~Auto3D.compute_thermo` / ``auto3d thermo``. Note that post-optimization
   connectivity validation (``check_connectivity``) skips ``Pd``-containing
   atom pairs with a warning because ``Pd`` is not tabulated in
   ``UFF_BOND_RADII``.

Drug Discovery and Virtual Screening Pipelines
----------------------------------------------

A typical multi-stage medicinal chemistry workflow balances throughput at early
filtering stages with accuracy during hit expansion and lead optimization:

1. **Library preflight**: catch malformed SMILES, duplicate IDs, and unsupported
   elements before allocating GPU nodes:

   .. code-block:: console

      auto3d validate screening_library.smi -p aimnet2

2. **High-throughput virtual screening** (single low-energy conformer per
   compound; use ``aimnet2`` for broad organic/charged coverage or optional
   ``ani2xt`` for neutral ``H, C, N, O, F, S, Cl`` libraries):

   .. code-block:: console

      auto3d run screening_library.smi --preset quick -p aimnet2 \
          --device cuda:0,cuda:1,cuda:2,cuda:3 -o library_3d.sdf

3. **Hit expansion** (diverse conformer ensemble per hit):

   .. code-block:: console

      auto3d run hits.smi -k 10 --rmsd-tol 0.5 -p aimnet2-2025 -o hits_3d.sdf

4. **Lead optimization with tautomers and Boltzmann QC**:

   .. code-block:: console

      auto3d tautomers generate leads.smi -w 3.0 -p aimnet2 -o leads_tauts.sdf
      auto3d inspect leads_tauts.sdf --boltzmann-cutoff 0.95 --export leads_qc.csv
