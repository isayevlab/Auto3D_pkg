Thermochemistry (RRHO & qRRHO)
==============================

Auto3D 4.0 includes a native, ASE-free statistical-mechanics engine built on
exact CODATA 2018 / 2019 SI physical constants. It relaxes each 3D structure to
a stationary point, checks post-relaxation stereochemistry and connectivity,
computes the Cartesian Hessian, projects external translations and rotations
using Eckart/Sayvetz conditions, classifies imaginary modes, and evaluates
zero-point vibrational energy (ZPE), enthalpy (:math:`H`), entropy (:math:`S`),
and Gibbs free energy (:math:`G`).

Quick Example
-------------

.. tab-set::

   .. tab-item:: Python

      .. code-block:: python

         from pathlib import Path
         from Auto3D import compute_thermo

         result = compute_thermo(
             Path("conformers.sdf"),
             potential="aimnet2",
             model="truhlar",
             temperature_k=298.15,
             pressure_pa=101325.0,
             low_freq_cutoff_cm=100.0,
             relative_gibbs=True,
             output=Path("conformers_G.sdf"),
             overwrite=True,
         )

         print(result.summary())
         for rec in result.records:
             if rec.terms is not None:
                 print(
                     rec.mol.GetProp("_Name"),
                     f"G={rec.terms.gibbs_hartree:.6f} Ha",
                     f"ZPE={rec.terms.zpe_hartree:.6f} Ha",
                     f"imag={rec.spectrum.n_imaginary}",
                 )

   .. tab-item:: CLI

      .. code-block:: console

         auto3d thermo conformers.sdf \
             -p aimnet2 \
             --model truhlar \
             -T 298.15 \
             -P 101325 \
             --low-freq-cutoff-cm 100 \
             --relative-gibbs \
             -o conformers_G.sdf

Statistical-Mechanics Models
----------------------------

All three built-in models compute **unfloored** harmonic zero-point vibrational
energies and thermal vibrational enthalpies (:math:`\text{ZPE}` and
:math:`\Delta H_{\text{vib}}`), ideal-gas translational enthalpy/entropy
(including :math:`PV = k_B T`), rigid-rotor rotational enthalpy/entropy
(monatomic, linear, or nonlinear), and electronic spin degeneracy
:math:`S_{\text{elec}} = k_B \ln(2S + 1)`. They differ only in how low-frequency
vibrational entropy is treated:

.. list-table::
   :header-rows: 1
   :widths: 16 26 58

   * - Model name
     - Class
     - Vibrational entropy formulation
   * - ``truhlar`` (default)
     - :class:`~Auto3D.plugins.TruhlarQRRHOModel`
     - Truhlar (2011) entropy-only qRRHO: raises any real mode below
       ``low_freq_cutoff_cm`` (default ``100.0`` :math:`\text{cm}^{-1}`) to
       ``cutoff_cm`` when computing :math:`S_{\text{vib}}`, recording the count
       in ``n_raised_modes``. Setting ``low_freq_cutoff_cm=0`` reduces smoothly
       to plain RRHO.
   * - ``grimme``
     - :class:`~Auto3D.plugins.GrimmeQRRHOModel`
     - Grimme (2012) damped free-rotor qRRHO: smoothly interpolates each mode
       between the harmonic oscillator entropy :math:`S_V(\nu)` and a damped
       free-rotor entropy :math:`S_R(\nu)` using Chai–Head-Gordon weighting
       :math:`w(\nu) = [1 + (\nu_0 / \nu)^\alpha]^{-1}` and effective moment of
       inertia :math:`\mu' = \mu B_{\text{av}} / (\mu + B_{\text{av}})`.
       Accepts ``model_options={"alpha": 4.0, "b_av_kg_m2": 1e-44}``.
   * - ``rrho``
     - :class:`~Auto3D.plugins.RRHOModel`
     - Unfloored harmonic rigid-rotor ideal-gas RRHO.

Using Grimme (2012) qRRHO with custom damping parameters:

.. code-block:: python

   from Auto3D import ThermoConfig, compute_thermo

   cfg = ThermoConfig(
       model="grimme",
       low_freq_cutoff_cm=100.0,
       model_options={"alpha": 4.0, "b_av_kg_m2": 1e-44},
       temperature_k=310.15,
       relative_gibbs=True,
   )
   result = compute_thermo(mols, potential="aimnet2", config=cfg)

Stationary-Point Relaxation
---------------------------

Harmonic frequency analysis is only physically valid at a stationary point, so
Auto3D tightens input geometries to ``force_tol=2e-4`` eV/Å before evaluating
the Hessian.

- **``NativeBFGSRelaxer`` (default)**: Pure NumPy/PyTorch BFGS relaxer with
  initial Hessian :math:`H_0 = \alpha I` (``alpha=70.0`` eV/Å\ :sup:`2`),
  per-atom displacement cap ``maxstep=0.2`` Å, curvature-guarded rank-2 secant
  updates, and automatic reset on non-positive-definite spectra. Requires no
  ASE.
- **``NoOpRelaxer`` (``--no-relax`` / ``max_steps=0``)**: Evaluates single-point
  energy and forces at the input coordinates without moving atoms. Useful when
  structures were already tightly converged with the same potential, or when
  diagnosing an existing stationary point or transition state.
- **Custom relaxers**: Pass any object implementing
  :class:`~Auto3D.plugins.SingleMolRelaxer` to ``compute_thermo(..., relaxer=...)``
  (including :class:`~Auto3D.ase.ASEBFGSRelaxer` when ``Auto3D[ase]`` is
  installed).

If relaxation fails to reach ``force_tol`` within ``max_steps``, or if
post-relaxation stereochemistry or bond connectivity changes, the molecule's
original coordinates are preserved, stale thermo properties are cleared, and
``thermo_failed`` is stamped with ``"not_converged"``, ``"stereo_changed"``, or
``"connectivity"``. More generally, ``thermo_failed`` is ``""`` on clean
minima, ``"transition_state"`` on saddle points, or a skip reason / exception
class name (for example ``"NumericalError"``) when evaluation fails.

Analytic vs. Autograd Hessians
------------------------------

Auto3D selects the Hessian strategy automatically from the potential's
:class:`~Auto3D.plugins.Capabilities`:

- **Analytic Hessian (``has_analytic_hessian=True``)**: Used by the AIMNet2
  family (``aimnet2``, ``aimnet2-2025``, ``aimnet2-nse``, ``aimnet2-pd``). Calls
  ``potential.analytic_hessian(batch)`` in float32, including external D3
  dispersion and Coulomb contributions.
- **Autograd Hessian (``has_analytic_hessian=False``)**: Used by ANI potentials
  and custom PyTorch potentials. When ``supports_fp64=True``, Auto3D promotes
  model weights to float64 and evaluates exact second derivatives via
  ``torch.autograd.functional.hessian``.

.. tip::

   Automatic float64 promotion applies when passing a potential name string
   (e.g. ``potential="ani2xt"``). If you pass a pre-loaded autograd
   :class:`~Auto3D.plugins.Potential` instance to :func:`~Auto3D.compute_thermo`,
   load it in double precision explicitly via
   ``load_potential(..., dtype="float64")``.

Eckart/Sayvetz Projection and Linearity Handling
------------------------------------------------

The Cartesian Hessian :math:`H` is symmetrized, mass-weighted
(:math:`M^{-1/2} H M^{-1/2}`), and projected onto the internal vibrational
subspace :math:`P = I - V V^\top` via SVD of the mass-weighted translation and
infinitesimal-rotation vectors:

- Monatomic systems: 3 external modes, 0 vibrational modes.
- Linear molecules: 5 external modes, :math:`3N - 5` vibrational modes.
- Nonlinear molecules: 6 external modes, :math:`3N - 6` vibrational modes.

For near-linear polyatomics inside the geometric linearity window, Auto3D checks
curvature along the near-axis rotation vector and compares the smallest moment
of inertia :math:`I_{\min}` against the temperature-dependent classical-rotor
crossover :math:`h^2 / (8\pi^3 k_B T)`:

- If the molecule is genuinely bent and above the classical floor, it is
  reclassified to :math:`3N - 6` modes and a nonlinear rotor
  (``thermo_linearity="bent_reclassified_nonlinear"``).
- If it is quasilinear below the classical crossover, the phantom mode is
  dropped (:math:`3N - 6`) while retaining the linear rotor so :math:`G(T)` stays
  continuous (``thermo_linearity="bent_quasilinear_linear_rotor"``).
- If external and internal eigenvalues are not cleanly separated,
  ``projection.projection_warning`` is set to ``True`` and a warning is logged.

Imaginary Modes and Transition-State Classification
---------------------------------------------------

Projected modes are analyzed against ``imag_cutoff_cm`` (default ``50.0``
:math:`\text{cm}^{-1}`):

1. Diagnostics ``n_imaginary_modes`` and ``max_imaginary_cm`` are computed on
   the **untouched** projected spectrum first.
2. Small numerical imaginary modes with
   :math:`0 < |\nu| < \text{imag\_cutoff\_cm}` are inverted to :math:`|\nu|`
   (counted in ``n_inverted_imaginary_modes``) so the full :math:`3N - 6` or
   :math:`3N - 5` vibrational mode count is preserved.
3. Modes with :math:`|\nu| \ge \text{imag\_cutoff\_cm}` are removed as reaction
   coordinates (``n_removed``). Any structure with ``n_removed >= 1`` is flagged
   as a saddle point:

   - ``spectrum.is_transition_state = True`` (and ``is_higher_order_saddle = True``
     if ``n_removed >= 2``)
   - SDF properties ``is_transition_state=True`` (serialized as JSON ``true``
     in ``--json`` and ``.json`` exports) and ``thermo_failed=transition_state``
   - Thermodynamic terms are still reported on the remaining real modes for
     transition-state barrier analysis, while conformer ranking automatically
     excludes ``thermo_failed`` records from minimum ensembles.

Rotational Symmetry Number and Isotope Masses
---------------------------------------------

**Rotational symmetry number (:math:`\sigma`)**

Auto3D reads the integer ``symmetry_number`` SDF property (valid range ``1..60``)
when present. If absent, it uses :math:`\sigma = 1` and logs a once-per-run
reminder because omitting :math:`\sigma` shifts :math:`G` low by
:math:`R T \ln(\sigma)` when comparing species with different point-group
symmetries (e.g., :math:`\sigma = 12` for methane or benzene vs. :math:`\sigma = 1`
for an asymmetric conformer):

.. code-block:: python

   from Auto3D import PropertyKey

   benzene.SetProp(PropertyKey.SYMMETRY_NUMBER, "12")

**Atomic mass convention**

Unlabeled atoms use RDKit's most-abundant isotope masses (matching Gaussian and
ORCA ``!Mass2016``), while atoms with explicit RDKit isotope labels
(``atom.SetIsotope(2)`` for deuterium, ``atom.SetIsotope(13)`` for
:sup:`13`\ C, etc.) use their exact isotope mass, enabling direct kinetic
isotope effect (KIE) calculations. ``thermo_convention`` records this as part
of a composite semicolon-delimited string—for example
``"qRRHO-Truhlar(100cm-1); 1 atm; most-abundant-isotope masses"`` versus
``"qRRHO-Truhlar(100cm-1); 1 atm; isotope-labeled masses"``.

Per-Molecule Temperatures
-------------------------

Pass a callable ``temperature_k=lambda mol: ...`` to evaluate different
molecules at distinct temperatures in a single pass:

.. code-block:: python

   from Auto3D import compute_thermo

   temps = {"reactant": 298.15, "product": 373.15}
   result = compute_thermo(
       mols,
       potential="aimnet2",
       temperature_k=lambda mol: temps.get(mol.GetProp("_Name"), 298.15),
   )

Inspecting ``ThermoResult`` and Re-Ranking by Gibbs Free Energy
---------------------------------------------------------------

:class:`~Auto3D.ThermoResult` exposes both vectorized series properties and full
per-molecule :class:`~Auto3D.MolThermoResult` diagnostic records:

.. code-block:: python

   from pathlib import Path
   from Auto3D import EnergyBasis, compute_thermo, rank_conformers

   thermo = compute_thermo(Path("conformers.sdf"), potential="aimnet2", relative_gibbs=True)

   # Vectorized accessors across all records
   print("G (Ha):", thermo.gibbs_hartree)
   print("H (Ha):", thermo.enthalpies_hartree)
   print("S (Ha/K):", thermo.entropies_hartree_per_k)
   print("ZPE (Ha):", thermo.zpes_hartree)
   print("Frequencies (cm^-1):", thermo.frequencies_cm)
   print("Transition states:", len(thermo.transition_states))

   # Detailed per-molecule inspection
   for rec in thermo.succeeded:
       terms = rec.terms          # ThermoTerms
       spec = rec.spectrum        # VibrationSpectrum
       proj = rec.projection      # Projection
       print(
           rec.mol.GetProp("_Name"),
           f"G={terms.gibbs_hartree:.6f} Ha",
           f"linearity={proj.linearity_verdict}",
           f"n_modes={len(spec.real_wavenumbers_cm)}",
       )

   # Re-rank conformers on Gibbs free energy
   ranked = rank_conformers(thermo, top_k=5, basis=EnergyBasis.GIBBS)
   # boltzmann_weights defaults to temperature_k=298.15 (does not read SDF temperature_k);
   # pass temperature_k=... explicitly for non-standard temperatures.
   gibbs_weights = ranked.boltzmann_weights(basis=EnergyBasis.GIBBS, temperature_k=298.15)

Optional ASE Interoperability (``Auto3D[ase]``)
-----------------------------------------------

Native thermochemistry does **not** require ASE. If you install
``pip install "Auto3D[ase]>=4.0"``, :mod:`Auto3D.ase` exposes three optional
helpers:

- :class:`~Auto3D.ase.Auto3DCalculator`: ASE ``Calculator`` wrapping any Auto3D
  :class:`~Auto3D.plugins.Potential` with automatic cache invalidation when
  ``charge`` or ``multiplicity`` changes.
- :class:`~Auto3D.ase.ASEBFGSRelaxer`: :class:`~Auto3D.plugins.SingleMolRelaxer`
  backed by ``ase.optimize.BFGS`` (also selectable on the CLI with
  ``auto3d thermo --relaxer ase``).
- :func:`~Auto3D.ase.mol_to_atoms`: converts an RDKit ``Mol`` to ``ase.Atoms``
  carrying Auto3D's exact isotope mass convention.

.. code-block:: python

   import numpy as np
   from Auto3D import load_potential
   from Auto3D.ase import ASEBFGSRelaxer, Auto3DCalculator, mol_to_atoms

   pot = load_potential("aimnet2", device="cpu")
   atoms = mol_to_atoms(mol)
   atoms.calc = Auto3DCalculator(pot, charge=0, multiplicity=1)
   print("E (eV):", atoms.get_potential_energy())
   print("Max force (eV/A):", np.linalg.norm(atoms.get_forces(), axis=1).max())

   # Or inject ASEBFGSRelaxer into compute_thermo:
   # thermo = compute_thermo(mol, potential=pot, relaxer=ASEBFGSRelaxer())
