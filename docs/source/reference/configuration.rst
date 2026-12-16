Configuration and SDF Property Reference
========================================

.. py:module:: Auto3D.foundation.config

All Auto3D 4.0 configuration classes are frozen, extra-forbidding Pydantic v2
models in :mod:`Auto3D.foundation.config` (re-exported directly from
:mod:`Auto3D`). Unknown keys, wrong types, booleans passed where numbers are
expected, or non-finite floats immediately raise
:class:`~Auto3D.ConfigurationError`.

Configuration Classes
---------------------

``Auto3DConfig``
~~~~~~~~~~~~~~~~

Top-level configuration object passed to :func:`~Auto3D.generate_conformers`
and :func:`~Auto3D.generate_tautomers`.

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``potential``
     - ``str``
     - ``"aimnet2"``
     - Registered potential name, AIMNet2 registry key, or local PyTorch model
       file path.
   * - ``selection``
     - :class:`~Auto3D.SelectionConfig`
     - ``SelectionConfig()``
     - Conformer selection rule (``top_k`` or ``window_kcal_mol``) and RMSD
       deduplication tolerance.
   * - ``isomers``
     - :class:`~Auto3D.IsomerConfig`
     - ``IsomerConfig()``
     - Stereoisomer enumeration and 3D conformer embedding settings.
   * - ``tautomers``
     - :class:`~Auto3D.TautomerConfig`
     - ``TautomerConfig()``
     - Tautomer enumeration toggle, backend, and backend options.
   * - ``optimization``
     - :class:`~Auto3D.OptimizationConfig`
     - ``OptimizationConfig()``
     - Geometry optimizer, convergence threshold, max steps, patience, and
       batching.
   * - ``thermo``
     - :class:`~Auto3D.ThermoConfig`
     - ``ThermoConfig()``
     - Ideal-gas RRHO/qRRHO thermochemistry parameters.
   * - ``compute``
     - :class:`~Auto3D.ComputeConfig`
     - ``ComputeConfig()``
     - Hardware devices, memory budget, execution mode, TF32, compile,
       determinism, and offline mode.
   * - ``job_name``
     - ``str | None``
     - ``None``
     - Custom job-directory suffix (must not be empty/whitespace-only, bare
       ``"."``, or contain path separators, ``".."``, or control characters;
       defaults to microsecond timestamp).
   * - ``keep_intermediates``
     - ``bool``
     - ``False``
     - Archive intermediate chunk artifacts into ``intermediates.tar.gz`` and
       log at ``DEBUG`` level.

``SelectionConfig``
~~~~~~~~~~~~~~~~~~~

Mutually exclusive conformer selection strategy. Setting ``window_kcal_mol``
automatically clears ``top_k`` (both at construction and via
``with_overrides``), and setting ``top_k`` via ``with_overrides`` automatically
clears ``window_kcal_mol``; specifying both or neither raises
:class:`~Auto3D.ConfigurationError`.

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``top_k``
     - ``int | None`` (≥ 1)
     - ``1``
     - Keep the *k* lowest-energy unique conformers per molecule.
   * - ``window_kcal_mol``
     - ``float | None`` (≥ 0)
     - ``None``
     - Keep all unique conformers within this energy window (kcal/mol) of the
       per-molecule minimum.
   * - ``rmsd_tol``
     - ``float`` (> 0)
     - ``0.3``
     - Heavy-atom symmetry-aware RMSD deduplication threshold in Ångström.

``IsomerConfig``
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``backend``
     - ``str``
     - ``"rdkit"``
     - Registered isomer backend (``"rdkit"``, ``"omega"``, or plugin).
   * - ``enumerate_stereo``
     - ``bool``
     - ``True``
     - Enumerate unspecified R/S stereocenters and E/Z double bonds.
   * - ``max_conformers``
     - ``int | None`` (≥ 1)
     - ``None``
     - Maximum initial 3D conformers generated per stereoisomer (auto-scaled
       by rotatable bonds when ``None``).
   * - ``threads``
     - ``int`` (≥ 1)
     - ``4``
     - CPU threads per embedding worker.
   * - ``parallel``
     - ``bool | Literal["auto"]``
     - ``"auto"``
     - Parallelize embedding across molecules (``"auto"`` enables when safe for
       ``spawn`` and beneficial).
   * - ``parallel_workers``
     - ``int | None`` (≥ 1)
     - ``None``
     - Explicit parallel worker count when parallel embedding is active.
   * - ``parallel_threshold``
     - ``int`` (≥ 1)
     - ``10``
     - Minimum molecule count to trigger parallel embedding.
   * - ``random_seed``
     - ``int``
     - ``42``
     - RNG seed for RDKit ETKDGv3 conformer embedding.
   * - ``embed_timeout_s``
     - ``int`` (≥ 1)
     - ``60``
     - Per-molecule embedding timeout in seconds.
   * - ``options``
     - ``dict[str, Any]``
     - ``{}``
     - Backend-specific options (e.g. ``{"omega_mode": "classic"|"dense"|
       "pose"|"rocs"|"fast_rocs"|"macrocycle"}`` for ``omega``).

``TautomerConfig``
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``enabled``
     - ``bool``
     - ``False``
     - Enable tautomer enumeration prior to isomer/conformer generation.
   * - ``backend``
     - ``str``
     - ``"rdkit"``
     - Registered tautomer backend (``"rdkit"``, ``"oechem"``, or plugin).
   * - ``options``
     - ``dict[str, Any]``
     - ``{}``
     - Backend-specific options (e.g. ``{"pka_norm": True}`` for ``oechem``).

``OptimizationConfig``
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``optimizer``
     - ``str``
     - ``"fire"``
     - Registered step optimizer name (``"fire"`` or plugin).
   * - ``options``
     - ``dict[str, Any]``
     - ``{}``
     - Optimizer options (for FIRE: ``preset`` in ``"auto3d"``/``"bitzek2006"``,
       or :class:`~Auto3D.plugins.FireParams` fields ``dt_max``, ``dt_init``,
       ``maxstep``, ``finc``, ``fdec``, ``astart``, ``fa``, ``n_min``,
       ``skip_first_progress_test``).
   * - ``max_steps``
     - ``int`` (≥ 1)
     - ``2000``
     - Maximum optimization steps per conformer.
   * - ``force_tol``
     - ``float`` (> 0)
     - ``0.01``
     - Convergence threshold on maximum atomic force norm (eV/Å).
   * - ``patience``
     - ``int | None`` (≥ 1)
     - ``250``
     - Drop oscillating conformers after this many non-improving steps
       (``None`` disables oscillation dropping).
   * - ``batch_atoms``
     - ``int | None`` (≥ 1)
     - ``None``
     - Explicit absolute atom batch size (overrides ``compute.batch_atoms_per_gb``
       scaling when set).

``ThermoConfig``
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``model``
     - ``str``
     - ``"truhlar"``
     - Registered statistical-mechanics model (``"truhlar"``, ``"grimme"``,
       ``"rrho"``, or plugin).
   * - ``model_options``
     - ``dict[str, Any]``
     - ``{}``
     - Model-specific options (for ``"grimme"``: ``{"alpha": 4.0,
       "b_av_kg_m2": 1e-44}``). Specify ``low_freq_cutoff_cm`` on
       ``ThermoConfig`` directly.
   * - ``temperature_k``
     - ``float`` (> 0)
     - ``298.15``
     - Temperature in Kelvin.
   * - ``pressure_pa``
     - ``float`` (> 0)
     - ``101325.0``
     - Standard-state pressure in Pascal (101325 Pa = 1 atm).
   * - ``low_freq_cutoff_cm``
     - ``float`` (≥ 0)
     - ``100.0``
     - qRRHO low-frequency cutoff in :math:`\text{cm}^{-1}` (``0`` disables
       quasi-harmonic correction).
   * - ``imag_cutoff_cm``
     - ``float`` (> 0)
     - ``50.0``
     - Imaginary-mode threshold in :math:`\text{cm}^{-1}` separating soft
       numerical modes (inverted) from reaction coordinates (saddle points).
   * - ``force_tol``
     - ``float`` (> 0)
     - ``2e-4``
     - Stationary-point relaxation force threshold (eV/Å).
   * - ``max_steps``
     - ``int`` (≥ 0)
     - ``2000``
     - Maximum BFGS relaxation steps (``0`` uses ``NoOpRelaxer``).
   * - ``relative_gibbs``
     - ``bool``
     - ``False``
     - Annotate per-molecule relative Gibbs free energies (``g_rel_kcal_mol``).

``ComputeConfig``
~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 24 14 40

   * - Field
     - Type
     - Default
     - Description
   * - ``device``
     - ``str | tuple[str, ...]``
     - ``"auto"``
     - ``"auto"``, ``"cpu"``, ``"cuda"``, ``"cuda:N"``, or a tuple of
       ``"cuda:N"`` strings (also accepts ``torch.device`` objects).
   * - ``memory_gb``
     - ``int | None`` (≥ 1)
     - ``None``
     - Explicit memory budget in GB (auto-probed from cgroup/host RAM and
       ``nvidia-smi`` VRAM when ``None``).
   * - ``batch_atoms_per_gb``
     - ``int`` (≥ 1)
     - ``1024``
     - Atoms per optimization batch per GB of memory, scaled as
       ``max(batch_atoms_per_gb, min(batch_atoms_per_gb * memory_gb, 16384))``.
   * - ``molecules_per_gb``
     - ``int`` (≥ 1)
     - ``42``
     - Chunk-sizing capacity in molecules per GB of host/cgroup memory.
   * - ``execution``
     - ``Literal["auto", "inprocess", "multiprocess"]``
     - ``"auto"``
     - Execution strategy for file pipelines.
   * - ``allow_tf32``
     - ``bool``
     - ``False``
     - Allow TensorFloat-32 matrix math on Ampere+ NVIDIA GPUs.
   * - ``compile_model``
     - ``bool``
     - ``False``
     - Enable ``torch.compile`` with automatic probe verification.
   * - ``deterministic``
     - ``bool | None``
     - ``None``
     - Toggle ``torch.use_deterministic_algorithms`` (``None`` leaves global
       PyTorch state untouched).
   * - ``random_seed``
     - ``int | None`` (:math:`0 \le x < 2^{32}`)
     - ``None``
     - Optional PyTorch/NumPy/Python RNG seed applied before evaluation.
   * - ``offline``
     - ``bool``
     - ``False``
     - Forbid network weight downloads and require verified local cache.

Serialization, Overrides, and JSON Schema
-----------------------------------------

All config models inherit common helpers:

- ``cls.from_file(path)`` — auto-dispatches ``.yaml``, ``.yml``, ``.json``,
  and ``.toml`` (using stdlib ``tomllib``).
- ``cls.from_yaml(path)`` / ``cls.from_json(path)`` / ``cls.from_toml(path)``
- ``cfg.to_file(path, overwrite=False)`` — atomic write to ``.yaml``, ``.yml``,
  or ``.json``.
- ``cfg.to_yaml()`` / ``cfg.to_json(indent=2)``
- ``cfg.with_overrides(**changes)`` — validated immutable copy recursively
  merging nested config mappings (``cfg.model_copy(update=...)`` routes through
  ``with_overrides``).
- ``cls.validate_partial(data)`` — validate a partial mapping against the model
  schema.
- ``Auto3DConfig.preset(name, **overrides)`` — build ``"quick"``,
  ``"balanced"``, or ``"thorough"`` presets (:class:`~Auto3D.Preset`).
- ``cls.json_schema()`` — export JSON Schema (or run ``auto3d config schema -o
  auto3d.schema.json`` for editor autocompletion in VS Code / YAML Language
  Server).

.. _sdf-property-schema:

Canonical SDF Property Keys (``PropertyKey``)
---------------------------------------------

Auto3D reads and writes every SD tag exclusively through the
:class:`~Auto3D.PropertyKey` string enumeration (all lowercase ``snake_case``
keys with explicit units in the key name). Boolean SDF tags are written as
capitalized ``"True"`` / ``"False"`` strings (parsed case-insensitively from
``"true"``/``"false"``/``"1"``/``"0"``/``"yes"``/``"no"`` on read; JSON
exports serialize lowercase ``true``/``false``):

.. list-table::
   :header-rows: 1
   :widths: 28 14 58

   * - SDF tag (``PropertyKey``)
     - Type / Unit
     - Description
   * - ``id``
     - ``str``
     - Canonical molecule/conformer identifier (``<species>_<iso>_<conf>`` or
       ``<species>@tautN``).
   * - ``e_hartree``
     - ``float`` (Ha)
     - Electronic potential energy in Hartree.
   * - ``e_rel_kcal_mol``
     - ``float`` (kcal/mol)
     - Relative electronic energy referenced to the lowest-energy conformer of
       the molecule.
   * - ``g_hartree``
     - ``float`` (Ha)
     - Ideal-gas / qRRHO Gibbs free energy :math:`G(T, P)` in Hartree.
   * - ``g_rel_kcal_mol``
     - ``float`` (kcal/mol)
     - Relative Gibbs free energy referenced to the lowest-Gibbs conformer of
       the molecule.
   * - ``h_hartree``
     - ``float`` (Ha)
     - Ideal-gas enthalpy :math:`H(T)` in Hartree.
   * - ``s_hartree_per_k``
     - ``float`` (Ha/K)
     - Ideal-gas / qRRHO entropy :math:`S(T, P)` in Hartree/K.
   * - ``zpe_hartree``
     - ``float`` (Ha)
     - Harmonic zero-point vibrational energy in Hartree.
   * - ``tautomer_rel_kcal_mol``
     - ``float`` (kcal/mol)
     - Relative energy between distinct selected tautomers (electronic or Gibbs
       according to selection basis).
   * - ``fmax_ev_a``
     - ``float`` (eV/Å)
     - Final maximum atomic force norm after optimization or relaxation.
   * - ``converged``
     - ``bool``
     - ``"True"`` when optimization/relaxation reached ``force_tol`` within
       ``max_steps`` (``"False"`` otherwise).
   * - ``stereo_changed``
     - ``bool``
     - ``"True"`` if 3D tetrahedral (including P(III)/As(III)) or E/Z
       stereochemistry inverted during optimization or relaxation.
   * - ``oscillating``
     - ``bool``
     - ``"True"`` if optimization dropped the structure after ``patience``
       non-improving steps.
   * - ``opt_failed``
     - ``str``
     - Non-empty failure tag when geometry optimization failed (e.g.
       ``"non_finite_energy"``).
   * - ``multiplicity``
     - ``int``
     - Spin multiplicity :math:`2S + 1` (read on input and respected by
       ``aimnet2-nse`` and thermochemistry).
   * - ``symmetry_number``
     - ``int``
     - External rotational symmetry number :math:`\sigma \in [1, 60]` used in
       rotational entropy (defaults to ``1``).
   * - ``temperature_k``
     - ``float`` (K)
     - Temperature at which thermochemistry was evaluated.
   * - ``pressure_pa``
     - ``float`` (Pa)
     - Standard-state pressure at which thermochemistry was evaluated.
   * - ``thermo_model``
     - ``str``
     - Name of the statistical-mechanics model used (``"truhlar"``,
       ``"grimme"``, ``"rrho"``, or plugin name).
   * - ``thermo_convention``
     - ``str``
     - Full human-readable convention string (e.g.
       ``"qRRHO-Truhlar(100cm-1); 1 atm; most-abundant-isotope masses"``).
   * - ``thermo_standard_state``
     - ``str``
     - Standard-state pressure label (``"1 atm"`` or ``"<P> Pa"``).
   * - ``thermo_linearity``
     - ``str``
     - Rotor/mode linearity verdict (``"monatomic"``, ``"linear"``,
       ``"nonlinear"``, ``"bent_reclassified_nonlinear"``, or
       ``"bent_quasilinear_linear_rotor"``).
   * - ``thermo_vib_modes``
     - ``int``
     - Number of real vibrational modes included in the thermodynamic sum.
   * - ``n_imaginary_modes``
     - ``int``
     - Count of negative eigenvalues in the untouched projected Hessian
       spectrum.
   * - ``n_inverted_imaginary_modes``
     - ``int``
     - Count of soft imaginary modes (:math:`0 < |\nu| < \text{imag\_cutoff\_cm}`)
       inverted to :math:`|\nu|`.
   * - ``max_imaginary_cm``
     - ``float`` (:math:`\text{cm}^{-1}`)
     - Magnitude of the largest imaginary frequency in the projected spectrum
       (``0.0`` when none).
   * - ``n_raised_modes``
     - ``int``
     - Count of low-frequency real modes raised to ``low_freq_cutoff_cm``
       (Truhlar qRRHO).
   * - ``is_transition_state``
     - ``bool``
     - ``"True"`` when at least one imaginary mode has
       :math:`|\nu| \ge \text{imag\_cutoff\_cm}`.
   * - ``thermo_failed``
     - ``str``
     - Empty on clean minima; set to ``"transition_state"``,
       ``"not_converged"``, ``"stereo_changed"``, ``"connectivity"``, or
       skip/error reason otherwise.
