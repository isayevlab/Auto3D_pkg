# Changelog

All notable changes to Auto3D will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [4.0.0] - 2026-12-16

Auto3D 4.0.0 is a clean-slate architectural release with zero legacy 2.x/3.x
compatibility shims, canonical `potential` and `PropertyKey` naming end to end,
a lean 8-package core dependency footprint, native ASE-free thermochemistry
(RRHO, Truhlar qRRHO, and Grimme qRRHO), a first-class plugin SDK
(`Auto3D.plugins`), an optional ASE facade (`Auto3D.ase`), a two-tier Terminal
UX (Rich Live Dashboard + optional `Auto3D[tui]` Textual workbench), Furo
Diátaxis documentation, 12 clean zero-pandas example notebooks, and 0-error
blocking `mypy` across all 112 source modules.

### Breaking Changes

- **Unified Python API** (all exported lazily from `Auto3D` via PEP 562):
  - `generate_conformers(inputs, *, config=None, potential=None, top_k=None, window_kcal_mol=None, device=None, execution=None, conformer_filter=None, stepper_factory=None, output=None, overwrite=False, progress=None, on_event=None, mirror_stderr=True, allow_unsafe_pickle=False) -> ConformerResult` replaces `main()` and `smiles2mols()`. `Path` designates `.smi`/`.sdf` files on disk, while bare `str` is parsed as a single SMILES string; `Chem.Mol`, sequences of SMILES/`Chem.Mol`, and `{id: smiles}` mappings execute in memory with zero disk I/O unless `output` is provided.
  - `compute_energy(...) -> EnergyResult` replaces `calc_spe()`.
  - `optimize_geometry(...) -> OptimizeResult` replaces `opt_geometry()`.
  - `compute_thermo(...) -> ThermoResult` replaces `calc_thermo()`.
  - `generate_tautomers(...) -> TautomerResult` replaces `get_stable_tautomers()`; `select_tautomers(...) -> TautomerResult` and `enumerate_tautomers(...)` complete the tautomer workflow.
  - `rank_conformers(...) -> ConformerResult` provides standalone zero-PyTorch ranking and RMSD deduplication.
  - `load_potential()`, `list_potentials()`, `get_potential_info()`, `fetch_potential()`, `test_potential()`, `clear_potential_cache()`, and `validate_input()` replace `ModelFactory`, `create_model`, and `get_device`.
- **Canonical `potential` and `PropertyKey` schema**:
  - `potential` is the single canonical term across configuration, APIs, and CLI (`Auto3DConfig.potential`, `potential=...`, `--potential`/`-p`, `PotentialError`, `PotentialLoadError`). Built-in potential names are canonical lowercase: `aimnet2` (default), `aimnet2-2025`, `aimnet2-nse`, `aimnet2-pd`, `ani2x`, and `ani2xt`.
  - All SDF properties follow the lowercase `PropertyKey` (`StrEnum`) schema (`id`, `e_hartree`, `e_rel_kcal_mol`, `g_hartree`, `g_rel_kcal_mol`, `h_hartree`, `s_hartree_per_k`, `zpe_hartree`, `tautomer_rel_kcal_mol`, `fmax_ev_a`, `converged`, `stereo_changed`, `oscillating`, `opt_failed`, `multiplicity`, `symmetry_number`, `temperature_k`, `pressure_pa`, `thermo_model`, `thermo_convention`, `n_imaginary_modes`, `is_transition_state`, `thermo_failed`, etc.) alongside `EnergyBasis` (`electronic`, `gibbs`).
- **Valid-by-default structured immutable configuration**:
  - `Auto3DConfig()` is valid out of the box (`potential="aimnet2"`, `SelectionConfig(top_k=1)`) and composes frozen, `extra="forbid"` Pydantic v2 sub-configs (`SelectionConfig`, `IsomerConfig`, `TautomerConfig`, `OptimizationConfig`, `ThermoConfig`, `ComputeConfig`). Setting `window_kcal_mol` automatically clears `top_k` via smart substitution.
  - Supports `Auto3DConfig.preset(Preset.QUICK | Preset.BALANCED | Preset.THOROUGH)`, `.with_overrides(...)`, `.json_schema()`, `.from_file()` (`.yaml`, `.yml`, `.json`, `.toml`), and `.to_file()` (`.yaml`, `.yml`, `.json`).
  - Unified device specification: `device="auto"` (default: `cuda:0` if available, else `cpu`), `"cpu"`, `"cuda"`, `"cuda:N"`, or tuple of `"cuda:N"` replaces `use_gpu` + `gpu_idx`. Explicit CUDA requests remain fatal (`GPUError`, exit 4) when unavailable.
- **Unified custom NNP contract**: `CustomModule` uses `forward(self, coords, species, charges) -> energies` (`coords` first, matching `Potential`). `load_custom_module` requires TorchScript (`torch.jit.load`) by default and raises `PotentialLoadError` for eager pickled checkpoints unless the caller explicitly opts in with `allow_unsafe_pickle=True` (emitting a `UserWarning`), and rejects wrong argument ordering with `PotentialLoadError`. Potential resolution (`PotentialRegistry.resolve`) is CWD-hijack-safe.
- **Clean 4.0 CLI (`Auto3D.cli.app:app`)**:
  - Removed the deprecated `auto3d parameters.yaml` positional YAML runner.
  - Supports inline `-s/--smiles`, stdin (`-`), stdout SDF (`-o -`), repeatable `--set KEY=VAL` overrides, zero-torch shell autocompletion, `--json` with stdout isolated from third-party import noise, and differentiated exit codes (`0`–`7`, `130`, `143`).
  - Command surface: `run`, `energy`, `optimize`, `thermo`, `tautomers {generate,select,enumerate}`, `inspect`, `validate`, `potentials {list,info,fetch,test}`, `plugins`, `config {init,show,validate,schema}`, `doctor`, and `tui`.
- **7-layer acyclic package layout**: `L0 foundation/` -> `L1 io/` -> `L2 domain/` -> `L3 engines/` -> `L4 orchestration/` -> `L5 api/` -> `L6 cli/` + top-level lazy facades (`Auto3D/__init__.py`, `Auto3D/plugins.py`, `Auto3D/ase.py`, `Auto3D/__main__.py`). Legacy `entry/` and `presentation/` packages are removed with no shims.

### Added

- **Pythonic immutable result objects**: `ConformerResult`, `EnergyResult`, `OptimizeResult`, `ThermoResult`, and `TautomerResult` support `len()`, iteration, indexing, `.ok`, `.raise_for_failures()`, `.by_molecule()`, `.energies()`, `.relative_energies()`, `.boltzmann_weights()`, `.lowest_energy()`, `.lowest_by_molecule()`, `.to_records()`, `.to_mols()`, `.to_sdf()`, `.to_json()`, Rich `__rich__()`, and Jupyter `_repr_html_()`. `ThermoResult.records` preserves full `MolThermoResult` diagnostics (`terms`, `spectrum`, `projection`, `converged`, `failed_reason`). `ValidationResult` provides `.valid`, `.issues`, `bool(...)`, `.raise_if_invalid()`, `.summary()`, `.to_dict()`, `.to_json()`, `__rich__()`, and `_repr_html_()`.
- **Ensemble analysis helpers** (`Auto3D.domain.analysis`): `load_sdf_dataset`, `filter_dataset`, `boltzmann_weights_from_energies`, `effective_conformer_count`, `compute_group_rmsds`, `export_dataset_csv`, and `export_dataset_sdf`.
- **Native ASE-free thermochemistry** (`Auto3D.engines.thermo`): pure NumPy/PyTorch BFGS relaxer (`NativeBFGSRelaxer`), analytic/autograd Hessian computation, Eckart/Sayvetz translation-rotation projection, and CODATA 2018 ideal-gas statistical mechanics supporting `truhlar` (default), `grimme` (Grimme 2012 damped free-rotor qRRHO), and `rrho` models without requiring ASE. Optional ASE interoperability (`Auto3DCalculator`, `ASEBFGSRelaxer`, `mol_to_atoms`) is exposed via `Auto3D.ase` under the `[ase]` extra.
- **Dedicated plugin SDK (`Auto3D.plugins`)** backed by `Auto3D.foundation.registry.Registry` and Python `importlib.metadata` entry points across all five registries (with symmetric `register_*`, `unregister_*`, and `list_*` helpers):
  - `auto3d.potentials` (`Potential`, `BaseAutogradPotential`, `PotentialSpec`, `PotentialFamily`, `CustomModule`, `register_potential`, `unregister_potential`, `register_potential_family`, `unregister_potential_family`)
  - `auto3d.optimizers` (`StepOptimizer`, `FIRE`, `register_optimizer`, `unregister_optimizer`; built-in `fire` with `auto3d` and `bitzek2006` presets)
  - `auto3d.isomers` (`IsomerBackend`, `register_isomer_backend`, `unregister_isomer_backend`; built-in `rdkit`, `omega`)
  - `auto3d.tautomers` (`TautomerBackend`, `register_tautomer_backend`, `unregister_tautomer_backend`; built-in `rdkit`, `oechem`)
  - `auto3d.thermo` (`ThermoModel`, `register_thermo_model`, `unregister_thermo_model`; built-in `truhlar`, `grimme`, `rrho`)
- **Two-tier Terminal UX & structured events**:
  - Core Rich Live Dashboard (`Auto3D.cli.dashboard`, `EventBus`, `RunStartedEvent`, `StageEvent`, `ItemProgressEvent`, `WorkerStatusEvent`, `AdvisoryEvent`, `ProgressEvent`) that auto-degrades cleanly in pipes/CI/`AUTO3D_PROGRESS=off`.
  - Optional interactive Textual workbench (`Auto3D[tui]`, `textual>=8.0.0`) launched via `auto3d tui` or `auto3d inspect <file.sdf> -i`.
  - New inspection and diagnostic CLI commands: `auto3d inspect` (Boltzmann populations, 2D Unicode Braille structure preview, `.sdf`/`.csv`/`.tsv`/`.json` export), `auto3d doctor` (zero-torch environment/GPU/cache check), `auto3d plugins`, `auto3d potentials fetch`, and `auto3d config schema`.
- **In-process and multiprocess execution**: `generate_conformers(..., execution="auto" | "inprocess" | "multiprocess")` and `ComputeConfig.execution` support single-process execution for scripts, notebooks, and in-memory workloads alongside multi-GPU multiprocess execution for large files.
- **New exception**: `OutputExistsError` (subclass of `InputValidationError`, exit 2) for atomic overwrite protection.

### Changed

- **Core dependency diet**: trimmed runtime dependencies from 13 to 8 (`numpy`, `rdkit`, `torch`, `aimnet`, `pyyaml`, `pydantic`, `typer>=0.12.4`, `rich`), dropping `pandas`, `requests`, `tqdm`, `psutil`, and `Send2Trash`. Host/cgroup memory detection (`foundation/host_memory.py`) and AIMNet2 warm-cache SHA-256 preflight are stdlib-only.
- **Documentation & examples**: migrated Sphinx documentation to Furo with Diátaxis structure, `sphinx-copybutton`, `sphinx-design`, `sphinx-autodoc-typehints`, and fatal warnings (`fail_on_warning: true` / `-W`); curated 12 self-contained zero-pandas notebooks under `example/`.
- **Zero-error strict typing and linting**: `mypy --no-incremental src/Auto3D/` passes with 0 errors across all 112 source modules under `check_untyped_defs`, `warn_redundant_casts`, and `warn_unused_ignores`, and is a blocking CI gate alongside `ruff check` and `ruff format --check`.

### Removed

- Removed legacy v3 benchmark scripts under `benchmarks/` (modernized `scripts/bench_optimizer.py` to Auto3D 4.0 APIs: `load_potential`, `optimize_mols`, `OptimizationConfig`) and removed all 17 static legacy test fixtures under `tests/files/` (tests construct inputs programmatically via `tests/helpers.py` and `tmp_path`).

## [3.2.4] - 2026-11-17

### Fixed
- `auto3d run --engine ANI2xt` (or `ANI2x`, or a custom NNP path) no longer
  exits 3 with "AIMNet optimizing engines require the 'aimnet' package" when
  `aimnet` is not installed. That covers every conda-forge install, which
  omits `aimnet` by design. The CLI built its base configuration from the
  defaults, or from the `-c` file, and resolved that configuration's engine
  before merging `--engine`. So it checked the default `AIMNET` that the user
  had already overridden. The base is now validated without resolving its
  engine, and the engine is resolved once, after the overrides are merged.
  Present since 3.1.1. A config file naming the ANI engine, and the Python
  API, were never affected.
- `installation.yml` no longer installs Auto3D 2.3.1. It asked for
  `python>=3.11` with no cap, so conda now picks Python 3.15, where `aimnet`
  cannot install (`nvalchemi-toolkit-ops` requires Python <3.15). pip then
  fell back to 2.3.1, the newest release that needs no `aimnet` and declares
  `requires-python >=3.7`. That release fails at `import Auto3D`, and
  `conda env create` still reported success. The file now caps Python below
  3.15. Its `Auto3D[ani,ase]>=3.0` floor turns any future fallback into a
  resolver error. It also drops the unused `pytorch` channel.
- `pip install auto3d` on Python 3.15 now installs current Auto3D instead of
  silently falling back to 2.3.1, which is broken there. The `aimnet`
  requirement is now `aimnet>=0.2; python_version < "3.15"`, because
  `aimnet`'s dependency `nvalchemi-toolkit-ops` does not support 3.15.
  Previously that made every 3.x release uninstallable on 3.15, and pip
  chose the newest release that did not need `aimnet`. On 3.15, requesting
  an AIMNet engine now says that `aimnet` cannot be installed on that Python,
  and suggests Python 3.11-3.14 or an ANI engine, rather than recommending
  `pip install aimnet`. That command would fail there. The cutoff lives in
  `Auto3D.engines.models.availability.AIMNET_PYTHON_CEILING`, and a test
  keeps it equal to the marker in `pyproject.toml`. The ANI engines on 3.15
  still depend on torchani's own PyTorch cap (see the installation guide).
  A Python version beyond 3.15 that a dependency does not support can still
  make pip fall back to a 2.x release. Only yanking the pre-3.0 releases on
  PyPI closes that.

### Documentation
- `howto/conda_build.rst` describes the recipe as it is rather than as the
  3.1.1 change would make it. It drops the stale `pip check` and "2.3.0 gap"
  passages, records the two expected differences between the in-tree recipe
  and the feedstock's copy, and adds a release step: open the feedstock pull
  request from a fork, because a branch pushed to the feedstock itself
  uploads before review.
- `README.md` and `installation.rst` no longer name a conda-forge version,
  which went stale three releases running.

## [3.2.3] - 2026-10-22

### Fixed
- An element outside the selected AIMNet2 model's training set -- or a net
  charge on a model whose family does not support one -- now raises Auto3D's
  `ConfigurationError` instead of an unhandled `ValueError` out of the
  `aimnet` package. Auto3D's own engine check already refused such a molecule
  for ANI2x/ANI2xt with a typed error pointing at AIMNET, then accepted it for
  AIMNET, so the run died inside the engine Auto3D had just recommended. The
  upstream message is preserved whole -- it names the offending atomic numbers
  and the model's full supported set, which differs per registry model -- with
  the model name and a hint added.

  Three different behaviors follow, each measured on tetramethylgermane
  (Ge = 32, outside the default `aimnet2` element set) through
  `--engine AIMNET`:

  - `auto3d energy`, `auto3d optimize` and `smiles2mols()` run the adapter in
    the caller's own process and let the typed error reach the caller. The two
    commands go from exit 1 and a generic panel to exit 2, a Configuration
    Error panel and an actionable hint; `smiles2mols()` raises the
    `ConfigurationError` itself. Exit 2 is the code
    `check_engine_supports_molecules` already gave the same molecule for
    ANI2x/ANI2xt, so the two engines now refuse it the same way.
  - `auto3d thermo` stays at exit 0 and still writes its output file: the
    thermo driver keeps and marks a failed record rather than aborting the
    run, which is its documented contract and deliberately unlike `calc_spe`
    and `opt_geometry`. What changed is the per-record warning, now
    `Thermo calculation failed for ...: ConfigurationError: aimnet2 cannot
    evaluate this input. ...` where it was a bare `ValueError`, so the failure
    is classified and names the model.
  - `auto3d run` and `main()` optimize in a child process, so they still
    report the generic "no chunk produced a 3D structure output file"
    `OptimizationError` at exit 7; what changed there is the typed error
    recorded in the chunk's log.

  There is still no up-front element check for AIMNet2 on any of these paths:
  the refusal arrives at the first forward pass, not at startup.
- The `ConfigurationError` that `ANI2x`/`ANI2xt` raise for a molecule they do
  not cover (`<engine> does not cover: [...]`) now resolves to the same
  `aimnet_rejected_input` hint the AIMNet2 adapter's own refusal above
  already carries -- "Choose another model with --engine; `auto3d models
  list` shows what is available." -- instead of falling through to
  `ConfigurationError`'s generic class hint ("Run `auto3d config init` to
  generate a valid config file"), which has nothing to do with an
  unsupported element, charge, or radical. The message itself now also names
  "AIMNET or your own NNP" rather than "AIMNET" alone: a custom NNP bypasses
  this check the same way AIMNET does, and the suggestion right above the
  raise in `auto3d run`'s own input check already says so.
- `AUTO3D_COMPILE_MODEL=1` (`compile_model=True`) now keeps ANI2xt compiled
  for a whole run. Each distinct combination of which of ANI2xt's seven
  elements a batch contains leaves some per-element row-index tensors empty
  or one row long, and Dynamo specializes a compiled frame on a 0- or 1-sized
  dimension; past its recompile limit the frame ran eager for the rest of the
  process, with no error and no warning, so a long run could be asking for
  compilation and getting none. Every index tensor is now padded up to a
  positive multiple of eight rows -- the added rows point at scratch rows
  that are sliced away -- so there is no 0 and no 1 left to specialize on.
  Measured on an NVIDIA L40S over 32 element-presence patterns, two sessions:
  the whole set compiles twice with nothing suppressed, against nine attempts
  of which one was suppressed and run eager before; the forward with forces is
  1.07x and 1.21x eager at 64 conformers per batch in the two sessions and
  1.18x and 1.24x at 256, and within noise of eager at 1 and 8. The two
  sessions are given as a range because two is too few to put an interval on.
  The padding costs one copy of the AEV block, kept for the backward pass --
  57.5 MiB over the unpadded peak, a 14.3% rise -- and up to 56 discarded
  network rows per forward; nothing reaches a run with the flag off, which is
  the default. Energies agree with eager to 1.5e-06 eV over the pattern set
  (not bit-identical: padding changes how many rows each matrix multiply
  reduces over, which is one to two float32 ULP); forces agree to 1e-4 eV/A
  in `tests/test_compile_values.py`. See
  `benchmarks/results-notes/2026-10-19-mark-dynamic.md`.

### Changed
- The engine check's refusal names what the selected engine does not cover
  instead of claiming that AIMNET covers it. A molecule with an element
  outside the ANI training set, a nonzero net charge, or unpaired electrons
  handed to `ANI2x`/`ANI2xt` now raises `<engine> does not cover: [...]` where
  it read `Only AIMNET can handle: [...]`. The `main()` / `smiles2mols()`
  input check carries the same refusal now too, so the two refusals read
  alike. The old wording promised more than AIMNet2 delivers: every registry
  model refuses an element outside its own supported set, which is the
  refusal the entry above gives a type, and that model's own error names its
  own supported set when it is reached. The exit codes, the exception type
  and which molecules are refused are unchanged.

## [3.2.2] - 2026-10-16

### Changed
- The model adapter's `forward`, `energy` and `analytic_hessian` take an
  optional keyword `mults` (the spin multiplicity per molecule, or `None` for
  all singlets); callers written against 3.2.1 and custom NNPs
  (`forward(species, coords, charges)`) are unaffected.
- CI: test and documentation jobs install the CPU build of torch and cache pip
  downloads; the documentation link check runs weekly instead of on every pull
  request and can fail again; the documentation build's error gate reads the
  build's own log and fails on an autodoc import failure; the redundant py3.12
  fast leg moved to a weekly run with the 3.13 interpreter; pull request runs
  are not repeated on the merge commit (branch protection requires an
  up-to-date branch instead); releases verify the tag, the merge gates and the
  built wheel before publishing.
- The duplicate-conformer test reads its energy tolerance from the model
  adapter that produced the energies. Every adapter Auto3D ships keeps
  `DEFAULT_DUPLICATE_ENERGY_TOL` (0.01 eV, 0.23 kcal/mol), so for the same
  input a run deduplicates exactly as 3.2.1 did; an adapter class can carry
  its own `duplicate_energy_tol`, and conformers from that adapter are then
  deduplicated with its value instead. `filter_conformers`,
  `filter_unique_optimized` and `ConformerRanker` take the tolerance as a
  parameter (`energy_tol`, `duplicate_energy_tol`), defaulting to the
  constant, and the pipeline passes the adapter's value down to the filter.
  The three bundled engines were measured for this release (three batch
  arrangements, three repeats, one idle card, each largest case checked as
  the same structure by the duplicate filter's own heavy-atom criterion):
  the spread between two optimizations of the same starting structure reached
  9.93e-3 eV (0.23 kcal/mol) for AIMNet2, 2.10e-3 eV (0.048 kcal/mol) for
  ANI2xt and 1.95e-2 eV (0.45 kcal/mol) for ANI2x. Widening the tolerance to
  five times each of those spreads -- 0.050, 0.011 and 0.098 eV (1.15, 0.25 and
  2.26 kcal/mol) -- was computed and rejected: the spreads themselves moved by
  1.4x and 2.5x between two runs an hour apart, and the AIMNet2 and ANI2x
  windows would merge conformer pairs that heavy-atom RMSD cannot separate,
  which the energy half of this test exists to keep apart and whose gaps were
  later measured over 12, 11 and 13 distinct pairs spanning 0.17 to 5.5, 0.04
  to 4.3 and 0.09 to 7.2 kcal/mol, medians 1.3, 0.5 and 2.4
  (`benchmarks/results-notes/2026-10-19-rotamer-splittings.md`), while
  ANI2xt's 0.011 eV (0.25 kcal/mol) sits inside its own measured span and is
  within rounding of the constant. The measurement and that
  reading are written up in
  `benchmarks/results-notes/2026-10-16-batch-noise.md`.
  Known limitation: ANI2x's measured spread is twice the tolerance (its total
  energy is a float32 quantity, quantized at 3.91e-3 eV (0.090 kcal/mol)
  near the largest of these molecules), so a true duplicate can survive as
  two near-degenerate copies about 0.02 eV (0.46 kcal/mol) apart; AIMNet2's
  measured spread sits just inside the tolerance and could land past it on
  another run, while ANI2xt's is a fifth of it.
- `OptimizationConfig.fire_constants` names which set of FIRE constants the
  optimizer runs. Two sets are shipped, `auto3d` and `bitzek2006`
  (`FIRE_CONSTANT_SETS` in `Auto3D.foundation.constants`); the field defaults
  to `auto3d`, every shipped run uses it, and a name no set answers to is
  rejected with a `ConfigurationError` naming the field rather than failing
  inside an optimizer worker. The field is carried in
  `OptimizationConfig.to_dict()` and reaches the optimizer as
  `n_steps(..., fire_constants=...)`, so a caller can select the other set by
  name without editing constants. Nothing changes for a run that does not set
  it: `auto3d` holds the constants every release has used. The two sets were
  measured against each other on one NVIDIA L40S for this release (AIMNet2 and
  ANI2xt, four repeats per arm) and the `auto3d` default was kept, all three
  clauses of the adoption rule failing on both engines; the measurement, the
  rule and what it does not cover are written up in
  `benchmarks/results-notes/2026-10-16-fire-constants.md`.

### Fixed
- Tautomer enumeration no longer emits the mirror image of a legitimate
  tautomer. A stereo element that every proton-shift route to a tautomer must
  flatten is now emitted unspecified, so stereoisomer enumeration and enantiomer
  removal handle it, while elements the shift leaves untouched keep the
  configuration the input gave them (a center flanked by two independent
  carbonyl migrations is emitted unspecified as well, which costs its epimers
  downstream and never a wrong configuration). Fewer tautomer ids are emitted
  for such inputs and their `@tautN` numbering changes; when stereoisomer
  enumeration is disabled, a tautomer whose element was cleared is written
  once per configuration (mirror pairs collapsed) with a warning.
- The `aimnet2-nse` engine runs. It was registered but raised on its first
  forward because the model needs each molecule's spin multiplicity, which
  Auto3D never sent; the optimizer, the single-point energies and the
  thermochemistry now resolve one multiplicity per molecule (an explicit
  valid `multiplicity` property, otherwise unpaired electrons + 1) and pass it
  to a spin-aware model, so
  open-shell energies, forces and Hessians use it. One-channel AIMNet2 models
  and the ANI engines are unchanged; an open-shell molecule sent to a
  one-channel AIMNet2 model is evaluated as a closed shell, with one warning
  naming `aimnet2-nse`.
- `calc_thermo` records: `Thermo_vib_modes` now counts the vibrational modes
  that entered *G* (under plain RRHO, `low_freq_cutoff_cm=0.0`, ASE drops an
  exactly-zero mode from the list Auto3D hands it, and the record used to
  report the longer list; a record that fails inside `IdealGasThermo` no
  longer carries `Thermo_vib_modes` at all, since it never carried a usable
  G); every record carries `ZPE_hartree`, the zero-point energy that entered
  *H* and *G*; and the mass token in `Thermo_convention` describes the masses
  the thermochemistry used, read from the atoms object itself, so a
  caller-supplied `Atoms` with other masses is reported as `standard atomic
  weights` or `caller-supplied masses` instead of the default token.
- `ConformerRanker` refuses a record whose ranking-basis energy (`E_tot` or
  `G_hartree`) is present but not a finite number, with the same kind of
  input-validation error a missing property raises, instead of carrying it
  into the selection where `k>1` and `window` on the Gibbs basis crashed with
  a bare `TypeError` and `k=1` silently returned another record.
- The ranker forms relative energies (`E_rel(eV)`, `E_rel(kcal/mol)`,
  `G_rel(kcal/mol)` on the Gibbs basis, and the energy window's comparison)
  as a difference of the stored Hartree values rather than of their eV
  conversions, so a conformer exactly `window` kcal/mol above the reference
  is kept; converting each absolute energy to eV first lost about ten digits
  to cancellation and placed such a conformer just outside an inclusive
  window.
- The default conformer budget requests at least 16 embeddings for any
  molecule with two or more heavy atoms (previously one per heavy atom for a
  rotor-free molecule, so oxane requested 6 and kept 1; it now keeps 3), because
  ring puckering is not a rotatable bond and the rotor term is zero for such
  molecules. The budget's documentation now states what the published constants
  estimate (how many low-energy conformers a molecule has, checked against the
  authors' deposited data) and which parts of the expression are Auto3D's own.
  A small rotor-free molecule with an unspecified stereo element and
  stereoisomer enumeration disabled is now more likely to embed both
  configurations among its conformers (2-butene does from 5 requests up under
  RDKit 2025.09.6, and it requested 4 before; RDKit 2026.9.1 already mixes at
  4), so a `k=1` result for such an input can change; the
  existing warning about unspecified stereo already covers it.
- The optimizer releases the CUDA cache once per chunk instead of after every
  size bucket. The per-bucket release was measured on and off against the
  production path on 2026-10-16 on one NVIDIA L40S (240 conformers in two size
  buckets, four repeats per arm, AIMNet2 and ANI2xt): it lowered neither peak
  reserved memory -- 10 MiB higher with it, on both engines, in every repeat,
  which is below the 20 MiB the rule treats as this comparison's resolution --
  nor the allocator's retry and out-of-memory counts, which were zero in every
  arm. The release at the end of a chunk, after the output is written, and the
  out-of-memory retry inside `BatchedEnergyForce` are unchanged. The
  measurement and the rule it was read against are written up in
  `benchmarks/results-notes/2026-10-16-empty-cache.md`, whose "What this
  measurement exercises" bounds what it covers: two size buckets, so one
  release beyond the per-chunk one, and no memory pressure in either arm.

### Removed
- `benchmarks/measure_empty_cache.py`, the cache-release measurement script, is
  removed together with the per-bucket switch it measured: it selected each arm
  by flipping `Optimizer.EMPTY_CACHE_PER_BUCKET`, which no longer exists. Its
  record and the decision it produced are kept in
  `benchmarks/results-notes/2026-10-16-empty-cache.md` and the JSON beside it,
  and the script itself remains readable in the history at the commit that
  record names. In the other benchmark files, only their cross-references to
  the removed script changed (`benchmarks/bench_optimization_perf.py`,
  `benchmarks/measure_fire_constants.py`, `benchmarks/measure_batch_noise.py`);
  no other benchmark script's behavior changes.

## [3.2.1] - 2026-10-11

### Fixed
- The isomer-enumeration log line now spells out "cis/trans" correctly
  (previously logged as "cis/tran").

### Changed
- An out-of-range `--gpu-idx` now exits 4 (`GPUError`) from `auto3d run` and
  from `main()`/`smiles2mols`, matching the documented exit-code table;
  `check_valid_configuration` previously folded it into its returned error
  list, which was wrapped as a `ConfigurationError` (exit 2).
- The SMILES input check now warns once per file about every record left
  with unspecified stereo elements under `enumerate_isomers=False`, instead
  of once per record.
- `requires_aimnet` is now a public name in `Auto3D.engines.models.policy`
  (`_requires_aimnet` remains as an alias).
- `ChunkManager` no longer allocates an empty trailing chunk when the input
  size divides the chunk size evenly.
- `ChunkManager`'s CPU-only chunk sizing now uses the host's *available*
  memory instead of *total*, and is further clamped to this process'
  cgroup memory limit (v1 or v2) when one is set, never below 1 GB; the
  figure used is logged.
- `ChunkManager`'s `num_jobs` now reflects every GPU listed in `--gpu-idx`
  even when `--memory` is also given explicitly; it previously collapsed
  back to a single job in that combination.
- The encoded `.smi` read inside `ChunkManager.prepare_chunks` and the chunk
  files it writes now go through `smi_io`'s one parser (`iter_smi_records`)
  and new one writer (`write_smi_records`) instead of a second, independent
  pandas-based reader/writer; `pandas` is no longer a dependency of the
  orchestrator. A `#`-prefixed line in an intermediate `.smi` file is now
  skipped like any other comment line, not kept as data, and the
  enumerated-isomer `.smi` files RDKit's isomer engine writes are now
  space-separated rather than tab-separated.
- A custom NNP whose `forward` returns a wrong energy shape (not one energy
  per molecule) is refused at its first use, with the shape named, instead
  of failing deep inside the optimization loop.
- `check_engine_supports_molecules` now warns (once per call) when a
  net-zero zwitterion -- a cation with no directly-bonded anionic neighbor
  and an anion with no directly-bonded cationic neighbor, net formal charge
  zero -- is requested on ANI2x/ANI2xt: those networks take no total-charge
  input and were parameterized on net-neutral, closed-shell molecules, so a
  zwitterion's internal charge separation is an extrapolation for them.
  Nitro, N-oxide, sulfoxide, azide and diazo groups, whose opposite charges
  sit on bonded neighbors, are not flagged.
- `create_model`/`ModelFactory.create` gain a `double` keyword to request an
  fp64 adapter; it is part of the model cache key, so a `double=True` request
  never returns, or mutates in place, a cached fp32 instance.
- The three legacy lowercase unit-conversion aliases in `Auto3D.domain.energy`
  (`hartree2ev`, `hartree2kcalpermol`, `ev2kcalpermol`) are removed; use
  `HARTREE_TO_EV`, `HARTREE_TO_KCAL_PER_MOL` and `EV_TO_KCAL_PER_MOL`.
- Six `Auto3D.foundation.utils` modules (`connectivity`, `geometry`,
  `convergence`, `stereochemistry`, `energy`, `stereo_check`) moved to
  `Auto3D.domain`, `torch_config` moved from `Auto3D.foundation` to
  `Auto3D.engines`, the worker-index helper moved from
  `Auto3D.foundation.config` to `Auto3D.orchestration.job_layout`, and
  `calculate_conformer_count` moved from `Auto3D.foundation.utils.molprops`
  to `Auto3D.domain.conformer_budget` (`has_dummy_atoms` stayed in
  `Auto3D.foundation.utils.molprops`). None of these paths was ever
  documented public API. `ChunkMeta` and the `OptionsDict` alias are gone.
- `OptimizationConfig.to_dict()` now names its force-convergence key
  `convergence_threshold`.
- The ranked output file is staged through a temporary sibling and renamed
  into place, so the target is all-or-nothing: a worker that fails or is
  killed mid-write leaves the target exactly as it was (a killed process can
  leave a `tmp*.sdf` sibling in the job directory, which the combine step
  never reads), the combine step can no longer merge a partial chunk, and the
  file keeps the mode a plain `open()` gives it.
- Bonded pairs are exempt from the 0.9 A non-bonded clash test (H2 survives),
  while a bond shorter than 60% of its own UFF reference length still
  triggers relief.
- Names without two trailing integer groups are no longer shortened; energy
  ties keep input order.
- The broken-bond threshold for every P-X bond drops by 0.02 A (P-C: 2.3425
  to 2.3225 A).
- The O and S radii follow their aromatic UFF types, moving the broken-bond
  threshold by +0.028 A (C-O) and +0.016 A (C-S).
- `ConformerRanker`'s `k`/`window` parameters default to `None`; `False` is
  still accepted.
- The SMILES-surgery half of `Auto3D.domain.stereochemistry` moved to
  `Auto3D.domain.stereochemistry_smiles`; the unused `enantiomer()` function
  is gone (no production caller).
- A wrong input file extension now exits 2 with a hint naming the supported
  formats; `rank_by`, `window` and tautomer-engine misconfiguration now
  raise `ConfigurationError` instead of a bare `ValueError`; the Omega mode
  error names every accepted mode.
- Omega-produced conformer names always carry the isomer and conformer
  indices, so grouping and `k`/`window` behave the same as for the RDKit
  producers.
- Relative energies are no longer withheld for a title whose records are
  different compounds; each identity now gets its own reference.
- Input file extensions are case-insensitive.
- The SMILES isomer engine's serial-embedding "no conformers" warning now
  distinguishes its cause: a species whose embedding produced zero
  conformers reports "embedding produced no conformers", while a species
  whose conformers were all rejected by clash relief keeps the existing
  "produced no conformers after clash relief" wording.
- An out-of-memory error at the final batch concatenation
  (`BatchedEnergyForce.forward_batched`/`energy_batched`) is now retried
  once after `torch.cuda.empty_cache()`, each concatenation retried
  separately so a failure on one does not re-run an already-succeeded one;
  a CUDA out-of-memory reported as a bare `RuntimeError` (rather than the
  typed `torch.cuda.OutOfMemoryError`) is now recognized and retried the
  same way everywhere this package catches one; an out-of-memory during the
  FIRE optimization step now raises `OptimizationError`, carrying the
  original CUDA message, instead of a bare CUDA error -- exit 7 under
  `auto3d optimize`/`opt_geometry`; under `auto3d run` the affected chunk is
  logged and skipped, as any other `OptimizationError` already was there
  (the per-chunk handler is revisited in a later PR).
- The tautomer engine lookup in `IsomerEngineFactory`/`create_tautomer_engine`
  goes through the same `Registry` every other backend lookup uses, so an
  unknown tautomer engine name is reported the same way
  (`"Available: 'rdkit', 'oechem'"`) as any other unknown backend name.
- Worker-side progress bars (`tqdm`) are now disabled when `sys.stderr` is
  not a terminal (piped output, a CI log) or when the environment variable
  `AUTO3D_PROGRESS` is set to `off`.
- `Auto3DOptions.enumerate_isomers` and `Auto3DOptions.isomer_threads` are
  the one name each for "enumerate stereoisomers" and "CPU threads for
  isomer generation" end to end: the CLI (`--enumerate-isomers/
  --no-enumerate-isomers`, `--isomer-threads`), `IsomerEngineFactory.create`
  (`enumerate_isomers=`, `n_threads=`) and the isomer engine constructors
  (`RDKitIsomer`, `RDKitSdfIsomer`, `oe_isomer`) all use these names now.
- `opt_geometry` refuses `patience < 1` (via `OptimizationConfig.__post_init__`,
  the one field that dataclass validates itself) instead of silently
  dropping every converged structure as oscillating on the optimizer's
  first step, and warns once when an explicitly passed `patience` reaches
  or exceeds `opt_steps`, which can never trigger before the step limit
  does.
- `EV_PER_WAVENUMBER` is the CODATA 2018 value (1 eV = 8065.543937 cm^-1,
  a 0.044 ppm shift from the prior 8065.54429) and `HARTREE_TO_KCAL_PER_MOL`
  is now derived from `HARTREE_TO_EV * EV_TO_KCAL_PER_MOL` rather than an
  independent literal (a 1.1e-9 relative shift); neither moves any caller's
  value by an observable amount.
- An id containing the literal text `@taut` with no digit immediately after
  it (e.g. `"sample@tautonomy_1"`) is no longer mistaken for a hashed
  `@tautN` suffix: `strip_taut_suffix` now requires at least one digit right
  after `"taut"` before stripping, instead of matching the bare substring
  `"@taut"` anywhere in the id, which could truncate such an id and confuse
  it with an unrelated one.
- A `$$$$` line inside an SD property value no longer splits or terminates a
  record: both `SDF2chunks` and the chunk-combine step now require an
  `M  END` line (and, when the record carries properties, the blank line
  that ends the last one) to immediately precede a `$$$$` before treating
  it as the terminator.
- `count_sdf` is removed from `Auto3D.foundation.utils.sdf_io` (zero
  production callers); count records through `iter_conformer_records`.
- `WorkflowResult` carries the molecule/conformer counts computed at the end
  of the run (from the record list the finalize step already produced),
  rather than only a lazy count re-read from the output path on first
  access, so moving or deleting that file no longer zeroes them.
- `find_smiles_not_in_sdf` and `find_ids_not_in_sdf` read the output SDF
  with `removeHs=False`, like every other reader of an Auto3D output file,
  so an explicit-hydrogen record is not at risk of a parse failure or a
  silent structural change during reconciliation. `classify_records` gains
  a `keep` parameter (default `()`, unchanged behavior for every existing
  caller); the SDF isomer engine now reads through it with
  `keep=("implicit_hydrogens", "no_conformer")` instead of its own
  `SDMolSupplier` loop and inline dummy-atom check.
- The "Program running time" line now reports the real elapsed time to the
  second, instead of the elapsed whole minutes plus one.
- The missing-selector error (neither `k` nor `window` given) now has one
  wording everywhere it is raised -- the CLI, YAML validation, the Python
  API and the ranker's own guard -- and its hint no longer spells a CLI
  flag; the CLI's own hint table still renders flag-bearing advice for it.
- An existing job directory (a `--job-name` collision) is now a
  configuration error (exit 2) naming the directory, instead of an
  unhandled `FileExistsError` traceback.
- An optimizer or isomer worker that exits abnormally is now recorded in
  `Auto3D.log`, not only on the console.
- A worker whose run-log queue is full now drops the record silently
  instead of printing a `queue.Full` traceback to its stderr, the same way
  the parent's own run-log handler already did.
- A configuration-class error (wrong engine or option, missing dependency,
  GPU, input format) in one chunk now stops that optimization worker
  instead of being retried on every chunk; its exit is recorded in
  `Auto3D.log`.
- Worker progress bars are now off while the CLI draws its own progress
  panel.
- The imaginary-mode inversion warning and the `analyze_vibrations`
  docstring now name the convention Auto3D actually follows: inverting a
  sub-cutoff imaginary mode to its real counterpart follows the GoodVibes
  `--invert` option and the xtb program's practice, not Gaussian or ORCA,
  which instead exclude such modes from the thermochemistry.
- `calc_thermo` no longer prints ASE's enthalpy, entropy and Gibbs energy
  component tables to stdout for every molecule.
- `calc_thermo` no longer writes a derived `multiplicity` property back onto
  the record, since no energy engine reads it; an input that already
  carries a `multiplicity` property is still honored. Threading the
  resolved multiplicity through to aimnet2-nse is tracked separately. An
  invalid `multiplicity` property is now dropped from the output record
  with a warning instead of being carried through unused.
- `auto3d models info ANI2xt`/`ANI2x` and the engine table in the usage docs
  now name the training choice behind the shipped ANI2xt checkpoint (retrained
  without the standalone pairwise repulsion term its own earlier variant
  added) and note that stock ANI2x carries no repulsion term either, so
  neither ANI engine analytically pushes apart a clashing geometry.
- `auto3d thermo` gains `--low-freq-cutoff` (default: the existing
  quasi-harmonic floor), forwarded to `calc_thermo`'s `low_freq_cutoff_cm`;
  previously only the Python API could change it.
- `Auto3DError` gains `hint_key`, a per-raise-site reason that
  `cli.errors.get_error_hint` looks up in the CLI's own hint table before the
  per-class hint. The GPU index/availability checks, the output-overwrite
  refusal and the missing-selector error no longer spell a CLI flag in their
  own message or `hint`; the CLI hint sentence at each of those four sites is
  reworded, and the missing-selector error gains a flag-bearing `--k=1` CLI
  hint it did not have before. A Python-API caller that prints the exception's
  message or `hint` no longer sees a CLI flag spelling at any of the four.

### Deprecated
- Dict-style access on `Auto3DOptions` (`options["field"]`, `options["field"]
  = value`, `.get()`, `.keys()`, `.items()`) now emits a `DeprecationWarning`
  naming its replacement -- the attribute form (`options.<field>`) for
  `__getitem__`/`__setitem__`/`get`, or the new `options.field_items()`
  accessor for `.keys()`/`.items()`, which have no single field name to
  point to; the shim is removed in 4.0.
- A hand-written `OptimizationConfig`-style parameter dict may still spell
  its force-convergence key `opttol` rather than `convergence_threshold`;
  doing so now emits a `DeprecationWarning`, and the legacy key is removed
  in 4.0.
- `Auto3D.engines.batch_opt.batchopt.optimizing`,
  `Auto3D.engines.batch_opt.model_wrapper.EnForce_ANI` and
  `Auto3D.domain.ranking.ranking` are renamed `Optimizer`,
  `BatchedEnergyForce` and `ConformerRanker`; the old lowercase names stay
  importable for one release through a module `__getattr__` that emits a
  `DeprecationWarning`, and are removed in 4.0.
- `Auto3DOptions(enumerate_isomer=...)` and `Auto3DOptions(mpi_np=...)` (and
  the matching CLI flags `--enumerate-isomer/--no-enumerate-isomer` and
  `--mpi-np`) still work, with a `DeprecationWarning` naming the replacement
  field (`enumerate_isomers`, `isomer_threads`); removed in 4.0. If both the
  old and new name are given, the new one wins (the warning still fires),
  matching the CLI's own "new flag wins" rule for the same case.
  `IsomerEngineFactory.create(..., n_jobs=...)` is accepted the same way,
  naming `n_threads`.

## [3.2.0] - 2026-10-09

### Fixed
- `auto3d run` and `main()` resolved the AIMNet2 model name and checked the
  cached model through `aimnet.calculators`, which loads torch, warp and the
  CUDA runtime in the parent process before any worker starts (about 17 s on
  the development box under load, 7.7 s in the 2026-09-21 review's
  measurement, paid again by each worker); the parent now reads aimnet's
  registry file directly and verifies a cached model by its checksum, and
  imports `aimnet.calculators` only for a cold cache or a corrupt file.
- `AUTO3D_COMPILE_MODEL=1` compiled torchani's AEV computer, which returned
  energies off by hundreds of eV without raising; ANI2xt now compiles only its
  per-element networks, ANI2x ignores the option with a warning, and
  `create_model` verifies any adapter Auto3D itself compiles against eager on
  a probe batch (AIMNet2's compilation happens inside `aimnet` and is not
  probed).
- A parent killed by SIGTERM/SIGKILL, or interrupted with Ctrl-C, left the
  optimizer workers running through the whole remaining queue on the GPU;
  workers now die with their parent and the parent terminates them on any exit.
- SIGTERM during `main()` now unwinds through `SystemExit(143)` so the workers
  are terminated (previously the process died by signal and left them running).
  A host that has installed its own SIGTERM handler keeps it.
- Each `main()` call in one interpreter leaked a log handler and a Manager process.
- The CUDA-OOM sub-batch halving was forgotten on every optimizer step.
- The spawned optimizer worker did not apply `allow_tf32` or the GPU policy.
- Manager server processes (chunk queue, progress queue, run log) start with the
  same parent-death detection as the workers, so a SIGKILLed parent no longer
  leaves them behind.
- `rank_by="G"` (Gibbs) with `k>1` selected and ordered conformers by
  electronic energy instead of Gibbs free energy; `G_rel(kcal/mol)` was
  referenced to the lowest-*E* conformer, overwriting correct upstream values
  with negative ones; and the energy-window cutoff could silently drop
  in-window conformers on the Gibbs basis. All three shared one root cause —
  the ranking basis is now honored end to end.
- The orchestrator hung forever when the isomer worker died without cleanup
  (OOM kill, segfault): the parent now injects the queue sentinels itself and
  bounds the optimizer join.
- fp64 model energies were rounded to float32 on the optimization/ranking
  path (custom NNPs; ANI2x on torchani versions with fp64 self-energies) —
  a ~0.05 kcal/mol quantization at NNP total-energy scale that could reorder
  close conformers.
- ANI2xt without torchani installed failed mid-run with a misleading error
  instead of exit 3 at preflight, like ANI2x already did.
- `opt_geometry` and `smiles2mols` could return a stale previous output file
  (or crash naming the wrong path) when the input contained no usable
  molecules; both now raise instead — `opt_geometry` an `InputValidationError`
  (exit 2) before any model is loaded, naming how many records were
  unparseable or defective, and `smiles2mols` an `OptimizationError` (exit 7)
  when the optimizer reports that nothing was written.
- `calc_spe` wrote a 0-byte output SDF and exited 0 when no record of its input
  was usable, which a pipeline reading that file could not tell from an input
  that genuinely held no molecules; it now raises `InputValidationError`
  (exit 2) naming the per-reason counts, and writes nothing. `calc_thermo`
  raises the same error when its input yielded no record at all — a file whose
  records are merely defective still produces output there, each record marked
  `Thermo_failed`.
- Molecule IDs containing a bare `@` were truncated by the run summary and
  reconciliation, producing false "produced no output" failures (exit 6) on
  successful runs; the `@tautN` parse now has a single owner
  (`strip_taut_suffix`).
- Radical/open-shell inputs were silently accepted by ANI2x/ANI2xt and
  optimized as closed-shell species; they are now rejected for ANI engines
  (same mechanism as the charge gate) and warned about on AIMNet engines.
- Tautomer selection with the OpenEye engine could rank different protonation
  states of one input against each other on raw `E_tot` (the extra proton
  always wins); selection now stays within same-species groups and warns when
  a group splits.
- FIRE's timestep adaptation was coupled across the batch: acceleration
  effectively never engaged, and a molecule's optimization trajectory
  depended on which molecules shared its bucket. Decoupled to the published
  per-molecule rule (Bitzek et al. 2006).
- `OptimizationError` ("no 3D structure converged") now exits 7 instead of
  the generic 1, so scripts can tell a legitimate convergence failure from an
  internal crash.
- `_finalize_output` no longer materializes the whole combined SDF in memory
  (measured 2.7x file size); chunk outputs are streamed.
- `Thermo_failed` is written and read through one constant again; the thermo
  driver's duplicate definition is gone.
- Optimizer workers derive their device via `get_device` again instead of a
  hand-rolled `cuda:{idx}` string that bypassed its out-of-range check.
- Benchmarks, `scripts/bench_optimizer.py`, and the examples import live
  3.1.x module paths again (they still referenced pre-layer-move paths and
  crashed on import).
- SDF records with implicit hydrogens (a heavy-atom-only 3D record) were
  scored as the bare skeleton by `calc_spe`, `calc_thermo`, `opt_geometry`,
  `select_tautomers` and the batch optimizer; every reader now goes through
  one record filter (`iter_conformer_records` / `record_skip_reason`) that
  skips them with a warning. `calc_thermo` keeps such records in its output
  marked `Thermo_failed="implicit_hydrogens"` (a record without any conformer
  is marked `"no_conformer"`); `opt_geometry` raises `InputValidationError`
  (exit 2) when every record is skipped. The batch optimizer's
  unparseable-record warning now says `record N` instead of `index N`.
- `auto3d ... -v` rendered the verbose traceback at the ambient console
  width, so under a pipe, a log file or test capture long file paths wrapped
  mid-name and could not be searched for; when stderr is not a terminal the
  traceback now renders at 200 columns (a terminal keeps its own width).
- The post-optimization stereo check read `_CIPCode`, which RDKit's new
  stereo perception never populates, so under that mode an inverted center
  passed as preserved; it now reads chiral tags, which both modes assign and
  which also cover ring cis/trans diastereocenters (e.g.
  1,4-disubstituted cyclohexanes) that carried no `_CIPCode`, so a ring
  diastereomer that flips during optimization is now reported as
  `Stereo_changed`. Trivalent phosphorus epimers shared one species key (and
  one post-optimization descriptor) because RDKit assigns no chiral tag to
  P(III); the key and the descriptor now derive P(III)'s tag from the
  coordinates, so `[P@]`/`[P@@]` phosphines are distinct species. The same
  hand-assigned tag covers trivalent arsenic (`[As@]`/`[As@@]` arsines were
  collapsed the same way); aromatic P (phospholes), whose near-planar center
  makes the sign conformer noise, and charged or radical P centers are
  excluded, since the lone-pair-as-fourth-vertex model does not describe
  their geometry. A trivalent P left unspecified is enumerated by RDKit, so
  what the user sees depends on what else the molecule carries. When the P is
  the only stereo element (e.g. `CCP(C)CCC`) the two epimers are enantiomers
  and the existing enantiomer filter keeps one of them, so the output is a
  single compound as before. When the molecule has another stereocenter (e.g.
  `C[C@H](O)P(C)CCC`) they are diastereomers, both are enumerated and both are
  kept; with `enumerate_isomer=False` the center is not enumerated at all and
  embedding produces conformers of both. In those last two cases the two
  epimers are now distinct species rather than conformers of one, so the
  relative Gibbs energies for that title are withheld with a warning (the
  existing "not all the same compound" guard) rather than subtracted across
  two compounds.
- A stereoisomer that ETKDG cannot embed (for example a geometrically
  impossible fused-ring configuration) used to run unbounded, roughly a minute
  per species serially on the 2026-09-21 bench set, before failing. Every ETKDG
  call now carries a 60 s `EmbedParameters.timeout` (`EMBED_TIMEOUT_S`), and a
  species that embeds nothing gets a single retry with random initial
  coordinates — which recovers strained systems the default initial coordinates
  cannot solve — on whatever the first attempt left of those 60 s, so the two
  attempts together stay inside one cap.
- `calc_spe`, `opt_geometry` and `calc_thermo` each hand-copied the same
  nine-step input setup, and the copies had already drifted: `opt_geometry`
  resolved the GPU device before reading the input file, while the other two
  read the file first, so a bad file there was not refused until after the
  device lookup. The three now share one prologue, in one order, before any
  model is built.
- `check_sdf_format` parsed the input with its own loop and reported an
  unreadable record in wording no other reader used; it now reads through
  the shared record classifier (`classify_records`), reporting a documented
  subset of what it finds.
- A bent stationary point whose coordinates sat inside the linearity window
  (O-C-O at 160-175 degrees, every atom within 0.25 A of the principal axis)
  was projected as linear: the sixth external direction survived as a
  near-zero phantom vibration (below a few tens of cm-1 at the force gate;
  0.05 cm-1 in the exact synthetic fixtures) that the quasi-harmonic floor
  raised to 100 cm-1 (`N_raised_modes=1`, no warning) while the rotational
  term stayed linear, moving *G* by 0.06-0.47 kcal/mol against the nonlinear
  treatment for quasi-linear species an NNP renders bent. The Hessian is now
  consulted: when the curvature along the rotation about the near-axis is
  negligible against the smallest nonlinear vibration (below 5 percent in
  eigenvalue space), the phantom is dropped and the molecule gets `3N-6`
  modes; it also gets the nonlinear rotor when its smallest moment of inertia
  is above the classical floor `h^2 / (8 pi^3 k T)`
  (`Thermo_linearity="bent_reclassified_nonlinear"`) and keeps the linear
  rotor below it, where the classical nonlinear formula's overshoot is zero
  at the floor by construction and grows without bound below it -- +1.0
  kcal/mol at 179 degrees, +2.4 at 179.9 for CO2 at 298 K
  (`"bent_quasilinear_linear_rotor"`). *H* and *S* step by RT/2 and R/2 at
  that same floor while *G* stays continuous, so an `H_hartree` jump across a
  set of records straddling it is the convention, not a bug. A warning names
  the molecule either way, and a second warning flags the marginal band where
  the test did not fire but the near-axis curvature was within a factor of
  two in eigenvalue space (1.4 in frequency) of the softest vibration. With
  the floor off the phantom was worth about 5 kcal/mol; with it on, up to
  0.5. A truly linear molecule left a few degrees off axis by the optimizer
  is unaffected.
- The optimizer benchmark's `--compare` outcome gate was a single 1e-4 eV,
  below every engine's measured run-to-run spread, so two runs of identical
  code could not pass it. The gate is now one value per engine, set from the
  converged-energy spread measured across batch arrangements on one card
  (`benchmarks/results-notes/2026-10-05-batch-noise.md`): 2e-2 eV for
  AIMNet2, 1e-2 eV for ANI2xt, 5e-2 eV for ANI2x. Engine names are validated
  before any benchmark run is spent.
- The padding-invariance test budgets and the comment justifying
  `DEFAULT_DUPLICATE_ENERGY_TOL` rested on asserted float32 figures that
  disagreed with each other by 10x; both now rest on a measurement
  (`benchmarks/measure_batch_noise.py`, with the note and raw results beside
  it). The tolerance stays 0.01 eV; the note states the measured margins,
  including that ANI2x's float32 total energy can leave two copies of one
  minimum both surviving dedup for large molecules. `usage.rst` documents
  `memory` as the reproducibility knob: with it unset on a GPU the free
  memory is sampled once per run, so the sub-batch composition, and energies
  at the measured noise level, can differ between runs on a shared card. The
  ANI2xt docstring no longer quotes a ~4e-3 eV float32 precision cap that
  belongs to ANI2x.
- A molecule whose energy became non-finite mid-optimization aborted its
  whole bucket with exit 5; such a molecule is now written `Converged=False`
  with a new `Optimization_failed="non_finite_energy"` SD property and a
  warning naming it, while the rest of its bucket finishes normally (WS6,
  R38). `calc_spe` (the `auto3d energy` / exit-5 path) is unchanged — it
  still raises on a non-finite energy.
- `calc_thermo` now refuses a non-positive temperature with a clear
  `ConfigurationError` (`do_mol_thermo` and `project_vibrations` raise it
  directly; a per-record `mol_info_func` returning one is caught before the
  relaxation and marks the record `Thermo_failed` instead of dividing by zero
  or an ill-defined classical entropy deep inside the calculation).
- Conformer embedding's worker count now reads the process's CPU affinity
  mask (`os.sched_getaffinity`, falling back to `os.cpu_count()` where the
  affinity API is unavailable) instead of the machine's total core count, so
  a run confined to a cgroup/cpuset cap no longer oversubscribes the cores it
  was actually given.
- The benchmarks' environment record names a CPU-only run explicitly
  (`"CPU-ONLY"`): a run that asked for the CPU on a box that also has a GPU
  used to be recorded with GPU 0's identity and capability, because the
  record checked only whether CUDA was available. The noise-measurement and
  optimizer benchmarks pass their device through; the bucket-policy benchmark
  refuses a non-CUDA device and now records the card it actually used.
- The 3.0.0 and 3.1.0 sections of this file were corrected in place: the ORCA
  mass-convention default (standard atomic weights, not most-abundant-isotope,
  unless `!Mass2016` is requested) and the "4.0" wording for releases that
  shipped as 3.0.0 and 3.1.0.

### Changed
- `auto3d --help` no longer imports torch/rdkit (measured ~2.4 s → ~0.1 s);
  `engines/models/policy.py` defers both, and an import-boundary test pins it.
- The `aimnet2-nse` CLI description no longer claims spin-state control that
  Auto3D does not yet expose (multiplicity is not threaded to models).
- `ProgressEvent` is importable from the top-level `Auto3D` package and
  documented in the API reference.
- **conda-recipe/meta.yaml**: Dropped `aimnet` from run requirements (it
  depends on pip-only `nvalchemi-toolkit-ops` and cannot be packaged for
  conda-forge); added `torchani` and `ase` as run dependencies instead (both
  required for ANI2x/ANI2xt engines and ASE thermochemistry APIs to work out
  of the box). Dropped `pip check` from test commands (it would flag the
  intentional absence of `aimnet`, not a bug). Users wanting AIMNet2 should
  install it with `pip install aimnet` in the same environment.
- Records containing a dummy atom (atomic number 0, an R-group placeholder)
  are skipped with a warning at every record seam: input validation warns up
  front, the isomer engines and the embedder skip the species,
  `iter_conformer_records` skips the record, `calc_thermo` keeps it marked
  `Thermo_failed="dummy_atoms"`, and reconciliation reports the species
  (exit 6). `smiles2smi` (the `smiles2mols` input path) also skips a
  dummy-atom SMILES with a warning before minting an ID, instead of minting
  an empty ID that failed validation with a misleading message. A record
  reaching the optimizer through an SDF seam used to be scored with AIMNet2's
  padding embedding; one reaching it from a SMILES input disappeared silently
  in clash relief instead, since neither MMFF nor UFF can type atom `*`.
- `calc_thermo` now runs the engine-support check on the filtered records,
  matching `calc_spe` and `opt_geometry`, so a dummy record under
  ANI2x/ANI2xt no longer refuses the whole file.
- The connectivity check now logs an element with no reference radius once
  per element instead of silently skipping its pairs. Once per element per
  worker process, so a chunked run can name the same element more than once.
- Conformer embedding runs in parallel worker processes by default
  (`use_parallel_embedding=True`); `parallel_workers=None` resolves to
  min(cores // threads per worker, species after stereoisomer enumeration and
  enantiomer removal, 32), dividing by the per-worker RDKit thread count so one
  worker per core does not oversubscribe the box, while an explicit integer is
  honored as given. Pass `--no-parallel-embedding` /
  `use_parallel_embedding=False` for the serial path, which also remains the
  path for inputs below `parallel_embedding_threshold`. The pool's workers die
  with their parent, so a killed or OOM-reaped run no longer leaves processes
  burning cores on ETKDG; a species a worker refuses (an unparseable SMILES, a
  dummy atom) now reports its reason once in the run log, instead of twice on
  raw stderr and never in the log; and serial and parallel embedding produce
  byte-identical output, so the switch is a performance choice only.
  `smiles2mols` is the exception, and now says so in its signature: it ignores
  `use_parallel_embedding` and takes `smiles2mols(..., parallel_embedding=True)`
  as its opt-in, because parallel embedding spawns worker processes that
  re-import the calling script and only the caller knows whether theirs keeps
  its work behind an `if __name__ == "__main__":` guard. A broken worker pool
  carries a note telling the user to add that guard or pass
  `use_parallel_embedding=False`. Every ETKDG call (SMILES and SDF isomer
  engines, serial and parallel) is capped at `EMBED_TIMEOUT_S` (60 s), and the
  random-coordinates retry runs on what the first attempt left of that cap
  rather than on a fresh copy of it, so the two attempts together honor it.
- `pad_from_mols` returns a `PaddedBatch` named tuple; tuple unpacking is
  unchanged, and the four fields are also reachable as `.coords`, `.species`,
  `.charges` and `.atom_mask`, alongside `.n_mols` and a `.sub()` method for
  taking a sub-batch. `.sub()` accepts a slice, a bool tensor or an index
  tensor over the molecule axis, and raises `TypeError` for a scalar index.
  `AIMNet2Adapter.forward` now raises `ValueError` for a batch of two or more
  molecules passed without `atom_mask` when a species slot equals the padding
  value, instead of scoring that slot as a real atom; an unpadded batch may
  still omit the mask.
- `optim_rank_wrapper` now takes the absolute `OptimizationConfig` as its own
  argument instead of rebuilding it from `Auto3DOptions` once per chunk
  (internal signature, not part of the public API).
  `Auto3DOptions.to_optimization_config()` now requires the keyword
  `batchsize_atoms` as an absolute atom count; the options field of the same
  name stays a per-gigabyte figure. A caller building its own
  `OptimizationConfig` this way restores the previous behavior with
  `options.to_optimization_config(batchsize_atoms=options.batchsize_atoms)`;
  passing a memory-scaled count instead matches what `main()` does. A
  non-positive or non-integer value raises `ConfigurationError`.
- `smiles2mols` now scales `batchsize_atoms` per gigabyte of memory the way
  `main()` does, instead of reading it as an absolute atom count; on a GPU
  run with no explicit `memory` it therefore queries the device memory once
  (the same `nvidia-smi` call `main()` always made) and logs the scaled batch
  size at INFO. `opt_geometry` remains the only entry point that reads
  `batchsize_atoms` as an absolute count.
- The `auto3d energy`, `optimize` and `thermo` commands no longer run their
  own engine-name and GPU checks; the shared setup in `calc_spe`,
  `opt_geometry` and `calc_thermo` does, with the same exit codes (2 for a
  bad engine name, 4 for a GPU request without CUDA). One precedence
  changes: on a machine without `ase`, `auto3d thermo` now reports the
  missing dependency (exit 3) before a bad engine name or a GPU request
  without CUDA.
- `Thermo_convention` now names the standard state and the mass convention
  alongside the vibrational treatment:
  `"RRHO+quasiharmonic(100cm-1); 1 atm; most-abundant-isotope masses"`
  (`"RRHO; ..."` with the floor off; `"...; isotope-labeled masses"` when a
  record's atoms carry an RDKit isotope label). The first token is
  unchanged, so a consumer testing `startswith("RRHO")` is unaffected; one
  comparing the whole string must update.
- Every record that reaches the thermochemistry also carries
  `Symmetry_number` (the rotational symmetry number actually used: the
  record's `symmetry_number` property when it is a valid integer in 1-60,
  else 1), `Thermo_standard_state` (`"1 atm"`), and `Thermo_linearity`
  (`"monatomic"`, `"linear"`, `"nonlinear"`,
  `"bent_reclassified_nonlinear"`, or `"bent_quasilinear_linear_rotor"`).
  The sigma=1 default and the `symmetry_number` input property are now
  documented in the usage guide next to the thermo properties.
- `calculate_conformer_count` now counts rotatable bonds on the heavy-atom
  graph (`Chem.RemoveAllHs`) instead of whatever hydrogen state its input
  happened to carry. With explicit hydrogens, RDKit's
  `CalcNumRotatableBonds` also counts C-O-H / C-N-H torsions, which heavy-atom
  symmetry pruning collapses to one orientation per skeleton anyway (see
  `Auto3D.domain.embedding.embed_params`), so the larger with-H request
  bought more ETKDG attempts, not more rotamers. Molecules with hydroxyl or
  amine groups now request a smaller conformer pool: glycerol
  (`OCC(O)CO`) requests 52 conformers instead of 238, and keeps the same 9
  after pruning either way — under both RDKit 2025.09.6 and 2026.9.1;
  alpha-D-glucopyranose (`C([C@@H]1[C@H]([C@@H]([C@H]([C@H](O1)O)O)O)O)O`)
  requests 16 instead of 321 and keeps 12 of 16 / 69 of 321 under RDKit
  2025.09.6, 14 of 16 / 83 of 321 under 2026.9.1 — the installed RDKit moves
  how many survive pruning, not which request is smaller (both measured with
  `CONFORMER_RANDOM_SEED`, `pruneRmsThresh=0.3`, `useSymmetryForPruning=True`;
  see `benchmarks/results-notes/2026-10-09-rdkit-2026-09-kept-counts.md`).
  Pass `max_confs` for a larger pool.
- The optimizer's size buckets are wider: `BUCKET_SIZE_FACTOR` (the atom-count
  spread within one bucket) is now 4.0, not 1.25 — the 3.1.x value assumed
  serial size buckets saved wall clock by skipping padded-atom compute, but
  the production path is launch-bound at every batch size it reaches instead
  (perf review 2026-09-21, M2/M4), so splitting cost wall clock rather than
  saving it. Measured end to end on the production path, one NVIDIA L40S
  (`benchmarks/results-notes/2026-10-09-bucket-policy.md`): the
  production-path optimization of 240 conformers took 33.9 s in seven size
  buckets and 8.1 s as one bucket for AIMNet2, 21.0 s and 5.1 s for ANI2xt;
  converged counts and per-molecule minima unchanged within the per-engine
  gate; 3 and 4 conformers of 240 settled in a neighboring minimum under the
  other policy. `BUCKET_MAX_COUNT` (1024) is unchanged.
- The model adapter's consumer half -- `forward`, `energy` and `to_species` --
  is now documented in `docs/source/api.rst` as public and frozen for callers
  of `create_model` (decision D4), and a new `ModelAdapter` member is always
  supplied by `BaseModelAdapter`, never required of an implementer. The four
  in-tree adapters' `forward` tails collapsed into one shared template on
  `BaseModelAdapter`; each backend now supplies only its own energy graph
  (`_energy_graph`, plus `_model_inputs` for a float32 backend), except
  `AIMNet2Adapter`, which still overrides `forward` wholesale (it computes
  forces itself) and supplies its own one-line `_energy_graph`. A subclass
  that supplies neither `forward` nor `_energy_graph`, itself or through a
  parent, is now refused with a `TypeError` at class definition, rather than
  constructing successfully and failing later on its first real call.
  Energies and forces are unchanged.

## [3.1.1] - 2026-08-27

### Added
- Missing `aimnet` now reports as a `DependencyError` (CLI exit 3) with an
  install hint (`pip install aimnet`), from every entry point — CLI, `main()`,
  `smiles2mols()`, `calc_spe`, ASE geometry/thermo, and direct
  `AIMNet2Adapter` construction — instead of a raw `ModuleNotFoundError`.
  `import Auto3D`, the ANI2x/ANI2xt engines, custom NNP paths, and
  `auto3d models info` all work without aimnet installed
  (`Auto3D.engines.models.availability.require_aimnet`).
- CI job `no-aimnet` that proves the package imports, collects, and runs the
  ANI2xt engine in an environment without aimnet — the environment the
  conda-forge package creates.

## [3.1.0] - 2026-08-21

> ### ⚠️ This minor release contains breaking changes
>
> Read this before upgrading. Strict semantic versioning would have made these
> a major release; they ship in 3.1.0 instead, so a `>=3.0,<4` or `~=3.0` pin
> **will** pick them up automatically.
>
> The two that will reach the most code:
>
> 1. **Every module moved into a layer directory.** `Auto3D.exceptions` is now
>    `Auto3D.foundation.exceptions`, `Auto3D.SPE` is `Auto3D.entry.SPE`, and so
>    on for every module path. **The top-level API is unaffected** — `from
>    Auto3D import main, smiles2mols, Auto3DOptions, calc_spe, calc_thermo,
>    opt_geometry, create_model, ...` all still work, so code that imports from
>    `Auto3D` directly needs no change. Code that reaches into submodules does.
> 2. **`Auto3D.isomer_engine` no longer exists**, split into
>    `Auto3D.engines.isomers.{rdkit_smi,rdkit_sdf,omega,tautomers}`.
>
> There are **no compatibility shims** for either: a shim would give every moved
> name two supported spellings. Pin `Auto3D==3.0.0` if you need the old paths
> while you migrate. The tables below give the full before/after for each.

### Breaking Changes

- **Every module now lives in a layer directory. All public import paths
  change.** The package is organized into the six layers its dependency rules
  were already enforcing, so a module's directory *is* its layer:

  | layer | directory | holds |
  |---|---|---|
  | presentation | `Auto3D/presentation/` | `cli/`, `auto3Dcli` |
  | entry | `Auto3D/entry/` | `auto3D`, `SPE`, `ASE/`, `tautomer` |
  | orchestration | `Auto3D/orchestration/` | `workflow`, `workflow_workers`, `chunk_manager`, `job_layout`, `processors`, `pipeline/` |
  | engines | `Auto3D/engines/` | `models/`, `model_factory`, `isomers/`, `batch_opt/` |
  | domain | `Auto3D/domain/` | `ranking`, `filtering`, `embedding`, `clash_relief`, `id_mapping` |
  | foundation | `Auto3D/foundation/` | `config`, `constants`, `exceptions`, `registry`, `results`, `torch_config`, `utils/` |

  **The top-level API is unaffected.** `from Auto3D import main, smiles2mols,
  Auto3DOptions, calc_spe, calc_thermo, opt_geometry, create_model, ...` all
  still work — the package root re-exports them lazily and its contents did not
  change. If you import from `Auto3D` directly, nothing breaks.

  What changes is every *module* path:

  | before | after |
  |---|---|
  | `from Auto3D.exceptions import ConfigurationError` | `from Auto3D.foundation.exceptions import ConfigurationError` |
  | `from Auto3D.config import Auto3DOptions` | `from Auto3D.foundation.config import Auto3DOptions` |
  | `from Auto3D.results import WorkflowResult` | `from Auto3D.foundation.results import WorkflowResult` |
  | `from Auto3D.auto3D import main, smiles2mols` | `from Auto3D.entry.auto3D import main, smiles2mols` |
  | `from Auto3D.SPE import calc_spe` | `from Auto3D.entry.SPE import calc_spe` |
  | `from Auto3D.ASE.thermo import calc_thermo` | `from Auto3D.entry.ASE.thermo import calc_thermo` |
  | `from Auto3D.ASE.geometry import opt_geometry` | `from Auto3D.entry.ASE.geometry import opt_geometry` |
  | `from Auto3D.tautomer import get_stable_tautomers` | `from Auto3D.entry.tautomer import get_stable_tautomers` |
  | `from Auto3D.model_factory import create_model` | `from Auto3D.engines.model_factory import create_model` |
  | `from Auto3D.models.contract import CustomNNP` | `from Auto3D.engines.models.contract import CustomNNP` |
  | `from Auto3D.isomers import IsomerEngineFactory` | `from Auto3D.engines.isomers import IsomerEngineFactory` |

  **The exception classes are the ones most likely to be in your code.** All
  eight (`Auto3DError`, `ConfigurationError`, `InputValidationError`,
  `ModelError`, `ModelLoadError`, `NumericalError`, `OptimizationError`,
  `FileFormatError`, `GPUError`) moved to `Auto3D.foundation.exceptions`. A
  downstream `except` clause importing them by module path needs updating; one
  importing them from `Auto3D` does not.

  **No compatibility shims.** A shim would give every moved name two supported
  spellings, which is the rule the package barrels already state.

  What this buys: the layer map in `tests/test_layer_boundaries.py` was a
  per-module prefix list that had to be edited on every move and could go stale
  in both directions — a module in no layer, and a layer prefix naming no module.
  It is now derived from the directory names, and the only thing still declared
  is the *order* of the layers, which is the one fact a directory name cannot
  carry.

- **`Auto3D.cli.results.WorkflowResults` is now `RunSummary`.** It was one
  trailing `s` away from `Auto3D.results.WorkflowResult`, which is a different
  kind of thing entirely — `main()`'s return value, a `str` subclass that *is*
  the output SDF path — living in a module also called `results.py`. Nothing
  converted between them; they were never related types, so importing either
  into a file holding the other read as a typo in both directions.

  | before | after |
  |---|---|
  | `from Auto3D.cli.results import WorkflowResults` | `from Auto3D.cli.results import RunSummary` |

  `Auto3D.results.WorkflowResult` — the one the Python API returns — is
  **unchanged**. Only the CLI's display payload was renamed, and it is named for
  what it is (the summary printed after a run) rather than for where it came
  from. A test now rejects *any* pair of class names differing only by a trailing
  `s`, so this shape cannot come back under different names.

- **`Auto3D.isomer_engine` is gone; each backend has its own module.** The
  760-line flat module is split along the axis the factory already dispatches
  on, so every registry engine name now maps to exactly one file.

  | before | after |
  |---|---|
  | `from Auto3D.isomer_engine import RDKitIsomer` | `from Auto3D.isomers.rdkit_smi import RDKitIsomer` |
  | `from Auto3D.isomer_engine import RDKitSdfIsomer` | `from Auto3D.isomers.rdkit_sdf import RDKitSdfIsomer` |
  | `from Auto3D.isomer_engine import oe_isomer, oe_flipper` | `from Auto3D.isomers.omega import oe_isomer, oe_flipper` |
  | `from Auto3D.isomer_engine import RDKitOrOEChemTautomerEngine` | `from Auto3D.isomers.tautomers import RDKitOrOEChemTautomerEngine` |

  **No shim module.** A re-export would give every one of these names two
  supported spellings, which is the rule `Auto3D/isomers/__init__.py` exists to
  state. `Auto3D.isomers.IsomerEngineFactory` — the documented path in
  `docs/source/api.rst`, and the one production code uses — is unchanged, so a
  caller who went through the factory is unaffected.

  The **logger names change with the modules**, which matters to anyone
  asserting on them or filtering them: `Auto3D.isomer_engine` becomes
  `Auto3D.isomers.rdkit_smi`, `.rdkit_sdf`, `.omega` or `.tautomers`.

- **An unknown isomer engine name raises `ConfigurationError`, not `ValueError`.**
  `IsomerEngineFactory.create("bogus", ...)` used to raise a bare `ValueError`
  with its own hand-written wording. The lookup now goes through the shared
  backend registry, so it reports the same exception type as every other bad
  backend name — which the CLI maps to exit 2 with a hint rather than exit 1 as
  an unexpected error. The message also enumerates the alternatives, which the
  old one did inconsistently.

- **`Auto3D.cli.config_schema.CLIConfig` is gone. There is one configuration
  class.** It declared 27 of `Auto3DOptions`' 28 fields a second time, and a
  708-line parity suite existed to keep the two in step. `build_cli_config`,
  `load_yaml_config` and `merge_configs` all return `Auto3DOptions` now, so
  `config.to_auto3d_options()` has nothing left to convert and is removed.

  | before | after |
  |---|---|
  | `CLIConfig(path=Path("in.smi"), k=1)` | `build_cli_config(path="in.smi", k=1)` |
  | `config.to_auto3d_options()` | the config already *is* an `Auto3DOptions` |
  | `config.to_auto3d_options()` refusing a path-less config | `require_input_path(config)` |

  `Auto3DOptions` absorbed what only `CLIConfig` could do: it accepts a
  `pathlib.Path` for `path` and stores a string, parses `gpu_idx` from `"0"`,
  `"0,1"` or `[0, 1]`, and normalizes the three built-in engine names to their
  canonical spelling (`ani2x` → `ANI2x`) at construction rather than on the way
  across.

  **Engine-name resolution deliberately did not move onto the model.**
  `resolve_engine_name` lives in `Auto3D.models`, so a validator would point the
  foundation layer at the engine layer, and would run a registry lookup on every
  construction — including the pickled reconstruction inside each spawned
  worker. It runs at the CLI boundary instead, where its value always was:
  refusing a typo while the user is still looking at their terminal. The
  principle, in one line: **the config validates values, not resolvability.**

  One loss worth naming: `CLIConfig`'s `Literal["rdkit", "oechem"]` annotations
  are gone, so mypy no longer sees those as types. `ENGINE_CHOICES` and the
  model validator are the surviving guard, and they are checked at runtime on
  every entry point rather than only where a type checker was run.

- **`Auto3DOptions` is a pydantic model, and "not specified" is `None`.** Three
  changes to how the options object is built, none of them silent:

  | before | after |
  |---|---|
  | `Auto3DOptions("in.smi", k=5)` | `Auto3DOptions(path="in.smi", k=5)` |
  | `Auto3DOptions(k=False)` — "not specified" | `Auto3DOptions(k=None)`, or omit it |
  | `dataclasses.replace(config, k=1)` | `config.replace(k=1)` |

  Construction is **keyword-only**, as pydantic requires. `False` is refused
  outright on `k`, `window`, `memory` and `max_confs` rather than coerced:
  `bool` is an `int` subclass, so accepting it would report `k must be >= 1,
  got 0` — a bound the caller never went near. The error names `None` as the
  replacement. `memory` and `max_confs` already meant `None`; this makes all
  four agree, which is what let the CLI schema's `False`→`None` translation be
  deleted. The shipped `docs/legacy-v2/parameters.yaml` set `window: False` and
  is updated.

  **Every construction failure is now a `ConfigurationError`**, including a
  wrong *type* and an unknown key, which previously raised
  `pydantic.ValidationError` and `TypeError` respectively. The CLI maps
  `ConfigurationError` to exit 2 with a hint and anything else to exit 1 as an
  unexpected error, so one kind of mistake now gets one exit code from every
  entry point.

  **Numeric strings are accepted** where they were previously refused:
  `threshold="0.3"` parses to `0.3`. YAML hands every scalar over as text, so
  refusing it refused valid config files. `threshold="not-a-number"` still
  raises.

  `Auto3DOptions.replace()` is the replacement for `dataclasses.replace`, and
  is deliberately not a synonym for pydantic's `model_copy(update=...)` — that
  skips validators, which would have made every copied config unchecked.

  `CLIConfig` still exists; collapsing the two into one class is the second half
  of this work.

- **`Auto3D.utils.validation` is gone, split in two.** The module mixed two
  unrelated jobs — asking whether a model can run here, and parsing what the
  caller supplied — which is why a leaf helper package ended up reaching into
  the model layer.

  | before | after |
  |---|---|
  | `from Auto3D.utils.validation import check_gpu_requested` | `from Auto3D.models.policy import check_gpu_requested` |
  | `from Auto3D.utils.validation import check_engine_supports_molecules` | `from Auto3D.models.policy import check_engine_supports_molecules` |
  | `from Auto3D.utils.validation import check_input` | `from Auto3D.pipeline.input_checks import check_input` |
  | `from Auto3D.utils.validation import check_valid_configuration` | `from Auto3D.pipeline.input_checks import check_valid_configuration` |
  | `from Auto3D.utils.validation import check_smi_format` | `from Auto3D.pipeline.input_checks import check_smi_format` |
  | `from Auto3D.utils.validation import check_sdf_format` | `from Auto3D.pipeline.input_checks import check_sdf_format` |

  `Auto3D.pipeline` is a new package. None of these names were in
  `docs/source/api.rst`, so no documented API changed.

  **`Auto3D.utils` is now a true leaf**: nothing under it imports
  `Auto3D.models`, or anything else above `constants` and `exceptions`. The two
  imports that broke that were written at function scope specifically to dodge
  an import cycle; from `pipeline/`, which sits above the model layer, they are
  ordinary module-scope imports.

  The new module is `input_checks`, not `preflight` as originally sketched:
  `models/preflight.py` already exists and resolves a model *name* before
  forking, and two modules called preflight doing different jobs is the
  near-identical-name problem this codebase has been bitten by before.

- **`Auto3D.batch_opt.ANI2xt_no_rep` is now `Auto3D.models.ani2xt`.** The module
  defines the ANI2xt network and loads `models/ani2xt_no_repulsion.pt`, so it
  lived one package away from both the weights it reads and the adapter that
  builds it. There is no alias: import from the new path.

  | before | after |
  |---|---|
  | `from Auto3D.batch_opt.ANI2xt_no_rep import ANI2xt` | `from Auto3D.models.ani2xt import ANI2xt` |

  This removes the package's last mutual dependency. `models/adapter.py` had to
  import `batch_opt` from *inside* a method, with a comment explaining that
  promoting the import would create a cycle at package-import time. That comment
  had been false since 3.0.0 stopped `Auto3D/__init__.py` eagerly importing the
  module, and the import is now at module scope where it belongs.

  Two things went with the move. The checkpoint path was built by walking up two
  directories and back down into `models/`, which resolved only because both
  packages sit one level under `Auto3D/`; it is now relative to the module's own
  directory. And the module took its Hartree→eV factor from `utils.energy`,
  which is a re-export of `constants.HARTREE_TO_EV` — it now reads the constant
  directly, so `models` does not depend on `utils` at all.

- **The thermochemistry path takes a `ModelAdapter` instead of a model plus a
  name string.** 3.0.0 made `model_name` a *required* keyword on `Calculator`
  and `mol2aimnet_input` because omitting it silently ran the wrong species
  convention. This removes the parameter entirely: the adapter carries the
  convention as a member, so there is nothing left to dispatch on.

  | before | after |
  |---|---|
  | `Calculator(model, charge=0, model_name="ANI2xt")` | `Calculator(adapter, charge=0)` |
  | `mol2aimnet_input(mol, device, model_name="ANI2xt")` | `mol2aimnet_input(mol, device, adapter=adapter)` |
  | `vib_hessian(mol, calc, model, device, model_name=...)` | `vib_hessian(mol, calc, adapter, device)` |
  | `do_mol_thermo(mol, atoms, model, device, ..., model_name=...)` | `do_mol_thermo(mol, atoms, adapter, device, ...)` |

  Build the adapter with `Auto3D.model_factory.create_model(name, device)`.
  `Calculator.model` is now `Calculator.adapter`, and `Calculator.model_name` is
  gone; passing a non-adapter raises `TypeError`.

  **Removed:** `Auto3D.ASE.thermo.aimnet_hessian_helper` — a fifth
  model-calling convention with per-engine argument order and its own
  Hartree→eV conversion; `Auto3D.models.species.to_model_species` (use
  `ModelAdapter.to_species`, or `to_ani2xt_species` directly);
  `Auto3D.models.adapter.AIMNet2Adapter.calculator`, which existed so callers
  could reach past the adapter.

  `_load_hessian_model` now returns a `ModelAdapter` from every branch rather
  than either a bare `nn.Module` or an `AIMNet2Calculator`.

  **`ModelAdapter` gains a required member**, `analytic_hessian(coords, species,
  charges) -> Tensor | None`. `BaseModelAdapter` supplies a `None` default, which
  means "no analytic Hessian — differentiate `energy` instead", and
  `AIMNet2Adapter` overrides it. A structural implementation that does not
  subclass `BaseModelAdapter` must provide it.

  `CustomNNP`, the public custom-NNP contract, is unchanged.

- **`Auto3D.isomer_engine.rd_isomer` and `.rd_isomer_sdf` are removed.** 2.x
  aliases for `RDKitIsomer` and `RDKitSdfIsomer`; `rd_isomer_sdf` had no
  importers and `rd_isomer` had one, in Auto3D's own tests. Neither was
  documented.

### Added

- **`G_rel(kcal/mol)` on a `calc_thermo` output, opt-in** — Gibbs free energy
  relative to the lowest-*G* conformer of the same molecule. Request it with
  `--relative-gibbs` or `calc_thermo(..., relative_gibbs=True)`.

  Opt-in on purpose. The number is free once thermochemistry has run, but it is
  the entry point to the path that is not: obtaining a Δ*G* at all costs a
  Hessian per conformer, and a default that quietly depends on one turns the
  cheap path expensive.

- **`ConformerRanker(..., rank_by=RANK_BY_GIBBS)` selects on Gibbs free energy.**
  Also opt-in, and for the same reason: the default stays `RANK_BY_ELECTRONIC`,
  so the ordinary pipeline never depends on a thermochemistry run. Ranking a
  file with no `G_hartree` on this basis is refused with a message pointing at
  `calc_thermo`.

  The energy window is measured on whichever basis is selected, and the
  published relative energy is named for it — `G_rel(kcal/mol)` rather than
  `E_rel(kcal/mol)`. Duplicate detection is deliberately *not* switched:
  whether two records are the same structure is a question about geometry and
  electronic energy, not about which is favoured at temperature.

  This is the quantity conformer populations are built from: a Boltzmann weight
  goes as `exp(-ΔG/RT)`, and at 298 K `RT` is 0.59 kcal/mol while conformer
  differences in zero-point energy and vibrational entropy run 0.3–1 kcal/mol.
  Populations taken from the electronic `E_rel(kcal/mol)` are wrong by a factor
  of a few in exactly the regime anyone computes them for.

  Its reference is chosen independently of `E_rel(kcal/mol)`'s: once ZPE and
  *S*<sub>vib</sub> enter, the lowest-*G* conformer need not be the lowest-*E*
  one. That is ordinary chemistry, not an inconsistency.

  Withheld, rather than guessed, for any molecule whose conformers were
  evaluated at more than one temperature. `calc_thermo`'s `mol_info_func`
  returns a temperature per record, and *G*(*T*) carries a `-T·S` term — a
  difference taken across two temperatures is a thermal term, not a
  conformational preference, and for a druglike molecule it is tens of
  kcal/mol.

- **In-tree conda recipe.** `conda-recipe/meta.yaml` builds 3.0.0 from the
  published PyPI sdist, and `docs/source/howto/conda_build.rst` documents
  building and installing it locally. conda-forge itself remains on 2.3.0 until
  `aimnet` is available as a conda package; the recipe records what blocks the
  feedstock update.

### Changed

- **The package ships a `py.typed` marker.** `Typing :: Typed` was advertised
  without it, so PEP 561 told every downstream type checker to treat the package
  as `Any`. `main`'s `progress_callback` is now typed `Callable[[ProgressEvent],
  None]`, matching what it is actually invoked with.

- **`src/Auto3D/.gitignore` is no longer shipped inside the wheel.** It remains
  in the repository.

- **Single-point energies no longer pay for a backward pass they discard.**
  `SPE.calc_spe` called `forward_batched` and threw the forces away. It now uses
  a new `EnForce_ANI.energy_batched`, which routes through `ModelAdapter.energy`.
  Verified by counting `torch.autograd.grad` calls: the energy path makes none.

  The saving applies to ANI2xt, ANI2x and custom NNPs. `AIMNet2Adapter.energy`
  still goes through `forward`, deliberately: switching to the calculator's
  `forces=False` route changes which of aimnet's internal DFTD3/Coulomb paths
  computes the energy, and asserting the two agree needs a real model on a GPU.
  A test pins the current routing so it cannot change silently.

  Bucketing `pad_from_mols` by molecule size was considered and **not** done. Only
  the ANI engines pay for padded slots at all — AIMNet2 flattens to real atoms
  before the model sees them — and `forward_batched` already caps by atom count,
  so a wide batch costs throughput rather than memory. The reasoning is recorded
  at the call site; if it is worth doing, it is worth measuring first.

- **A custom NNP that returns float64 energies now keeps that precision in
  `calc_spe`.** `forward` ended with a cast back to the input dtype (float32);
  the energy path is dtype-preserving. `E_hartree` changes by ≤ 6e-8 relative
  (~1e-6 kcal/mol at typical magnitudes) for such a model. Every other engine,
  and a custom model returning float32, is bit-identical.

- **`auto3d models info` and `auto3d models list` no longer quote a speed
  ratio.** The `speed` field carried "~35x faster than ANI2x" for all four
  AIMNet2 registry entries, "Moderate" for ANI2x and "Faster than ANI2x" for
  ANI2xt. No benchmark for any of those exists in this repository -- the only
  thing `benchmarks/` measures is eager against compiled -- so the field now
  states what is actually checkable: how many networks the engine evaluates per
  step (ANI2x loads torchani's 8-model ensemble; AIMNet2 and ANI2xt are single
  models), marked "not benchmarked here". `auto3d models list` carried the same
  ranking as a five-star Speed column (AIMNET five, ANI2xt four, ANI2x three);
  that column is now `Networks/step`, showing the count itself. The guides that
  quoted the figure were updated to match. This is the same standard already applied when "~1.25x" was
  removed from the `torch.compile` documentation.

### Fixed

- **A saddle point could be selected as a molecule's most stable conformer.**
  `calc_thermo` writes `Thermo_failed` — `""` for a genuine minimum, otherwise
  `"transition_state"`, `"not_converged"`, or an exception name — and the docs
  tell readers to filter on it. No filter did. A transition state's electronic
  energy can sit below another conformer's minimum, so ranking a thermo output
  could publish a structure that is not a minimum at all as the best conformer.

  Both filter chains now drop it: `filter_conformers` and `ConformerRanker`'s
  `k == 1` fast path, which duplicates the predicate list. Absence of the
  property still means "not filtered on it", exactly as for `Converged` — an
  optimizer output has never carried it.

- **The conformer pool no longer depends on which RDKit is installed.**
  `EmbedMultipleConfs`'s keyword form cannot express `onlyHeavyAtomsForRMS` or
  `useSymmetryForPruning`; they exist only on the parameters object. Both
  default True on RDKit 2025.09 but have not always, and `pyproject.toml`
  floors at `rdkit>=2022.9.5` with no upper bound, so the size of the pool
  `pruneRmsThresh` left behind varied with the installed version.

  All four embed sites now share one `embed_params()` factory built on
  `ETKDGv3()`, which was verified field by field to be exactly the
  parameterization the keyword form applied — a bare `EmbedParameters()` would
  have silently disabled the torsion knowledge ETKDG is named for. A test
  asserts the geometry is bit-identical to the previous call form.

- **The float32 charge contract is now true on every path.** `vib_hessian`
  built `torch.tensor([charge])` — int64 — and `AIMNet2Adapter.analytic_hessian`
  deliberately does not cast, so the *default* engine's analytic Hessian was the
  one place still receiving an int64 charge after the optimizer path was fixed.

- **`torch.compile` opt-in works as documented.** `_try_compile`'s `try/except`
  promised "the original model if compilation fails" and could never deliver
  it: compilation is lazy, so Dynamo/Inductor failures surface at the first
  forward, inside the FIRE loop. It now sets `suppress_errors`, which is the
  mechanism that actually degrades to eager at the point of failure, and the
  dead `hasattr(torch, "compile")` guard is gone.

  `compile_model=True` is also no longer silently dropped for a custom NNP: it
  is honoured for an eager module and warn-and-skipped for a TorchScript
  archive, which is already a compiled graph.

- **A TorchScript custom NNP is now put in eval mode on load.** `load_custom_nnp`
  called `.eval()` only on the eager `torch.load` branch. `torch.jit.save`
  records the module's `training` flag, so a scripted archive saved before its
  author called `.eval()` kept dropout and batchnorm live at inference —
  measured as **4 distinct energies from 5 identical calls**.

  A stochastic energy is one FIRE cannot converge against: the run spends its
  whole step budget, every conformer leaves through the oscillation drop, and
  the record is written `Converged=False`. There is no diagnosis; it is
  indistinguishable from a genuinely floppy molecule.

  **Not covered:** a `torch.jit.trace` archive bakes the training-time branch
  into the graph as a constant, so `.eval()` clears the flag while the recorded
  dropout keeps firing. Call `.eval()` before tracing.

- **`calc_thermo` no longer leaves a stale `E_tot` on the record.** It relaxes
  to `2e-4` eV/Å, 50× tighter than the `0.01` conformer generation uses, so on
  the `main() → calc_thermo` path the geometry essentially always moves. The
  output then carried `E_hartree` for the relaxed geometry beside an `E_tot`
  describing the geometry before it — and `ConformerRanker` and
  `select_tautomers` both read `E_tot`.

  `E_tot` and `E_tot(Hartree)` are now written for the relaxed geometry, through
  `utils/energy.py`, and **`E_rel(kcal/mol)` is recomputed against them** once
  the whole set is in hand. Each record's inherited value is cleared as it is
  processed — `do_mol_thermo` sees one molecule and the quantity is defined
  across a conformer group — and `calc_thermo` restores it in a second pass
  after the loop.

  The second pass is deliberately narrow, because a relative energy is only
  meaningful within one compound:

  - **Successes only.** A saddle point's thermochemistry is not a minimum's, and
    a record that failed the stationary-point gate never reached the relaxation,
    so it still holds the *input* `E_tot` from whatever engine wrote the file.
    Either one as a group member would pollute the comparison; as the reference
    it would shift every other conformer in the group. Failed records now carry
    no relative energy at all.
  - **Grouped on `_Name` verbatim**, not through `ranking.species_id`. That
    helper strips `<isomer>_<conformer>`, and by the time a file is written the
    name has already been stripped once — applying it again is not idempotent
    and would turn `aspirin_analog_3` into `aspirin`, merging compounds that
    merely share a prefix.
  - **Withheld, not guessed**, for a group whose members are not the same
    compound (judged by canonical species key and formal charge) or that has no
    title. Reusing a title across molecules is ordinary in a hand-built SDF, and
    the difference between two compounds' energies looks exactly like a
    conformational preference.

  So the property present on a record now means "this took part in a valid
  comparison".

  **What changes:** every `calc_thermo` output. `E_tot` moves to the relaxed
  geometry's energy; a thermo run on an SDF that never had `E_tot` now gains it
  (and `E_tot(Hartree)`); `E_rel(kcal/mol)` is recomputed on successes and
  removed from failures. Note that a partially-failed run can still mix levels
  of theory under `E_tot` — failures keep the input value while successes carry
  `calc_thermo`'s. Filter on `Thermo_failed == ""` before comparing `E_tot`
  across a thermo output; `E_rel(kcal/mol)` already enforces that filter by
  construction.

- **A single-point energy no longer holds every sub-batch's autograd graph.**
  `energy_batched` accumulated graph-connected results until the final `cat`, so
  the sub-batching that exists to bound memory did not — and the OOM retry had
  nothing to free, since `empty_cache()` cannot release referenced blocks. Each
  sub-batch is now detached as it completes. `energy_batched` therefore returns a
  **detached** tensor; a caller needing gradients must use `ModelAdapter.energy`
  directly, as the Hessian path does. No reported number changes.

- **Molecular charges reach the optimizer as float32.** `ensemble_opt` re-cast to
  `torch.long` one frame after `pad_from_mols` deliberately built float32. No
  shipped path changed its numbers — formal charges are integral and the
  adapters cast on arrival — but a direct `ensemble_opt` caller passing a
  non-integral charge was truncated toward zero in silence. `ASE/thermo.py`'s
  Hessian path still builds an int64 charge, so the float32 contract is not yet
  true everywhere.

- **`auto3d models list` no longer claims an unprobed dependency is available**,
  and no longer dies when one raises on import. The probe special-cased
  `torchani` and returned an unconditional "Available" for any other name; a
  CUDA-linked package raising `OSError` now reports as unavailable instead of
  propagating out of the command whose job is to report status.

- **The no-selector error message reads as prose.** It rendered as
  `Append "--k=1" if youonly want one structure per SMILES`.

- `optim_rank_wrapper` no longer accumulates every chunk's ranked molecules into
  a list it returns. It runs only as an `mp.Process` target, so the return value
  was discarded while the list held the whole run's molecules in worker memory.
  It is now annotated `-> None`; an out-of-tree in-process caller gets `None`
  where it got a list, and the structures were already written to disk.

- Roughly thirty tests that could not fail. The recurring shapes, each found
  more than once: an assertion computed from the same source it compares against
  (`Auto3D.__all__` iterated self-referentially, so a *dropped* name was
  undetectable); a disjunct that recomputed its own premise
  (`or c.is_terminal is False`, which held whether or not the code under test
  set anything); a fixture whose before and after states were both empty, so a
  guard's presence made no difference; and a test named for a behavior it never
  checked. Also `test_auto3D_userNNP2`, which instantiates `userNNP1` — the
  eager-model path it appears to cover is untested outside a GPU-gated test.

## [3.0.0] - 2026-08-04

### Breaking Changes

- **Thermochemistry now uses most-abundant-isotope masses, matching Gaussian
  (and ORCA with `!Mass2016`). Every reported `H_hartree`, `S_hartree_per_K` and
  `G_hartree` changes.**

  `mol2atoms` left ASE's per-element default in place for any atom without an
  explicit isotope label, and that default is the IUPAC standard atomic weight —
  the natural-abundance average (C 12.011, Cl 35.45, Br 79.904). Gaussian builds
  thermochemistry on the most abundant isotope instead (12.000, 34.96885,
  78.91834); ORCA's default is standard atomic weights — the same convention
  `mol2atoms` is replacing — unless `!Mass2016` is requested, which switches it
  to the most abundant isotope too. `ASE/thermo.py` already stated that it
  reports G at the same standard state these programs do. The mass convention
  was an undeclared difference from that claim, against Gaussian's default and
  ORCA's `!Mass2016`.

  Mass enters three places at once: the moments of inertia (rotational partition
  function), the mass-weighted Hessian (every frequency, so ZPE and *S*<sub>vib</sub>
  too), and the molecular mass in the translational term. Auto3D now follows the
  QM convention everywhere.

  **Size of the change**, from the translational and rotational terms alone
  (vibrational input held fixed), as *T*Δ*S* at 298.15 K:

  | molecule | Σm average | Σm isotope | *T*Δ*S* (kcal/mol) |
  |---|---|---|---|
  | cyclooctane | 112.216 | 112.125 | −0.0014 |
  | CH₃Cl | 50.485 | 49.992 | −0.0113 |
  | *p*-dichlorobenzene | 146.998 | 145.969 | −0.0134 |
  | CH₂Br₂ | 173.835 | 171.852 | −0.0178 |

  Frequencies shift by up to ~1% on halogen-bearing modes, so the vibrational
  contribution adds to these. The effect is small in absolute terms and grows
  with heavy-halogen content.

  **What stops working:** any comparison against `G_hartree` /
  `S_hartree_per_K` / `H_hartree` values generated by an earlier Auto3D. Cached
  or published thermochemistry from a previous version is no longer bit-comparable
  with new output. **What to do instead:** regenerate. There is deliberately no
  option to keep the old convention — one convention, the one the reference
  programs use.

  An atom carrying an explicit isotope label (`[2H]`, `[13C]`) still gets the
  mass of the isotope it names; the change applies only where no isotope was
  specified.

- **`import Auto3D` no longer imports torch or RDKit, and four attributes are
  gone from the package namespace.** `Auto3D.ANI2xt`, `Auto3D.warnings`,
  `Auto3D.version` and `Auto3D.PackageNotFoundError` were never public API —
  they were leaked into the namespace by three eager optional-dependency probes
  and by module-level imports. All four are removed.

  The probes existed to detect whether an optional engine was installed, but
  probing for ANI2xt reached `batch_opt`, which reached the `utils` barrel,
  which reached `validation`, which imported torch and `models.loading`. So
  importing the package paid for the whole package, plus torch and RDKit,
  before the caller had asked for anything. Every real probe already exists at
  its use site, so nothing was lost by deleting them.

  | | before | after |
  |---|---|---|
  | `import Auto3D` | 1.35 s | 0.031 s |
  | `len(sys.modules)` | 1175 | 154 |
  | torch / RDKit loaded | yes | no |
  | `Auto3D.*` submodules loaded | 20 | 0 |

  **What stops working:** referencing any of those four names through the
  `Auto3D` package object. **What to do instead:** `import warnings` yourself;
  read the version from `Auto3D.__version__`; import optional engines from the
  module that owns them. Documented public names are unaffected and still
  resolve lazily on first access.

- **One model contract, and `batch_opt` no longer imports `model_factory`.**
  `optimizing` used to resolve a model name itself; it now takes a built adapter,
  and everything after `out_f` is keyword-only.

  | before | after |
  |---|---|
  | `optimizing(in_f, out_f, "AIMNET", device, config)` | `optimizing(in_f, out_f, adapter=…, device=…, config=…)` |
  | `pad_from_mols(mols, model_name, device, coord_pad, species_pad)` | `pad_from_mols(mols, adapter, device)` |
  | `from Auto3D.batch_opt.species import …` | `from Auto3D.models.species import …` |
  | `to_model_species(nums, "ANI2xt")` | `to_ani2xt_species(nums)` |
  | `Auto3D.models.adapter.ModelAdapter` | `Auto3D.models.contract.ModelAdapter` |

  Build the adapter **inside** the worker process — an adapter must not cross a
  `spawn` boundary. `ModelAdapter` loses `device` and gains `to_species` and
  `energy`; `Auto3D.model_factory.BaseModelAdapter` is no longer re-exported.
  `Auto3D.models` no longer re-exports `ModelAdapter` either: import it from
  `Auto3D.models.contract`. Re-exporting the *internal* interface one level
  shallower than the public one is the confusion `contract.py` exists to end.

  `CustomNNP` — the *public* custom-NNP contract — is unchanged, and remains
  `forward(species, coords, charges) -> energies`. It does lose
  `@runtime_checkable`: `isinstance` against a Protocol checks only attribute
  presence, so it could not see `Module.forward`'s stub and never told you
  anything the validator wasn't already checking by hand. `isinstance(x, CustomNNP)`
  now raises `TypeError` and points at `validate_custom_nnp`.

- **`opt_steps` below 10 is now refused at construction.** `FIELD_BOUNDS`
  declared a minimum of 1 while `utils/validation.py` hand-wrote `>= 10` in two
  other places — two different minimums for one option. 10 is the correct one:
  `n_steps` only tests all-converged on `istep % 10 == 0`, emits progress on the
  same cadence, and guards its statistics with an explicit `n >= 10`, so below 10
  there is no early exit, no progress and no reporting. FIRE also needs several
  steps to build velocity. `opt_steps < 10` was returning an unconverged
  structure labelled as optimized; loosening the bound to 1 would have accepted
  that, so the stricter value wins.

- **`check_valid_configuration` takes an `Auto3DOptions`** instead of ten keyword
  arguments. It carried a third set of defaults, including a literal
  `opt_steps=2000`, which is exactly how a schema drifts from the one users
  configure. `Auto3DOptions` is now the single source of truth, and engine
  choices live in one `ENGINE_CHOICES` table.

  Also: `tauto_engine` is validated unconditionally rather than only when
  `enumerate_tautomer` is set (the CLI schema already did this, so the two
  disagreed), and `check_input` no longer validates `opt_steps`.

- **`auto3d <config>.yaml` now exits 2, not 1, on a malformed config file.** An
  empty file, a non-mapping top level, or a YAML syntax error raised through the
  generic handler as exit 1 "Unexpected Error", while the same file through
  `auto3d run -c` gave exit 2 `ConfigurationError`. The legacy path now uses the
  same loader, so a script gating on exit 2 gets the same answer from both. The
  startup banner also moved after validation, so an unrunnable config is no
  longer announced as running.

- **`from Auto3D.utils import <name>` no longer resolves for 41 names, and
  `utils/chemistry.py` and `utils/file_ops.py` are gone.** `Auto3D/utils/__init__.py`
  re-exported 41 names drawn from five of its eight modules, so three modules had
  no way in and the same function was reachable by two different paths in sibling
  files. It is now docstring-only. The two largest modules — 849 and 580 lines,
  each holding several unrelated responsibilities — were split.

  Import each name from the module that now defines it:

  | new home | names |
  |---|---|
  | `Auto3D.constants` | `EV_TO_KCAL_PER_MOL`, `HARTREE_TO_EV`, `HARTREE_TO_KCAL_PER_MOL` |
  | `Auto3D.utils.energy` | `ev2kcalpermol`, `hartree2ev`, `hartree2kcalpermol` |
  | `Auto3D.utils.connectivity` | `amend_mol`, `check_connectivity`, `get_mol_connectivity` |
  | `Auto3D.utils.geometry` | `get_rmsd`, `min_pairwise_distance` |
  | `Auto3D.utils.molprops` | `get_mol_charge` |
  | `Auto3D.utils.smi_io` | `combine_smi`, `hash_enumerated_smi_IDs`, `hash_taut_smi` |
  | `Auto3D.utils.sdf_io` | `SDF2chunks`, `guess_file_type`, `reorder_sdf` |
  | `Auto3D.utils.stereochemistry` | `amend_configuration`, `amend_configuration_w`, `check_value`, `count_unspecified_stereo`, `create_enantiomer`, `enantiomer`, `enantiomer_helper`, `get_stereo_info`, `no_enantiomer`, `no_enantiomer_helper`, `remove_enantiomers` |
  | `Auto3D.utils.validation` | `check_input`, `check_sdf_format`, `check_smi_format`, `check_valid_configuration` |
  | `Auto3D.utils.logging_config` | `configure_logging`, `get_logger` |
  | `Auto3D.clash_relief` | `relieve_clash` |
  | `Auto3D.id_mapping` | `decode_ids`, `encode_ids` |
  | `Auto3D.job_layout` | `create_chunk_meta_names`, `housekeeping` |

  `filter_unique` is **deleted**, not moved — see the single-filter entry above.

  Also gone: `Auto3D.utils.__all__`; `batch_opt.batchopt.print_stats` (now
  `batch_opt.optimization_engine.print_stats`); and two attributes that were
  never in any `__all__` but were reachable as module-scope imports,
  `Auto3D.utils.validation.load_custom_nnp` and `.resolve_engine_name` (now
  `Auto3D.models.loading.load_custom_nnp` and
  `Auto3D.models.preflight.resolve_engine_name`).

  **If you installed from PyPI or conda-forge this table is unlikely to affect
  you**: 2.3.1's `Auto3D.utils` was a single module with a different surface, so
  those imports need rewriting regardless. The 41-name barrel only ever existed
  in git-tag installs of 3.x.

- **One exit-code scheme, used by every command.** `cli/errors.py` has mapped
  exception types to differentiated exit codes since 3.x -- 0 success, 1
  generic, 2 configuration/input, 3 dependency, 4 GPU, 5 model, plus 6 for a
  partial `auto3d run` (added earlier in this release) -- but eight raise
  sites hard-coded `SystemExit(1)` and never reached the mapping at all. The
  worst consequence: the pre-flight commands disagreed with the run they
  exist to predict. The same `k: 0` config gave `auto3d config validate` -> 1
  and `auto3d run -c` -> 2, so a script gating on 2 got the wrong answer from
  the checker. **The following exit codes changed, all from 1:**

  | Command | Condition | Was | Now |
  | --- | --- | --- | --- |
  | `auto3d config validate` | any invalid config file | 1 | 2 |
  | `auto3d config validate` | config file not found (direct API call only) | 1 | 2 |
  | `auto3d config init -o existing.yaml` | refusing to clobber, no `--force` | 1 | 2 |
  | `auto3d config init -p bogus` | unknown preset (direct API call only) | 1 | 2 |
  | `auto3d config show missing.yaml` | config file not found | 1 | 2 |
  | `auto3d validate mols.smi` | unparseable SMILES / SDF records | 1 | 2 |
  | `auto3d validate mols.txt` | unsupported file extension | 1 | 2 |
  | `auto3d validate mols.smi --json` | same, with `--json` | 1 | 2 |
  | `auto3d models info BOGUS` | unrecognized engine name | 1 | 2 |
  | `auto3d models test ANI2x`, `auto3d energy/optimize/thermo --engine ANI2x` | `torchani` not installed | 1 | 3 |
  | `auto3d energy/optimize/thermo/models test --gpu-idx N` | `N` is not a visible CUDA device | 1 (from CUDA, later) | 4 |

  **What stops working:** any script branching on exit code 1 from one of
  these. **What to do instead:** branch on the class of failure rather than
  on 1 -- 2 for "your configuration or input is wrong", 3 for "install
  something", 4 for "GPU problem", 5 for "model problem", 6 for "the run
  finished but lost molecules", 130 for "you pressed Ctrl-C" (new in 3.0.0).
  `docs/source/cli.rst` now carries exactly one
  exit-code table (it used to carry two, which disagreed with each other and
  neither of which listed 6), every row of which is provoked and asserted by
  a test in `tests/test_cli_exit_codes.py`.

  Three supporting fixes made those codes reachable:

  - `Auto3D.model_factory.get_device` now **range-checks `gpu_idx`** and
    raises `GPUError`. It used to return `torch.device("cuda:99")` on an
    8-device machine, deferring the failure into CUDA -- where it surfaces as
    a driver error far from the `--gpu-idx` that caused it and maps to the
    generic code 1. `check_valid_configuration` already range-checked the
    index, but only for `main()`/`smiles2mols`; `calc_spe`, `opt_geometry`,
    `calc_thermo` and `auto3d models test` call `get_device` directly and had
    no bounds check at all. **This is a Python-API change too:** those four
    functions now raise `GPUError` for an out-of-range `gpu_idx` instead of
    failing later inside CUDA.
  - `ModelFactory.create` translates a missing `torchani` into
    `DependencyError` with the `pip install torchani` hint. `auto3d run`
    already reported this as exit 3 via `check_input`'s own probe; every
    other command reported the identical environment problem as "Unexpected
    Error" at exit 1 with no hint. A `torchani` that is installed but broken
    (an `ImportError` naming some other module) deliberately still propagates
    untranslated -- "install torchani" would be the wrong advice for it.
  - `auto3d validate` had **no error handling at all**: a `.smi` file that is
    not valid UTF-8 produced a raw `UnicodeDecodeError` traceback. It now
    goes through the same error panel as every other command.

  `auto3d validate`, `auto3d config init/show/validate` and `auto3d models
  info` also gained `-v`/`--verbose`, which every one of their error panels
  already told users to pass.

- **`auto3d run` names the molecules it lost.** The results summary reported
  only a count (`1 failed`), so an interactive user who saw exit 6 had to
  rerun with `--json` to learn which molecule was missing.
  `migration-3.0.rst` already said the summary listed them. It now does: the
  names are printed under the summary, in full with `-v`.

- **The CLI refuses to overwrite an existing output file; pass `-f`/`--force`
  to allow it.** `auto3d energy mols.sdf -o precious.sdf` used to exit 0,
  print "Wrote precious.sdf", and leave `precious.sdf` **empty** -- RDKit's
  `SDWriter` truncates on open, so the file was destroyed before the first
  record was written, and a run that computed nothing (every record failing
  to parse, for instance) wrote nothing back. `energy`, `optimize`, `thermo`
  and `tautomers` now stop with a `ConfigurationError` (exit code **2**) and
  the message `<path> already exists. Pass --force/-f to overwrite, or choose
  a different -o path.` -- the same message `auto3d config init` has always
  printed for this case, and (see the exit-code entry below) now the same
  exit code too.
  **What stops working:** any script that re-runs one of these four commands
  into a path that already exists. For `energy`, `optimize` and `thermo` that
  includes the *default* derived name (`mols_AIMNET_E.sdf`,
  `mols_AIMNET_opt.sdf`, `mols_AIMNET_G.sdf`), not only an explicit `-o`,
  because the check is on the resolved output path. `tautomers` checks only
  an explicit `-o`: its own name is derived inside the freshly created job
  directory (`<job_dir>/<stem>_out_top_tautomers.sdf`), which cannot collide
  with anything of yours. **What to do instead:** add `--force` if
  replacing the previous result is what you meant, or write to a fresh path
  and delete the old one yourself. **The Python API is unchanged by default:**
  `calc_spe`, `opt_geometry`, `calc_thermo` and `ConformerRanker` take a new
  `overwrite` parameter that defaults to `True`, so existing Python callers
  keep their current behavior; pass `overwrite=False` to opt into the CLI's
  refusal. The check lives in one place,
  `Auto3D.utils.validation.check_output_overwrite`. It does **not** replace
  the same-file guard: `-o` naming the input is still refused even with
  `--force`, because there is no recovering an input overwritten by a
  filtered subset of itself.

- **`auto3d run` no longer writes its encoded input beside your input file.**
  The pipeline rewrites molecule IDs into a temporary `<stem>_encoded.<ext>`
  copy. That copy used to be written next to the input with no existence
  check and `unlink`ed when the run finished, so a user who happened to own
  `mols_encoded.smi` next to `mols.smi` lost it: silently overwritten, then
  deleted. The encoded copy is now written **inside the run's own job
  directory** (created fresh by a bare `mkdir()`, so it can never contain a
  pre-existing file), and `Auto3D.utils.file_ops.encode_ids` additionally
  refuses to write over an existing file and raises `ConfigurationError`.
  **What stops working:** code that assumed the encoded file appears next to
  the input during a run, or that called `encode_ids(path)` twice for the
  same `path` without deleting the first result in between. **What to do
  instead:** pass the new `encode_ids(path, out_dir=...)` argument to choose
  where the encoded copy goes, or remove the stale `<stem>_encoded.<ext>`
  file. The final output path and its name are unchanged.

- **`auto3d run` no longer moves files out of your working directory.**
  `Auto3D.utils.file_ops.housekeeping` globbed the **process working
  directory** for `oeomega_*` and `flipper_*` and moved every hit into the
  run's `verbose/` folder -- which is then tarred, `rmtree`d and, under the
  default `verbose=False`, sent to trash or (when `send2trash` is
  unavailable, the cluster case) plainly `os.remove`d. So
  `cd ~/project && auto3d run mols.smi --k 1` with a file named
  `~/project/oeomega_settings.txt` destroyed it, unrecoverably on the
  `os.remove` path, and that loop ran on **every** run, not only ones using
  the OpenEye engine. `housekeeping` now touches nothing outside the job
  directory it is given. The OpenEye logfiles it existed to collect are still
  collected: `Auto3D.isomer_engine.oe_isomer` now runs the OpenEye section
  with its working directory set to the per-chunk directory it owns, so the
  toolkit drops them there and the ordinary sweep picks them up. **What stops
  working:** nothing a user does deliberately -- but if you relied on an
  `omega` run tidying `oeomega_*` logfiles out of your shell's working
  directory, they now appear inside the run's `verbose` folder instead (or
  not at all, under the default `verbose=False`). A single failed move no
  longer aborts the rest of the sweep either; it is logged as a warning.

- **A rejected `auto3d run` no longer leaves an empty job directory behind.**
  Duplicate molecule IDs, blank names and malformed `.smi` rows can only be
  detected while reading the records, which happens in `encode_ids` -- and
  `encode_ids` now runs after the job directory is created, because that is
  where it writes. `auto3d run dupes.smi --k 1` therefore raised
  `InputValidationError` and left an empty `dupes_<timestamp>/` beside the
  input, one more on every retry (plus a partial `dupes_encoded.sdf` inside
  it, for `.sdf` input). The run now removes that directory on its way out,
  restoring the property that a rejected run leaves no trace on disk. The
  directory is provably new -- it was created moments earlier by a bare
  `mkdir()` -- so nothing that predates the run can be inside it.

- **Configuration bounds are now enforced on every entry point.** A single
  `FIELD_BOUNDS` table in `config.py` is now consulted by both
  `Auto3DOptions.__post_init__` and `CLIConfig`'s model validator, so a config
  that used to be silently accepted on one path now raises a
  `ConfigurationError`/`ValidationError` on all of them (Python API, `auto3d
  run -c`, and the legacy `auto3d parameters.yaml`). This closes real gaps,
  not just theoretical ones: `threshold=-1` silently disabled duplicate-
  conformer removal in 3.x while the output was presented as deduplicated,
  `convergence_threshold=0` made the optimizer treat every step as unstable
  and burn the full step budget, and `max_confs=0` produced zero conformers
  for every molecule (`max_confs` had no lower bound on any path before this
  release). If a 3.x run used any of these values, its output was not what it
  appeared to be -- recompute rather than trust it. The newly-enforced bounds
  are `k>=1`, `window>0`, `mpi_np>=1`, `opt_steps>=1`,
  `convergence_threshold>0`, `patience>=1`, `threshold>0`,
  `batchsize_atoms>=1`, `memory>=1`, `capacity>=1`, and `max_confs>=1`.
  `None`/`False` still mean "not specified" and are not rejected, but **only**
  for the four optional fields with a genuine "unset" meaning -- `k`,
  `window`, `memory`, and `max_confs` (`Auto3D.config.SENTINEL_FIELDS`). The
  other seven bounds above (`mpi_np`, `opt_steps`, `convergence_threshold`,
  `patience`, `threshold`, `batchsize_atoms`, `capacity`) always have a
  concrete default and have no "unset" state to opt into, so `None`/`False`
  now raise there too, on both entry points -- closing the same
  entry-point-dependent gap this release closes everywhere else
  (`Auto3DOptions(path="x.smi", threshold=None)` used to be silently accepted
  while `CLIConfig(path=Path("x.smi"), threshold=None)` always rejected it).
  One additional change beyond these bounds: `k=0` was a silent "unset" sentinel
  accepted only by `Auto3DOptions` (`CLIConfig` already rejected it via
  `Field(ge=1)`); it is now rejected on both, for parity, not because it is
  one of the newly-added bounds. Separately, the legacy `auto3d
  parameters.yaml` entry point now constructs a `CLIConfig` instead of
  building `Auto3DOptions` directly, so `extra="forbid"` reaches it for the
  first time: a stray key that used to be ignored now raises (an existing
  `docs/legacy-v2/tauto.yaml` example with a stale `tauto_k`/`tauto_window`
  key already failed before this change with a bare `TypeError`; it still
  fails, now with an `Auto3D.exceptions.ConfigurationError` whose message
  names the offending keys). Note the exception type: every `CLIConfig` the
  CLI builds goes through `build_cli_config`, which translates pydantic's
  `ValidationError` into `ConfigurationError` so the message keeps the field
  names while the type stays inside Auto3D's own hierarchy -- an
  `except Auto3DError` clause catches it, and the CLI reports it as a
  configuration problem (exit code 2, with a hint) rather than an
  "Unexpected Error" (exit code 1). Constructing `CLIConfig(...)` directly,
  bypassing that helper, still raises the raw pydantic `ValidationError`.

- **`k` and `window` can no longer be set together.** They are alternative
  conformer-selection strategies and `ConformerRanker.run` only ever consulted
  one of them (`if self.k: ... elif self.window: ...`), so setting both meant
  `k` silently won and `window` was inert. Both `Auto3DOptions`/`CLIConfig`
  (via the shared bounds check) and `ConformerRanker.run` itself now raise if
  both are specified. **The shipped `thorough` preset set both** (`k: 10,
  window: 5.0`) -- since `k` always won, every user of `-p thorough` has only
  ever gotten top-10 selection, and `window: 5.0` never took effect. The
  preset now sets only `k: 10`, preserving exactly what users of that preset
  actually got, rather than silently switching them to window-based selection
  as part of an unrelated bug fix. A previously-generated `thorough.yaml` on
  disk still has both keys and will now raise until one is removed.

- **`smiles2mols` raises on options it cannot honor, instead of silently
  ignoring them.** `enumerate_tautomer`, `isomer_engine`, and `mode_oe` were
  all accepted and silently had no effect (`smiles2mols` has no tautomer step
  and hardcodes the RDKit isomer engine); it now raises `ConfigurationError`
  naming the option and pointing at `main()` for tautomer enumeration or a
  non-RDKit isomer engine. `smiles2mols` now also calls
  `check_valid_configuration` (the GPU/engine/path checks it previously
  skipped entirely), catching a bad configuration up front instead of failing
  deep inside a worker. Separately, `smiles2mols` no longer mutates the
  caller's `Auto3DOptions` object in place (it copies it
  via `dataclasses.replace` on entry) -- previously it overwrote the caller's
  own `path` and `input_format` fields, which could leave the caller holding a
  config whose `path` pointed into a temporary directory `smiles2mols` had
  already deleted. `WorkflowOrchestrator.run()` makes the same copy for the
  same reason.

- **GPU requested but unavailable is now fatal at every entry point.**
  `use_gpu=True` on a CPU-only box used to behave three different ways
  depending on how you called Auto3D: `main()` and `smiles2mols` raised
  `ConfigurationError` (with an unrelated "config init" hint); `auto3d
  energy`/`optimize`/`thermo` silently fell back to CPU through
  `model_factory.get_device` with no error and no warning at all; and
  `auto3d models test --gpu` had the identical silent fallback through its
  own call site, while the three single-purpose API functions `calc_spe`,
  `opt_geometry`, and `calc_thermo` were guarded only at their CLI wrappers --
  calling any of them directly from a script, with no CLI involved, bypassed
  the guard entirely. A user -- or a scripted caller who never goes through
  the CLI -- who asked for GPU and got CPU results had no way to know. A
  single `check_gpu_requested` helper is now the one place this is decided:
  it raises `GPUError` (naming `--no-gpu`), and every entry point --
  `check_input`, `check_valid_configuration`, the CLI commands, and
  `calc_spe`/`opt_geometry`/`calc_thermo` themselves -- calls it before any
  work starts. `model_factory.get_device` itself is unchanged and still
  silently returns a CPU device -- the fatal check is enforced by its
  callers, not by the device picker.

- **An output path equal to the input file is now rejected.** `auto3d energy
  mols.sdf -o mols.sdf` -- and the same request through `auto3d
  optimize`/`thermo`, or through `calc_spe`/`opt_geometry`/`calc_thermo` with
  `out_path` set to the input -- used to open the user's input file for
  writing and destroy it. The input was not recoverable: for `calc_spe` and
  `calc_thermo` the overwrite simply succeeded, so the only copy of the input
  was replaced by output; for `opt_geometry` the rewrite pass also clobbered
  the file it had just read. The Phase 6 tmp+`os.replace` staging (see
  *Fixed*, below) makes a *failed* rewrite non-destructive, but it cannot
  help here -- a successful same-file run overwrites the input by design.
  A single `Auto3D.utils.validation.check_output_not_input` guard, called by
  all three API functions before any device or model is constructed -- and by
  `ConformerRanker`, a fourth public writer with the same exposure -- now
  raises `ConfigurationError` instead. Two comparisons back it: `os.path.
  realpath`, so `mols.sdf`, `./mols.sdf`, an absolute path, and a symlink to
  the input are refused even when the output does not exist yet; and
  `os.path.samefile` when both exist, which compares `st_dev`/`st_ino` and so
  additionally catches a **hardlink** (`cp -l mols.sdf results.sdf` is one file
  under two real paths) and a **case-insensitive filesystem** (`Mols.sdf` and
  `mols.sdf` are one file on macOS APFS and Windows NTFS). Either of those
  would slip past a realpath-only comparison and destroy the input.
  **This is breaking for
  anyone who relied on in-place overwrite**: pass a distinct output path (or
  omit `-o`/`out_path` to get the default `<stem>_<model>_<E|opt|G>.sdf`
  beside the input) and move the result over the input yourself afterwards if
  that is what you want.

- **`auto3d validate` now rejects exactly what the runner rejects.**
  `validate_smiles_file` never required an ID column, so an ID-less line
  passed validation and then failed the actual run with a hint telling the
  user to run the validator that had just approved it. `validate` now
  requires the same SMILES+ID pair `encode_ids`/`iter_smi_records` do.
  Comment-line handling was also inconsistent (`validate` skipped `#`-prefixed
  lines; the runner did not) and is now consistent both ways: `#`-prefixed
  lines are skipped by both `validate` and the runner (`iter_smi_records`,
  `check_smi_format`) -- a SMILES token can never start with `#`, so this
  cannot misclassify real data.

- **Four exception classes with no raise sites were deleted**:
  `ModelNotFoundError`, `ConvergenceError`, `IsomerEnumerationError`,
  `TautomerEnumerationError`. Each failure they were meant to describe already
  happens today through a different, already-relied-upon type
  (`ConfigurationError`/`ModelLoadError` for a bad or unobtainable model,
  `OptimizationError` directly for "no 3D structure converged") or through a
  soft per-molecule warn-and-skip path (isomer/tautomer enumeration), never
  through these classes. Anyone catching them by name must stop; catch the
  type that is actually raised instead.

- **`DependencyError` now carries `dependency_name`.** None of its four raise
  sites set one, so `cli/errors.py`'s install-hint lookup (keyed on
  `openeye`/`torchani`/`ase`) was unreachable and every dependency failure
  showed "Install the missing dependency: unknown" regardless of which
  package was actually missing. All four raise sites now name their
  dependency, so the real install hint (e.g. `pip install torchani`) finally
  reaches the user. `DependencyError(message)` without a name still falls
  back to `"unknown"` rather than crashing the hint lookup.

- **`auto3d run` exits non-zero (code `6`) when input molecules are missing
  from the output.** `_finalize_output` previously raised only when *zero*
  outputs existed at all, so a run that silently lost 9 of 10 chunks -- to
  memory pressure, a crashed worker, or any other per-chunk failure -- still
  printed a results summary and exited `0`, indistinguishable from complete
  success to a calling shell script (`auto3d run --json && next_step`). When
  the run *completes* but is missing molecules, the results summary and, with
  `--json`, the JSON document are still printed *before* the process exits
  `6` -- a scripted consumer checking for that exit code always receives a
  parseable description of what was missing. This guarantee is specific to
  that partial-success path: if `main()` raises instead of returning (a
  crash, not a partial run), no JSON is emitted at all -- the process exits
  `1`-`5` via `handle_error`'s panel on stderr, same as before. `6`
  (`EXIT_PARTIAL_SUCCESS`) extends `cli/errors.py`'s
  existing `0`-`5` exit-code convention (`2` configuration/input, `3`
  dependency, `4` GPU, `5` model) with the next unused code, rather than
  reusing `1` and making a partial run indistinguishable from a crash.
  Scripts that treat exit `0` as "everything succeeded" must now also check
  for `6`, and can inspect the JSON `failures` list (or
  `WorkflowResult.failures` from the Python API) for which molecules were
  missing.

- **`calc_thermo` relaxes more inputs, and relaxes them further, before it will
  compute a Hessian.** The entry gate and the optimizer's convergence
  threshold both now use `opt_tol` (`DEFAULT_THERMO_CONVERGENCE_THRESHOLD`,
  `2e-4` eV/Angstrom) throughout. 3.x gated entry on a hardcoded
  `fmax <= 0.01` and relaxed only to `3e-3` - the tighter, documented
  `opt_tol` was reachable only from a `ValueError` fallback branch that most
  runs never hit. A structure whose starting force was between `3e-3` and
  `0.01` previously skipped relaxation entirely and had its Hessian computed
  at a non-stationary geometry; one that reached `3e-3` previously stopped
  there. Both now continue relaxing to `2e-4`. Expect longer `calc_thermo`
  runs, and treat thermochemistry computed with 3.x as having been produced
  at a looser convergence than `constants.py` documented at the time.

- **Thermochemistry is refused for a geometry the optimizer did not
  converge.** `BFGS.run`'s return value was previously ignored entirely, so a
  structure that exhausted `opt_steps` received a Hessian and a Gibbs energy
  indistinguishable from a converged one, even though the harmonic
  approximation this module relies on is only defined at a stationary point.
  Such a record is no longer passed to the Hessian/vibrational analysis at
  all; it carries `Thermo_failed = "not_converged"` and none of `G_hartree`,
  `H_hartree`, or `S_hartree_per_K`.

- **Every `calc_thermo` output record now carries a `Thermo_failed`
  property.** Successes and failures were previously concatenated into one
  output file with no marker distinguishing them, so a downstream
  `mol.GetProp("G_hartree")` raised on an arbitrary record whenever a run had
  any failures at all. `Thermo_failed` is now empty (`""`) on success,
  `"not_converged"` for the stationary-point gate above, and the exception
  type name (e.g. `"RuntimeError"`) for any other failure. Filter on this
  property instead of on the presence of `G_hartree`.

- **The vibrational spectrum now comes from a projected Hessian, and ASE's own
  mode selection is disabled.** `VibrationsData.get_energies()` returns all 3N
  eigenvalues of the raw mass-weighted Hessian, translations and rotations
  included -- eigenvalues that are exactly zero only at a stationary point in
  exact arithmetic and in practice land a few cm-1 either side of zero, some
  of them imaginary. 3.x handed that whole list to `IdealGasThermo` and let
  ASE decide which 3N-6 entries were vibrations. **That was never a stable
  interface, and ASE changed it:** releases 3.23.0-3.27.x sort by `np.abs` and
  keep the last 3N-6, while 3.28.0 (2026-03-17) and later sort by
  `(f**2).real` instead (`vib_selection='highest'`). Under the newer key every
  imaginary mode ranks below every real one, so a genuine imaginary mode is
  discarded by the *selection* and a translation/rotation noise mode is
  promoted into the vibrational partition function to fill the quota. Measured
  on a 9-atom test spectrum at 298.15 K, that is worth **-2.39 kcal/mol on
  every transition-state record**, and it moved a tolerated artifact's G by
  -0.59 to -1.53 kcal/mol against a 3.27 spread of +0.85 to +1.80 -- a
  **2.4-2.9 kcal/mol difference between two ASE versions on identical input**.

  3.0.0 removes translation and rotation by Eckart/Sayvetz projection instead
  (`projected_vibrations`): mass-weight the Hessian, build the three
  translation and three (or two) infinitesimal-rotation vectors,
  orthonormalize them to `V`, and diagonalize `P H P` with `P = I - V V'`. The
  external subspace is then a null space by construction -- no threshold, no
  sorting, no tie-breaking -- and exactly 3N-6 (or 3N-5, or 0) modes reach
  `IdealGasThermo`, which is told to consume them verbatim
  (`vib_selection='exact'`/`'all'` where available, `natoms=0` otherwise).
  **Gibbs energies no longer depend on the installed ASE version.** The number
  of external degrees of freedom comes from `_detect_geometry`, never from a
  rank test on the projection basis: `_is_collinear` deliberately calls a
  molecule linear up to 0.25 A of bend, where an SVD rank test would already
  say "nonlinear" and cost a whole low-frequency mode.

  At a converged stationary point the projected frequencies are identical to
  what the old heuristic selected (measured on MMFF n-butane and n-butanol:
  0.00 cm-1 difference), so this changes nothing for a clean minimum. Off a
  stationary point it is the only correct answer.

- **Records gain `N_imaginary_modes`, `Max_imaginary_mode_cm-1`, and
  `Is_transition_state` properties.** These are computed from the projected
  spectrum, before any correction is applied, so they describe the same mode
  set that produced `G_hartree`. `Is_transition_state` is `True` when
  `Max_imaginary_mode_cm-1` is at or above the 50 cm-1 artifact threshold:
  3.x's `ignore_imag_modes=True` discarded every imaginary mode alike, so a
  genuine reaction coordinate (e.g. -400 cm-1) was reported as an unmarked
  minimum on the same footing as a numerical artifact.

- **A transition state no longer passes the `Thermo_failed` success filter.**
  `analyze_vibrations` already identified a first-order saddle point and set
  `Is_transition_state`, but the record was still written with
  `Thermo_failed = ""` -- the property this changelog and the migration guide
  document as *the* success filter -- so a saddle point was indistinguishable
  from a minimum to every documented way of reading the output. The
  rigid-rotor/harmonic partition function assumes a minimum; at a saddle point
  the reaction coordinate is deleted outright and the resulting "free energy"
  is a different quantity. Such a record now carries
  `Thermo_failed = "transition_state"` and is written with the failures.
  `G_hartree`, `H_hartree`, `S_hartree_per_K` and `E_hartree` are still
  present, so a deliberate transition-state calculation can opt in by testing
  for that exact value. A run whose output contained saddle points now reports
  a higher failure count and a lower success count; no record is dropped.

- **Sub-cutoff imaginary vibrational modes are kept at `|nu|` instead of being
  deleted, and a confirmed reaction coordinate is removed deliberately.**
  `IMAGINARY_MODE_CUTOFF_CM = 50` declares an imaginary mode below 50 cm-1 a
  numerical artifact of a low-frequency vibration, but ASE's
  `ignore_imag_modes=True` *removed* it from the mode list, deleting its entire
  vibrational partition-function contribution while the log said only "treat
  the result as approximate". The argument against deleting is mode counting,
  not the size of any one number: a nonlinear molecule has exactly 3N-6
  vibrational degrees of freedom, so deleting an artifact gives a species with
  one artifact a 3N-7-mode partition function and a species with none a
  3N-6-mode one, and those two free energies are not the same thermodynamic
  quantity. 3.0.0 substitutes `|nu|` -- the Gaussian/ORCA convention -- and keeps
  the mode. A mode at or above the cutoff is a reaction coordinate; Auto3D now
  removes it itself and passes 3N-7 deliberately, rather than leaving the count
  to `ignore_imag_modes` (which, on ASE >= 3.28, never saw it -- the selection
  had already dropped it and pulled in a rotation instead). New
  `N_inverted_imaginary_modes` and `Thermo_vib_modes` SD properties record how
  many modes were inverted and how many the partition function actually used.

- **A quasi-harmonic floor of 100 cm-1 is applied to vibrational frequencies by
  default, which moves published Gibbs energies.** Every real mode below
  `LOW_FREQUENCY_CUTOFF_CM = 100` is evaluated at 100 cm-1 instead (Truhlar's
  raising; Ribeiro, Marenich, Cramer & Truhlar, *J. Phys. Chem. B* **2011**,
  *115*, 14556). The harmonic entropy of a mode diverges as `-R*ln(h*nu/kT)`
  as `nu -> 0`, so G is most sensitive to exactly the modes an fp32 NNP
  Hessian resolves worst: at 298 K `dG/dnu` is +0.059 kcal/mol per cm-1 at
  10 cm-1 against +0.006 at 100 cm-1, so a torsion placed at 30 +/- 5 cm-1
  carries +/-0.10 kcal/mol of pure noise. The floor makes that derivative zero
  below the cutoff, and it means an inverted artifact at 10i, 20i, 30i or 49i
  all contribute identically -- G stops depending on a frequency the code has
  just declared untrustworthy.

  **This changes numbers.** Any molecule with a mode below 100 cm-1 moves;
  measured on MMFF spectra, n-decane (three modes at 36-45 cm-1) by
  **+1.635 kcal/mol**, n-butanol by +0.154, n-butane (lowest mode 123 cm-1) by
  +0.000. It does not cancel between species. Every record therefore states
  the prescription that produced it in a new `Thermo_convention` property
  (`"RRHO+quasiharmonic(100cm-1)"`, or `"RRHO"` when disabled), alongside
  `N_raised_modes`. Pass `low_freq_cutoff_cm=0.0` to `calc_thermo` (or
  `do_mol_thermo`) for plain RRHO, e.g. to compare against a Gaussian/ORCA
  number computed without a quasi-harmonic correction. The floor is applied to
  the zero-point and enthalpy sums as well as the entropy; at 298 K that
  differs from raising inside the entropy alone by 0.010-0.012 kcal/mol per
  mode, because a sub-floor mode's `ZPE + dH_vib` is nearly independent of
  `nu` (0.594 kcal/mol at 30 cm-1, 0.604 at 100).

  **Do not mix pre-3.0.0 and 3.0.0 Gibbs energies in one comparison**, and check
  `Thermo_convention` before comparing two 3.0.0 files.

- **The `ase` extra now requires `ase>=3.23.0` (was `>=3.22.1`).** 3.22.1's
  `IdealGasThermo` has no `ignore_imag_modes` parameter at all, so
  `calc_thermo` raised `TypeError` on it; the declared floor was never
  installable. 3.22.1 also slices the last 3N-6 of the input list without
  sorting it first, a third distinct mode-selection semantics inside the old
  pin range. Verified against the 3.22.1 and 3.23.0 wheels.

- **Molecules with unspecified double-bond stereo now produce roughly twice the
  conformer groups.** One geometric isomer of every such molecule was previously
  discarded before embedding, because the enantiomer filter treated two empty
  stereo-center lists as an enantiomeric pair and `FindMolChiralCenters` never
  reports double-bond stereo. Which isomer survived was decided by SMILES sort
  order. Fumaric and maleic acid differ by ~5 kcal/mol, and one of them silently
  disappeared. Expect larger output and longer runs for affected inputs; this is
  the cis/trans enumeration that was already being requested.

- **Conformers whose configuration changed during optimization are excluded from
  the results.** Optimization can invert a stereocenter or rotate through a
  double bond, producing a molecule of different chemical identity than its
  title. Such records are marked with a `Stereo_changed` SD property and dropped
  by the conformer filters, with a count logged. A molecule whose every
  conformer changed configuration now yields no output where it previously
  yielded a mislabeled structure. Every surviving record now carries
  `Stereo_changed` too, set to `False` - this SD property did not exist on 3.x
  output at all, so code that enumerates every SD property on a record should
  expect it. Clash relief (`relieve_clash`, the force-field relaxation that runs
  on the enumerated SDF before the neural network optimization) can invert a
  center or rotate a double bond by the same mechanism and is now guarded the
  same way at its own call site: a conformer whose configuration changes during
  clash relief is discarded there, with a warning logged, before it can reach
  the optimization step and be baked in as that step's unwitting "before" state.

- **SDF input enumerates unspecified stereocenters and removes enantiomers.**
  `RDKitSdfIsomer` embedded a single molecule per record, so ETKDG returned a
  mixture of configurations written as numbered conformers of one species. Each
  configuration is now embedded separately, and conformers are named
  `<species>_<isomer>_<conformer>` to match the SMILES path. Enantiomeric pairs
  are also reduced to one representative here, the same rule the SMILES path
  already applies via `remove_enantiomers` - without it, this path emitted twice
  the species (alanine: 1 -> 2, glucose: 16 -> 32). `max_confs` is therefore a
  per-stereoisomer budget on this path, as it already was on the SMILES path,
  but "per-stereoisomer" now means *per surviving* stereoisomer: a flat SDF with
  one unspecified center and no other stereo element has only one surviving
  isomer, because the two configurations at a lone center are always
  enantiomers of each other, so `max_confs=12` produces up to 12 conformers, not
  24; a molecule with two independent unspecified centers (e.g. threonine) keeps
  two surviving diastereomers, so `max_confs=12` there does produce up to 24. An
  isomer ETKDG cannot embed is now named in a logged warning instead of
  disappearing from the output with no trace.

- **`Auto3D.utils.stereo_check.stereo_changed` removed.** It had no caller and
  compared CIP codes by raw atom index against a separately parsed reference
  SMILES. Use `stereo_descriptors_from_3d` to read a molecule's configuration
  and `stereo_preserved` to test the marker the pipeline sets.

- **`pad_from_mols` returns a 4-tuple** - `(coords, species, charges, atom_mask)`.
  `atom_mask` is a `(batch, max_atoms)` boolean tensor, `True` for real atoms.
  `ensemble_opt` and `n_steps` now take `atom_mask` in place of `species_pad`.
  Padding was previously reconstructed by value-matching the `species_pad`
  sentinel, which broke for any model whose sentinel collided with a real
  species index.

- **`pad_molecular_batch` removed** - use `pad_from_mols`.

- **`ANI2XT_INDEX` and `getidx` moved out of `Auto3D.utils`** - import from
  `Auto3D.batch_opt.species` instead. `getidx`'s per-atom, model-name string
  dispatch is replaced by `to_model_species(atomic_numbers, model_name)`, which
  converts a whole molecule at once.

- **`Calculator` and `mol2aimnet_input` now require `model_name`** - both
  previously defaulted to `'AIMNET'` (`src/Auto3D/ASE/thermo.py`), so a caller
  who omitted the argument silently got the atomic-number passthrough instead
  of ANI2xt's index conversion -- the same class of defect this release fixes,
  one layer up at the call-site contract. Both parameters are now
  keyword-only with no default; omitting one raises `TypeError`.

- **`use_ensemble` removed** from `create_model`, `ModelFactory.create` and
  `optimizing`, along with the `AUTO3D_USE_ENSEMBLE` environment variable.
  The parameter reached only a warning and was part of the model cache key, so
  `True` and `False` produced two identical cached models.

- **`**kwargs` removed** from `create_model` and `ModelFactory.create`. It was
  documented as passed to the adapter constructor and never referenced, so
  misspelled arguments were silently ignored.

- **The energy-stability convergence criterion is removed, along with its
  `energy_tol`/`energy_patience` knobs.** `n_steps` no longer accepts
  `energy_tol` or `energy_patience`, `OptimizationConfig` no longer carries
  those fields (and `to_dict()` no longer emits those keys), and
  `Auto3D.constants.DEFAULT_ENERGY_TOL`/`DEFAULT_ENERGY_PATIENCE` are gone.
  **No geometry, energy or convergence flag changes** -- the criterion could
  never fire. It was `energy_converged = (energy_stable_subset >=
  energy_patience) & (fmax < opttol)`, combined as `not_converged_post =
  (fmax > opttol) & not_oscillating & ~energy_converged`. Wherever
  `~energy_converged` was consulted, `fmax > opttol` already held, so
  `fmax < opttol` was false and the term was the identity of `&`; everywhere
  else the first factor already forced the conjunction false. At the
  `fmax == opttol` boundary both comparisons are false, so the same holds
  there. Documentation claiming "energy-based early termination" described
  behavior that never occurred; the loop converges on force or drops for
  oscillation, and nothing else. Tuning `energy_tol` in 3.x had no effect on
  any result, so no 3.x output needs recomputing -- delete the argument at
  your call sites. Legacy dict configs are unaffected: `ensemble_opt` reads
  only `opt_steps`/`opttol`/`patience`/`batchsize_atoms` from the dict and
  ignores a stray `energy_tol` key. `Auto3D.filtering`'s unrelated
  `energy_tol` (duplicate-conformer energy tolerance) is untouched.

- **`Auto3D.NNPModel` is removed; the custom-NNP contract is now enforced when
  the model file is loaded.** The protocol a custom NNP must satisfy now lives
  in one place, `Auto3D.models.contract.CustomNNP`, next to the adapter that
  calls it. The old `Auto3D.NNPModel` was a second, never-consulted copy in
  `config.py`; it was `@runtime_checkable` and exported in `__all__`, so it
  looked authoritative while nothing in Auto3D ever checked a model against it.
  Replace `from Auto3D import NNPModel` with
  `from Auto3D.models.contract import CustomNNP`.

  **The signature is unchanged**: a custom NNP still implements
  `forward(species, coords, charges) -> energies`, species first, returning an
  energy tensor of shape `(batch,)` in eV. Auto3D derives forces by
  differentiating that energy with respect to `coords`, so a model must not
  return forces. **One real break:** `coord_pad` and `species_pad` were
  documented as optional in 3.x ("defaults used if absent") and supplied by
  `getattr` fallbacks, so a model that omitted them loaded and ran. They are
  now required, and such a model is refused at load. Add both attributes in
  `__init__` (see the migration guide) -- this is a two-line change, and the
  old fallbacks are gone precisely because the two layers disagreed about what
  they defaulted to.

  What changed is that `load_custom_nnp` now checks the contract and refuses a
  model that violates it, instead of accepting it and failing later inside
  `torch.autograd.grad` with an error that pointed nowhere near the cause:

  - `coord_pad` and `species_pad` are now **required**. 3.x substituted
    defaults through `getattr`, and the two layers disagreed about what the
    default was -- `CustomModelAdapter` supplied `-1` while `BaseModelAdapter`'s
    own default was `0` -- so a model without the attributes got a different
    notion of padding depending on which layer answered. `0` also collides with
    ANI2xt's hydrogen index. Neither default survives: `CustomModelAdapter`'s
    `getattr` fallback was **removed**, not retargeted, so a model missing
    EITHER attribute is now rejected rather than guessed at. Where Auto3D still
    documents a recommended value for your own model to set, it is `-1`, which
    can be neither an atomic number nor a 0-based species index.
  - A `forward` whose first three parameters are recognizable but ordered
    `(coords, species, charges)` is rejected. **This is the trap worth
    naming**: Auto3D's *internal* `Auto3D.models.adapter.ModelAdapter` interface
    does take `(coords, species, charges)` and does return `(energies, forces)`
    -- the opposite argument order and a different return type. Only Auto3D's
    own adapters implement it. A user model written against it computed an
    energy from transposed tensors and blew up much later; it now fails at load
    with a message naming the expected signature.
  - A `forward` that cannot accept three positional arguments is rejected.
  - Models whose `forward` parameter names carry no ordering information (for
    example `forward(a, b, c)` or `forward(*args)`) are still accepted: the
    order cannot be determined from such names, and a false rejection would
    break a working model.

  **TorchScript archives need one change.** `torch.jit.save` does not carry
  plain *class* attributes into the archive, so a model declaring
  `coord_pad`/`species_pad` at class level arrives with neither and is now
  rejected. Set them in `__init__` (`self.coord_pad = 0.0`) or list them in
  `__constants__`. Models saved with `torch.save` keep class attributes and are
  unaffected. TorchScript models are exempt from the signature check --- a
  loaded `RecursiveScriptModule`'s `forward` exposes no Python signature to
  `inspect.signature` --- but not from the attribute check.

  No 3.x *results* change --- the calling convention is identical --- but two
  kinds of model that loaded in 3.x are now refused at load, both because the
  padding attributes became required:

  - Any model, eager or scripted, that simply omitted `coord_pad`/`species_pad`
    and relied on the `getattr` defaults. This is the common case, and the 3.x
    adapter docstring called the attributes "Optional".
  - A TorchScript archive that declared them as bare class attributes, which
    TorchScript does not carry into the archive; in 3.x it was silently given
    `species_pad = -1` by the fallback rather than its own value.

  Both are fixed by setting the two attributes in `__init__` (or listing them
  in `__constants__` for TorchScript). The failure is now a clear
  `ModelLoadError` at load rather than a wrong padding value applied silently.

- **`E_tot` is written in Hartree by every entry point.** The SDF property
  name meant two different units depending on which code wrote the file:
  `batch_opt.optimizing.run` wrote **eV**, while `opt_geometry` and
  `ConformerRanker` wrote **Hartree** under the same name -- and the five
  in-package consumers (`ranking`, `filtering`, `utils.chemistry.filter_unique`)
  all hard-coded eV, so they misread the very files Auto3D itself produced.
  Feeding an `opt_geometry` output to `ConformerRanker(window=2.0)` opened a
  window **27.211x too wide** (3 conformers kept where 2 belong), reported
  `E_rel` 0.037 kcal/mol where the truth is 1.000, and wrote an
  `E_tot(Hartree)` that had been divided by 27.211 **twice**.

  | Producer | `E_tot` in 2.x / 3.0.0-pre | `E_tot` now |
  | --- | --- | --- |
  | `optimizing.run()` (`*_3d.sdf` in the job dir, `--verbose` output) | eV | **Hartree** |
  | `opt_geometry` / `auto3d optimize` | Hartree | Hartree (unchanged) |
  | `ConformerRanker` / `main()` / `smiles2mols` (final output) | Hartree | Hartree (unchanged) |
  | `calc_spe` / `auto3d energy` (writes `E_hartree`) | Hartree | Hartree (unchanged) |

  **Which unit is my file in?** Only the intermediate optimizer output
  changed. If a file has both `E_tot` and `E_tot(Hartree)` it is Hartree by
  construction. If it has `E_tot` alone and came from a 2.x/3.0.0-pre
  `optimizing.run()` (an unranked, un-annotated SDF straight out of the
  optimization step), it is in eV -- divide by 27.211386245988 to migrate it,
  or simply re-run. Every finished Auto3D output (`main()`, `smiles2mols`,
  `opt_geometry`, `auto3d run/optimize`) was already Hartree and is
  bit-identical.

  `opt_geometry` output now also carries the unit-labeled `E_tot(Hartree)`
  sibling, which previously only the ranked output had. `fmax` is unchanged
  and remains eV/Angstrom. `Auto3D.utils.energy` is the single owner of this
  conversion: writers call `set_e_tot_from_ev`, readers call `e_tot_ev` /
  `try_e_tot_ev`, so `energy_cluster_window` and the duplicate-energy
  tolerance keep their documented eV meaning and no public parameter changed
  units.

- **Conformer names always carry `<isomer>_<conformer>`, in every mode.**
  The SMILES path with `enumerate_isomer=False` used to append only the
  conformer index, so a conformer's `ID` read `<species>_<conformer>` there
  and `<species>_<isomer>_<conformer>` everywhere else.
  `Auto3D.ranking.species_id` strips two trailing components, which made
  `KEY_2_0` ambiguous -- species `KEY_2` conformer 0, or species `KEY` isomer
  2 conformer 0? -- and `smiles2smi` mints exactly ids like `KEY_2`, for the
  **second of two different molecules that share a standard InChIKey**
  (a tautomer pair the standard key conflates, or the same molecule written
  two ways). Both then grouped as one species: `k=1` returned a single
  conformer for the pair, and because selection is by energy across the
  merged group, the survivor could be the other molecule's geometry carrying
  this molecule's name. `smiles2mols` returned a silently shorter list.

  **What changes:** with `enumerate_isomer=False` and SMILES input, the `ID`
  property of an output record gains one component --  `mol_3` becomes
  `mol_0_3` (the isomer index is always 0 in that mode, since there is
  exactly one "isomer": the molecule as written). The record's `_Name` (the
  species id) is unchanged, as is every other mode and both SDF-input paths.
  **What to do:** a script that parses `ID` with `split("_")` should read the
  first component for the species id and the last for the conformer index, or
  use `Auto3D.ranking.species_id`. Runs made with `enumerate_isomer=False`
  and two inputs sharing an InChIKey lost a molecule and should be re-run.

### Performance

- **The optimization loop no longer subsets the batch with boolean masks: 18
  host-device synchronizations per step become 2.** `n_steps` gathered the
  still-active structures with `state['coord'][not_converged]` and friends --
  six masked reads, six masked writes, and four more inside `FIRE.clean`. On
  CUDA every one of those is a GPU->CPU synchronization, because ATen has to
  `nonzero()` the mask and copy the match count to the host to size the output.
  Measured with a dispatch-mode counter: exactly 18 per step, on every step of
  a loop that runs up to 2000 steps per bucket.

  The loop now computes `torch.nonzero(not_converged)` **once** and feeds the
  resulting int64 index to `index_select` (reads) and `index_copy_` (writes),
  neither of which synchronizes. The `smallest_fmax` and oscillation-counter
  updates need no index at all and became `torch.where`.

  **This is 18 -> 2, not 18 -> 0.** `nonzero` *is* the synchronization -- it is
  the mechanism by which boolean-mask indexing synced in the first place. The
  win is that one `nonzero` result is reused by twelve gathers and scatters
  instead of each computing its own, plus a second `nonzero` for `FIRE.clean`,
  whose mask is indexed within the active subset rather than the full batch.

  **Results are bit-identical.** `index_select(0, nonzero(m))` and `x[m]` gather
  the same rows in the same order (`nonzero` returns ascending indices), and
  `index_copy_` writes the same rows as `x[m] = v`. No arithmetic, dtype or
  reduction order changed. `tests/test_optimization_engine_indexing.py` runs a
  test-local reimplementation of the old boolean-mask loop against the new one in
  the same process and asserts `torch.equal` on coordinates, energies, fmax,
  convergence mask and oscillation counters across 17 scenarios -- staggered
  convergence, oscillation drops, a single molecule, `n=0`, batch 64, a padded
  batch, and ten random seeds. `torch.where` rather than `torch.minimum` for
  `smallest_fmax`, because `<` is False for NaN and the masked assignment it
  replaced therefore *kept* the previous value; `minimum` would propagate the
  NaN.

  **No speedup is claimed here.** The sync count is a fact this repository can
  prove and CI enforces; the wall-clock value of removing a synchronization is
  not, because it depends on the ratio of CPU launch time to GPU work at a given
  batch size. `benchmarks/run_perf_ab.sh <base-ref>` is one command that
  measures it on a real GPU, sweeping batch 8/64/256/1024 across three molecule
  sizes, and prints a block for this file. It aborts rather than reporting a
  ratio if the two sides converge differently.

- **ANI2xt's per-element energy loop: 22 host-device synchronizations per
  forward become 2, and it compiles for the first time.** `ANI2xt.forward`
  looped over its seven networks doing
  `if mask.any(): atom_energies[mask] = network(aev[mask])` -- 7 guard
  readbacks, 7 masked reads and 7 masked writes, plus 1 in `_validate_outputs`.
  The guard protected nothing: `network(empty)` returns an empty tensor and the
  write is a no-op, which is why deleting it is bit-identical even for a batch
  containing 2 of the 7 elements.

  The loop is now `index_select`/`index_copy` over a flattened atom axis with
  per-element indices computed by `element_indices()`, which reproduces seven
  `nonzero` calls exactly (same indices, same order, verified over 200+ species
  patterns including padding and out-of-range values) using a single host
  readback of a fixed-size count vector. Self-atomic energies, a pure function
  of species that was recomputed on every forward, moved to
  `self_atomic_energies()`.

  **`compile_model=True` / `AUTO3D_COMPILE_MODEL=1` compiled *zero* subgraphs
  for this model.** `if mask.any():` is a data-dependent branch, and a graph
  break inside a `for` loop gives Dynamo nowhere to place a resume point, so it
  skipped the entire frame. Deleting the guard alone does not fix that --
  `nonzero` and boolean-mask indexing are dynamic-output-shape ops and break the
  same way -- which is why the indices are computed outside `forward` and passed
  in. The per-element loop now compiles to one subgraph and passes
  `fullgraph=True` (`tests/test_ani2xt_atom_energies.py`, which needs neither a
  GPU nor torchani). Whether the *whole* `forward`, with torchani's AEVComputer
  in the frame, also reaches one subgraph is a torchani-only measurement that
  `benchmarks/bench_optimization_perf.py` reports.

- **A custom NNP returning float64 forces no longer crashes the optimizer.**
  `smallest_fmax` is allocated float32 and `fmax` inherited float64 from the
  forces, so `smallest_fmax[reduced] = fmax[reduced]` raised `"Index put
  requires the source and destination dtypes match"` -- but only when two or
  more structures reduced their force in the same step, since a single-element
  value took ATen's `masked_fill_` fast path and silently cast. The failure was
  therefore batch-size dependent and invisible to a single-molecule test. Every
  state write now casts explicitly to the destination dtype.

### Changed

- **The documented "~1.25x" `torch.compile` speedup for ANI models has been
  removed from the docs, because no measurement supports it.** It appeared in
  `docs/source/advanced_usage.rst`, `docs/source/migration.rst`,
  `docs/source/howto/hpc.rst` and two adapter docstrings. For ANI2xt it cannot
  have originated in the model at all: as described above, that path compiled
  zero subgraphs. The docs now state that the setting is off by default, that no
  figure has been measured, and how to measure one.

### Added

- **`benchmarks/bench_optimization_perf.py` and `benchmarks/run_perf_ab.sh`.**
  One command -- `bash benchmarks/run_perf_ab.sh <base-ref>` -- creates a read-only
  git worktree of the base ref, benchmarks it and the current tree on the same
  GPU with identical instrumentation, and prints a CHANGELOG-ready block. Fixed
  work (`opttol=0`, `patience=1e9`) so both sides execute the same number of
  full-width steps; 3x20-step warmup discarded; 7 reps reported as median with
  IQR; rows whose IQR exceeds 10% of the median are flagged noisy and excluded
  from the summary; sync counts come from a separate `set_sync_debug_mode` pass
  because the instrumentation perturbs timing. It aborts if both runs import
  Auto3D from the same tree, if the hardware differs, if there is no GPU, or if
  converged counts or energies moved -- and the summary quotes a range across
  batch sizes rather than a best case.

- **`auto3d validate` accepts `--json`**, the one result-producing command
  that did not have it while `run`, `energy`, `optimize`, `thermo` and
  `tautomers` all did. The document reports `success`, `format`, `molecules`,
  `valid_molecules` and an `errors` list of `{line, content, error}`. Unlike
  the human table, which shows the first ten problems, the JSON lists every
  one; exit code is unchanged (0 clean, 1 with findings).

- **Every `--json` document now carries a boolean `success`**, including the
  ones from `energy`/`optimize`/`thermo`/`tautomers`, which previously emitted
  only `{"command": ..., "output_file": ...}`. `jq -e .success` now answers
  the same question for every command.

- **`--json` emits a document on the failure path too.** A command that fails
  used to leave stdout completely empty, so a caller parsing stdout could not
  distinguish "failed" from "nothing to report". Failures now write
  `{"success": false, "error", "error_type", "hint", "exit_code"}` to stdout.
  The Rich error panel is unchanged and still goes to stderr.

### Fixed

- **The SMILES path's unspecified-stereo warning now sees double-bond
  geometry.** `check_smi_format` counted unspecified stereo with
  `CalcNumUnspecifiedAtomStereoCenters`, which reports **atom** centers only,
  so with `enumerate_isomer=False` a molecule whose only open stereo element
  was a C=C passed through with no warning. Measured: `OC(=O)C=CC(=O)O` embeds
  as `O=C(O)/C=C/C(=O)O` *and* `O=C(O)/C=C\C(=O)O` -- fumaric and maleic acid,
  ~5 kcal/mol apart -- under a single species id, so `k=1` returns whichever is
  lower; `CC=CC` embeds as `C/C=C\C` (cis-2-butene) alone, with the trans
  isomer absent entirely. The SDF path had already been fixed for exactly this
  gap; both paths now use one predicate,
  `Auto3D.utils.stereochemistry.count_unspecified_stereo`
  (`Chem.FindPotentialStereo`), so the same molecule cannot warn on one path
  and pass silently on the other. The conformers Auto3D emits are unchanged --
  the warning makes the condition visible rather than overriding an explicit
  `enumerate_isomer=False`.

- **`calc_thermo` no longer runs one call on two devices at two precisions.**
  For a custom NNP holding no `nn.Parameter` (one that builds its backend
  lazily), `ASE/thermo.Calculator.__init__` had no parameter to read a device
  off and chose
  `torch.device("cuda" if torch.cuda.is_available() else "cpu")` with
  `torch.double`. `use_gpu` and `gpu_idx` never reached it, so
  `calc_thermo(..., use_gpu=False)` -- or `auto3d thermo ... --no-gpu` --
  relaxed the geometry on **cuda:0 in float64** while the fmax pre-check and
  the Hessian ran on **cpu in float32**: a GPU seized on a shared box against
  an explicit `--no-gpu`, `gpu_idx` ignored entirely (always device 0), and a
  Hessian built at a different precision from the geometry it describes.
  Nothing was logged. `calc_thermo` now threads the device it already
  resolved through `check_gpu_requested` + `get_device(gpu_idx, use_gpu)` --
  Auto3D's single GPU policy -- into the calculator, and a `Calculator`
  constructed with neither a device nor a parameter to infer one from stays
  on CPU/float32 instead of taking a GPU nobody asked for.

- **Auto3D no longer turns off a caller's deterministic algorithms.**
  Every entry point calls `configure_torch`, which wrote
  `torch.use_deterministic_algorithms(False)`,
  `torch.backends.cudnn.deterministic = False` and
  `torch.backends.cudnn.benchmark = False` unconditionally -- process-global
  state. A script that called `torch.use_deterministic_algorithms(True)` for
  reproducibility lost it for the rest of the process the moment it called
  Auto3D, with nothing logged and no way to ask for it back; the next
  nondeterministic op then silently produced a nondeterministic result
  instead of raising, which is precisely the signal that setting exists to
  obtain. `TorchConfig.deterministic` and `TorchConfig.cudnn_benchmark` now
  default to `None`, meaning "leave the process's setting alone"; an explicit
  `True`/`False` is still applied in both directions. `allow_tf32` keeps
  being applied unconditionally -- it is a real Auto3D option with a
  documented default. New `TorchConfig.deterministic_warn_only` (default
  `True`, as before) lets a caller ask for `use_deterministic_algorithms` to
  raise rather than warn.

- **A conformer with no `Converged` property is no longer deleted.** The
  three convergence filters (`ConformerRanker`,
  `filtering.filter_unique_optimized`, `utils.chemistry.filter_unique`) read
  the property inside `try/except KeyError` and treated its absence as
  "did not converge". Only `batch_opt` writes that property, so the public
  `ConformerRanker` -- pointed at an `opt_geometry` output, an ORCA/Gaussian
  export or a hand-built conformer set -- dropped **every** record, returned
  `[]`, wrote a **0-byte SDF** and exited 0. The only message was an INFO
  line on a logger tree with no handler outside `main()`. Absence of the
  property now means "not filtered on convergence" and the record is kept
  (`Auto3D.utils.convergence` is the single owner of this property);
  an explicit `Converged=false` is still dropped. Two related changes to
  `ConformerRanker.run`: a record with no `E_tot` now raises
  `InputValidationError` (exit 2) naming the record instead of emitting a
  bare `KeyError` from inside RDKit, and selecting 0 structures from a
  non-empty input now logs a **WARNING** -- which `logging.lastResort` puts
  on stderr even for a caller who never configured logging -- instead of an
  INFO nobody sees.

- **The `userNNP2` example in the test suite padded species with 0.** Atomic
  number 0 is a real element there (an R-group `*` atom), so the example's own
  `mask = species != self.species_pad` deleted dummy atoms from the batch --
  in code users copy. It now uses `-1`, matching
  `docs/source/howto/custom_nnp.rst` and `pad_from_mols`' default.

- **A charge change no longer reuses the previous molecule's energy and
  forces.** `ASE/thermo.py`'s `Calculator.set_charge` reassigned the charge
  without discarding the cached result. ASE decides cache validity with
  `Calculator.check_state` -> `compare_atoms`, which compares positions,
  atomic numbers, cell and pbc -- the charge is invisible to it. In
  `calc_thermo`'s shared-calculator loop, two records with the **same geometry
  and different formal charge** therefore shared one energy *and* one gradient:
  `BFGS` "converged" in zero steps on the previous molecule's forces, the
  stationary-point gate passed, and the reported `E_hartree`/`H_hartree`/
  `G_hartree` combined molecule 1's electronic energy with molecule 2's
  Hessian. A vertical IP/EA input -- one geometry at two charges -- is an
  ordinary use, and the error is the whole ionization energy or electron
  affinity (20-90 kcal/mol) with no warning. The charge now lives in the ASE
  calculator's own `parameters`, and both `set_charge(q)` and a direct
  `calc.charge = q` invalidate the cache.

- **An R-group (`*`) atom is no longer deleted as padding.**
  `AIMNet2Adapter.forward` derived its real-atom mask as
  `species != self.species_pad`, and that adapter's `species_pad` is `0` --
  which is also the atomic number of a dummy atom. `padding.pad_from_mols`
  documents exactly this hazard (audit C13) and returns an explicit
  `atom_mask` so callers need not guess; this consumer was the last one still
  guessing. For `*CCO` the padder reported 9 real atoms and the adapter scored
  8: the energy belonged to a different species, the dummy atom received
  exactly zero force and stayed frozen for the whole optimization, and
  `utils.validation._requires_aimnet` routes precisely these molecules to this
  engine. The explicit mask is now threaded from `pad_from_mols` through
  `EnForce_ANI.forward`/`forward_batched` (new optional `atom_mask=`
  parameter, sliced per sub-batch) to the adapters, and `calc_spe` forwards it
  too. Recompute any run containing dummy/R-group atoms.

- **`auto3d <config.yaml>` no longer reports success on a run that lost
  molecules.** The deprecated single-argument form printed a green
  `OK Output: <path>` and returned 0 without ever consulting
  `result.failures`, while `auto3d run` on the identical result named the
  missing molecules and exited 6 -- so the two supported ways of running the
  same configuration disagreed about whether the run had succeeded. The
  reconciliation data was correct all along; only this entry point never read
  it. It now prints the same results summary, names every missing molecule,
  and exits 6. The `OK Output:` line is replaced by that summary, so a script
  scraping it for the output path should read `Output:` from the panel or move
  to `auto3d run ... --json`. Because this form has no `-v` flag to offer
  (`cli()` reaches it only for a single argv entry that is a YAML path), it
  always lists the failed molecules by name instead of advising a re-run
  with a flag that cannot be passed.

- **Ctrl-C now says how far the run got.** `KeyboardInterrupt` is a
  `BaseException`, so neither `execute_run`'s `except Exception` nor the
  legacy runner's saw it: interrupting a run printed *nothing at all* (the
  legacy form additionally dumped a raw traceback), leaving no indication of
  how much work had been done or whether anything had reached disk. Both entry
  points now print elapsed time, the counts for the optimizer batch that was
  in flight, and the job directory partial output was written to, then exit
  **130** (128 + `SIGINT`). The report goes to stderr, so `--json` consumers
  still see nothing but the document on stdout.

- **The optimization progress bar measured the step budget, not progress.**
  `n_steps` wrapped its loop in `tqdm(range(1, opt_steps + 1))`, so a run
  converging at step 300 of 2000 showed 15% and then vanished, while a run
  where nothing converged marched confidently to 100%. It also wrote carriage
  returns into stderr unconditionally (tqdm only auto-disables on
  `disable=None`), so every redirected log and CI transcript collected the
  control characters. The bar is removed; `print_stats` still logs real
  converged/dropped/active counts at every 10% of the step budget.

- **`auto3d run`'s live panel no longer sawtooths, and no longer renders on
  stdout.** Its percentage divided by the *current batch's* size while the
  display aggregated across jobs, so the figure ran `25% -> 75% -> 100% -> 6%
  -> 100% -> 2%` as workers picked up new chunks -- and the docstring claimed
  it "renders exactly its own progress", which it never did. There is no
  whole-run denominator available while enumeration is still producing
  structures, so the panel now reports the converged/active/dropped counts for
  the batch in flight and says so in its title, with no bar and no fraction.
  It is also rendered on **stderr** now: on stdout it interleaved with the
  optimizer's own stderr status under a pty and tore the panel border apart,
  and `auto3d run > log` filed the panel into the log and showed the user
  nothing. Three dead pieces went with it -- `create_progress`,
  `IsomerProgressCallback` (isomer enumeration uses raw tqdm and never called
  either) and `OptimizationDisplay.update`, along with the panel's
  `best_energy` row, which no emitter ever populated and which labelled its
  never-shown value `kcal/mol` while the pipeline's energies are in eV.

- **`auto3d ... --json` writes the JSON document and nothing else to stdout.**
  Resolving the engine name imports `aimnet`, which pulls in `warp`, which
  prints a 734-byte device banner to **stdout** at import time -- before any
  output decision is made -- so `auto3d run mols.smi --k 1 --json | jq .`
  could never parse. There was no Auto3D `print` to guard: the write was not
  ours. The CLI now reserves stdout for its own output for the duration of a
  command and routes every other write to stderr (`Auto3D.cli.console`), in
  the parent process and in each spawned optimizer worker, which re-prints the
  same banner from its own interpreter. Help text and usage errors are
  deliberately outside the reservation and still go to stdout. Nothing is
  discarded -- a library's genuine failure message still reaches the user, on
  stderr where diagnostics belong.

- **`--quiet` is quiet, including output Auto3D does not write.** It gated
  only Auto3D's own `console.print` calls, so `auto3d run mols.smi --k 1 -q`
  still printed 14 lines of third-party banner. Third-party stdout is now held
  back for the run and released to stderr only if the run fails, so quieting a
  banner cannot also swallow the message that explained a crash.

- **`--json` output is no longer colorized.** It was rendered with
  `Console.print_json`, and Rich emits ANSI escapes whenever stdout is a
  terminal, so a user running `auto3d ... --json` interactively and copying
  the result got `ESC[1;34m"success"ESC[0m`. JSON documents are now serialized
  directly, with no styling and no width-dependent wrapping.

- **CLI error panels no longer suggest `auto3d config init` for errors that
  have nothing to do with a config file.** `get_error_hint` picked its hint
  from the exception *class* alone, so every `ConfigurationError` -- including
  the new "`precious.sdf` already exists, pass `--force`" refusal, likely to
  become one of the most frequently printed errors in the CLI -- carried
  "Run 'auto3d config init' to generate a valid config file". `Auto3DError`
  now accepts a per-raise `hint`, which wins over the class hint (and, when
  empty, suppresses it for a message that already says what to do). The
  per-class hints are unchanged for every error that does not set one.

- **A failed rewrite can no longer destroy a completed optimization.**
  `opt_geometry` converts `E_tot` from eV to hartree by reading the SDF that
  `optimizing.run()` just wrote and reopening that same path with
  `Chem.SDWriter`, which truncates on open. Any failure partway through that
  pass -- a full disk, a `KeyboardInterrupt` -- left a partial file, and since
  `optimizing.run()` wrote its only copy there, the finished optimization was
  unrecoverable. `amend_configuration_w` had the identical shape with
  `open(smi, "w+")` on the `.smi` file it had just read. Both now stage the
  rewrite into a sibling temp file and move it into place with `os.replace`
  (atomic on POSIX and Windows), so the target is only ever the old complete
  file or the new complete file, and the temp file is removed on any failure.
  Staging alone does not address the Windows hazard that `reorder_sdf` hit in
  `74474ed`: that function was already staging, and failed because an open
  `SDMolSupplier` held the `os.replace` *destination*, which Windows refuses
  to overwrite. `_annotate_and_rewrite` reads its destination too, so it
  releases the supplier explicitly before replacing, the same way
  `reorder_sdf` does. The staged file inherits the target's permission bits,
  so an output file's mode is unchanged by the rewrite -- including a
  read-only target, whose protection a plain `rename(2)` would have bypassed.
  One behavior change to note: because `os.replace` acts on the final path
  component, an output path that is a **symlink** is now replaced by a regular
  file rather than written through to the link's target. This matches
  `reorder_sdf`'s long-standing behavior.

- **`calc_spe`, `opt_geometry`, and `calc_thermo` now reject molecules ANI2x/
  ANI2xt cannot represent.** The element-set/charge guard (elements outside
  {H, C, N, O, F, S, Cl}, or nonzero formal charge) was only ever inlined
  inside `check_smi_format`/`check_sdf_format`, reachable solely through
  `check_input` -- i.e. only from `main()` and `smiles2mols`. The three
  single-purpose API functions never called it: a carboxylate (or any other
  charged or out-of-set species) handed to `calc_spe`/`opt_geometry`/
  `calc_thermo` with `optimizing_engine="ANI2x"`/`"ANI2xt"` was silently
  evaluated as its neutral form, giving energies and forces wrong by tens of
  kcal/mol -- and, for `opt_geometry`, an optimized output geometry that is
  therefore also wrong, not just its reported energy. The guard is now
  extracted into `utils/validation.py`'s `check_engine_supports_molecules`
  and called from all three functions before any model inference.

- **A duplicate InChIKey no longer loses one of the two inputs it was meant to
  preserve.** `smiles2smi` disambiguates two inputs that collapse to the same
  standard InChIKey by renaming the second to `f"{inchikey}_2"` specifically
  so it survives instead of being silently deduplicated away. Three separate
  places downstream then grouped names on the text before the *first*
  underscore and mapped `KEY_2` straight back to `KEY`: `ranking.py`'s
  conformer grouping, and `utils/stereochemistry.py`'s `remove_enantiomers`
  and `amend_configuration` -- the latter two run before conformer embedding
  even happens, so with `k=1` the second molecule vanished well before
  ranking ever saw it, and fixing `ranking.py` alone would not have been
  sufficient. All three now recover the full assigned id (`ranking.py` via a
  new `species_id()` helper that strips exactly the two trailing
  `<isomer>_<conformer>` components; the two `stereochemistry.py` sites via
  the analogous one-component strip, since only the isomer index has been
  appended at that earlier stage). **Residual, disclosed rather than fixed:**
  with `enumerate_isomer=False` *and* an InChIKey collision, the SMILES path
  appends only one trailing component (no isomer index), so a name like
  `KEY_2_0` is genuinely ambiguous between "species `KEY_2` conformer 0" and
  "species `KEY` isomer 2 conformer 0" -- this narrow combination still
  mis-groups, exactly as before this fix, and is not pinned by any test.

- **Three `select_tautomers` configuration errors, and one `check_sdf_format`
  input error, are now typed exceptions instead of bare `ValueError`.**
  `select_tautomers`'s "both k and window given", "k<1", and "neither k nor
  window given" checks now raise `ConfigurationError`, closing a gap the
  CLI-level guard in `execute_tautomers` did not cover for direct Python API
  callers. `check_sdf_format`'s empty-molecule-ID check now raises
  `InputValidationError`, matching `check_smi_format`'s handling of the
  identical defect (an asymmetry between the two that had gone unfixed).

- **ANI2xt species conversion in the thermochemistry and health-check paths** -
  ANI2xt is constructed with `periodic_table_index=False` everywhere, so it
  expects 0-based network indices, but `ASE/thermo.py` and
  `auto3d models test` passed raw atomic numbers. Hydrogen was evaluated by the
  carbon network and carbon by the chlorine network, while N/O/F/S/Cl fell
  outside the seven networks entirely. `calc_thermo(..., "ANI2xt")` results
  from earlier releases are invalid. ANI2x was unaffected.

- **Case-insensitive engine matching in species conversion** - `create_model`
  dispatches case-insensitively, but species conversion previously required an
  exact `"ANI2xt"` match, so `auto3d models test ani2xt` loaded the correct
  model and then silently evaluated raw atomic numbers. Both now derive from
  the same `MODEL_ANI2XT` constant.

- **Padded atoms can no longer be mistaken for real ones** - a custom NNP
  declaring `species_pad=0` with 0-based species indices previously had every
  hydrogen's force zeroed and excluded from the convergence check, producing
  output marked `Converged=True` with an understated `fmax`. That masking
  happened before the FIRE optimizer step, and FIRE's velocity update is
  purely force-driven from `v = 0`, so every affected hydrogen was frozen at
  its input coordinate for the entire run - the output geometry itself was
  wrong, not merely the convergence metadata.

- **Geometric isomers are no longer discarded as enantiomers** - `enantiomer()`
  returned `True` for two empty descriptor lists because its loop body never
  executed. `enantiomer_helper` no longer does a pairwise, index-keyed
  comparison at all: it now deduplicates by `enantiomer_key(smi)` - a
  molecule's canonical SMILES paired with its mirror image's - which needs no
  atom mapping between two independently canonicalized structures and is exact
  on E/Z, since a reflection cannot change double-bond geometry and geometric
  isomers therefore never share a key. This also removes the latent failure
  where the old index-keyed comparison could raise `ValueError` on a legitimate
  pair and silently disable the filter for that whole batch, and it fixes a
  meso compound being emitted twice: the same key collapses a meso form against
  the string-inverted twin `amend_configuration_w` appends for it, which a
  pairwise enantiomer test could not recognize as one molecule written two
  ways. `enantiomer()` itself is fixed and still public; new public
  `are_enantiomers(smi1, smi2)` and `enantiomer_key(smi)` helpers are also
  available from `Auto3D.utils.stereochemistry`.

- **Tautomer enumeration preserves specified stereochemistry** - RDKit's
  `TautomerEnumerator` defaults to `SetRemoveSp3Stereo(True)`, so every output
  tautomer was written stereo-stripped and then re-enumerated downstream as
  unassigned. A submitted (S) molecule came back as (R) roughly half the time,
  at identical energy and undetectable from the output. Affects
  `enumerate_tautomer=True` runs only.

  Preserving sp3 and bond stereo this way is only safe for single-step
  flattening: across a multi-step path (D-erythrose reaching the shared
  2,3-enediol, which flattens both of its centers) RDKit restores a definite
  tag rather than leaving the center unspecified, and for one output that tag
  is the input's mirror image. A tautomer that reproduces the input's
  constitution with a different configuration is therefore rejected outright -
  without that check, D-erythrose came back with L-erythrose emitted as one of
  its own tautomers. Tautomers of a genuinely different constitution are left
  untouched, since a keto/enol shift can legitimately relabel an untouched
  center's CIP priority without inverting it, and no new descriptors are
  assigned.

- **SDF input no longer randomizes unspecified stereocenters** - the SDF path
  ignored `enumerate_isomers` entirely; the adapter did not accept it. With
  enumeration disabled, a molecule with unspecified stereo now logs a warning
  naming the count instead of silently emitting a mixture.

- **Hessian computed at the relaxed geometry, not the input one** - BFGS
  mutates the ASE atoms in place, but `mol`'s RDKit conformer was synced from
  them only at the end of `do_mol_thermo`, after `vib_hessian` had already
  read the conformer. The Hessian therefore described the input structure
  while the energy, the geometry classification, and the moments of inertia
  described the relaxed one, and since the relaxed coordinates are what get
  written, nothing in the output revealed the mismatch. `do_mol_thermo` now
  passes the relaxed positions to `vib_hessian` explicitly and defers the
  conformer sync until every thermo property has been set, so a record that
  fails partway through keeps its pristine input geometry instead of an
  unvalidated relaxed one.

- **Transition states are no longer indistinguishable from imaginary-mode
  artifacts** - `ignore_imag_modes=True` let ASE sort by absolute value and
  delete every imaginary mode alike, so a -400 cm-1 reaction coordinate was
  discarded on the same footing as a -15 cm-1 numerical artifact and a saddle
  point was reported as a minimum. Imaginary modes are now counted and sized
  over the vibrational subset only (see `N_imaginary_modes`,
  `Max_imaginary_mode_cm-1`, and `Is_transition_state` above), correctly
  excluding the translational/rotational modes among the raw 3N that
  `VibrationsData.get_energies()` returns.

- **Defaulted rotational symmetry number now warns, and multiplicity is
  validated rather than merely read** - `symmetry_number` defaulted to 1 with
  only an informational log line, biasing Gibbs energy low by
  `RT*ln(sigma)` - 1.47 kcal/mol for benzene - in a way that does not cancel
  between tautomers, isomers, or reaction partners the way it does between
  conformers of one species. Defaulting now warns once per run and says how
  to set the property; sigma is still not derived automatically from the
  molecular graph, since graph automorphisms overcount internal-rotor and
  hydrogen-permutation symmetry (12x for ethane, 128x for cyclohexane).
  Separately, an out-of-range `multiplicity` property - below 1, above
  `n_electrons + 1`, or of the wrong parity for the molecule's electron count
  - is now rejected with a warning and the radical-electron-derived value used
  instead, rather than parsed and used as-is: `multiplicity="-1"` previously
  became 4294967295 through RDKit's unsigned property accessor, giving a spin
  of over two billion and shifting Gibbs energy by 13.1 kcal/mol at 298.15 K.

- **Linearity is decided by moments of inertia and by off-axis atom distance,
  and isotope masses are honored** - `_is_collinear` used to apply an absolute
  1e-3 Angstrom rank tolerance to raw coordinates, putting the linear/nonlinear
  boundary only ~7 degrees off linear - inside CO2's own thermal bending
  amplitude, so a linear molecule merely left imperfectly optimized could flip
  to nonlinear and lose a real vibrational mode's zero-point energy. The
  boundary was then decided solely by the dimensionless ratio of the smallest
  to largest principal moment of inertia, placed by measurement at roughly 22
  degrees off linear for a small triatomic - an order of magnitude above CO2's
  thermal excursion and well below NO2, the most nearly-linear common
  genuinely bent species. That ratio alone is a size cutoff, not a shape test:
  the largest moment grows as N^2, so the same absolute bend shrinks the ratio
  as a molecule gets longer, and a long chain with substituents off its axis
  (e.g. 2,4,6-octatriyne, atoms 1.02 A off axis) could pass the ratio test and
  be called linear outright. `_is_collinear` now also requires no atom to sit
  more than 0.25 A from the principal axis (`LINEARITY_MAX_PERP_ANGSTROM`); a
  molecule is linear only when both the ratio and the off-axis distance agree.
  The 22-degrees-off-linear boundary from the ratio test still holds for small
  molecules where it was measured; the off-axis distance test is what now
  additionally catches longer, substituted chains the ratio alone misses.
  Moments of inertia now also honor isotope labels: molecules were previously
  converted to an ASE `Atoms` object from element symbol alone, so a deuterium
  label was silently given protium mass, giving wrong rotational constants and
  wrong zero-point energy.

- **A malformed or conformer-less record no longer aborts the whole batch** -
  `SDMolSupplier` yields `None` for a record it cannot parse, and
  `GetConformer()`, `GetProp('_Name')`, and `set_calculator` all previously ran
  before the try block, so one bad record raised an uncaught `AttributeError`
  and killed a run that may already have computed hundreds of Hessians - none
  of which are written until the loop ends. `calc_thermo` now skips such
  records with a logged warning, the same guard `SPE.py` already used.

- **`aimnet_hessian_helper` raises for an unrecognized model name** - its
  branch chain previously had no `else`, so any name matching none of its
  explicit cases - every aimnet registry alias (`aimnet2-2025`, `aimnet2-nse`,
  ...) and the lowercase `aimnet` - fell off the end returning `None`, which
  then flowed into `torch.autograd.functional.hessian` and failed with an
  error naming neither the model nor the dispatch. It now raises `ValueError`
  listing the recognized values. The AIMNET/registry branch of
  `_load_hessian_model` is also now routed through `ModelFactory`
  (`create_model(...).calculator`) instead of hand-rolling a second
  `AIMNet2Calculator`, and `ModelFactory.create` resolves built-in engine
  names before checking for a same-named file on disk, so a stray file named
  e.g. `ANI2xt` in the working directory can no longer shadow the built-in
  engine.

- **Unknown `optimizing_engine` names are rejected up front instead of
  failing silently inside a worker.** `optimizing_engine` validation
  prefix-matched on `"aimnet2"`, so a typo like `"aimnet2-2025x"` passed
  both `utils/validation.py`'s `check_valid_configuration` and the CLI's
  `CLIConfig` schema, survived config parsing, and only failed once a
  spawned worker tried to resolve it -- where `optim_rank_wrapper`'s
  per-chunk handler swallowed the error and the run quietly produced
  nothing. Both call sites now resolve the name through
  `models/preflight.py`'s `resolve_engine_name` (a pure, offline registry
  lookup), which raises `ConfigurationError` listing the valid registry
  aliases. `CLIConfig._validate_engine` and the three auxiliary CLI
  commands (`auto3d energy`/`optimize`/`thermo`) are now validated the same
  way -- those three previously passed `engine` straight through to
  `calc_spe`/`opt_geometry`/`calc_thermo` with no validation at all, despite
  a comment claiming it was "validated downstream". That downstream
  validation still does not exist: `calc_spe`, `opt_geometry`, and
  `calc_thermo` themselves remain unguarded, so a script that calls any of
  the three directly with a bad engine name gets exactly the old, opaque
  failure. Only the CLI layer (`auto3d run`/`energy`/`optimize`/`thermo`)
  rejects it up front.

- **The optimizing model's availability is verified, without loading it,
  before any worker is forked.** `WorkflowOrchestrator._validate_input` (and
  `smiles2mols`) call `preflight_model`, which resolves the engine name and
  confirms the model file can be obtained -- a cache hit, a successful
  download and checksum, or an ANI2xt/custom-path model that exists on disk
  -- before any chunk is processed. A cold cache with no network, a cached
  file whose checksum no longer matches, or an unwritable cache directory
  previously surfaced only inside a spawned worker's per-chunk handler,
  reported as an opaque "no 3D structure converged"; the failure now names
  the network, the cache directory (respecting `AIMNET_CACHE_DIR`), and, for
  a checksum mismatch, the exact file to delete. `preflight_model` resolves
  only the model's on-disk path
  (`aimnet.calculators.model_registry.get_registry_model_path`); it does
  **not** construct or load the model. An earlier version of this fix built
  the full model to validate it, which made the fast test suite construct a
  real AIMNet2 model six times over (wall time 20s -> 75s, peak RSS 1.38GB
  on a ~2GB box) and would have made every fast CI job attempt a network
  download; that version was replaced with the path-only check before
  landing, and `preflight_model` also lost its unused `device` parameter.
  Separately, the cache-directory-naming fallback inside `preflight_model`'s
  error handlers could itself raise: calling the real `get_cache_dir()` from
  inside a handler re-ran the same failing `os.makedirs` call that triggered
  the handler, double-faulting into a raw `PermissionError` instead of the
  intended `ModelLoadError` and losing the `AIMNET_CACHE_DIR` hint along
  with it. The directory is now resolved once, before the `try`, as a plain
  string that cannot itself fail. The two "no 3D structure converged"
  messages in `workflow.py` were reworded to state what pre-flight has
  actually ruled out, replacing a stock three-reason guess ("1. Allocated
  memory is not enough; 2. invalid SMILES; 3. Patience is too small") that
  named causes irrelevant to, e.g., a cold cache behind a firewall.

- **`main()`/`smiles2mols()` report every input molecule that produced no
  output, by ID.** `find_smiles_not_in_sdf` existed, was exported, and was
  tested, but had no production caller, so a molecule that vanished
  mid-pipeline left no trace anywhere reachable from `main()`'s return
  value. `WorkflowOrchestrator._finalize_output` now reconciles the original
  input against the final, decoded output SDF -- via `find_smiles_not_in_sdf`
  for `.smi` input, and a new `find_ids_not_in_sdf` for `.sdf` input -- and
  populates `self.failures`; `main()` carries that list through as
  `WorkflowResult.failures` (the existing `str`-subclass return type, not a
  new one -- it already carried `n_molecules`/`n_conformers`).
  `smiles2mols` calls `find_smiles_not_in_sdf` directly and logs the result,
  since its `list[Chem.Mol]` return has no carrier for a failure list.
  `auto3d run`'s CLI summary and `--json` output now report *which*
  molecules failed, replacing a count derived as
  `max(0, input_count - molecules)` that silently floored to zero whenever
  tautomer enumeration made the output count legitimately exceed the input
  count and could never say which molecule was lost.

- **Warnings logged via `get_logger(__name__)` now reach the run's
  `Auto3D.log` file, not just stderr.** `get_logger` produces loggers under
  the `Auto3D.*` tree, but the worker processes' `QueueHandler` (the
  mechanism that feeds `Auto3D.log`) was attached only to the case-distinct,
  unrelated `auto3d` tree, so no warning issued through `get_logger` --
  including several diagnostics added earlier in this release, e.g. the
  stereochemistry-change count and the symmetry-number default warning --
  ever reached the run log; `Auto3D.workflow`, `Auto3D.utils.chemistry`, and
  one warning in `Auto3D.batch_opt.batchopt` avoided this only by logging
  through `auto3d` directly. `workflow_workers.py`'s worker functions
  (`isomer_wrapper`, `optim_rank_wrapper`) now attach a `QueueHandler` to
  both the `auto3d` and `Auto3D` trees. A gap remains: a warning fired
  purely in the main process, outside `chunk_manager`/`workflow.py` (i.e.
  not inside a spawned worker, and not one of the call sites above that
  already logs through `auto3d`), still reaches only stderr, not
  `Auto3D.log`.

- **`--verbose` shows a full traceback for an unexpected (non-`Auto3DError`)
  failure.** `handle_error` previously printed only `str(error)` at every
  verbosity, so an internal bug (e.g. a bare `KeyError('ID')` from a missing
  SDF property) rendered as an unactionable red box with no file, line, or
  stack -- and every CLI entry point funnels through `handle_error`. The
  panel now always names the exception type and points at `-v`/`--verbose`;
  passing `-v` (or, for the legacy `auto3d parameters.yaml` entry point,
  setting `verbose: true` in the YAML, which has no `-v` flag of its own)
  additionally prints the traceback via `rich.traceback.Traceback`. Wired
  into every CLI command (`run`, `energy`, `optimize`, `thermo`, `tautomers`,
  `models test`, and the legacy YAML path).

- **`EnForce_ANI`'s type-switched second parameter is gone.** It was
  `name_or_batchsize: str | int | None`, switching between a model name (the
  pre-adapter API) and a batch size, and passing a string warned that it would be
  *"removed in Auto3D v2.0"*. The package reached 3.0.0 with it still in place,
  two majors past its own removal notice, and no caller in `src/` ever passed one.
  The signature is now `EnForce_ANI(model_adapter, batchsize_atoms=16384)` and
  `_legacy_forward` (55 lines dispatching on `self.name`) is deleted.

  **Migration:** build an adapter with `Auto3D.model_factory.create_model` and pass
  it as the first argument. A string in the second position now raises `TypeError`
  naming the parameter — without that guard, removing the union would have silently
  assigned a model name to `batchsize_atoms` and failed much later inside batching,
  as a comparison error mentioning neither the parameter nor the removal.

- **`use_parallel_embedding` is now reachable.** Parallel conformer embedding
  existed as a constructor argument on the isomer engine with no route from
  `Auto3DOptions`, so no `main()` or `smiles2mols` run could turn it on and the
  module behind it was reachable only from tests — which is why an audit listed
  `isomers/parallel_embed.py` as dead code. Three fields now flow from
  `Auto3DOptions` through `CLIConfig` (so they work from a YAML config too) to
  both isomer-engine construction sites: `use_parallel_embedding`,
  `parallel_workers`, and `parallel_embedding_threshold`, the last of which keeps a
  run serial below a given molecule count because spawning processes for a handful
  of molecules costs more than it saves.

  Wiring only the boolean would have half-plumbed it: the other two are read by the
  same code path and would have stayed at their constructor defaults, leaving the
  worker count and the batch-size gate untunable.

  **Default is unchanged (off).** Enabling it changes a run's resource profile,
  which should be the caller's choice rather than something they discover.

- **A monatomic molecule no longer crashes the ANI2xt thermochemistry path.**
  `aimnet_hessian_helper` built its species list with `numbers.squeeze()`, which
  collapses the `(1, 1)` tensor of a one-atom molecule to 0-d; `.tolist()` then
  returns a bare `int`, and iterating it raises `TypeError`. Nothing skipped the
  branch, because `vib_hessian` builds the Hessian *before* `_detect_geometry`
  runs three lines later — so a lone atom died inside the catch-all handler and
  was reported as `Thermo_failed` rather than as monatomic. Now `reshape(-1)`.

- **A custom NNP is handed the same charge dtype by both halves of a
  `calc_thermo` call.** The Hessian path passed the int64 tensor built from a
  Python `int`, while the optimization half of the same call passes float32 via
  `pad_from_mols` — so a model that does arithmetic on the charge, or that is
  dtype-sensitive, produced two different answers in one run. Charge is now cast
  to the coordinates' dtype. (The remaining float64-vs-float32 *coordinate*
  difference between the two paths is deliberate: the Hessian is built in double.)

- **`calc_thermo` and `auto3d thermo` accept engine names in any case, like
  every other entry point.** `ModelFactory.create`, `resolve_engine_name`,
  `to_model_species` and `check_engine_supports_molecules` all fold case; the two
  dispatch sites in `ASE/thermo.py` did not. So `calc_thermo(path, "ani2x")` and
  `auto3d thermo -e ani2x` passed every gate, missed the ANI branch, fell through
  to the aimnet-registry branch, and died with `AttributeError: 'ANI2xAdapter'
  object has no attribute 'calculator'` in the generic "Unexpected Error" panel
  at exit 1 — *after* paying for model construction. `auto3d run -e ani2x` worked,
  so two entry points disagreed about the same string. A custom-NNP path is still
  matched with its case intact, since filesystem paths are case-sensitive on most
  platforms, and an unrecognized name still raises.

- **An impossible `symmetry_number` is reported instead of silently used or
  clamped.** `max(1, int(...))` turned `"0"` and `"-3"` into σ=1 with nothing
  logged, while every other invalid value in that function warns; and there was
  no upper bound at all, so a mistyped `"1000000"` was accepted and shifted Gibbs
  energy by *R·T*·ln(10⁶) = **8.2 kcal/mol** at 298 K. Values outside 1–60 now
  warn and fall back to σ=1. The ceiling is the largest external rotational
  symmetry number any real molecule has — 60, for the icosahedral point groups
  (C₆₀, B₁₂H₁₂²⁻). `_resolve_multiplicity`, two functions below, already bounded
  and parity-checked its own property.

- **`Auto3DOptions.max_confs`'s docstring no longer understates the conformer
  budget by two orders of magnitude.** It claimed `None` uses
  `num_heavy_atoms - 1`. The actual rule is
  `min(max(1, num_heavy, 2·8.481·num_rotatable^1.642), 1000)`, and the
  rotatable-bond term dominates: glycerol gets **238**, not 5. The corrected
  docstring quotes that number and a test pins it.

- **`STANDARD_PRESSURE` is read rather than re-typed.** The constant had no
  reader anywhere in `src/` or `tests/` while `do_mol_thermo` hardcoded `101325`
  twice, so editing it would have changed nothing. Reported values are unchanged.

- **Duplicate removal no longer deletes a distinct stereoisomer.** Both
  conformer filters treated a pair as duplicates on heavy-atom RMSD plus an
  energy check, with nothing asking whether the two were the same compound.
  `ranking.species_id` strips `<isomer>_<conformer>`, so every enumerated
  stereoisomer of one input arrives in one group, and `GetBestRMS` between two
  diastereomers of a 1,4-disubstituted ring is small: **0.300 Å** measured
  between cis- and trans-4-*tert*-butylcyclohexanol, 0.335 Å for
  cyclohexane-1,4-diol, both at or below the 0.3 Å default `threshold`. Only the
  0.23 kcal/mol duplicate-energy tolerance stood between them and a collapse, and
  ring diastereomers that close are ordinary — so raising `--threshold`, a
  documented knob, could make one of two distinct compounds vanish from the
  output with nothing logged. A pair must now also *be the same compound*, judged
  by stereochemistry perceived from the coordinates
  (`Auto3D.utils.stereo_check.species_key`) rather than from tags that a foreign
  SDF may not carry. Applied to `filter_unique_optimized` **and** the legacy
  `utils.chemistry.filter_unique`, so the defect is not still reachable through
  `ConformerRanker(use_optimized_filtering=False)`. No effect on single-isomer
  inputs, where every conformer has the same key.

- **A duplicate pair can no longer escape by straddling an energy boundary.**
  `filter_unique_optimized` grouped molecules by energy and only RMSD-compared
  within a group, measuring each against its group's *minimum*. Two molecules
  2×10⁻⁶ eV apart could therefore land in different groups — one just inside the
  window, the next just outside — and never be compared at all: three
  bit-identical geometries at 0.0 / 0.099999 / 0.100001 eV all survived, which is
  how a `k=5` request returned five slots holding two distinct structures. A
  group now ends only where the gap to the *previous* molecule exceeds the
  duplicate energy tolerance, which no duplicate pair can straddle, making the
  result identical to comparing every pair. `energy_cluster_window` keeps its
  meaning as a performance knob and can no longer become a correctness hole.

- **`Converged` and `fmax` in the output SDF now describe the same geometry.**
  The optimizer decided convergence from the force measured *before* its last
  FIRE step and then took that step anyway, while `fmax` is recomputed at the
  final geometry — so one record asserted both a convergence flag for one
  geometry and a force for another. A consumer filtering on `fmax <= opt_tol` and
  one filtering on `Converged == "True"` got different sets from the same file.
  Measured on a harmonic potential at `opt_tol = 0.01 eV/Å`, `Converged=True`
  came back beside fmax up to **6.9× the tolerance**; the discrepancy grows with
  stiffness, which is why a soft test case shows it as negligible. The force
  criterion is now tested before the step, and a structure that has met it keeps
  the geometry its force was measured at. Convergence decisions are unchanged and
  the trajectory of every still-moving structure is bit-identical; only the
  reported geometry of a converged structure moves, back by the one step that
  used to follow its own measurement. Deriving the flag from the final force
  instead was rejected: it would flip structures to `Converged=False`, which the
  filters **drop**, trading a wrong label for a deleted conformer.

- **A failed chunk now says why on stderr, not only in the run log.** Worker
  processes log through a `QueueHandler` whose collector had a `FileHandler` as
  its only destination, so a chunk that died wrote its traceback to
  `<job_dir>/Auto3D.log` and told the user nothing. The *loss* was reported —
  reconciliation names the missing molecules and the run exits 6 — but the
  *cause* was not, so a systematic bug failing every chunk identically was
  indistinguishable from a batch of hard molecules and read as "N molecules
  produced no conformer". WARNING and above now also go to stderr (keeping
  stdout clean for `--json`); INFO stays in the run log, where the step-by-step
  narrative belongs. Fixed at the collector, so it covers every worker
  diagnostic rather than the one call site — including the sibling "no optimized
  structures were produced" warning, which was equally invisible.

- **The test suite no longer depends on the order its tests run in.** No
  shipped behavior changes here, but the suite is how this release is verified,
  so it is recorded. With `pytest-randomly` installed -- as it is in a typical
  dev environment, though the repo does not declare it -- `pytest tests/`
  shuffles the order by default, and three runs of the same commit produced 0,
  1 and 13 failures. CI does *not* install it, so CI's order is fixed and only
  one of the three causes below was costing it anything; the other two were
  latent there, and would surface on CI the first time a test module is added
  or renamed, with no code change to blame. Three independent causes, all
  pre-existing:

  - A test patched `Auto3D.cli.errors.handle_error`, but
    `cli/commands/run.py` copies that function into its own namespace with
    `from ... import handle_error` at import time, and the CLI imports `run`
    lazily. Whenever that test was the first to reach the lazy import, `run`
    captured the stub permanently -- `monkeypatch` restored the module it had
    patched and could not know a second module had copied the value meanwhile.
    The leaked stub swallows the exception it is handed, so 13 later tests
    across six CLI modules saw exit 0 where they expected a non-zero code.
  - A test evicted `Auto3D.ASE.thermo` from `sys.modules` and re-imported it
    without restoring the original, which does not refresh a module but builds
    a second one with its own globals. 182 tests downstream, a thermo test
    patched a flag on one copy and called a helper bound to the other.
  - `main()` sets the multiprocessing start method to `spawn` process-wide (a
    deliberate fix: forking from a CUDA-initialized process breaks the child),
    which outlived the test that called it. A `parallel_embed` test gates on
    `get_start_method() != "fork"`, so it *skipped* whenever any
    `main()`-calling test was scheduled ahead of it -- which in CI's fixed order
    was every run. This is the one cause that was costing CI real coverage, and
    the CI skip count dropping from 2 to 1 is the evidence.

  `tests/conftest.py` now imports Auto3D's modules eagerly so module identity
  is fixed before any test can patch anything, restores the start method after
  each test, and asserts per test that Auto3D's modules come out as they went
  in -- naming the guilty test and repairing the damage, rather than letting it
  surface as unrelated failures later. Twelve seeds now give identical pass and
  skip counts.

## [3.5.0-dev] - 2026-06-13 — never published

> Tagged `v3.5.0` in git and never released under *that version number*.
> Retained as a development record. **The changes below did reach users**: they
> are part of the 3.0.0 release above, which is what pip installs. In
> particular, note the unbundling of AIMNet2 (first use now requires network)
> and the `S_hartree` -> `S_hartree_per_K` rename if you are upgrading from
> 2.3.1.

### Breaking Changes

- **Python 3.11+ and PyTorch 2.8+ required** - Dropped support for Python 3.10
  and PyTorch < 2.8. `torchani` now requires >= 2.8 for the ANI2x/ANI2xt engines.

- **Bundled AIMNet2 `.jpt` models removed** - AIMNet2 is now provided by the
  `aimnet` package (a core dependency) instead of files shipped inside Auto3D.
  Models are auto-downloaded and sha256-validated into `~/.cache/aimnet` on
  first use; set `AIMNET_CACHE_DIR` to override the cache location. Network
  access is required once per model.

- **Default AIMNet energies and forces differ from 3.x** - The `aimnet`
  registry `.pt` externalizes D3 dispersion (vs the embedded-D3 `.jpt` used in
  3.x). Absolute `E_tot` values shift and conformer rankings may differ
  slightly as a result.

- **Thermo entropy property renamed** - The thermochemistry output SDF property
  `S_hartree` is now `S_hartree_per_K`, correctly reflecting its units
  (Hartree/Kelvin). Update any code that reads the old property name.

### Added

- **Registry model selection** - `optimizing_engine` now accepts any `aimnet`
  registry name (`aimnet2`, `aimnet2-2025`, `aimnet2-nse`, `aimnet2-pd`, ...) and
  custom model file paths, in addition to `AIMNET`, `ANI2x`, and `ANI2xt`.
  `AIMNET` remains an alias for the registry default `aimnet2`.

- **CLI surfaces the registry** - `auto3d models list` now shows the AIMNet2
  registry families, and `auto3d models info` reports the correct 14-element
  AIMNet2 set (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I).

- **First-class property subcommands** - `auto3d energy`, `auto3d optimize`,
  `auto3d thermo`, and `auto3d tautomers` expose single-point energy, geometry
  optimization, thermochemistry, and tautomer ranking from the CLI (previously
  Python-only). Each supports `--engine`, `--gpu/--no-gpu`, `--gpu-idx`,
  `-o/--output`, and `--json`.

- **`auto3d models test <engine>`** - loads an engine and runs a tiny forward
  pass as a health check (catches a missing torchani, a failed aimnet registry
  download, or a broken custom model file before a full run).

- **Live optimization progress** - interactive `auto3d run` shows a live panel
  (converged / active / dropped / step) during geometry optimization instead of
  a static spinner.

- **CLI ergonomics** - `auto3d run` gains `--job-name` and `--save-intermediate`;
  `config init` gains `--force`; choice flags use enums with shell completion;
  input paths are validated up front; and commands return differentiated exit
  codes (2 config/input, 3 dependency, 4 GPU, 5 model).

- **API additions (backwards-compatible)** - `calc_spe`, `opt_geometry`, and
  `calc_thermo` accept `out_path`, `use_gpu`, and `allow_tf32`. A canonical
  `generate_conformers` alias for `main()` is exported (`main` still works), and
  `get_stable_tautomers` / `select_tautomers` are now part of the public API
  (`Auto3D.__all__`). `main()` returns a `WorkflowResult` -- a `str` subclass
  holding the output SDF path (drop-in for the previous return) plus
  `n_molecules` / `n_conformers` counts.

### Changed

- `use_ensemble` no longer loads a bundled 8-model ensemble file. A single
  registry member is used; passing `use_ensemble=True` now emits a warning.

- **`allow_tf32` now applies to the energy/optimize/thermo paths.** These
  previously selected the device inline and ignored TF32; they now route through
  the shared device + torch configuration, so enabling TF32 affects them too
  (a small numerical change for anyone who had set it expecting it to apply).

- **Thermochemistry reference temperature is now 298.15 K** - The default
  temperature for thermodynamic property calculation changed from 298 K to the
  standard 298.15 K.

### Fixed

- **`smiles2mols()` no longer silently drops inputs that share an InChIKey** -
  Distinct inputs that collapse to the same standard InChIKey (e.g. some
  tautomers, or the same molecule written two ways) are now disambiguated with a
  suffixed id and a log message instead of being dropped.
- **Energy-guarded conformer deduplication** - Conformers within the heavy-atom
  RMSD threshold are merged only when their energies also agree within
  `DEFAULT_DUPLICATE_ENERGY_TOL`, so genuine O-H/N-H rotamers are no longer
  collapsed.
- **Thermochemistry robustness** - Spin multiplicity is derived from the
  molecule's radical electrons (with a warning that NNP energies are
  closed-shell), and imaginary vibrational modes are ignored rather than
  failing the whole molecule.
- **GPU index is validated up front** - An out-of-range `gpu_idx` now raises a
  clear configuration error instead of crashing inside a worker; a CPU run with
  a list of GPU indices no longer spawns redundant contending workers.
- **CLI reports a real failure count** - `auto3d run` reports the number of
  input molecules that produced no conformer instead of always reporting zero.
- **Deterministic file handling** - `combine_smi` preserves input order, and
  `.smi` molecule indexing is gap-free when blank lines are present.
- **Read the Docs build** - the docs build now runs on Python 3.11 to match
  `requires-python`, fixing the failing hosted documentation build.

### Removed

- Dead `torch.jit.optimized_execution` guard in the batch optimizer (a no-op for
  the eager-mode model wrapper).

## [3.0.0-dev] - 2026-01-02 — never published

> Tagged `v3.0.0` in git and never released to any package channel. The version
> number is reused by the release above, which is the 3.0.0 users actually get:
> PyPI went 2.3.1 -> 3.0.0, with no 3.x in between. conda-forge remains on
> 2.3.0 until `aimnet` is packaged for conda (see
> `docs/source/howto/conda_build.rst`). Retained as a development record.

### Breaking Changes

- **Removed `options()` function** - Use `Auto3DOptions` dataclass instead
  ```python
  # Before (v2.x)
  from Auto3D.auto3D import options, main
  args = options("input.smi", k=1)
  main(args)

  # After (v3.0)
  from Auto3D import Auto3DOptions, main
  config = Auto3DOptions(path="input.smi", k=1)
  main(config)
  ```

- **CLI now uses subcommands** - Primary command is `auto3d run`
  ```bash
  # Before (v2.x)
  auto3d input.smi --k=1

  # After (v3.0)
  auto3d run input.smi --k=1
  ```

- **Python 3.10+ required** - Dropped support for Python 3.7-3.9

- **Default optimization parameters changed**:
  - `opt_steps`: 5000 → 2000
  - `patience`: 1000 → 250
  - `convergence_threshold`: 0.003 → 0.01

### Added

- **Modern CLI with Typer and Rich**
  - Beautiful terminal output with progress bars
  - Syntax-highlighted configuration display
  - Shell completion for bash, zsh, fish
  - Helpful error messages with suggestions

- **New CLI subcommands**
  - `auto3d run` - Main conformer generation
  - `auto3d config init` - Generate configuration template
  - `auto3d config show` - Display configuration
  - `auto3d config validate` - Validate configuration
  - `auto3d models list` - List available NNP models
  - `auto3d models info` - Show model details
  - `auto3d validate` - Validate input files

- **Type-safe configuration with `Auto3DOptions` dataclass**
  - Full IDE support with type hints
  - Validation at creation time
  - Backward-compatible dict-like access

- **`ModelFactory` API for direct model access**
  ```python
  from Auto3D import create_model
  model = create_model("AIMNET", device=torch.device("cuda:0"))
  ```

- **Single-model AIMNet mode** (~35x faster)
  - Default uses single model for geometry optimization
  - Set `use_ensemble=True` for highest accuracy

- **`NNPModel` Protocol for custom models**
  - Clear interface for custom neural network potentials
  - Runtime protocol checking

- **Performance options**
  - `allow_tf32` parameter for Ampere+ GPU acceleration
  - `AUTO3D_COMPILE_MODEL` env var for torch.compile()
  - `AUTO3D_USE_ENSEMBLE` env var for ensemble control

- **Comprehensive exception hierarchy**
  - `Auto3DError` base class
  - Specific exceptions: `ConfigurationError`, `ModelError`, `GPUError`, etc.

- **Structured logging** throughout the codebase

### Changed

- Simplified imports: `from Auto3D import Auto3DOptions, main, smiles2mols`
- Improved error messages with actionable suggestions
- Better memory management for large datasets
- Optimized batch processing

### Deprecated

- Legacy YAML-only invocation (`auto3d parameters.yaml`) still works but is deprecated

### Fixed

- Various bug fixes and stability improvements
- Better handling of edge cases in stereoisomer enumeration

## [2.3.1] - 2024-08-13

- Published to PyPI. No CHANGELOG entry was written at the time; recorded here
  so the file and the package index agree.

## [2.3.0] - 2024-08-02

- Published to PyPI and conda-forge. No CHANGELOG entry was written at the time;
  recorded here for the same reason.

## [2.2.10] - 2024-03-29 — never published

> Present in this file but absent from PyPI, which went 2.2.9 -> 2.3.0.

### Fixed
- Minor bug fixes

## [2.2.9] - 2024-03-15

> PyPI records this upload as 2024-02-13. The date above is as originally
> written; the discrepancy is noted rather than overwritten.

### Changed
- Performance improvements

## [2.2.5] - 2023-12-20

### Added
- Initial AIMNet2 integration

## [2.2.1] - 2023-10-01

### Changed
- AIMNet2 is now the default model (replacing original AIMNet)

### Deprecated
- Original AIMNet model deprecated

## [2.0.0] - 2023-06-01

### Added
- ANI2xt model support
- Tautomer enumeration
- Improved isomer handling

### Changed
- Major refactoring of optimization engine

## [1.0.0] - 2022-10-01

### Added
- Initial release
- ANI2x and AIMNET support
- RDKit and Omega isomer engines
- GPU acceleration
- Multi-process support

---

## Documentation & Reporting Issues

- Documentation: [auto3d.readthedocs.io](https://auto3d.readthedocs.io/)
- Bugs & feature requests: [GitHub Issues](https://github.com/isayevlab/Auto3D_pkg/issues)
