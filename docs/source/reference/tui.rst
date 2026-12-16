Terminal UI, Live Dashboard, and Inspector
==========================================

Auto3D 4.0 ships with a layered terminal experience: a zero-extra Rich live
dashboard for running jobs, an inspection & Boltzmann-analysis CLI with 2D
Unicode Braille molecular rendering, an 18-column Periodic Table element
coverage view, and an optional 4-tab interactive Textual TUI workbench
(``Auto3D[tui]``).

Rich Live Run Dashboard
-----------------------

During interactive terminal runs (``auto3d run``, ``auto3d energy``,
``auto3d optimize``, ``auto3d thermo``, ``auto3d tautomers generate``),
``RunDashboard`` consumes typed ``RunEvent`` telemetry and renders a live Rich
layout on ``stderr``:

- **Run header**: Auto3D version, command, input label, active potential,
  resolved device(s) with memory budget (GB), selection criterion,
  molecule/chunk counts, and elapsed time.
- **Stage timeline**: live spinner and elapsed timings across ``Preflight``,
  ``Plan``, ``Tautomers``, ``Isomers``, ``Load Potential``, ``Optimize`` /
  ``Energy`` / ``Thermo``, ``Rank & Dedup``, and ``Finalize``.
- **Batch optimization telemetry**: per-device/job bucket progress, step
  counters, converged/active/dropped/``NaN`` (``non_finite``) conformer counts,
  median :math:`F_{\max}` (eV/Å), step throughput, active atom batch size
  (``batch_atoms``), and multi-GPU worker status.
- **Item telemetry**: per-molecule progress, active item ID, sub-stage detail,
  ok/fail/TS/skip counters, throughput, and ETA during per-molecule stages
  (``isomers``, ``energy``, and ``thermo``).
- **Advisory feed**: captures parent ``Auto3D`` log warnings/errors (and
  ``INFO`` under ``-v``) without tearing Rich ``Live`` frames, displaying the
  most recent advisories cleanly inside the dashboard.
- **Responsive layout**: automatically switches between a side-by-side split
  layout (terminal width ≥ 88 columns) and a stacked single-column layout on
  narrower terminals.

``UiMode`` Auto-Degradation
---------------------------

Auto3D resolves one of four display modes (``UiMode``) in strict priority order
so interactive terminals stay rich while CI logs, SLURM batch scripts, and Unix
pipelines stay clean and parseable:

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Mode
     - When selected
     - Output behavior
   * - ``JSON``
     - ``--json`` is passed
     - No progress UI; emits one strict RFC-8259 JSON document to ``stdout``
       with foreign stdout redirected to ``stderr``.
   * - ``QUIET``
     - ``-q`` / ``--quiet`` is passed
     - Suppresses progress and non-error summaries; buffers foreign stdout
       unless an error escapes.
   * - ``LIVE``
     - ``--progress on``, or ``AUTO3D_PROGRESS=on|1|true|yes``, or
       ``--progress auto`` on an interactive TTY (``stderr.isatty()``) outside
       CI/dumb terminals
     - Renders the animated Rich ``Live`` run dashboard on ``stderr`` with log
       capture.
   * - ``PLAIN``
     - ``--progress off``, or ``AUTO3D_PROGRESS=off|0|false|no``, or
       ``TERM=dumb``, or ``CI=true|1|yes``, or non-TTY ``stderr`` (pipes,
       SLURM/PBS logs)
     - Prints compact, throttled single-line progress updates without ANSI
       cursor control codes.

``auto3d inspect``: Ensemble Analysis & Braille 2D Structures
-------------------------------------------------------------

``auto3d inspect`` reads any Auto3D SDF file (or ``-`` from stdin), groups
conformers by molecule ID, selects Gibbs or electronic energies automatically
(``--basis auto``), and computes Boltzmann populations and Shannon effective
conformer counts:

.. math::

   N_{\text{eff}} = \exp\!\left(-\sum_{p_i > 0} p_i \ln p_i\right)

**Multi-molecule overview**

.. code-block:: console

   auto3d inspect library_out.sdf

Displays a summary table showing molecule ID, formula, conformer count, minimum
energy (Hartree), energy span (kcal/mol), :math:`N_{\text{eff}}`, and issue
count.

**Single-molecule detailed view**

.. code-block:: console

   auto3d inspect library_out.sdf --mol ibuprofen --sort boltzmann

When filtered to one molecule (or when the SDF contains one molecule),
``auto3d inspect`` renders:

- Metadata summary (formula, molecular weight, canonical SMILES, formal charge,
  spin multiplicity, atom/heavy/rotatable-bond counts, basis, temperature,
  :math:`N_{\text{eff}}`, energy span)
- **2D Unicode Braille structure preview** with CPK element coloring (disable
  with ``--no-structure``)
- Ranked conformer table with absolute energy, relative energy (kcal/mol),
  Boltzmann percentage, proportional Unicode population bar, symmetry-aware
  heavy-atom RMSD to the lowest-energy conformer, final :math:`F_{\max}`, and
  status badges (``✓``, ``TS``, ``stereo``, ``osc``, ``not conv``,
  ``opt:<reason>``, ``thermo:<reason>``)
- **Thermochemistry breakdown panel** (``E``, ``ZPE``, ``H``, ``S``, ``G``,
  thermo model, imaginary modes) whenever thermochemistry properties are present

**Filtering and atomic export**

.. code-block:: console

   # Export converged, non-TS conformers covering 95% Boltzmann weight to CSV
   auto3d inspect library_G.sdf \
       --basis gibbs \
       --converged-only \
       --exclude-ts \
       --exclude-stereo-changed \
       --boltzmann-cutoff 0.95 \
       --export top95_boltzmann.csv

   # Export top 3 conformers per molecule to a new SDF
   auto3d inspect library_out.sdf --top 3 --export top3.sdf --force

Supported export formats: ``.sdf``, ``.csv``, ``.tsv``, and ``.json``.

Periodic Table Element Coverage
-------------------------------

Inspect any potential's supported elements in a compact 18-column terminal
Periodic Table (without importing PyTorch or RDKit):

.. code-block:: console

   auto3d potentials info aimnet2 --periodic-table
   auto3d potentials info aimnet2-pd --periodic-table
   auto3d potentials info ani2x --periodic-table

Supported elements are highlighted in bright cyan against dimmed unsupported
elements, accompanied by a compact element count and IUPAC symbol list.

Interactive Textual TUI Workbench (``Auto3D[tui]``)
---------------------------------------------------

Install the optional Textual extra (``textual>=8.0.0``) to unlock the
full-screen terminal workbench:

.. code-block:: console

   pip install "Auto3D[tui]>=4.0"

   # Launch directly or route a file / job directory to the matching tab
   auto3d tui
   auto3d tui conformers.sdf
   auto3d inspect conformers.sdf -i

When ``PATH`` is provided, ``auto3d tui`` routes ``.sdf`` files to
**Inspector** (loading the file directly), ``.smi``/``.smiles`` and
``.yaml``/``.yml``/``.json``/``.toml`` files to **Run Builder**,
``.log``/``.txt`` files to **Logs**, and job directories to **Logs** (when
``Auto3D.log`` is present) or to **Inspector** ready for a file path when
``Auto3D.log`` is absent.

The Textual workbench is organized into four tabs:

1. **1 Inspector**: interactive molecule and conformer browser with search,
   basis (``Auto`` / ``E`` / ``G``), sort (``Energy`` / ``Boltzmann`` /
   ``Fmax`` / ``Index``), temperature, converged-only, and exclude-TS controls;
   side-by-side **2D and rotatable 3D Unicode Braille molecular previews**
   (depth-sorted bonds, CPK atom coloring, explicit-H toggle); four detail
   sub-tabs (**Structure**, **Energy & Boltzmann**, **Thermochemistry**, and
   **SD Properties**); and an atomic **Export** modal writing filtered ``.sdf``
   or ``.csv`` files.
2. **2 Run Builder**: interactive form for ``quick``/``balanced``/``thorough``
   presets, loading ``.yaml``/``.yml``/``.json``/``.toml`` configs and saving
   ``.yaml`` configs, a live :class:`~Auto3D.Auto3DConfig` validation badge,
   input **Validate** preflight checks, auto/file/inline-SMILES input modes, a
   copy-pasteable ``auto3d run`` CLI preview (for shell or SLURM jobs),
   background execution with live telemetry, and an **Open in Inspector**
   handoff upon completion.
3. **3 Models & HW**: registered potentials table with capabilities and cache
   readiness, an 18-column Periodic Table element coverage view, a 5-registry
   plugin summary (``potentials``, ``optimizers``, ``isomers``, ``tautomers``,
   ``thermo``), a zero-CUDA hardware probe card (CPU, RAM, and ``nvidia-smi``
   GPUs), and **Fetch Weights** and **Run CH₄ Smoke Test** actions.
4. **4 Logs**: live run event, stage-milestone, and diagnostic advisory stream
   with severity filters (``ALL``, ``WARNING+``, ``ERROR``), **Open Log** file
   viewer (up to 5,000 lines from ``Auto3D.log`` or a job directory), and
   **Clear** controls.

Keybindings & Command Palette
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Single-key shortcuts pause automatically while typing in an ``Input`` field or
while a modal dialog is open:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Key
     - Action
   * - ``1`` / ``2`` / ``3`` / ``4``
     - Switch to **1 Inspector**, **2 Run Builder**, **3 Models & HW**, or
       **4 Logs**.
   * - ``h`` / ``l``
     - Rotate Inspector 3D Braille structure yaw by ``-15°`` / ``+15°``.
   * - ``k`` / ``j``
     - Rotate Inspector 3D Braille structure pitch by ``+15°`` / ``-15°``.
   * - ``H``
     - Toggle explicit hydrogens in the Inspector 3D Braille view.
   * - ``e``
     - Open the Inspector **Export** modal (``.sdf`` / ``.csv``).
   * - ``Escape``
     - Close the active modal dialog.
   * - ``q``
     - Quit the workbench.
   * - ``Ctrl+P``
     - Open Textual's **Command Palette** with custom Auto3D commands: tab
       switches (**Inspector Tab**, **Run Builder Tab**, **Models & Hardware
       Tab**, **Logs & Diagnostics Tab**), **Export Filtered SDF/CSV**,
       **Toggle Inspector E/G Basis**, and **Reset 3D View**.
