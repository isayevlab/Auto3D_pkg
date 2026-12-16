Custom PyTorch Potentials
=========================

You can use any trained PyTorch neural network potential directly with Auto3D
by passing its file path to ``potential=`` in Python or ``-p/--potential`` on
the CLI—without packaging a plugin or modifying Auto3D's source code.

The ``CustomModule`` Contract
-----------------------------

Every custom PyTorch model loaded by Auto3D must satisfy the
:class:`~Auto3D.plugins.CustomModule` protocol:

- Define two attributes on the module:

  - ``coord_pad: float`` — fill value used to pad coordinate slots for smaller
    molecules in a batch (typically ``0.0``).
  - ``species_pad: int`` — fill value used to pad atomic-number slots (typically
    ``-1`` or ``0``).

- Implement ``forward(self, coords, species, charges) -> energies`` with the
  exact argument order:

  1. ``coords``: ``torch.Tensor`` of shape ``(B, N, 3)`` in **Ångström**
  2. ``species``: ``torch.Tensor`` of shape ``(B, N)`` (``torch.long`` atomic
     numbers, padded with ``species_pad``)
  3. ``charges``: ``torch.Tensor`` of shape ``(B,)`` (molecular net formal
     charge, same floating-point dtype as ``coords``)

- Return ``energies`` of shape ``(B,)`` in **eV** (differentiable with respect
  to ``coords`` so Auto3D obtains forces via ``torch.autograd.grad`` and
  Hessians via ``torch.autograd.functional.hessian``).

.. important::

   For TorchScript models (``torch.jit.script``), declare
   ``__constants__ = ["coord_pad", "species_pad"]`` (or assign them as typed
   attributes in ``__init__``) so TorchScript preserves both attributes on the
   saved archive.

Minimal Example
---------------

.. code-block:: python

   import torch
   import torch.nn as nn


   class PairwiseDemoPotential(nn.Module):
       """Minimal translationally/rotationally invariant custom potential."""

       __constants__ = ["coord_pad", "species_pad"]
       cov_radii: torch.Tensor

       def __init__(self) -> None:
           super().__init__()
           self.coord_pad: float = 0.0
           self.species_pad: int = -1
           # Covalent radii (Angstrom) indexed by atomic number Z (0..118)
           radii = torch.full((119,), 0.77, dtype=torch.float32)
           radii[0] = 0.0
           radii[1], radii[6], radii[7], radii[8] = 0.31, 0.76, 0.71, 0.66
           self.register_buffer("cov_radii", radii)

       def forward(
           self,
           coords: torch.Tensor,
           species: torch.Tensor,
           charges: torch.Tensor,
       ) -> torch.Tensor:
           # Mask padded atoms and self-pairs before sqrt so autograd never sees sqrt(0)
           valid = species != self.species_pad
           z = species.clamp(min=0, max=118)
           eye = torch.eye(species.shape[1], dtype=torch.bool, device=coords.device).unsqueeze(0)
           pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye)

           diff = coords.unsqueeze(2) - coords.unsqueeze(1)
           dist_sq = (diff * diff).sum(dim=-1)
           dist = torch.sqrt(torch.where(pair_mask, dist_sq + 1e-8, torch.ones_like(dist_sq)))

           r_cov = self.cov_radii.to(dtype=coords.dtype)[z]
           r_eq = r_cov.unsqueeze(2) + r_cov.unsqueeze(1)

           # Smooth Morse bonding well (1,2 covalent bonds) + soft non-bonded steric repulsion
           morse = (1.0 - torch.exp(-1.8 * (dist - r_eq))) ** 2 - 1.0
           r_on, r_off = 1.15 * r_eq, 1.35 * r_eq
           t = ((dist - r_on) / (r_off - r_on).clamp(min=1e-4)).clamp(min=0.0, max=1.0)
           switch = 0.5 * (1.0 + torch.cos(3.141592653589793 * t))
           steric = 0.2 * (1.0 - switch) * (1.35 * r_eq + 0.25 - dist).clamp(min=0.0) ** 2

           pair_e = torch.where(pair_mask, switch * morse + steric, torch.zeros_like(dist))
           return 0.5 * pair_e.sum(dim=(1, 2)) + 0.01 * (charges.to(dtype=coords.dtype) ** 2)


   model = PairwiseDemoPotential().eval()

   # Preferred: save as TorchScript archive (no pickle execution on load)
   scripted = torch.jit.script(model)
   torch.jit.save(scripted, "my_potential.pt")

At load time, Auto3D inspects ``coord_pad``, ``species_pad``, and the
``forward`` signature (catching swapped argument orders such as
``(species, coords, charges)`` immediately with a descriptive
:class:`~Auto3D.PotentialLoadError`). At forward time (exercised immediately by
:func:`~Auto3D.test_potential` / ``auto3d potentials test``), Auto3D verifies
that the returned energy is a floating-point ``torch.Tensor`` of shape
``(batch_size,)``.

TorchScript vs. Eager ``torch.load`` Security Model
---------------------------------------------------

When loading a custom model path, Auto3D requires a TorchScript archive by
default:

1. **TorchScript archive (default, recommended)**: Loaded via
   ``torch.jit.load(path, map_location=device)``. Does not invoke Python
   unpickling of arbitrary classes, requires no external class definitions on
   ``sys.path``, and works cleanly across spawned multiprocessing workers.
   Passing ``compile_model=True`` on a TorchScript archive emits a
   ``UserWarning`` and runs the already-compiled archive as-is.
2. **Eager ``nn.Module`` checkpoints (explicit opt-in only)**: If the file is
   not a TorchScript archive, Auto3D raises :class:`~Auto3D.PotentialLoadError`
   by default instead of invoking Python ``pickle`` deserialization. To load a
   trusted eager ``nn.Module`` saved with ``torch.save``, explicitly opt in
   with ``allow_unsafe_pickle=True`` via the public APIs
   :func:`~Auto3D.load_potential`, :func:`~Auto3D.test_potential`, or
   :func:`~Auto3D.generate_conformers` (for example
   ``load_potential("./my_potential.pt", allow_unsafe_pickle=True)``,
   ``test_potential("./my_potential.pt", allow_unsafe_pickle=True)``, or
   ``generate_conformers("CCO", potential="./my_potential.pt", allow_unsafe_pickle=True)``).
   CLI commands and the other 3D workflows (:func:`~Auto3D.compute_energy`,
   :func:`~Auto3D.optimize_geometry`, :func:`~Auto3D.compute_thermo`,
   :func:`~Auto3D.generate_tautomers`) do not accept ``allow_unsafe_pickle``;
   export to TorchScript or pass a pre-loaded :class:`~Auto3D.plugins.Potential`
   instance from ``load_potential(...)`` instead. When opted in, Auto3D emits a
   ``UserWarning`` and loads the checkpoint via
   ``torch.load(path, map_location=device, weights_only=False)``. Because pickle
   deserialization can execute arbitrary code, **never enable
   ``allow_unsafe_pickle=True`` on untrusted ``.pt`` files**, and ensure the
   defining class module is importable. Eager ``nn.Module`` checkpoints support
   ``compile_model=True``.

CWD-Hijack-Safe Potential Resolution Order
------------------------------------------

To prevent an unrelated file in your working directory (for example, a file
named ``aimnet2``) from silently shadowing a built-in potential, Auto3D resolves
potential identifiers in a strict 5-step order:

1. **Explicit filesystem path** (contains a path separator such as ``./``,
   ``../``, ``/``, or ``\``, or is absolute): must be an existing regular file
   (directories and missing paths raise :class:`~Auto3D.ConfigurationError`).
2. **Registered single potentials and aliases** (case-insensitive, including
   ``ani2x``, ``ani2xt``, and any plugin-registered single potentials).
3. **Registered :class:`~Auto3D.plugins.PotentialFamily` instances** (such as
   ``aimnet2`` and all AIMNet2 registry variants)—checked *before* the current
   working directory.
4. **Bare filename in CWD**: matched only if it is an existing regular file
   (never a directory) and did not match steps 1–3.
5. **Unrecognized identifier**: raises :class:`~Auto3D.ConfigurationError`
   listing available potentials.

.. tip::

   Always pass an explicit relative or absolute path (e.g., ``./my_potential.pt``
   or ``/models/my_potential.pt``) for local files so resolution resolves in
   step 1 without ambiguity.

Stat-Based Cache Invalidation
-----------------------------

Loaded custom potentials are cached in memory keyed by
``("custom", resolved_path, (st_mtime_ns, st_size, st_ino), device, compile_model, double, allow_unsafe_pickle, deterministic)``,
where ``deterministic`` reflects ``torch.are_deterministic_algorithms_enabled()``.
If you retrain and overwrite ``./my_potential.pt`` in the same Python session or
Jupyter kernel, Auto3D automatically detects the updated file stat tuple, evicts
the stale cache entry, and loads the new weights. Call
:func:`~Auto3D.clear_potential_cache` to release all cached potentials manually.

Testing and Using a Custom Potential
------------------------------------

Smoke-test your custom model file on methane (verifying loadability, signature,
finite energies, and finite autograd forces) before running a large batch:

.. tab-set::

   .. tab-item:: CLI

      .. code-block:: console

         # Inspect resolved spec and cache status (zero-torch: shows default custom capabilities without loading the .pt file)
         auto3d potentials info ./my_potential.pt

         # Run a single-methane energy & force smoke test (float32 or float64)
         auto3d potentials test ./my_potential.pt --device cpu --dtype float32

         # Run conformer generation with the custom potential
         auto3d run molecules.smi -p ./my_potential.pt -k 3

   .. tab-item:: Python

      .. code-block:: python

         from Auto3D import generate_conformers, test_potential

         report = test_potential("./my_potential.pt", device="cpu")
         print(report)

         result = generate_conformers("CCO", potential="./my_potential.pt", device="cpu", top_k=3)
         print(result.summary())

When to Graduate to a Plugin
----------------------------

A standalone custom ``.pt`` file is ideal for quick prototyping. If your
potential needs custom element/charge/spin :class:`~Auto3D.plugins.Capabilities`,
analytic Hessians, custom species encoding, non-PyTorch backends, or
discoverability by name across CLI commands, package it as a plugin using
:doc:`plugins`.
