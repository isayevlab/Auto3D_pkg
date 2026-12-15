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

   from pathlib import Path
   import torch
   import torch.nn as nn


   class HarmonicDemoPotential(nn.Module):
       """Minimal custom potential illustrating Auto3D's (coords, species, charges) contract."""

       __constants__ = ["coord_pad", "species_pad"]

       def __init__(self) -> None:
           super().__init__()
           self.coord_pad: float = 0.0
           self.species_pad: int = -1

       def forward(
           self,
           coords: torch.Tensor,
           species: torch.Tensor,
           charges: torch.Tensor,
       ) -> torch.Tensor:
           # Mask padded atoms so they never contribute to energy or forces
           mask = (species != self.species_pad).unsqueeze(-1)
           real_coords = coords * mask
           # Simple harmonic well centered at origin (returns shape (B,) in eV)
           return 0.01 * (real_coords**2).sum(dim=(1, 2)) + 0.0 * charges


   model = HarmonicDemoPotential().eval()

   # Preferred: save as TorchScript archive (no pickle execution on load)
   scripted = torch.jit.script(model)
   torch.jit.save(scripted, "my_potential.pt")

At load time, Auto3D inspects ``coord_pad``, ``species_pad``, and the
``forward`` signature (catching swapped argument orders such as
``(species, coords, charges)`` immediately with a descriptive
:class:`~Auto3D.PotentialLoadError`) and verifies that the returned energy
tensor has shape ``(batch_size,)``.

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
   with ``allow_unsafe_pickle=True`` (for example via
   ``load_potential("./my_potential.pt", allow_unsafe_pickle=True)`` or
   ``load_custom_module(path, device, allow_unsafe_pickle=True)``). When opted
   in, Auto3D emits a ``UserWarning`` and loads the checkpoint via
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
``(resolved_path, (st_mtime_ns, st_size, st_ino), device, compile_model, double)``.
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

         # Inspect resolved spec and cache status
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

         result = generate_conformers("CCO", potential="./my_potential.pt", top_k=3)
         print(result.summary())

When to Graduate to a Plugin
----------------------------

A standalone custom ``.pt`` file is ideal for quick prototyping. If your
potential needs custom element/charge/spin :class:`~Auto3D.plugins.Capabilities`,
analytic Hessians, custom species encoding, non-PyTorch backends, or
discoverability by name across CLI commands, package it as a plugin using
:doc:`plugins`.
