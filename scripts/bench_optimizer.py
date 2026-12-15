#!/usr/bin/env python3
"""Opt-in micro-benchmark for the Auto3D 4.0 geometry-optimization hot loop.

This is a manual baseline tool, NOT a test: it lives outside ``tests/`` so it
never runs in the default suite and never gates CI. Use it to get a wall-clock
and throughput signal before/after changes to the steppers, batched evaluator,
or size bucketing in ``Auto3D.engines.batch_opt``.

It builds a deterministic set of drug-like conformers in memory (RDKit ETKDGv3
with a fixed seed so starting geometries are identical run-to-run), then times
a single ``optimize_mols(...)`` pass and reports wall time, throughput, and
peak memory.

Examples::

    python scripts/bench_optimizer.py --potential aimnet2 --n 200 --steps 200
    python scripts/bench_optimizer.py --potential ani2xt --n 50 --device cpu
    python scripts/bench_optimizer.py --potential aimnet2 --device cuda:0

Note: step throughput is reported against the configured ``--steps`` as an
upper bound; individual conformers may converge and exit the active set early,
so steps/sec is a relative regression signal across runs on the same machine.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import TYPE_CHECKING, Any

resource: Any
try:
    import resource
except ImportError:  # Windows has no POSIX resource module
    resource = None

if TYPE_CHECKING:
    from rdkit import Chem

# A small, fixed pool of diverse drug-like molecules (real drugs and fragments).
# The pool is cycled to reach --n so the benchmark is deterministic at any size.
_SMILES_POOL: tuple[str, ...] = (
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
    "CC(=O)Nc1ccc(O)cc1",  # paracetamol
    "OC(=O)c1ccccc1O",  # salicylic acid
    "C1=CC=C(C=C1)C2=CC=CC=C2",  # biphenyl
    "CN1CCC[C@H]1c1cccnc1",  # nicotine
    "Cc1ccc(cc1)S(=O)(=O)N",  # p-toluenesulfonamide
    "C1CCC(CC1)NC(=O)c1ccccc1",  # N-cyclohexylbenzamide
    "Clc1ccccc1Cl",  # o-dichlorobenzene
    "OCC(O)C(O)C(O)C(O)CO",  # sorbitol
    "c1ccc2c(c1)cccc2",  # naphthalene
    "CC(C)(C)OC(=O)N1CCNCC1",  # boc-piperazine
    "Fc1ccc(cc1)C(=O)c1ccccc1",  # 4-fluorobenzophenone
    "COc1ccc(cc1)CCN",  # 4-methoxyphenethylamine
    "O=C1CCCCC1",  # cyclohexanone
    "CCN(CC)CCOC(=O)c1ccc(N)cc1",  # procaine
    "c1ccncc1",  # pyridine
    "CC1=CC(=O)CC(C)(C)C1",  # isophorone
    "Oc1ccc(cc1)C(=O)c1ccc(O)cc1",  # 4,4'-dihydroxybenzophenone
)


def _build_conformers(n: int, seed: int) -> list[Chem.Mol]:
    """Embed ``n`` deterministic 3D conformers with explicit hydrogens."""
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    params: Any = rdDistGeom.ETKDGv3()
    params.randomSeed = seed

    mols: list[Chem.Mol] = []
    for i in range(n):
        smiles = _SMILES_POOL[i % len(_SMILES_POOL)]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        mol = Chem.AddHs(mol)
        if rdDistGeom.EmbedMolecule(mol, params) != 0:
            continue
        mol.SetProp("_Name", f"bench{i}")
        mols.append(mol)
    return mols


def _peak_rss_mb() -> float | None:
    """Peak resident set size of this process in MiB, or None if unavailable."""
    if resource is None:
        return None
    max_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports ru_maxrss in bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return max_rss / (1024.0 * 1024.0)
    return max_rss / 1024.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--n", type=int, default=200, help="number of conformers (default: 200)")
    parser.add_argument(
        "--potential",
        default="aimnet2",
        help=(
            "neural network potential name or custom .pt path "
            "(e.g. aimnet2, aimnet2-2025, aimnet2-nse, aimnet2-pd, ani2x, ani2xt)"
        ),
    )
    parser.add_argument(
        "--optimizer",
        default="fire",
        help="registered step optimizer name (default: fire)",
    )
    parser.add_argument(
        "--steps", type=int, default=200, help="max optimization steps (default: 200)"
    )
    parser.add_argument(
        "--force-tol",
        type=float,
        default=0.01,
        help="max-force convergence threshold in eV/A (default: 0.01)",
    )
    parser.add_argument(
        "--device", default="cpu", help="torch device: auto, cpu, cuda, cuda:0, ..."
    )
    parser.add_argument("--seed", type=int, default=42, help="RDKit embedding seed (default: 42)")
    parser.add_argument(
        "--batch-atoms",
        type=int,
        default=1024,
        help="atoms per optimization batch (default: 1024)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="enable torch.compile acceleration where supported",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="allow TF32 matrix math on Ampere+ GPUs",
    )
    args = parser.parse_args(argv)

    import torch

    from Auto3D import OptimizationConfig, PropertyKey, load_potential
    from Auto3D.engines.batch_opt.driver import optimize_mols

    print(f"Building {args.n} conformers (seed={args.seed}) ...", flush=True)
    t0 = time.perf_counter()
    mols = _build_conformers(args.n, args.seed)
    build_s = time.perf_counter() - t0
    n_built = len(mols)
    if n_built == 0:
        print("ERROR: no conformers were embedded.", file=sys.stderr)
        return 1
    print(f"  embedded {n_built} conformers in {build_s:.2f}s", flush=True)

    config = OptimizationConfig(
        optimizer=args.optimizer,
        max_steps=args.steps,
        force_tol=args.force_tol,
        batch_atoms=args.batch_atoms,
    )

    # Load the potential OUTSIDE the timed region so weight download/deserialization
    # does not skew the optimization hot-loop measurement.
    print(f"Loading potential={args.potential} on device={args.device} ...", flush=True)
    potential = load_potential(
        args.potential,
        device=args.device,
        compile_model=args.compile,
        allow_tf32=args.allow_tf32,
    )
    device = potential.device
    is_cuda = device.type == "cuda"

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    print(
        f"Optimizing {n_built} conformers ({args.optimizer}) for up to {args.steps} steps ...",
        flush=True,
    )
    t0 = time.perf_counter()
    optimized = optimize_mols(mols, potential, config, copy=False)
    if is_cuda:
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    n_converged = sum(
        1
        for mol in optimized
        if mol.HasProp(PropertyKey.CONVERGED)
        and mol.GetProp(PropertyKey.CONVERGED).strip().lower() == "true"
    )
    confs_per_s = n_built / wall_s if wall_s > 0 else float("nan")
    steps_per_s = (n_built * args.steps) / wall_s if wall_s > 0 else float("nan")

    print("\n=== bench_optimizer results ===")
    print(f"potential         : {args.potential}")
    print(f"optimizer         : {args.optimizer}")
    print(f"device            : {device}")
    print(f"conformers        : {n_built} ({n_converged} converged)")
    print(f"max steps         : {args.steps}")
    print(f"wall time         : {wall_s:.3f} s")
    print(f"throughput        : {confs_per_s:.2f} conformers/s")
    print(f"step throughput   : {steps_per_s:.0f} conformer-steps/s (upper bound)")
    if is_cuda:
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        print(f"peak GPU memory   : {peak_mb:.1f} MiB")
    peak_rss = _peak_rss_mb()
    if peak_rss is not None:
        print(f"peak process RSS  : {peak_rss:.1f} MiB")
    else:
        print("peak process RSS  : n/a")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
