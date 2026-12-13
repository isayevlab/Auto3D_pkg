"""A molecule whose energy goes non-finite leaves the optimization as not converged;
the rest of its bucket finishes. The single-point path keeps raising."""

import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from Auto3D.engines.batch_opt.model_wrapper import BatchedEnergyForce
from Auto3D.engines.batch_opt.optimization_engine import n_steps, optimization_counts
from Auto3D.foundation.exceptions import NumericalError
from tests.helpers_adapter import FakeAdapter


def _nan_on_tagged_row(coords, species, charges):
    """Poison whichever row carries species 2, wherever it lands in a sub-batch.

    Tagged by species identity, not by position: ``_run_in_sub_batches``'s
    bisection re-slices ``coords``/``species`` into ever-smaller sub-batches,
    so a position-based poison (e.g. ``poison[1] = nan``) would tag a
    DIFFERENT row once the original row 1 is isolated into its own size-1
    sub-batch (or go out of bounds once a sub-batch shrinks below index 1).
    Species travels with its row through every slice, so tagging by species
    keeps poisoning the same molecule regardless of how it gets sliced.
    """
    energy = coords.pow(2).sum(dim=(1, 2))
    poison = torch.zeros_like(energy)
    poison[(species == 2).any(dim=1)] = float("nan")
    return energy + poison


def _nan_on_oxygen(coords, species, charges):
    """Poison any row containing oxygen (species 8) -- water, not methane."""
    energy = coords.pow(2).sum(dim=(1, 2))
    poison = torch.zeros_like(energy)
    poison[(species == 8).any(dim=1)] = float("nan")
    return energy + poison


def _validating(adapter):
    """Wrap the fake's forward with the production NaN gate so it raises like a real adapter."""
    from Auto3D.engines.models.adapter import _validate_outputs

    raw = adapter.forward

    def forward(coords, species, charges, atom_mask=None):
        e, f = raw(coords, species, charges, atom_mask=atom_mask)
        _validate_outputs(e, f)
        return e, f

    adapter.forward = forward
    return adapter


def _state(adapter, batch=4, atoms=3):
    coord = torch.randn(batch, atoms, 3, dtype=torch.float)
    numbers = torch.ones(batch, atoms, dtype=torch.long)
    # Tags row 1 so `_nan_on_tagged_row` keeps poisoning THIS row through any
    # bisection, rather than whatever row happens to sit at position 1 of a
    # shrinking sub-batch.
    numbers[1] = 2
    return {
        "coord": coord,
        "numbers": numbers,
        "charges": torch.zeros(batch, dtype=torch.float),
        "nn": BatchedEnergyForce(adapter, 1024),
        "converged_mask": torch.zeros(batch, dtype=torch.bool),
        "fmax": torch.full((batch,), 999.0),
        "energy": torch.full((batch,), 999.0, dtype=torch.double),
    }


def test_non_finite_row_is_dropped_and_the_rest_converge():
    adapter = _validating(FakeAdapter(energy_fn=_nan_on_tagged_row))
    state = _state(adapter)
    n_steps(state, n=200, opttol=1e-3, patience=250)
    assert not bool(state["converged_mask"][1])
    assert bool(state["non_finite"][1])
    assert torch.isnan(state["energy"][1])
    assert bool(state["converged_mask"][[0, 2, 3]].all())
    assert torch.isfinite(state["energy"][[0, 2, 3]]).all()
    # R70: a non-finite row left the active set for good, not merely
    # "not yet converged" -- optimization_counts (and therefore print_stats
    # and the live-progress callback) must not keep reporting it active for
    # the rest of the run.
    _, num_converged, num_dropped, num_active = optimization_counts(state, patience=250)
    assert num_converged == 3
    assert num_dropped == 0
    assert num_active == 0


def test_energy_batched_still_raises_on_non_finite():
    adapter = _validating(FakeAdapter(energy_fn=_nan_on_tagged_row))
    nn = BatchedEnergyForce(adapter, 1024)
    coords = torch.randn(4, 3, 3)
    species = torch.ones(4, 3, dtype=torch.long)
    species[1] = 2
    with pytest.raises(NumericalError):
        nn.energy_batched(coords, species, torch.zeros(4))


def test_optimizing_run_writes_non_finite_row_not_converged(tmp_path):
    """End to end: `Optimizer.run` on a two-record SDF, one record poisoned.

    The first record (Converged=True) and the second (Converged=False,
    Optimization_failed=non_finite_energy, no E_tot) are the R65 contract
    `batchopt.run` must honor regardless of which bucket(s) the two records
    land in.
    """
    from Auto3D.domain.convergence import OPTIMIZATION_FAILED_PROP
    from Auto3D.engines.batch_opt.batchopt import Optimizer

    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(methane, randomSeed=1)
    methane.SetProp("_Name", "methane")
    water = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(water, randomSeed=1)
    water.SetProp("_Name", "water")

    inp = tmp_path / "in.sdf"
    with Chem.SDWriter(str(inp)) as w:
        w.write(methane)
        w.write(water)

    adapter = _validating(FakeAdapter(energy_fn=_nan_on_oxygen))
    out = tmp_path / "out.sdf"
    opt = Optimizer(
        str(inp),
        str(out),
        adapter=adapter,
        device=torch.device("cpu"),
        config={
            "opt_steps": 200,
            "convergence_threshold": 1e-3,
            "patience": 50,
            "batchsize_atoms": 1024,
        },
    )
    opt.run()

    mols = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(out), removeHs=False)}
    assert set(mols) == {"methane", "water"}

    assert mols["methane"].GetProp("Converged") == "True"
    assert mols["methane"].HasProp("E_tot")

    assert mols["water"].GetProp("Converged") == "False"
    assert mols["water"].GetProp(OPTIMIZATION_FAILED_PROP) == "non_finite_energy"
    assert not mols["water"].HasProp("E_tot")
    assert not mols["water"].HasProp("fmax")


def test_post_step_non_finite_in_final_recompute_is_flagged_with_nan_fmax():
    """NNP-3: A row that goes non-finite ONLY during _recompute_final_energy_and_fmax
    must be marked non_finite=True, converged_mask=False, energy=nan, fmax=nan (NOT 0.0)."""
    call_count = {"n": 0}

    def _fail_only_on_recompute(coords, species, charges):
        call_count["n"] += 1
        energy = coords.pow(2).sum(dim=(1, 2))
        if call_count["n"] >= 2:
            poison = torch.zeros_like(energy)
            poison[(species == 2).any(dim=1)] = float("nan")
            return energy + poison
        return energy

    adapter = _validating(FakeAdapter(energy_fn=_fail_only_on_recompute))
    state = _state(adapter, batch=3, atoms=3)
    # Force row 1 to converge on step 1 if we hadn't stepped, or run n=1 so step 1 is finite
    # and the final recompute (call 2) fails on row 1.
    n_steps(state, n=1, opttol=1e-6, patience=50)

    assert bool(state["non_finite"][1]) is True
    assert bool(state["converged_mask"][1]) is False
    assert torch.isnan(state["energy"][1])
    assert torch.isnan(state["fmax"][1]), (
        f"post-step non-finite row got fmax={state['fmax'][1].item()} instead of NaN"
    )
    assert int(state["converged_step"][1]) == -1
    # Healthy rows stay finite.
    assert bool((~state["non_finite"][[0, 2]]).all())
    assert torch.isfinite(state["energy"][[0, 2]]).all()
    assert torch.isfinite(state["fmax"][[0, 2]]).all()


def test_post_step_non_finite_forces_with_finite_energy_is_flagged():
    """NNP-3 defense in depth: finite energy + non-finite real-atom forces in final recompute."""
    from Auto3D.engines.batch_opt.optimization_engine import _recompute_final_energy_and_fmax

    class _BadFinalForcesNet:
        def forward_batched(self, coord, numbers, charges, atom_mask=None):
            energy = torch.zeros(coord.shape[0], dtype=torch.double)
            forces = torch.zeros_like(coord)
            forces[1, 0, 0] = float("nan")
            return energy, forces

    batch, atoms = 2, 3
    state = {
        "coord": torch.zeros(batch, atoms, 3),
        "numbers": torch.ones(batch, atoms, dtype=torch.long),
        "charges": torch.zeros(batch),
        "mults": None,
        "atom_mask": torch.ones(batch, atoms, dtype=torch.bool),
        "nn": _BadFinalForcesNet(),
        "converged_mask": torch.tensor([True, True]),
        "converged_step": torch.tensor([1, 1], dtype=torch.long),
        "non_finite": torch.tensor([False, False]),
        "fmax": torch.tensor([0.0, 0.0]),
        "energy": torch.tensor([0.0, 0.0], dtype=torch.double),
    }

    _recompute_final_energy_and_fmax(state)

    assert bool(state["non_finite"][0]) is False
    assert bool(state["converged_mask"][0]) is True
    assert bool(state["non_finite"][1]) is True
    assert bool(state["converged_mask"][1]) is False
    assert torch.isnan(state["energy"][1])
    assert torch.isnan(state["fmax"][1])
    assert int(state["converged_step"][1]) == -1


def test_model_wrapper_logs_non_finite_warning_once_without_duplicate(caplog):
    """ARCH-6: BatchedEnergyForce must not emit a duplicate warning to logging.getLogger('auto3d')."""
    import logging

    adapter = _validating(FakeAdapter(energy_fn=_nan_on_tagged_row))
    wrapper = BatchedEnergyForce(adapter, 1024)
    coords = torch.randn(3, 3, 3)
    species = torch.ones(3, 3, dtype=torch.long)
    species[1] = 2

    with caplog.at_level(logging.WARNING):
        wrapper.forward_batched(coords, species, torch.zeros(3))

    non_finite_logs = [
        r for r in caplog.records if "returned a non-finite energy" in r.getMessage()
    ]
    assert len(non_finite_logs) == 1, [(r.name, r.getMessage()) for r in non_finite_logs]


def test_batchopt_write_results_is_atomic(tmp_path, monkeypatch):
    """ARCH-3: Optimizer._write_results stages output through atomic_write_path."""
    import Auto3D.engines.batch_opt.batchopt as bo

    methane = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(methane, randomSeed=1)
    methane.SetProp("_Name", "methane")

    inp = tmp_path / "in.sdf"
    with Chem.SDWriter(str(inp)) as w:
        w.write(methane)

    out = tmp_path / "out.sdf"
    out.write_text("PRIOR_ATOMIC_SENTINEL\n")

    class _ExplodingWriter:
        def __init__(self, path):
            self._path = path

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write(self, mol):
            raise OSError("disk full during batchopt write")

    monkeypatch.setattr(bo.Chem, "SDWriter", _ExplodingWriter)

    opt = bo.Optimizer(
        str(inp),
        str(out),
        adapter=FakeAdapter(),
        device=torch.device("cpu"),
        config={
            "opt_steps": 5,
            "convergence_threshold": 1e-2,
            "patience": 5,
            "batchsize_atoms": 1024,
        },
    )
    with pytest.raises(OSError, match="disk full during batchopt write"):
        opt.run()
    assert out.read_text() == "PRIOR_ATOMIC_SENTINEL\n"
