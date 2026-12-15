"""Tests for L3 batched optimization engine: FIRE, BatchedEvaluator, optimize_batch, and drivers."""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import DummyPotential, make_3d_mol, make_mol, read_sdf, write_sdf

from Auto3D.engines.batch_opt import steppers as steppers_mod
from Auto3D.engines.batch_opt.driver import (
    make_size_buckets,
    optimize_mols,
    optimize_sdf,
    single_point_mols,
)
from Auto3D.engines.batch_opt.engine import optimize_batch
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import (
    FIRE,
    FIRE_PRESETS,
    StepOptimizer,
    StepperFactory,
    create_stepper,
    list_optimizers,
    register_optimizer,
    unregister_optimizer,
)
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.constants import HARTREE_TO_EV
from Auto3D.foundation.events import ItemProgressEvent, ProgressEvent, RunEvent, StageId
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError, OptimizationError
from Auto3D.foundation.properties import PropertyKey
from Auto3D.foundation.registry import Registry

# ===========================================================================
# 1. FIRE independence, presets, and custom StepOptimizer plugins
# ===========================================================================


class _SteepestDescentStepper:
    """Minimal custom StepOptimizer plugin for registry & engine testing."""

    def __init__(self, coords: torch.Tensor, step_size: float = 0.05) -> None:
        self._lr = torch.full(
            (coords.shape[0],), step_size, dtype=coords.dtype, device=coords.device
        )

    def step(self, coords: torch.Tensor, forces: torch.Tensor) -> torch.Tensor:
        return coords + self._lr.view(-1, 1, 1) * forces

    def retain(self, active_idx: torch.Tensor) -> None:
        self._lr = self._lr.index_select(0, active_idx)


class TestFireAndSteppers:
    def test_fire_per_molecule_independence(self) -> None:
        # Two molecules with completely different force schedules (mol 0 steadily aligns,
        # mol 1 reverses sign midway -> triggers reset while mol 0 speeds up).
        c0 = torch.tensor([[[1.0, 0.0, 0.0], [-1.0, 0.5, 0.0]]], dtype=torch.float32)
        c1 = torch.tensor([[[0.0, 2.0, -1.0], [0.5, -0.5, 1.0]]], dtype=torch.float32)
        c_both = torch.cat([c0, c1], dim=0)

        fire_both = FIRE(c_both, FIRE_PRESETS["bitzek2006"])
        fire_0 = FIRE(c0.clone(), FIRE_PRESETS["bitzek2006"])
        fire_1 = FIRE(c1.clone(), FIRE_PRESETS["bitzek2006"])

        x_both, x0, x1 = c_both.clone(), c0.clone(), c1.clone()
        for step_idx in range(12):
            f0 = -0.8 * x0
            # Mol 1 flips force direction on step 4 to force vf <= 0 reset.
            sign = -1.0 if step_idx == 4 else 1.0
            f1 = sign * (-1.2 * x1)
            f_both = torch.cat([f0, f1], dim=0)

            x_both = fire_both.step(x_both, f_both)
            x0 = fire_0.step(x0, f0)
            x1 = fire_1.step(x1, f1)

            assert torch.allclose(x_both[0], x0[0], atol=1e-7)
            assert torch.allclose(x_both[1], x1[0], atol=1e-7)
            assert torch.allclose(fire_both.dt[0], fire_0.dt[0], atol=1e-7)
            assert torch.allclose(fire_both.dt[1], fire_1.dt[0], atol=1e-7)
            assert int(fire_both.Nsteps[0].item()) == int(fire_0.Nsteps[0].item())
            assert int(fire_both.Nsteps[1].item()) == int(fire_1.Nsteps[0].item())

        # retain requires torch.long (not bool mask) and subsets cleanly.
        with pytest.raises(ValueError, match="torch.long"):
            fire_both.retain(torch.tensor([True, False]))
        fire_both.retain(torch.tensor([1], dtype=torch.long))
        assert fire_both.dt.shape == (1,)
        assert torch.allclose(fire_both.dt, fire_1.dt)

    def test_fire_presets_and_custom_optimizer_plugin(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        coords = torch.ones((1, 2, 3), dtype=torch.float32)
        forces = torch.ones((1, 2, 3), dtype=torch.float32)

        # Step 1 differs: auto3d applies fdec when v=0 (vf=0), bitzek2006 skips first test.
        f_auto = FIRE(coords, FIRE_PRESETS["auto3d"])
        f_bitz = FIRE(coords, FIRE_PRESETS["bitzek2006"])
        f_auto.step(coords, forces)
        f_bitz.step(coords, forces)
        assert float(f_auto.dt.item()) == pytest.approx(0.1 * 0.7)
        assert float(f_bitz.dt.item()) == pytest.approx(0.1)

        with pytest.raises(ConfigurationError):
            FIRE.factory("unknown_preset")
        with pytest.raises(ConfigurationError, match="Unknown FIRE option"):
            FIRE.factory("auto3d", nonexistent_opt=1.0)

        assert "fire" in list_optimizers()
        assert callable(create_stepper("fire", preset="bitzek2006"))

        # FIRE.factory(...) must be pickleable for spawned worker configs.
        pickled_factory = pickle.dumps(FIRE.factory("bitzek2006"))
        restored_factory = pickle.loads(pickled_factory)
        restored_stepper = restored_factory(torch.zeros((1, 2, 3), dtype=torch.float32))
        assert isinstance(restored_stepper, FIRE)

        # Register, replace, and unregister custom StepOptimizer plugin on an isolated registry.
        isolated: Registry[object, str] = Registry("optimizer", case_insensitive=True)
        monkeypatch.setattr(steppers_mod, "STEPPER_REGISTRY", isolated)

        def _sd_factory_builder(step_size: float = 0.25) -> StepperFactory:
            def _build(c: torch.Tensor) -> StepOptimizer:
                return _SteepestDescentStepper(c, step_size=step_size)

            return _build

        register_optimizer("sd_custom", _sd_factory_builder, aliases=("sd",), meta="SD")
        assert list_optimizers() == ["sd_custom"]
        assert callable(create_stepper("SD"))

        # replace=True updates existing registration cleanly.
        register_optimizer("sd_custom", _sd_factory_builder, aliases=("sd2",), replace=True)
        assert callable(create_stepper("SD2", step_size=0.25))

        pot = DummyPotential(spring_k=2.0)
        batch = MolecularBatch.unpadded(
            torch.tensor([[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]], dtype=torch.float32),
            torch.tensor([[6, 6]], dtype=torch.long),
            torch.tensor([0.0], dtype=torch.float32),
        )
        res = optimize_batch(
            batch,
            BatchedEvaluator(pot, batch_atoms=64),
            OptimizationConfig(
                optimizer="sd_custom",
                options={"step_size": 0.25},
                force_tol=1e-3,
                max_steps=40,
            ),
        )
        assert bool(res.converged[0].item()) is True
        assert float(res.fmax[0].item()) <= 1e-3

        assert unregister_optimizer("sd2") is True
        assert unregister_optimizer("sd_custom") is False
        assert list_optimizers() == []


# ===========================================================================
# 2. BatchedEvaluator: OOM halving, NaN bisection, energies() propagation
# ===========================================================================


class TestBatchedEvaluator:
    def test_oom_halving_persists_reduced_bsize_and_single_mol_oom_raises(self) -> None:
        seen_sizes: list[int] = []
        base_pot = DummyPotential(spring_k=1.0)

        def _oom_above_2(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            seen_sizes.append(sub.batch_size)
            if sub.batch_size > 2:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
            return base_pot.energy_and_forces(sub)

        pot = DummyPotential(energy_and_forces_hook=_oom_above_2)
        ev = BatchedEvaluator(pot, batch_atoms=100)
        batch = MolecularBatch.unpadded(
            torch.arange(15, dtype=torch.float32).reshape(5, 1, 3),
            torch.ones((5, 1), dtype=torch.long),
            torch.zeros(5, dtype=torch.float32),
        )
        e, f = ev.energy_and_forces(batch)
        assert e.shape == (5,) and f.shape == (5, 1, 3)
        assert ev._bsize_by_n[1] == 2
        # Immediate sub-batch halving from actual sub_len (5 -> 2), not stalling from bsize=100.
        assert seen_sizes[0] == 5
        assert seen_sizes[1] == 2

        # Second call reuses memorized bsize=2 without trying 5 again.
        seen_sizes.clear()
        ev.energy_and_forces(batch)
        assert all(sz <= 2 for sz in seen_sizes)

        # energies() also performs immediate OOM sub-batch halving.
        e_seen: list[int] = []

        def _e_oom_above_2(sub: MolecularBatch) -> torch.Tensor:
            e_seen.append(sub.batch_size)
            if sub.batch_size > 2:
                raise RuntimeError("CUDA out of memory")
            return base_pot.energy(sub)

        ev_e = BatchedEvaluator(DummyPotential(energy_hook=_e_oom_above_2), batch_atoms=100)
        e_only = ev_e.energies(batch)
        assert e_only.shape == (5,)
        assert e_seen[0] == 5
        assert e_seen[1] == 2
        assert ev_e._bsize_by_n[1] == 2

        # OOM at batch_size == 1 escalates to OptimizationError.
        def _always_oom(_sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            raise RuntimeError("CUDA out of memory")

        ev_fail = BatchedEvaluator(DummyPotential(energy_and_forces_hook=_always_oom))
        with pytest.raises(OptimizationError, match="batch size 1"):
            ev_fail.energy_and_forces(batch.select(torch.tensor([0])))

    def test_nan_bisection_preserves_order_and_energies_propagates(self) -> None:
        bad_ids = {1.0, 3.0}  # identified via distinct x-coord on atom 0

        def _ef_with_nan(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            xs = sub.coords[:, 0, 0].tolist()
            if any(x in bad_ids for x in xs):
                raise NumericalError("NaN detected")
            e = sub.coords[:, 0, 0].to(torch.float64) * 10.0
            f = torch.ones_like(sub.coords) * sub.coords[:, 0:1, 0:1]
            return e, f

        def _e_with_nan(sub: MolecularBatch) -> torch.Tensor:
            if any(x in bad_ids for x in sub.coords[:, 0, 0].tolist()):
                raise NumericalError("NaN energy")
            return sub.coords[:, 0, 0].to(torch.float64)

        pot = DummyPotential(energy_and_forces_hook=_ef_with_nan, energy_hook=_e_with_nan)
        ev = BatchedEvaluator(pot, batch_atoms=100)
        coords = torch.zeros((5, 1, 3), dtype=torch.float32)
        for i in range(5):
            coords[i, 0, 0] = float(i)
        batch = MolecularBatch.unpadded(
            coords,
            torch.ones((5, 1), dtype=torch.long),
            torch.zeros(5, dtype=torch.float32),
        )

        e, f = ev.energy_and_forces(batch, isolate_non_finite=True)
        # Ascending order [0, 1, 2, 3, 4] preserved; rows 1 & 3 get (NaN, 0).
        assert e[0].item() == pytest.approx(0.0)
        assert math.isnan(e[1].item())
        assert e[2].item() == pytest.approx(20.0)
        assert math.isnan(e[3].item())
        assert e[4].item() == pytest.approx(40.0)
        assert torch.equal(f[1], torch.zeros((1, 3)))
        assert torch.equal(f[3], torch.zeros((1, 3)))
        assert float(f[4, 0, 0].item()) == pytest.approx(4.0)
        # NaN bisection must NOT shrink OOM bsize cache.
        assert 1 not in ev._bsize_by_n

        # energies() MUST propagate NumericalError instead of substituting NaN.
        with pytest.raises(NumericalError):
            ev.energies(batch)


# ===========================================================================
# 3. optimize_batch state machine, step-0 fused ProgressEvent & invariants
# ===========================================================================


class TestOptimizeBatch:
    def test_pre_step_convergence_keeps_exact_coords_and_step0_progress_event(self) -> None:
        # Row 0 already at equilibrium (fmax=0 <= force_tol); row 1 displaced.
        target = torch.zeros((1, 2, 3), dtype=torch.float64)
        pot = DummyPotential(spring_k=2.0, target_coords=target)
        coords = torch.tensor(
            [
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            ],
            dtype=torch.float32,
        )
        batch = MolecularBatch.unpadded(
            coords,
            torch.ones((2, 2), dtype=torch.long),
            torch.zeros(2, dtype=torch.float32),
        )
        events: list[ProgressEvent] = []
        res = optimize_batch(
            batch,
            BatchedEvaluator(pot),
            OptimizationConfig(max_steps=1, force_tol=0.01),
            progress_cb=events.append,
        )
        assert res.steps_run == 1
        assert bool(res.converged[0].item()) is True
        assert int(res.converged_step[0].item()) == 1
        # Row 0 retained exact initial geometry without taking a FIRE step.
        assert torch.equal(res.coords[0], coords[0])
        assert bool(res.converged[1].item()) is False

        # Step-0 emit occurs before iteration 1; final emit carries active median_fmax.
        assert len(events) >= 2
        assert events[0].step == 0
        assert events[0].total == 2
        assert events[0].active == 2
        assert events[0].converged == 0
        assert events[0].non_finite == 0
        assert events[0].median_fmax is None

        final_ev = events[-1]
        assert final_ev.step == 1
        assert final_ev.converged == 1
        assert final_ev.active == 1
        assert final_ev.non_finite == 0
        assert final_ev.max_steps == 1
        assert final_ev.stage == StageId.OPTIMIZE.value
        assert final_ev.median_fmax is not None and math.isfinite(final_ev.median_fmax)
        assert final_ev.median_fmax > 0.0

        # Regression: optimize_batch(max_steps=1) marks final-step convergence converged=True.
        pot_exact = DummyPotential(spring_k=2.0)
        batch_one = MolecularBatch.unpadded(
            torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32),
            torch.ones((1, 1), dtype=torch.long),
            torch.zeros(1, dtype=torch.float32),
        )
        res_final = optimize_batch(
            batch_one,
            BatchedEvaluator(pot_exact),
            OptimizationConfig(max_steps=1, force_tol=0.01),
            stepper_factory=lambda c: _SteepestDescentStepper(c, step_size=0.5),
        )
        assert res_final.steps_run == 1
        assert bool(res_final.converged[0].item()) is True
        assert int(res_final.converged_step[0].item()) == 1
        assert float(res_final.fmax[0].item()) <= 0.01

    def test_post_step_non_finite_retirement_disjoint_masks_and_progress_counts(self) -> None:
        # 3 molecules:
        #   row 0 (charge=0): harmonic -> converges cleanly.
        #   row 1 (charge=1): constant force 1.0 -> fmax never decreases -> hits patience=3 (oscillating).
        #   row 2 (charge=2): finite on step 1, non-finite on step 2 -> retired as non_finite!
        step_counter = {"row2": 0}

        def _mixed_ef(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            b = sub.batch_size
            energies = torch.zeros(b, dtype=torch.float64)
            forces = torch.zeros_like(sub.coords)
            for i in range(b):
                tag = int(round(float(sub.charges[i].item())))
                if tag == 0:
                    energies[i] = 0.5 * 2.0 * sub.coords[i].pow(2).sum()
                    forces[i] = -2.0 * sub.coords[i]
                elif tag == 1:
                    energies[i] = -1.0
                    forces[i, 0, 0] = 1.0  # constant fmax=1.0 -> oscillating
                else:
                    step_counter["row2"] += 1
                    if step_counter["row2"] == 1:
                        energies[i] = -2.0
                        forces[i, 0, 0] = 0.5
                    else:
                        raise NumericalError("exploded on step 2")
            return energies, forces

        pot = DummyPotential(energy_and_forces_hook=_mixed_ef)
        coords = torch.tensor(
            [
                [[0.002, 0.0, 0.0]],  # converges immediately (fmax=0.004 <= 0.01)
                [[1.0, 0.0, 0.0]],  # oscillating
                [[1.0, 0.0, 0.0]],  # explodes on step 2
            ],
            dtype=torch.float32,
        )
        batch = MolecularBatch.unpadded(
            coords,
            torch.ones((3, 1), dtype=torch.long),
            torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32),
        )
        events: list[ProgressEvent] = []
        res = optimize_batch(
            batch,
            BatchedEvaluator(pot),
            OptimizationConfig(max_steps=20, force_tol=0.01, patience=3),
            progress_cb=events.append,
            progress_every=1,
        )
        assert res.converged.tolist() == [True, False, False]
        assert res.oscillating.tolist() == [False, True, False]
        assert res.non_finite.tolist() == [False, False, True]
        assert math.isnan(float(res.energies[2].item()))
        assert math.isnan(float(res.fmax[2].item()))
        assert int(res.converged_step[2].item()) == -1

        # Outcome masks are strictly pairwise disjoint.
        assert not bool((res.converged & res.oscillating).any())
        assert not bool((res.converged & res.non_finite).any())
        assert not bool((res.oscillating & res.non_finite).any())

        # Fused ProgressEvent reports non_finite and clears median_fmax once active==0.
        assert events[-1].converged == 1
        assert events[-1].dropped == 1
        assert events[-1].non_finite == 1
        assert events[-1].active == 0
        assert events[-1].median_fmax is None


# ===========================================================================
# 4. In-memory and SDF drivers: optimize_mols, single_point_mols, optimize_sdf
# ===========================================================================


class TestDrivers:
    def test_optimize_mols_buckets_input_order_non_finite_and_monotonic_progress(self) -> None:
        # Mix sizes so make_size_buckets splits them into >= 2 buckets, verifying input order
        # and monotonic multi-bucket progress accumulation.
        big = make_3d_mol("CCCCCCCC", name="octane")  # 26 atoms
        small = make_3d_mol("O", name="water")  # 3 atoms
        mid = make_3d_mol("CCO", name="ethanol")  # 9 atoms
        buckets = make_size_buckets([big, small, mid], size_factor=2.0)
        assert len(buckets) >= 2
        assert sorted(i for b in buckets for i in b) == [0, 1, 2]

        # Potential that converges molecules cleanly toward their initial coordinates
        # (zero force everywhere -> immediate convergence with finite energies).
        def _zero_force_ef(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            # Mark ethanol (9 real atoms) non-finite to test PropertyKey.OPT_FAILED stamping!
            atom_counts = sub.atom_mask.sum(dim=1)
            if bool((atom_counts == 9).any()):
                raise NumericalError("ethanol nan")
            e = -atom_counts.to(torch.float64) * HARTREE_TO_EV
            f = torch.zeros_like(sub.coords)
            return e, f

        pot = DummyPotential(energy_and_forces_hook=_zero_force_ef)
        cb_events: list[ProgressEvent] = []
        bus_events: list[RunEvent] = []
        out = optimize_mols(
            [big, small, mid],
            pot,
            OptimizationConfig(max_steps=5, force_tol=0.01),
            copy=True,
            progress_cb=cb_events.append,
            on_event=bus_events.append,
        )
        assert [m.GetProp("_Name") for m in out] == ["octane", "water", "ethanol"]
        assert out[0].GetProp(PropertyKey.CONVERGED) == "True"
        assert float(out[0].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-26.0)
        assert float(out[0].GetProp(PropertyKey.FMAX_EV_A)) == pytest.approx(0.0)
        assert out[1].GetProp(PropertyKey.CONVERGED) == "True"
        assert float(out[1].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-3.0)

        # Non-finite molecule stamped converged=False, opt_failed=non_finite_energy, no e_hartree.
        assert out[2].GetProp(PropertyKey.CONVERGED) == "False"
        assert out[2].GetProp(PropertyKey.OPT_FAILED) == "non_finite_energy"
        assert not out[2].HasProp(PropertyKey.E_HARTREE)
        assert not out[2].HasProp(PropertyKey.FMAX_EV_A)
        # copy=True leaves original input untouched.
        assert not big.HasProp(PropertyKey.E_HARTREE)

        # Multi-bucket ProgressEvents stay monotonic across buckets and reach total=3.
        assert len(cb_events) >= 4
        assert cb_events == bus_events
        assert all(ev.total == 3 for ev in cb_events)
        assert cb_events[-1].n_buckets >= 2
        assert cb_events[-1].bucket == cb_events[-1].n_buckets
        completed_seq = [ev.converged + ev.dropped + ev.non_finite for ev in cb_events]
        assert completed_seq == sorted(completed_seq)
        assert cb_events[-1].converged == 2
        assert cb_events[-1].non_finite == 1
        assert cb_events[-1].active == 0

        # Regression: cumulative active reaches 0 at completion even when an earlier bucket
        # finishes with unconverged (neither converged nor dropped) molecules.
        def _bucket1_unconverged_ef(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            atom_counts = sub.atom_mask.sum(dim=1)
            e = -atom_counts.to(torch.float64) * HARTREE_TO_EV
            f = torch.zeros_like(sub.coords)
            # Water (3 atoms, bucket 1) has constant force 1.0 so it hits max_steps unconverged;
            # octane (26 atoms, bucket 2) has zero force so it converges cleanly.
            for row_i in range(sub.batch_size):
                if int(atom_counts[row_i].item()) == 3:
                    f[row_i, 0, 0] = 1.0
            return e, f

        unconv_events: list[ProgressEvent] = []
        optimize_mols(
            [small, big],
            DummyPotential(energy_and_forces_hook=_bucket1_unconverged_ef),
            OptimizationConfig(max_steps=2, force_tol=0.01, patience=100),
            copy=True,
            progress_cb=unconv_events.append,
        )
        assert unconv_events
        assert unconv_events[-1].converged == 1
        assert unconv_events[-1].dropped == 0
        assert unconv_events[-1].active == 0

    def test_single_point_mols_energy_only_order_and_item_progress_events(self) -> None:
        pot = DummyPotential(spring_k=0.0, base_energy_ev=-5.0 * HARTREE_TO_EV)
        m1 = make_3d_mol("CCCCCCCC", name="oct")  # 26 atoms
        m2 = make_3d_mol("O", name="wat")  # 3 atoms
        events: list[RunEvent] = []
        progress_evs: list[ProgressEvent] = []
        res = single_point_mols(
            [m1, m2],
            pot,
            copy=True,
            on_event=events.append,
            progress_cb=progress_evs.append,
        )

        assert pot.energy_calls >= 2
        assert pot.energy_and_forces_calls == 0
        assert [m.GetProp("_Name") for m in res] == ["oct", "wat"]
        for m in res:
            assert float(m.GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-5.0)

        item_evs = [ev for ev in events if isinstance(ev, ItemProgressEvent)]
        assert len(item_evs) >= 2
        assert all(ev.stage is StageId.ENERGY for ev in item_evs)
        assert [ev.completed for ev in item_evs] == sorted(ev.completed for ev in item_evs)
        assert item_evs[-1].completed == 2 and item_evs[-1].total == 2
        assert item_evs[-1].succeeded == 2
        assert len(progress_evs) == len(item_evs)
        assert progress_evs[-1].stage == StageId.ENERGY.value

    def test_optimize_sdf_atomic_write_and_empty_missing_guards(self, tmp_path: Path) -> None:
        pot = DummyPotential(
            energy_and_forces_hook=lambda sub: (
                torch.full((sub.batch_size,), -2.0 * HARTREE_TO_EV, dtype=torch.float64),
                torch.zeros_like(sub.coords),
            )
        )
        out_sdf = tmp_path / "opt_out.sdf"

        # Missing & empty inputs return False without creating output.
        assert optimize_sdf(tmp_path / "missing.sdf", out_sdf, pot) is False
        assert not out_sdf.exists()

        empty_sdf = tmp_path / "empty.sdf"
        empty_sdf.write_text("", encoding="utf-8")
        assert optimize_sdf(empty_sdf, out_sdf, pot) is False
        assert not out_sdf.exists()

        # SDF with only defective records (dummy atom) returns False without creating output.
        bad_sdf = write_sdf(tmp_path / "bad.sdf", [make_3d_mol("*C", name="dum")])
        assert optimize_sdf(bad_sdf, out_sdf, pot) is False
        assert not out_sdf.exists()

        # Mixed valid + skipped SDF optimizes valid records and writes atomically.
        m_valid = make_3d_mol("O", name="ok")
        m_no_h = make_mol("C", name="imp_h", add_hs=False)
        in_sdf = write_sdf(tmp_path / "mixed.sdf", [m_valid, m_no_h])
        assert optimize_sdf(in_sdf, out_sdf, pot, OptimizationConfig(max_steps=5)) is True
        assert out_sdf.exists()
        written = read_sdf(out_sdf)
        assert len(written) == 1
        assert written[0].GetProp("_Name") == "ok"
        assert written[0].GetProp(PropertyKey.CONVERGED) == "True"
        assert float(written[0].GetProp(PropertyKey.E_HARTREE)) == pytest.approx(-2.0)
        # Ensure coordinates are preserved accurately.
        np.testing.assert_allclose(
            written[0].GetConformer().GetPositions(),
            m_valid.GetConformer().GetPositions(),
            atol=1e-4,
        )
