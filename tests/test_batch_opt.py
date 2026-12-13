"""Tests for L3 batched optimization engine: FIRE, BatchedEvaluator, optimize_batch, and drivers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import DummyPotential, make_3d_mol, make_mol, read_sdf, write_sdf

from Auto3D.domain.properties import (
    CONVERGED_PROP,
    E_HARTREE_PROP,
    E_TOT_PROP,
    FMAX_PROP,
    OPT_FAILED_PROP,
)
from Auto3D.engines.batch_opt import steppers as steppers_mod
from Auto3D.engines.batch_opt.driver import (
    make_size_buckets,
    optimize_mols,
    optimize_sdf,
    single_point_mols,
)
from Auto3D.engines.batch_opt.engine import ProgressSnapshot, optimize_batch
from Auto3D.engines.batch_opt.evaluator import BatchedEvaluator
from Auto3D.engines.batch_opt.steppers import (
    FIRE,
    FIRE_PRESETS,
    StepOptimizer,
    StepperFactory,
    create_stepper_factory,
    register_stepper,
)
from Auto3D.engines.potentials.batch import MolecularBatch
from Auto3D.foundation.config import OptimizationConfig
from Auto3D.foundation.constants import HARTREE_TO_EV
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError, OptimizationError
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

    def test_fire_presets_and_custom_stepper_plugin(self, monkeypatch: pytest.MonkeyPatch) -> None:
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

        # Register custom StepOptimizer plugin on an isolated registry and use in optimize_batch.
        isolated: Registry[object, str] = Registry("optimizer", case_insensitive=True)
        monkeypatch.setattr(steppers_mod, "STEPPER_REGISTRY", isolated)

        def _sd_factory_builder() -> StepperFactory:
            def _build(c: torch.Tensor) -> StepOptimizer:
                return _SteepestDescentStepper(c, step_size=0.25)

            return _build

        register_stepper("sd_custom", _sd_factory_builder, description="Steepest descent")
        assert callable(create_stepper_factory("SD_CUSTOM"))

        pot = DummyPotential(spring_k=2.0)
        batch = MolecularBatch.unpadded(
            torch.tensor([[[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]], dtype=torch.float32),
            torch.tensor([[6, 6]], dtype=torch.long),
            torch.tensor([0.0], dtype=torch.float32),
        )
        res = optimize_batch(
            batch,
            BatchedEvaluator(pot, batch_atoms=64),
            OptimizationConfig(optimizer="sd_custom", force_tol=1e-3, max_steps=40),
        )
        assert bool(res.converged[0].item()) is True
        assert float(res.fmax[0].item()) <= 1e-3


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

        # Second call reuses memorized bsize=2 without trying 5 again.
        seen_sizes.clear()
        ev.energy_and_forces(batch)
        assert all(sz <= 2 for sz in seen_sizes)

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
# 3. optimize_batch state machine & invariants
# ===========================================================================


class TestOptimizeBatch:
    def test_pre_step_convergence_keeps_exact_coords_and_max_steps_1(self) -> None:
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
        snapshots: list[ProgressSnapshot] = []
        res = optimize_batch(
            batch,
            BatchedEvaluator(pot),
            OptimizationConfig(max_steps=1, force_tol=0.01),
            progress_cb=snapshots.append,
        )
        assert res.steps_run == 1
        assert bool(res.converged[0].item()) is True
        assert int(res.converged_step[0].item()) == 1
        # Row 0 retained exact initial geometry without taking a FIRE step.
        assert torch.equal(res.coords[0], coords[0])
        assert bool(res.converged[1].item()) is False
        assert len(snapshots) >= 1

    def test_post_step_non_finite_retirement_and_disjoint_masks(self) -> None:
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
        res = optimize_batch(
            batch,
            BatchedEvaluator(pot),
            OptimizationConfig(max_steps=20, force_tol=0.01, patience=3),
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


# ===========================================================================
# 4. In-memory and SDF drivers: optimize_mols, single_point_mols, optimize_sdf
# ===========================================================================


class TestDrivers:
    def test_optimize_mols_buckets_input_order_and_non_finite_handling(self) -> None:
        # Mix sizes so make_size_buckets splits them into >= 2 buckets, verifying input order.
        big = make_3d_mol("CCCCCCCC", name="octane")  # 26 atoms
        small = make_3d_mol("O", name="water")  # 3 atoms
        mid = make_3d_mol("CCO", name="ethanol")  # 9 atoms
        buckets = make_size_buckets([big, small, mid], size_factor=2.0)
        assert len(buckets) >= 2
        assert sorted(i for b in buckets for i in b) == [0, 1, 2]

        # Potential that converges molecules cleanly toward their initial coordinates
        # (zero force everywhere -> immediate convergence with finite energies).
        def _zero_force_ef(sub: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
            # Mark ethanol (9 real atoms) non-finite to test OPT_FAILED_PROP stamping!
            atom_counts = sub.atom_mask.sum(dim=1)
            if bool((atom_counts == 9).any()):
                raise NumericalError("ethanol nan")
            e = -atom_counts.to(torch.float64) * HARTREE_TO_EV
            f = torch.zeros_like(sub.coords)
            return e, f

        pot = DummyPotential(energy_and_forces_hook=_zero_force_ef)
        out = optimize_mols(
            [big, small, mid],
            pot,
            OptimizationConfig(max_steps=5, force_tol=0.01),
            copy=True,
        )
        assert [m.GetProp("_Name") for m in out] == ["octane", "water", "ethanol"]
        assert out[0].GetProp(CONVERGED_PROP) == "True"
        assert float(out[0].GetProp(E_TOT_PROP)) == pytest.approx(-26.0)
        assert float(out[0].GetProp(FMAX_PROP)) == pytest.approx(0.0)
        assert out[1].GetProp(CONVERGED_PROP) == "True"
        assert float(out[1].GetProp(E_TOT_PROP)) == pytest.approx(-3.0)

        # Non-finite molecule stamped Converged=False, Optimization_failed=non_finite_energy, no E_tot.
        assert out[2].GetProp(CONVERGED_PROP) == "False"
        assert out[2].GetProp(OPT_FAILED_PROP) == "non_finite_energy"
        assert not out[2].HasProp(E_TOT_PROP)
        assert not out[2].HasProp(FMAX_PROP)
        # copy=True leaves original input untouched.
        assert not big.HasProp(E_TOT_PROP)

    def test_single_point_mols_uses_energy_only_and_preserves_order(self) -> None:
        pot = DummyPotential(spring_k=0.0, base_energy_ev=-5.0 * HARTREE_TO_EV)
        m1 = make_3d_mol("CCO", name="eth")
        m2 = make_3d_mol("O", name="wat")
        res = single_point_mols([m1, m2], pot, copy=True)

        assert pot.energy_calls >= 1
        assert pot.energy_and_forces_calls == 0
        assert [m.GetProp("_Name") for m in res] == ["eth", "wat"]
        for m in res:
            assert float(m.GetProp(E_HARTREE_PROP)) == pytest.approx(-5.0)
            assert float(m.GetProp(E_TOT_PROP)) == pytest.approx(-5.0)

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
        assert written[0].GetProp(CONVERGED_PROP) == "True"
        assert float(written[0].GetProp(E_TOT_PROP)) == pytest.approx(-2.0)
        # Ensure coordinates are preserved accurately.
        np.testing.assert_allclose(
            written[0].GetConformer().GetPositions(),
            m_valid.GetConformer().GetPositions(),
            atol=1e-4,
        )
