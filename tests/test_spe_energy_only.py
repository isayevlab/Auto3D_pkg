"""A single-point energy must not pay for a backward pass it discards (M39).

``calc_spe`` called ``BatchedEnergyForce.forward_batched`` and threw the forces away:

    es, fs = model.forward_batched(...)   # fs is never read again

Every adapter's ``forward`` derives forces unconditionally -- ``ANI2xtAdapter``,
``ANI2xAdapter`` and ``CustomModelAdapter`` each call ``torch.autograd.grad``,
and ``AIMNet2Adapter`` asks its calculator for ``forces=True`` -- so an SPE ran
a full backward pass per sub-batch for a tensor nobody looked at.

``ModelAdapter.energy`` already exists (it is what the autograd-Hessian path
differentiates) and is energy-only. These tests pin an energy-only *batched*
path built on it, and pin the two properties that make it safe to use:

* the energies are **bit-identical** to ``forward_batched``'s -- SPE writes
  ``E_hartree`` into an SDF, so a value that moved would be a silently wrong
  number, not a performance detail;
* a non-finite energy is still rejected. ``forward``'s ``_validate_outputs``
  was the only NaN gate on this path, and skipping it would have turned
  ``auto3d energy``'s exit-5 diagnosis into an SDF full of ``nan``.

Nothing here loads a neural network potential.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch import nn

from Auto3D.engines.batch_opt.model_wrapper import BatchedEnergyForce
from Auto3D.foundation.exceptions import NumericalError
from tests.helpers_adapter import AdapterModuleMixin, FakeAdapter


class _GradCountingAdapter(AdapterModuleMixin, nn.Module):
    """An adapter shaped like the real ones: ``forward`` backwards, ``energy`` does not.

    ``E = sum(coords**2)`` per molecule, so ``forward``'s autograd force is
    ``-2*coords`` and ``energy`` is the same energy computed without a
    ``torch.autograd.grad`` call -- the exact split every shipped adapter has.
    """

    def __init__(self) -> None:
        super().__init__()
        self.sub_batch_sizes: list[int] = []

    def _energies(self, coords: torch.Tensor) -> torch.Tensor:
        return coords.pow(2).sum(dim=(1, 2))

    def forward(self, coords, species, charges, atom_mask=None):
        self.sub_batch_sizes.append(int(coords.shape[0]))
        coords = coords if coords.requires_grad else coords.requires_grad_(True)
        energy = self._energies(coords)
        grad = torch.autograd.grad([energy.sum()], [coords], create_graph=False)[0]
        return energy, -grad

    def energy(self, coords, species, charges, atom_mask=None):
        self.sub_batch_sizes.append(int(coords.shape[0]))
        return self._energies(coords)


def _batch(n_mols: int = 6, n_atoms: int = 4):
    coords = (
        torch.arange(n_mols * n_atoms * 3, dtype=torch.float32)
        .reshape(n_mols, n_atoms, 3)
        .requires_grad_(True)
    )
    species = torch.ones(n_mols, n_atoms, dtype=torch.long)
    charges = torch.zeros(n_mols)
    atom_mask = torch.ones(n_mols, n_atoms, dtype=torch.bool)
    return coords, species, charges, atom_mask


def _count_autograd_grad(monkeypatch) -> list[int]:
    """Count every ``torch.autograd.grad`` call, wherever it is made from."""
    calls: list[int] = []
    real = torch.autograd.grad

    def _spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", _spy)
    return calls


class TestEnergyBatchedSkipsTheBackwardPass:
    """The finding itself, measured rather than asserted by inspection."""

    def test_forward_batched_does_run_a_backward_pass(self, monkeypatch):
        """The premise. Without this, the next test proves nothing."""
        calls = _count_autograd_grad(monkeypatch)
        wrapper = BatchedEnergyForce(_GradCountingAdapter(), batchsize_atoms=8)

        wrapper.forward_batched(*_batch())

        assert sum(calls) > 0, "test premise: forward_batched must backward"

    def test_energy_batched_runs_no_backward_pass(self, monkeypatch):
        calls = _count_autograd_grad(monkeypatch)
        wrapper = BatchedEnergyForce(_GradCountingAdapter(), batchsize_atoms=8)

        wrapper.energy_batched(*_batch())

        assert sum(calls) == 0, (
            f"energy_batched still ran {sum(calls)} backward pass(es); the "
            "point of the energy-only path is that it runs none"
        )

    def test_the_energies_are_bit_identical_to_forward_batched(self):
        """Exact equality, not a tolerance: the operations are the same ones.

        ``calc_spe`` writes this number into ``E_hartree``. An energy-only path
        that changed it by an ULP would be a wrong reported energy, and the
        arithmetic here is identical, so ``torch.equal`` is the right assertion.
        """
        wrapper = BatchedEnergyForce(_GradCountingAdapter(), batchsize_atoms=8)

        es_forward, _ = wrapper.forward_batched(*_batch())
        es_energy = wrapper.energy_batched(*_batch())

        assert torch.equal(es_forward.detach(), es_energy.detach())

    def test_it_splits_into_exactly_the_same_sub_batches(self):
        """Same batching, so memory behavior is unchanged -- only the backward goes."""
        forward_adapter = _GradCountingAdapter()
        energy_adapter = _GradCountingAdapter()

        BatchedEnergyForce(forward_adapter, batchsize_atoms=8).forward_batched(*_batch())
        BatchedEnergyForce(energy_adapter, batchsize_atoms=8).energy_batched(*_batch())

        assert energy_adapter.sub_batch_sizes == forward_adapter.sub_batch_sizes
        assert len(forward_adapter.sub_batch_sizes) > 1, (
            "test premise: batchsize_atoms=8 with 4 atoms/mol must split"
        )

    def test_the_mask_is_sliced_per_sub_batch_just_like_forward_batched(self):
        """A padded batch must not lose its explicit mask (audit C13)."""
        seen: list[int] = []

        class _MaskAdapter(AdapterModuleMixin, nn.Module):
            def forward(self, coords, species, charges, atom_mask=None):
                raise AssertionError("energy_batched must not call forward")

            def energy(self, coords, species, charges, atom_mask=None):
                assert atom_mask is not None, "the mask must survive the split"
                seen.append(int(atom_mask.sum()))
                return coords.pow(2).sum(dim=(1, 2))

        coords, species, charges, atom_mask = _batch(n_mols=3, n_atoms=4)
        atom_mask[1, 3] = False
        atom_mask[2, 2:] = False

        BatchedEnergyForce(_MaskAdapter(), batchsize_atoms=4).energy_batched(
            coords, species, charges, atom_mask=atom_mask
        )

        assert seen == [4, 3, 2]


class TestTheOneValueThatMoves:
    """A custom NNP returning float64 energies is no longer rounded to float32.

    ``CustomModelAdapter.forward`` used to end with
    ``energy.to(input_dtype)``, and ``input_dtype`` on this path is float32
    (``pad_from_mols`` builds float32 coordinates), so an SPE over a model
    that computes in double precision had its energy round-tripped through
    float32 before ``E_hartree`` was written -- a relative change of up to
    ~6e-8, around 1e-6 kcal/mol at a typical total energy.

    M39 fixed the ``energy_batched``/``ModelAdapter.energy`` route (dtype-
    preserving by contract, since the Hessian path must not be answered in
    fp32) but left the ``forward_batched``/``ModelAdapter.forward`` route --
    what the FIRE step loop actually calls, and what ``batchopt.py`` stores as
    ``E_tot`` -- still downcasting, so ``auto3d energy`` (energy-only) and the
    optimization pipeline (forward) could quantize or reorder two conformers
    on the same geometry. Issue #5 closed that second gap, casting only the
    RETURNED FORCES back to ``input_dtype`` and leaving energy at whatever
    dtype the model produced. The two routes are now bit-identical for this
    model, same as they already were for AIMNet2 (energies always float64),
    ANI2x (float32 both ways) and ANI2xt (float64 both ways).
    """

    @staticmethod
    def _fp64_custom_adapter():
        from Auto3D.engines.models.adapter import CustomModelAdapter

        class _Fp64Model(nn.Module):
            def forward(self, species, coords, charges):
                # A value that is NOT representable in float32, so a
                # regression back to downcasting would differ observably
                # rather than by luck. Kept connected to `coords` (times
                # zero) because `forward` differentiates it.
                zero = coords.to(torch.float64).sum(dim=(1, 2)) * 0.0
                return zero + (1.0 + 2.0**-40)

        adapter = CustomModelAdapter.__new__(CustomModelAdapter)
        nn.Module.__init__(adapter)
        adapter.model = _Fp64Model()
        adapter.coord_pad, adapter.species_pad = 0.0, -1
        return adapter

    def test_the_forward_path_now_also_reports_the_models_own_value(self):
        """The regression this class guards: forward used to round this to 1.0."""
        wrapper = BatchedEnergyForce(self._fp64_custom_adapter(), batchsize_atoms=1024)
        es, _ = wrapper.forward_batched(*_batch(n_mols=1, n_atoms=2))
        assert es.dtype is torch.float64
        assert float(es[0].detach()) == 1.0 + 2.0**-40

    def test_the_energy_path_reports_the_models_own_value(self):
        wrapper = BatchedEnergyForce(self._fp64_custom_adapter(), batchsize_atoms=1024)
        es = wrapper.energy_batched(*_batch(n_mols=1, n_atoms=2))
        assert es.dtype is torch.float64
        assert float(es[0].detach()) == 1.0 + 2.0**-40

    def test_forward_and_energy_paths_now_agree_bit_for_bit(self):
        """The gap M39 left open (forward vs. energy) is closed (issue #5)."""
        forward_es, _ = BatchedEnergyForce(
            self._fp64_custom_adapter(), batchsize_atoms=1024
        ).forward_batched(*_batch(n_mols=1, n_atoms=2))
        energy_es = BatchedEnergyForce(
            self._fp64_custom_adapter(), batchsize_atoms=1024
        ).energy_batched(*_batch(n_mols=1, n_atoms=2))
        assert torch.equal(forward_es.detach(), energy_es.detach())


class TestEnergyBatchedStillGuardsTheNumbers:
    """``forward``'s ``_validate_outputs`` was this path's only NaN gate."""

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    def test_a_non_finite_energy_is_rejected(self, bad):
        class _BadAdapter(AdapterModuleMixin, nn.Module):
            def forward(self, coords, species, charges, atom_mask=None):
                raise AssertionError("unused")

            def energy(self, coords, species, charges, atom_mask=None):
                return torch.full((coords.shape[0],), bad)

        wrapper = BatchedEnergyForce(_BadAdapter(), batchsize_atoms=1024)

        with pytest.raises(NumericalError):
            wrapper.energy_batched(*_batch(n_mols=2, n_atoms=3))

    def test_finite_energies_pass(self):
        wrapper = BatchedEnergyForce(FakeAdapter(), batchsize_atoms=1024)
        es = wrapper.energy_batched(*_batch(n_mols=2, n_atoms=3))
        assert torch.isfinite(es).all()


class TestEnergyBatchedKeepsTheOomBehavior:
    """The shrink-and-stay-shrunk retry is shared, not duplicated."""

    def test_an_oom_halves_the_batch_and_the_run_completes(self):
        class _OomOnceAdapter(AdapterModuleMixin, nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.sizes: list[int] = []
                self.raised = False

            def forward(self, coords, species, charges, atom_mask=None):
                raise AssertionError("unused")

            def energy(self, coords, species, charges, atom_mask=None):
                n = int(coords.shape[0])
                if not self.raised and n == 4:
                    self.raised = True
                    raise torch.cuda.OutOfMemoryError("simulated")
                self.sizes.append(n)
                return coords.pow(2).sum(dim=(1, 2))

        adapter = _OomOnceAdapter()
        # 4 atoms/mol, batchsize_atoms=16 -> 4 molecules per sub-batch.
        wrapper = BatchedEnergyForce(adapter, batchsize_atoms=16)

        es = wrapper.energy_batched(*_batch(n_mols=8, n_atoms=4))

        assert adapter.raised, "test premise: the first sub-batch must OOM"
        assert es.shape == (8,)
        assert adapter.sizes == [2, 2, 2, 2], (
            f"the halved batch size did not stick: {adapter.sizes}"
        )

    def test_a_single_molecule_that_still_ooms_raises_a_named_error(self):
        from Auto3D.foundation.exceptions import OptimizationError

        class _AlwaysOom(AdapterModuleMixin, nn.Module):
            def forward(self, coords, species, charges, atom_mask=None):
                raise AssertionError("unused")

            def energy(self, coords, species, charges, atom_mask=None):
                raise torch.cuda.OutOfMemoryError("simulated")

        wrapper = BatchedEnergyForce(_AlwaysOom(), batchsize_atoms=4)

        with pytest.raises(OptimizationError, match="batch size 1"):
            wrapper.energy_batched(*_batch(n_mols=2, n_atoms=4))


class TestEveryShippedAdapterEnergyIsBackwardFree:
    """The saving is real only if the adapters' own ``energy`` avoids autograd.

    ``AIMNet2Adapter`` is the deliberate exception and is asserted as such: its
    ``energy`` is contractually ``forward(...)[0]`` (the calculator's
    ``forces=True`` route), because that is the route documented to stay
    connected to ``coord`` in the autograd graph for a Hessian caller. Changing
    it would move the AIMNet2 energy onto the calculator's ``forces=False``
    external-module code path, which cannot be shown equal without loading a
    real model.
    """

    @staticmethod
    def _bypassed(cls, model):
        """An adapter instance with no weights loaded (``__init__`` skipped)."""
        adapter = cls.__new__(cls)
        nn.Module.__init__(adapter)
        adapter.model = model
        adapter.coord_pad = 0.0
        adapter.species_pad = -1
        return adapter

    def test_ani2xt_energy_runs_no_backward(self, monkeypatch):
        from Auto3D.engines.models.adapter import ANI2xtAdapter

        class _Toy(nn.Module):
            def forward(self, species, coords, **kwargs):
                return coords.pow(2).sum(dim=(1, 2))

        calls = _count_autograd_grad(monkeypatch)
        adapter = self._bypassed(ANI2xtAdapter, _Toy())
        adapter.energy(
            torch.ones(1, 2, 3, dtype=torch.double),
            torch.zeros(1, 2, dtype=torch.long),
            torch.zeros(1),
        )
        assert sum(calls) == 0

    def test_ani2x_energy_runs_no_backward(self, monkeypatch):
        from Auto3D.engines.models.adapter import ANI2xAdapter

        class _Toy(nn.Module):
            def forward(self, species_coords):
                _species, coords = species_coords
                return type("SpeciesEnergies", (), {"energies": coords.pow(2).sum(dim=(1, 2))})()

        calls = _count_autograd_grad(monkeypatch)
        adapter = self._bypassed(ANI2xAdapter, _Toy())
        adapter.energy(
            torch.ones(1, 2, 3, dtype=torch.double),
            torch.zeros(1, 2, dtype=torch.long),
            torch.zeros(1),
        )
        assert sum(calls) == 0

    def test_custom_energy_runs_no_backward(self, monkeypatch):
        from Auto3D.engines.models.adapter import CustomModelAdapter

        class _Toy(nn.Module):
            def forward(self, species, coords, charges):
                return coords.pow(2).sum(dim=(1, 2))

        calls = _count_autograd_grad(monkeypatch)
        adapter = self._bypassed(CustomModelAdapter, _Toy())
        adapter.energy(
            torch.ones(1, 2, 3, dtype=torch.double),
            torch.zeros(1, 2, dtype=torch.long),
            torch.zeros(1),
        )
        assert sum(calls) == 0

    def test_aimnet2_energy_uses_forces_false_and_preserves_autograd(self):
        """NNP-2: ``AIMNet2Adapter._energy_graph`` calls ``_run_calculator(..., forces=False)``
        directly instead of delegating to ``self.forward(...)[0]`` (which wasted a
        backward pass in ``calc_spe`` and freed the autograd graph)."""
        from Auto3D.engines.models.adapter import AIMNet2Adapter

        assert "forward" in AIMNet2Adapter.__dict__
        assert "_energy_graph" in AIMNet2Adapter.__dict__
        assert "energy" not in AIMNet2Adapter.__dict__

        calls: list[dict] = []

        class _DiffCalc:
            is_nse = False

            def __call__(self, data: dict, **kwargs):
                calls.append(dict(kwargs))
                coord = data["coord"]
                mol_idx = data["mol_idx"]
                n_mols = int(mol_idx.max().item()) + 1
                per_atom = coord.pow(2).sum(dim=-1)
                energy = torch.zeros(n_mols, dtype=coord.dtype).index_add(0, mol_idx, per_atom)
                return {"energy": energy}

        adapter = AIMNet2Adapter.__new__(AIMNet2Adapter)
        nn.Module.__init__(adapter)
        adapter.device = torch.device("cpu")
        adapter.coord_pad = 0.0
        adapter.species_pad = 0
        adapter.model_name = "aimnet2"
        adapter._compiled = False
        adapter._warned_open_shell = False
        adapter.model = nn.Identity()
        adapter._calc = _DiffCalc()

        coords = torch.randn(2, 3, 3, requires_grad=True)
        species = torch.tensor([[8, 1, 1], [6, 1, 0]])
        charges = torch.zeros(2)
        mask = torch.tensor([[True, True, True], [True, True, False]])

        e = adapter.energy(coords, species, charges, atom_mask=mask)
        assert calls == [{"forces": False}]
        assert e.dtype == torch.float64
        assert e.requires_grad is True
        (grad,) = torch.autograd.grad(e.sum(), coords)
        expected_grad = 2.0 * coords.detach() * mask.unsqueeze(-1)
        torch.testing.assert_close(grad, expected_grad)

    @pytest.mark.slow
    def test_aimnet2_live_energy_autograd_and_spe_skip_backward(self, aimnet_model, monkeypatch):
        """NNP-2 live check on cached aimnet2: differentiable energy() matches
        forward() forces, and energy_batched with requires_grad=False runs 0 backwards."""
        adapter = aimnet_model
        coords_base = torch.tensor(
            [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97], [0.0, 0.92, -0.25]]], dtype=torch.float32
        )
        species = torch.tensor([[8, 1, 1]], dtype=torch.long)
        charges = torch.tensor([0.0], dtype=torch.float32)

        e_fwd, f_fwd = adapter.forward(coords_base.clone(), species, charges)

        coords_req = coords_base.clone().requires_grad_(True)
        e_only = adapter.energy(coords_req, species, charges)
        assert e_only.dtype == torch.float64
        assert e_only.requires_grad is True
        (grad,) = torch.autograd.grad(e_only.sum(), coords_req)
        torch.testing.assert_close(e_only.detach(), e_fwd.detach(), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(-grad, f_fwd, atol=1e-4, rtol=1e-4)

        calls = _count_autograd_grad(monkeypatch)
        net = BatchedEnergyForce(adapter, batchsize_atoms=1024)
        e_spe = net.energy_batched(coords_base.clone(), species, charges)
        assert sum(calls) == 0
        torch.testing.assert_close(e_spe, e_fwd.detach(), atol=1e-6, rtol=0.0)


class TestCalcSpeUsesTheEnergyOnlyPath:
    """The call site itself, so the wiring cannot silently revert."""

    def test_calc_spe_never_calls_forward_batched(self, monkeypatch, tmp_path):
        from rdkit import Chem
        from rdkit.Chem import AllChem

        import Auto3D.entry._run_setup as run_setup
        import Auto3D.entry.SPE as spe_mod

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        mol.SetProp("_Name", "ethanol")
        sdf = tmp_path / "in.sdf"
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(mol)

        class _EnergyOnlyEnForce:
            def __init__(self, adapter, *a, **k):
                pass

            def forward_batched(self, *a, **k):
                raise AssertionError("calc_spe computed forces it does not use (M39)")

            def energy_batched(self, coords, numbers, charges, atom_mask=None):
                return torch.full((coords.shape[0],), -1.0, dtype=torch.double)

        monkeypatch.setattr(run_setup, "get_device", lambda *a, **k: torch.device("cpu"))
        monkeypatch.setattr(spe_mod, "create_model", lambda *a, **k: FakeAdapter())
        monkeypatch.setattr(spe_mod, "BatchedEnergyForce", _EnergyOnlyEnForce)

        out = tmp_path / "out.sdf"
        spe_mod.calc_spe(str(sdf), "AIMNET", use_gpu=False, out_path=str(out))

        written = [m for m in Chem.SDMolSupplier(str(out), removeHs=False)]
        assert len(written) == 1
        from Auto3D.foundation.constants import EV_TO_HARTREE

        assert float(written[0].GetProp("E_hartree")) == pytest.approx(-1.0 * EV_TO_HARTREE)

    def test_calc_spe_warns_on_drawn_closed_shell_o2_and_skips_when_multiplicity_set(
        self, monkeypatch, tmp_path, caplog
    ):
        """NNP-5: calc_spe matches batchopt's drawn_closed_shell_but_open_shell warning."""
        import logging

        from rdkit import Chem
        from rdkit.Chem import AllChem

        import Auto3D.entry._run_setup as run_setup
        import Auto3D.entry.SPE as spe_mod

        class _EnergyOnly:
            def __init__(self, adapter, *a, **k):
                pass

            def energy_batched(self, coords, numbers, charges, atom_mask=None, **kw):
                return torch.full((coords.shape[0],), -1.0, dtype=torch.double)

        monkeypatch.setattr(run_setup, "get_device", lambda *a, **k: torch.device("cpu"))
        monkeypatch.setattr(spe_mod, "create_model", lambda *a, **k: FakeAdapter())
        monkeypatch.setattr(spe_mod, "BatchedEnergyForce", _EnergyOnly)

        mol_default = Chem.AddHs(Chem.MolFromSmiles("O=O"))
        AllChem.EmbedMolecule(mol_default, randomSeed=42)
        mol_default.SetProp("_Name", "o2_singlet_drawn")
        sdf1 = tmp_path / "o2_default.sdf"
        with Chem.SDWriter(str(sdf1)) as writer:
            writer.write(mol_default)

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            spe_mod.calc_spe(str(sdf1), "AIMNET", use_gpu=False, out_path=str(tmp_path / "o1.sdf"))
        assert any("drawn closed-shell" in r.getMessage() for r in caplog.records)

        caplog.clear()
        mol_triplet = Chem.AddHs(Chem.MolFromSmiles("O=O"))
        AllChem.EmbedMolecule(mol_triplet, randomSeed=42)
        mol_triplet.SetProp("_Name", "o2_triplet")
        mol_triplet.SetProp("multiplicity", "3")
        sdf2 = tmp_path / "o2_triplet.sdf"
        with Chem.SDWriter(str(sdf2)) as writer:
            writer.write(mol_triplet)

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            spe_mod.calc_spe(str(sdf2), "AIMNET", use_gpu=False, out_path=str(tmp_path / "o2.sdf"))
        assert not any("drawn closed-shell" in r.getMessage() for r in caplog.records)

    def test_calc_spe_atomic_write_preserves_existing_output_on_write_failure(
        self, monkeypatch, tmp_path
    ):
        """ARCH-3: calc_spe stages SDF output through atomic_write_path."""
        from rdkit import Chem
        from rdkit.Chem import AllChem

        import Auto3D.entry._run_setup as run_setup
        import Auto3D.entry.SPE as spe_mod

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        mol.SetProp("_Name", "ethanol")
        sdf = tmp_path / "in.sdf"
        with Chem.SDWriter(str(sdf)) as writer:
            writer.write(mol)

        out = tmp_path / "out.sdf"
        out.write_text("SENTINEL_PRIOR_CONTENT\n")

        class _EnergyOnly:
            def __init__(self, adapter, *a, **k):
                pass

            def energy_batched(self, coords, numbers, charges, atom_mask=None, **kw):
                return torch.full((coords.shape[0],), -1.0, dtype=torch.double)

        class _ExplodingWriter:
            def __init__(self, path):
                self._path = path

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write(self, mol):
                raise OSError("disk full mid-write")

        monkeypatch.setattr(run_setup, "get_device", lambda *a, **k: torch.device("cpu"))
        monkeypatch.setattr(spe_mod, "create_model", lambda *a, **k: FakeAdapter())
        monkeypatch.setattr(spe_mod, "BatchedEnergyForce", _EnergyOnly)
        monkeypatch.setattr(spe_mod.Chem, "SDWriter", _ExplodingWriter)

        with pytest.raises(OSError, match="disk full mid-write"):
            spe_mod.calc_spe(str(sdf), "AIMNET", use_gpu=False, out_path=str(out))
        assert out.read_text() == "SENTINEL_PRIOR_CONTENT\n"


class TestEnergyBatchedDoesNotRetainSubBatchGraphs:
    """Sub-batching must bound memory, and a retained graph defeats that.

    ``pad_from_mols`` hands ``calc_spe`` coordinates with ``requires_grad=True``,
    and ``energy_batched`` deliberately has no ``no_grad`` wrapper (AIMNet2's
    ``energy`` differentiates internally, so disabling grad would break the
    default engine). Every sub-batch result therefore arrived graph-connected
    and was held in a list until the final ``torch.cat``, so the activations of
    *every completed sub-batch* stayed reachable at once. Peak memory then
    scaled with the whole input file rather than with ``batchsize_atoms``, and
    the OOM-retry could not recover: ``empty_cache()`` cannot free memory that
    is still referenced.
    """

    def test_each_sub_batch_graph_is_released_before_the_next_one_runs(self):
        """The load-bearing assertion: released *per sub-batch*, not at the end.

        Asserting only that the returned tensor is detached does not pin this.
        A single ``torch.cat(results).detach()`` at the end satisfies that while
        every sub-batch's graph is still held in ``results`` -- which is exactly
        the accumulation this fix exists to prevent. Verified: that variant
        passes a ``grad_fn is None`` check.

        So watch lifetime instead. A weak reference to the graph-connected
        tensor each call returns must already be dead by the time the next
        sub-batch runs, which is true only if the detach happens inside the
        loop.
        """
        alive_at_next_call: list[bool] = []

        class _LifetimeAdapter(AdapterModuleMixin, nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._previous: weakref.ref | None = None

            def energy(self, coords, species, charges, atom_mask=None):
                if self._previous is not None:
                    alive_at_next_call.append(self._previous() is not None)
                out = coords.pow(2).sum(dim=(1, 2))
                self._previous = weakref.ref(out)
                return out

            def forward(self, coords, species, charges, atom_mask=None):
                raise AssertionError("energy_batched must not call forward")

        adapter = _LifetimeAdapter()
        net = BatchedEnergyForce(adapter, batchsize_atoms=8)  # forces several sub-batches
        coords, species, charges, atom_mask = _batch(n_mols=6, n_atoms=4)

        energies = net.energy_batched(coords, species, charges, atom_mask=atom_mask)

        assert len(alive_at_next_call) > 1, (
            "the batch did not split into enough sub-batches to observe lifetime"
        )
        assert not any(alive_at_next_call), (
            "a previous sub-batch's graph-connected tensor was still alive when "
            "the next sub-batch ran, so the graphs accumulate across the batch"
        )
        assert energies.grad_fn is None
        assert energies.requires_grad is False

    def test_the_energy_values_are_unchanged_by_detaching(self):
        """Detaching must free memory without moving a reported number."""
        adapter = _GradCountingAdapter()
        net = BatchedEnergyForce(adapter, batchsize_atoms=8)
        coords, species, charges, atom_mask = _batch(n_mols=6, n_atoms=4)

        energies = net.energy_batched(coords, species, charges, atom_mask=atom_mask)

        torch.testing.assert_close(energies, coords.detach().pow(2).sum(dim=(1, 2)))
