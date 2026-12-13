# tests/test_adapter_fp64_contract.py
"""``to_double``: the fp64 upcast expressed on the contract, not through it.

``Auto3D.entry.ASE.thermo._load_hessian_model`` used to write ``adapter.model.double()``
-- reaching past :class:`~Auto3D.engines.models.contract.ModelAdapter` to the module the
adapter happens to wrap. It worked only because every in-tree adapter derives from
:class:`~Auto3D.engines.models.adapter.BaseModelAdapter`, which stores one; a conforming
structural adapter (which production has always accepted -- see
``tests/helpers_adapter``) has no ``.model`` at all and died with ``AttributeError``
inside the thermochemistry path. mypy said so on every run and ``|| true``
discarded it.
"""

from __future__ import annotations

import torch
from torch import nn

from Auto3D.engines.models.adapter import BaseModelAdapter
from Auto3D.engines.models.contract import missing_adapter_members
from tests.helpers_adapter import FakeAdapter


def test_to_double_is_part_of_the_adapter_contract():
    """The upcast is a member, so the gate rejects an adapter that lacks it.

    ``missing_adapter_members`` derives from the Protocol, so this asserts the
    member was added to :class:`ModelAdapter` itself rather than only to the
    implementation base class -- which is the whole distinction the contract
    module exists to keep.
    """

    class _WithoutUpcast:
        coord_pad = 0.0
        species_pad = -1

        def to_species(self, numbers):
            return list(numbers)

        def forward(self, coords, species, charges, atom_mask=None):
            raise AssertionError("not called")

        def energy(self, coords, species, charges, atom_mask=None):
            raise AssertionError("not called")

        def analytic_hessian(self, coords, species, charges):
            return None

    assert missing_adapter_members(_WithoutUpcast()) == ["to_double"]


def test_base_adapter_to_double_upcasts_the_wrapped_module():
    """The default implementation is exactly the operation it replaced.

    ``self.model.double()`` and not ``self.double()``: the adapter is itself an
    ``nn.Module``, so the second would additionally recurse into anything else a
    subclass registered as a child -- for ``AIMNet2Adapter`` that reaches modules
    the old call never touched. Byte-for-byte the previous operation is the point.
    """

    class _Concrete(BaseModelAdapter):
        def forward(self, coords, species, charges, atom_mask=None):
            raise AssertionError("not called")

    adapter = _Concrete(nn.Linear(2, 2), torch.device("cpu"))
    assert next(adapter.model.parameters()).dtype == torch.float32

    adapter.to_double()

    assert next(adapter.model.parameters()).dtype == torch.float64


class TestLoadHessianModelUpcastsThroughTheContract:
    """``_load_hessian_model`` must not reach past the adapter it was handed.

    ``create_model`` is monkeypatched in both tests, so no NNP is loaded and
    torchani need not be installed. ``_load_hessian_model`` no longer calls
    ``to_double()`` itself -- it requests ``double=True`` and the
    factory calls it on the fresh instance before caching (see
    ``ModelFactory.create``); the fake below plays that factory role, so what
    is under test is still only whether the ANI branch asks for the upcast
    through the contract member, not past it.
    """

    def _install(self, monkeypatch):
        from Auto3D.entry.ASE.thermo import driver as thermo_mod

        calls: list[str] = []

        class _NoDotModel(FakeAdapter):
            """Conforming, and deliberately without a ``.model`` attribute.

            That absence IS the assertion: the old ``adapter.model.double()``
            raises ``AttributeError`` here rather than quietly passing.
            """

            def to_double(self):
                calls.append("to_double")

        def _fake_create_model(name, device, compile_model=None, use_cache=True, double=False):
            adapter = _NoDotModel()
            if double:
                adapter.to_double()
            return adapter

        monkeypatch.setattr(thermo_mod, "create_model", _fake_create_model)
        return calls, thermo_mod

    def test_ani_branch_upcasts_through_to_double(self, monkeypatch):
        calls, thermo_mod = self._install(monkeypatch)

        thermo_mod._load_hessian_model("ANI2xt", torch.device("cpu"))

        assert calls == ["to_double"]

    def test_aimnet_branch_does_not_upcast_at_all(self, monkeypatch):
        """Whole-graph fp64 through AIMNet2 is false precision, and its Hessian
        is analytic anyway -- so this branch must leave the model fp32.

        Guards the direction the fast tests could not reach before: with
        ``create_model`` patched, nothing is loaded, so the branch that must
        *not* upcast is finally checkable without a real NNP.
        """
        calls, thermo_mod = self._install(monkeypatch)

        thermo_mod._load_hessian_model("AIMNET", torch.device("cpu"))

        assert calls == []


class _LinearFp64CustomNNP(nn.Module):
    """Picklable custom NNP with real Linear weights that reject fp32/fp64 mismatch."""

    def __init__(self):
        super().__init__()
        self.coord_pad = 0.0
        self.species_pad = -1
        self.lin = nn.Linear(3, 1)

    def forward(self, species, coords, charges):
        return self.lin(coords).squeeze(-1).sum(dim=1) + charges * 0.0


class TestToDoublePropagatesDtypeToModelInputs:
    """NNP-7: to_double() updates _dtype so forward() feeds float64 inputs to float64 weights."""

    def test_custom_adapter_double_forward_runs_in_fp64(self, tmp_path):
        from Auto3D.engines.model_factory import ModelFactory, create_model

        path = tmp_path / "lin_fp64.pt"
        torch.save(_LinearFp64CustomNNP(), str(path))
        ModelFactory.clear_cache()

        adapter = create_model(str(path), torch.device("cpu"), double=True, use_cache=False)
        assert adapter._dtype == torch.float64

        # Both fp64 and fp32 inputs must succeed without matmul dtype mismatch.
        coords64 = torch.randn(2, 3, 3, dtype=torch.float64)
        species = torch.tensor([[1, 6, 8], [1, 6, -1]])
        charges64 = torch.zeros(2, dtype=torch.float64)
        e64, f64 = adapter.forward(coords64, species, charges64)
        assert e64.dtype == torch.float64
        assert f64.dtype == torch.float64
        torch.testing.assert_close(
            e64.detach(), adapter.energy(coords64, species, charges64).detach()
        )

        coords32 = coords64.float()
        e32, f32 = adapter.forward(coords32, species, torch.zeros(2))
        assert e32.dtype == torch.float64
        assert f32.dtype == torch.float32

    def test_ani2x_adapter_to_double_passes_fp64_inputs_to_model(self):
        from collections import namedtuple

        from Auto3D.engines.models.adapter import ANI2xAdapter
        from Auto3D.foundation.constants import HARTREE_TO_EV

        _SpeciesEnergies = namedtuple("SpeciesEnergies", ["species", "energies"])
        seen: list[torch.dtype] = []

        class _LinearANI2x(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(3, 1)

            def forward(self, species_coords):
                species, coords = species_coords
                seen.append(coords.dtype)
                energies = self.lin(coords).squeeze(-1).sum(dim=1) / HARTREE_TO_EV
                return _SpeciesEnergies(species, energies)

        adapter = ANI2xAdapter.__new__(ANI2xAdapter)
        BaseModelAdapter.__init__(
            adapter, _LinearANI2x(), torch.device("cpu"), coord_pad=0.0, species_pad=-1
        )
        assert adapter._dtype == torch.float32

        adapter.to_double()
        assert adapter._dtype == torch.float64

        coords64 = torch.randn(2, 4, 3, dtype=torch.float64)
        species = torch.tensor([[1, 6, 7, 8], [1, 6, 7, -1]])
        charges64 = torch.zeros(2, dtype=torch.float64)

        e, f = adapter.forward(coords64, species, charges64)
        assert seen == [torch.float64]
        assert e.dtype == torch.float64
        assert f.dtype == torch.float64
