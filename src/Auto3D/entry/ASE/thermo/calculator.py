"""The ASE calculator that fronts an Auto3D model, and the conversions into it.

``Calculator`` is what ASE's optimizer and vibration machinery call; the
``mol2*`` helpers turn an RDKit ``Mol`` into what it and the adapter expect.
"""

from __future__ import annotations

import ase
import ase.calculators.calculator
import numpy as np
import torch
from ase import Atoms
from rdkit import Chem

from Auto3D.engines.model_factory import create_model
from Auto3D.engines.models.contract import (
    ModelAdapter,
    missing_adapter_members,
    spin_kwargs,
)
from Auto3D.foundation.utils.logging_config import get_logger

logger = get_logger(__name__)


def _devices_agree(a: torch.device, b: torch.device) -> bool:
    """True when two devices name the same hardware.

    ``torch.device("cuda")`` and ``torch.device("cuda:0")`` are different
    objects but the same device, so an unindexed device compares equal to any
    index of the same type. Used only to decide whether a mismatch is worth a
    warning.
    """
    if a.type != b.type:
        return False
    if a.index is None or b.index is None:
        return True
    return a.index == b.index


class Calculator(ase.calculators.calculator.Calculator):
    """ASE calculator over an Auto3D model adapter.

    The first argument is a :class:`Auto3D.engines.models.contract.ModelAdapter` and it
    is the ONLY model-dependent input: it supplies the energy/force call *and*
    the species convention (:meth:`~Auto3D.engines.models.contract.ModelAdapter.to_species`).
    Taking an engine-name string alongside the model and feeding that
    name to a name-keyed species converter instead would let ``Calculator.model_name``
    and the model actually wrapped disagree about which convention is in force --
    on a path where ANI2xt's 0-based network indices and
    raw atomic numbers are both plausible-looking integers. Asking one object
    makes the disagreement unrepresentable rather than merely absent.

    ``device`` and ``dtype`` are the caller's, not this class's to guess.
    ``calc_thermo`` resolves the device once, through
    ``check_gpu_requested`` + ``get_device(gpu_idx, use_gpu=...)`` -- Auto3D's
    single GPU policy -- and threads the result here, so every tensor in a
    ``calc_thermo`` call lives on the one device the user asked for. Omitting
    both arguments reads them off the model's own parameters, and falls back
    to CPU/float32 for a model that has none.

    The molecular charge and the spin multiplicity are part of the calculator's
    own ASE state (``self.parameters['charge']``, ``self.parameters['mult']``),
    not bare attributes the caller mutates.
    ASE decides whether a cached ``energy``/``forces`` may be reused by calling
    ``check_state``, which delegates to ``compare_atoms`` and compares only
    positions, atomic numbers, cell and pbc -- neither the charge nor the
    multiplicity is visible to it.
    Reassigning the charge without invalidating the cache would therefore let
    two records with the SAME geometry and DIFFERENT formal charge share one
    result: a vertical IP/EA input (one geometry, two charges) is the ordinary
    case, and it would silently report the neutral energy for the ion.
    Downstream that is the entire electron affinity, tens of kcal/mol, with
    no warning -- and because the cached FORCES would be reused too,
    ``BFGS`` would "converge" in zero steps on the previous molecule's
    gradient and the stationary-point gate would pass.

    The same argument holds for the multiplicity, one geometry at a time: a
    radical and its closed-shell shadow are the same atoms at the same
    positions, so only the parameter tells them apart, and the thermochemistry
    sets it per record beside the charge.

    ``discard_results_on_any_change`` makes ASE's own ``Calculator.set`` call
    ``reset()`` whenever a parameter actually changes, so routing each value
    through ``set(charge=...)``/``set(mult=...)`` (see the setters below) is
    what invalidates the cache. ``calc.set_charge(q)``, ``calc.set_mult(m)``
    and the direct ``calc.charge = q`` / ``calc.mult = m`` all go through that
    one path.
    """

    implemented_properties = ["energy", "forces"]
    #: A change to any parameter (there are two, ``charge`` and ``mult``) makes
    #: every cached result stale, so let ASE's ``Calculator.set`` call
    #: ``reset()``.
    discard_results_on_any_change = True
    #: Declared so ``self.parameters`` always carries a charge and a
    #: multiplicity entry, even before the first assignment in ``__init__``.
    default_parameters = {"charge": 0, "mult": 1}

    def __init__(self, adapter: ModelAdapter, charge=0, mult=1, *, device=None, dtype=None):
        """Wrap a model adapter as an ASE calculator.

        Args:
            adapter: The model, satisfying
                :class:`Auto3D.engines.models.contract.ModelAdapter`. Checked here, for
                the same reason ``BatchedEnergyForce`` checks it: a category error (a
                raw ``nn.Module``, a third-party calculator, a leftover engine
                name) is named at construction instead of surfacing as an
                ``AttributeError`` inside ASE's optimizer loop, several frames
                and one relaxation later.
            charge: Molecular charge. See the class docstring for why this is
                ASE parameter state and not a bare attribute.
            mult: Spin multiplicity (2S+1). ASE parameter state for the same
                reason the charge is: two records with the same geometry and
                different spin states must not share one cached result.
            device: Device for the ASE-facing tensors. ``None`` reads it off the
                model's parameters, falling back to CPU.
            dtype: dtype for the ASE-facing tensors. ``None`` reads it off the
                model's parameters, falling back to float32.

        Raises:
            TypeError: ``adapter`` does not structurally satisfy the contract.
        """
        super().__init__()
        missing = missing_adapter_members(adapter)
        if missing:
            raise TypeError(
                f"Calculator needs a model adapter satisfying "
                f"Auto3D.engines.models.contract.ModelAdapter; "
                f"{type(adapter).__name__} is missing {', '.join(missing)}. "
                f"Build one with Auto3D.engines.model_factory.create_model."
            )
        self.adapter = adapter
        # A ModelAdapter is not required to be an nn.Module -- `device` is
        # deliberately outside the contract -- so "has no parameters to read a
        # device off" and "is not a Module at all" are the same case here, and
        # both fall through to the documented CPU/float32 default below.
        params = list(adapter.parameters()) if hasattr(adapter, "parameters") else []
        for p in params:
            p.requires_grad_(False)
        param_device = params[0].device if params else None
        param_dtype = params[0].dtype if params else None
        if device is not None:
            self.device = torch.device(device)
            if param_device is not None and not _devices_agree(param_device, self.device):
                logger.warning(
                    "Calculator was asked for device %s but the model's "
                    "parameters are on %s; the ASE-facing tensors follow the "
                    "requested device.",
                    self.device,
                    param_device,
                )
        elif param_device is not None:
            self.device = param_device
        else:
            # Param-less custom model (e.g. one that builds its NNP backend
            # lazily) and no device from the caller. CPU is the only answer
            # that cannot violate Auto3D's GPU policy: reading
            # torch.cuda.is_available() and seizing cuda:0 here would run on
            # GPU even when the caller asked for use_gpu=False, which
            # check_gpu_requested/get_device already resolved to CPU. That
            # would make one calc_thermo call run
            # on two devices -- BFGS and the ASE energy on cuda:0, the fmax
            # pre-check and the Hessian on cpu -- and ignore gpu_idx entirely
            # (always device 0), with nothing logged to find out.
            self.device = torch.device("cpu")
        if dtype is not None:
            self.dtype = dtype
        elif param_dtype is not None:
            self.dtype = param_dtype
        else:
            # float32, not float64: mol2aimnet_input, the charge tensor below,
            # and every model adapter Auto3D ships are float32. Defaulting a
            # param-less model to torch.double relaxed the geometry at one
            # precision and built the Hessian on it at another, inside a single
            # calc_thermo call.
            self.dtype = torch.float32
        # Goes through the setters below, so each value lands in
        # `self.parameters` -- which is what invalidates ASE's cache, and the
        # one place the tensors `calculate()` sends are built from.
        self.charge = charge
        self.mult = mult

    @property
    def charge(self) -> torch.Tensor:
        """Molecular charge as a ``(1,)`` float tensor on ``self.device``.

        Kept as a tensor (rather than an int) because ``calculate`` hands it
        straight to the model, and aimnet's AIMNet2 requires a 1-D per-molecule
        charge tensor.

        Built from ``self.parameters['charge']`` on every read rather than kept
        as its own attribute, for the reason given on :attr:`mult`: ASE's own
        ``calc.set(charge=...)`` writes the parameter without passing through
        the setter below, and a stored tensor would then be sent to the model
        while the parameter -- the value ASE invalidates its cache on -- said
        something else.
        """
        return torch.tensor(
            [float(self.parameters["charge"])], dtype=torch.float, device=self.device
        )

    @charge.setter
    def charge(self, value) -> None:
        # Accept an int/float or a tensor: `Calculator(model, charge=1)` and a
        # caller-supplied `calc.charge = torch.tensor([1])` must both land in
        # `self.parameters`, or the assignment that skipped it would keep the
        # stale cache alive again.
        if isinstance(value, torch.Tensor):
            scalar = int(value.reshape(-1)[0].item())
        else:
            scalar = int(value)
        # ASE's own parameter bookkeeping: with
        # discard_results_on_any_change=True this calls reset() -- dropping the
        # cached energy AND forces -- exactly when the value actually changes.
        self.set(charge=scalar)

    def set_charge(self, charge: int) -> None:
        """Set the molecular charge, discarding any result cached at the old one.

        See the class docstring: ASE's cache-validity test never looks at the
        charge, so this must invalidate the cache itself.
        """
        self.charge = charge

    @property
    def mult(self) -> torch.Tensor:
        """Spin multiplicity as a ``(1,)`` float tensor on ``self.device``.

        A tensor for the same reason the charge is one: ``calculate`` hands it
        straight to the model, and a spin-aware AIMNet2 model wants a 1-D
        per-molecule value.

        Built from ``self.parameters['mult']`` on every read rather than kept
        as its own attribute: ASE's own ``calc.set(mult=...)`` writes the
        parameter without passing through the setter below, so a stored tensor
        could hold the previous multiplicity while the parameter -- which is
        what ``calculate`` decides a singlet from -- held the new one, and the
        model would be evaluated at the stale value. One source for both.
        """
        return torch.tensor([float(self.parameters["mult"])], dtype=torch.float, device=self.device)

    @mult.setter
    def mult(self, value) -> None:
        # Accepts an int/float or a tensor, as the charge setter does, so every
        # assignment reaches `self.parameters` and invalidates the cache.
        if isinstance(value, torch.Tensor):
            scalar = int(value.reshape(-1)[0].item())
        else:
            scalar = int(value)
        # Same ASE bookkeeping as the charge: with
        # discard_results_on_any_change=True this drops the cached energy AND
        # forces when the value actually changes. Geometry alone does not
        # distinguish a doublet from a singlet, so without this a radical and
        # its closed-shell shadow would share one result.
        self.set(mult=scalar)

    def set_mult(self, mult: int) -> None:
        """Set the spin multiplicity, discarding any result cached at the old one.

        The sibling of :meth:`set_charge`, and necessary for the same reason:
        ASE's cache-validity test looks at positions, numbers, cell and pbc, so
        a changed spin state is invisible to it.
        """
        self.mult = mult

    def calculate(
        self, atoms=None, properties=None, system_changes=ase.calculators.calculator.all_changes
    ):
        if properties is None:
            properties = ["energy"]
        super().calculate(atoms, properties, system_changes)

        # Atomic numbers directly from ASE (element-complete: no hardcoded
        # symbol table, so any aimnet-supported element incl. Pd works).
        # ANI2xt consumes 0-based network indices, not atomic numbers; every
        # other engine passes through. The ADAPTER decides which, so this site
        # cannot drift out of sync with batch_opt/padding.py.
        species = torch.tensor(
            self.adapter.to_species(self.atoms.get_atomic_numbers().tolist()),
            dtype=torch.long,
            device=self.device,
        )
        coordinates = torch.tensor(self.atoms.get_positions()).to(self.device).to(self.dtype)
        coordinates = coordinates.requires_grad_(True)

        species = species.unsqueeze(0)
        coordinates = coordinates.unsqueeze(0)

        # Decided from the ASE parameter, a host integer, rather than by reading
        # a device tensor back: this runs once per BFGS step, and reading one
        # back would be a device-to-host copy per step to learn a value that
        # only changes when the multiplicity is set. The `self.mult` property
        # is built from that same parameter, so the value sent and the value
        # the decision was made on cannot disagree. `spin_kwargs` states why a
        # singlet is not passed at all.
        #
        # The two scalars the model does receive, `self.charge` and `self.mult`,
        # are both rebuilt from the parameter state on every read, so each call
        # does allocate and copy a `(1,)` tensor for each of them. That is
        # accepted deliberately: the ASE parameter stays the single place either
        # value lives, which is what makes `calc.set(charge=...)` -- ASE's own
        # writer, which no property setter of ours sees -- unable to leave a
        # cached attribute holding the previous value. The traffic it costs is
        # two 4-byte host-to-device copies, against the two device-to-host
        # transfers this body already ends with (`energy.item()` and the force
        # copy to the host).
        mults = None if int(self.parameters["mult"]) == 1 else self.mult
        energy, forces = self.adapter.forward(
            coordinates, species, self.charge, **spin_kwargs(mults)
        )
        self.results["energy"] = energy.item()
        self.results["forces"] = forces.squeeze(0).detach().cpu().numpy()


def mol2aimnet_input(mol: Chem.Mol, device=torch.device("cpu"), *, adapter: ModelAdapter) -> dict:
    """Converts sdf to model input, assuming the sdf has only 1 conformer.

    Args:
        mol: RDKit molecule with exactly one conformer.
        device: Device the returned tensors live on.
        adapter: The model this input is being built for. It supplies the
            species convention (:meth:`ModelAdapter.to_species`) directly,
            rather than through an engine-name string that could disagree
            with the one the wrapped model actually wants.

    Returns:
        ``dict(coord=..., numbers=..., charge=...)``, batch dimension 1.
    """
    conf = mol.GetConformer()
    # RDKit positions are float64; build the coordinate tensor as float32 to
    # match the model weights (the other thermo entry point, Calculator.calculate,
    # also feeds model-dtype coords). Passing fp64 coords to the fp32 model is a
    # silent dtype mismatch; the energy/force adapters cast anyway, so fp32 is
    # the consistent, lossless choice here.
    coord = torch.tensor(conf.GetPositions(), dtype=torch.float32, device=device).unsqueeze(0)
    numbers = torch.tensor(
        adapter.to_species([a.GetAtomicNum() for a in mol.GetAtoms()]),
        device=device,
    ).unsqueeze(0)
    charge = torch.tensor([Chem.GetFormalCharge(mol)], device=device, dtype=torch.float)
    return dict(coord=coord, numbers=numbers, charge=charge)


def model_name2model_calculator(model_name: str, device=torch.device("cpu"), charge=0):
    """Return a model adapter and ASE calculator.

    Uses ModelFactory to create the model adapter, eliminating
    code duplication with batchopt.py and SPE.py.

    Args:
        model_name: Model name ('AIMNET', 'ANI2x', 'ANI2xt') or path to custom model.
        device: Target device for the model. Threaded into the calculator as
            well, so the ASE-facing tensors land on the same device as the
            rest of the call rather than on whatever the calculator would
            infer. A custom NNP with no parameters has no device to infer
            from, and inferring one is how ``use_gpu=False`` could otherwise
            end up running on cuda:0.
        charge: Molecular charge for the calculator.

    Returns:
        Tuple of (model_adapter, calculator). Both wrap the SAME adapter, so
        ``calc_thermo``'s fmax pre-check and its ASE relaxation cannot end up
        talking to two different models.
    """
    model_adapter = create_model(model_name, device)

    # The adapter goes straight in: wrapping it in a BatchedEnergyForce
    # first would only forward one unpadded single-molecule call through to
    # `adapter.forward(coord, numbers, charges, atom_mask=None)` -- exactly what
    # Calculator does itself -- while hiding the adapter from the calculator,
    # so the species convention would have to be re-supplied as a separate name string.
    calculator = Calculator(model_adapter, charge, device=device)

    return model_adapter, calculator


def mol2atoms(mol: Chem.Mol, positions=None) -> Atoms:
    """Convert an RDKit molecule to an ASE Atoms object.

    Args:
        mol: RDKit molecule with a conformer.
        positions: Coordinates to use instead of the mol's own conformer, for
            callers (e.g. vib_hessian) that need a relaxed geometry the
            conformer does not yet hold. Defaults to the conformer's positions.

    Returns:
        ASE Atoms object with the same species, the requested coordinates,
        and isotope masses applied where the mol carries isotope labels.
    """
    coord = (
        mol.GetConformer().GetPositions()
        if positions is None
        else np.asarray(positions, dtype=float)
    )
    species = [a.GetSymbol() for a in mol.GetAtoms()]
    atoms = Atoms(species, coord)
    # Masses are always set, never left to ASE's per-element default.
    #
    # That default is the IUPAC standard atomic weight -- the natural-abundance
    # average (C 12.011, Cl 35.45, Br 79.904). Gaussian builds its
    # thermochemistry on the most abundant isotope instead (12.000, 34.96885,
    # 78.91834); ORCA defaults to standard atomic weights unless ``!Mass2016``
    # is requested, so Auto3D's masses match Gaussian's default and ORCA's
    # ``!Mass2016``. This module states elsewhere that it reports G at the same
    # standard state both programs do. Mass enters the moments of inertia (rotational
    # partition function), the mass-weighted Hessian (every frequency, hence
    # ZPE and S_vib), and the molecular mass in the translational term, so the
    # convention was an undeclared difference from the programs Auto3D's numbers
    # get compared against -- around 1% on halogen-bearing frequencies and
    # growing with heavy-halogen content.
    #
    # Auto3D now follows the QM convention. This CHANGES reported H, S and G for
    # every molecule; see the CHANGELOG entry, which is why it is a breaking
    # change rather than a fix.
    #
    # A labeled atom keeps the mass of the isotope it names: RDKit's
    # ``Atom.GetMass()`` returns the isotope-specific mass when ``GetIsotope()``
    # is nonzero. It is exactly the unlabeled case where it cannot help -- it
    # falls back to the same natural-abundance average -- so the two cases are
    # taken from different accessors.
    periodic_table = Chem.GetPeriodicTable()
    atoms.set_masses(
        [
            atom.GetMass()
            if atom.GetIsotope()
            else periodic_table.GetMostCommonIsotopeMass(atom.GetAtomicNum())
            for atom in mol.GetAtoms()
        ]
    )
    return atoms
