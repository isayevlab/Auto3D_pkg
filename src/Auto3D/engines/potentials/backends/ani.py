"""ANI2xt and ANI2x neural network potential backends (TorchANI).

Module top-level is pure stdlib + ``foundation`` + ``spec`` (zero top-level ``torch`` or
``numpy`` imports) so listing potentials, inspecting metadata, and checking weight cache
status stay instant.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol

from Auto3D.engines.potentials.spec import (
    ELEMENT_SYMBOLS,
    CacheStatus,
    Capabilities,
    DependencySpec,
    PotentialDisplay,
    PotentialSpec,
    format_elements,
)
from Auto3D.foundation.constants import HARTREE_TO_EV
from Auto3D.foundation.exceptions import PotentialLoadError
from Auto3D.foundation.logging import get_logger

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

    from Auto3D.engines.potentials.batch import MolecularBatch
    from Auto3D.engines.potentials.protocol import Potential

    class _ANIPotentialCtor(Protocol):
        def __call__(
            self,
            device: torch.device,
            *,
            compile_model: bool = False,
        ) -> Potential: ...


logger = get_logger(__name__)

ANI_ELEMENTS: Final[frozenset[int]] = frozenset({1, 6, 7, 8, 9, 16, 17})
ANI2XT_INDEX: Final[dict[int, int]] = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4, 16: 5, 17: 6}
assert frozenset(ANI2XT_INDEX) == ANI_ELEMENTS

ANI2XT_WEIGHTS_PATH: Final[Path] = Path(__file__).with_name("ani2xt_no_repulsion.pt")
ANI_DEPENDENCY: Final[DependencySpec] = DependencySpec(
    package="torchani",
    install_hint="pip install 'Auto3D[ani]'",
)

# Per-element hidden widths in checkpoint ModuleList order: H, C, N, O, F, S, Cl.
WIDTHS: Final[tuple[tuple[int, int, int], ...]] = (
    (256, 192, 160),
    (224, 192, 160),
    (192, 160, 128),
    (192, 160, 128),
    (160, 128, 96),
    (160, 128, 96),
    (160, 128, 96),
)
NUM_ELEMENTS: Final[int] = len(WIDTHS)

_PAD_QUANTUM: Final[int] = 8
_ANI2X_STATE_DICT_FILE: Final[str] = "ani2x_state_dict.pt"
_ANI2XT_SHIFTS: Final[tuple[float, ...]] = (
    -0.5984,
    -38.0826,
    -54.7031,
    -75.1901,
    -99.8006,
    -398.1224,
    -460.1387,
)
_SHF_R: Final[list[float]] = [
    0.9,
    1.16875,
    1.4375,
    1.70625,
    1.975,
    2.24375,
    2.5125,
    2.78125,
    3.05,
    3.31875,
    3.5875,
    3.85625,
    4.125,
    4.39375,
    4.6625,
    4.93125,
]
_SHF_Z: Final[list[float]] = [
    0.19634954,
    0.58904862,
    0.9817477,
    1.3744468,
    1.7671459,
    2.1598449,
    2.552544,
    2.9452431,
]
_SHF_A: Final[list[float]] = [0.9, 1.55, 2.2, 2.85]


def to_ani2xt_species(atomic_numbers: Sequence[int]) -> list[int]:
    """Remap atomic numbers to ANI2xt's 0-based network indices (H=0..Cl=6)."""
    converted: list[int] = []
    for z in atomic_numbers:
        z_int = int(z)
        idx = ANI2XT_INDEX.get(z_int)
        if idx is None:
            sym = ELEMENT_SYMBOLS.get(z_int, f"Z={z_int}")
            raise ValueError(
                f"Element Z={z_int} ({sym}) is not supported by ANI2xt "
                f"(supported: {format_elements(ANI2XT_INDEX)})."
            )
        converted.append(idx)
    return converted


def _torchani_state_dict_path(filename: str) -> Path:
    env_dir = os.environ.get("TORCHANI_DATA_DIR")
    base = Path(env_dir) if env_dir else Path.home() / ".local" / "share" / "Torchani"
    return base / "StateDicts" / filename


def _cache_status_ani2x(name: str) -> CacheStatus:
    del name
    if not ANI_DEPENDENCY.is_available():
        return CacheStatus(
            cached=False,
            path=None,
            detail="torchani package not installed",
        )
    weights_path = _torchani_state_dict_path(_ANI2X_STATE_DICT_FILE)
    if weights_path.is_file():
        return CacheStatus(
            cached=True,
            path=weights_path,
            detail="cached (torchani)",
        )
    return CacheStatus(
        cached=False,
        path=weights_path,
        detail="not cached (auto-downloads on first use)",
    )


def _cache_status_ani2xt(name: str) -> CacheStatus:
    del name
    if ANI2XT_WEIGHTS_PATH.is_file():
        return CacheStatus(
            cached=True,
            path=ANI2XT_WEIGHTS_PATH,
            detail="bundled weights",
        )
    return CacheStatus(
        cached=False,
        path=ANI2XT_WEIGHTS_PATH,
        detail="bundled weights missing",
    )


def _preflight_ani2x(canonical: str, offline: bool) -> None:
    status = _cache_status_ani2x(canonical)
    if status.cached is True:
        return
    cache_dir = str(status.path.parent) if status.path is not None else None
    if offline:
        raise PotentialLoadError(
            f"Offline mode is active and cached ANI2x weights were not found ({status.detail}).",
            potential_name=canonical,
            cache_dir=cache_dir,
        )
    ANI_DEPENDENCY.require()
    import torchani

    fetch_fn = getattr(torchani.models, "_fetch_state_dict", None)
    try:
        if callable(fetch_fn):
            fetch_fn(_ANI2X_STATE_DICT_FILE, private=False)
        else:
            torchani.models.ANI2x(periodic_table_index=True)
    except Exception as exc:
        raise PotentialLoadError(
            f"Failed to download ANI2x weights into local cache: {type(exc).__name__}: {exc}",
            potential_name=canonical,
            cache_dir=cache_dir,
        ) from exc


def _preflight_ani2xt(canonical: str, offline: bool) -> None:
    del offline
    if not ANI2XT_WEIGHTS_PATH.is_file():
        raise PotentialLoadError(
            f"Bundled ANI2xt weights file not found at {ANI2XT_WEIGHTS_PATH}.",
            potential_name=canonical,
            cache_dir=str(ANI2XT_WEIGHTS_PATH.parent),
        )


def _atomic_mlp(aev_dim: int, widths: tuple[int, int, int]) -> nn.Sequential:
    import torch.nn as nn

    w0, w1, w2 = widths
    return nn.Sequential(
        nn.Linear(aev_dim, w0),
        nn.CELU(0.1),
        nn.Linear(w0, w1),
        nn.CELU(0.1),
        nn.Linear(w1, w2),
        nn.CELU(0.1),
        nn.Linear(w2, 1),
    )


def element_indices(
    species_idx: torch.Tensor,
    num_elements: int = NUM_ELEMENTS,
) -> list[torch.Tensor]:
    """Return per-element flattened atom indices using a single host count readback."""
    import torch

    flat = species_idx.reshape(-1)
    bucket = (flat + 1).clamp(0, num_elements + 1).to(torch.long)
    order = torch.argsort(bucket, stable=True)
    counts = torch.zeros(num_elements + 2, dtype=torch.long, device=flat.device)
    counts.scatter_add_(0, bucket, torch.ones_like(bucket))
    sizes: list[int] = [int(c) for c in counts.tolist()]
    return list(order.split(sizes))[1 : num_elements + 1]


def self_atomic_energies(
    species_idx: torch.Tensor,
    energy_shifts: torch.Tensor,
    num_elements: int = NUM_ELEMENTS,
) -> torch.Tensor:
    """Compute per-molecule self-atomic energy shifts in Hartree (float64)."""
    import torch

    out = torch.zeros(species_idx.shape[0], device=species_idx.device, dtype=torch.float64)
    for elem_idx in range(num_elements):
        counts = (species_idx == elem_idx).sum(dim=1).to(torch.float64)
        out += counts * energy_shifts[elem_idx]
    return out


def _atom_energies(
    networks: nn.ModuleList | Sequence[nn.Module],
    aev_flat: torch.Tensor,
    elem_index: list[torch.Tensor],
    n_rows: int,
) -> torch.Tensor:
    """Evaluate per-element MLPs over flattened AEVs with float64 energy accumulation."""
    import torch

    out = torch.zeros(n_rows, dtype=torch.float64, device=aev_flat.device)
    for elem_idx, network in enumerate(networks):
        idx = elem_index[elem_idx]
        selected = aev_flat.index_select(0, idx)
        out = out.index_copy(0, idx, network(selected).squeeze(-1).to(torch.float64))
    return out


def _pad_index_to_quantum(idx: torch.Tensor, scratch_start: int) -> torch.Tensor:
    """Pad index tensor to a positive multiple of ``_PAD_QUANTUM`` with unique scratch rows."""
    import torch

    n = int(idx.shape[0])
    target = max(1, -(-n // _PAD_QUANTUM)) * _PAD_QUANTUM
    if target == n:
        return idx
    pad = torch.arange(target - n, dtype=idx.dtype, device=idx.device) + scratch_start
    return torch.cat((idx, pad))


def _quantize_index_shapes(
    atom_energies_fn: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """Pad per-element index tensors outside Dynamo to eliminate 0/1-size recompiles."""
    import torch

    def padded(
        networks: nn.ModuleList | Sequence[nn.Module],
        aev_flat: torch.Tensor,
        elem_index: list[torch.Tensor],
        n_rows: int,
    ) -> torch.Tensor:
        scratch_rows = len(elem_index) * _PAD_QUANTUM
        aev_ext = torch.cat((aev_flat, aev_flat.new_zeros((scratch_rows, aev_flat.shape[-1]))))
        torch._dynamo.mark_dynamic(aev_ext, 0)
        padded_index: list[torch.Tensor] = []
        for pos, idx in enumerate(elem_index):
            padded_idx = _pad_index_to_quantum(idx, n_rows + pos * _PAD_QUANTUM)
            torch._dynamo.mark_dynamic(padded_idx, 0)
            padded_index.append(padded_idx)
        out = atom_energies_fn(networks, aev_ext, padded_index, n_rows + scratch_rows)
        return out[:n_rows]

    return padded


_ANI_CLS_LOCK: Final[threading.Lock] = threading.Lock()
_ANI_CLASSES: tuple[type[Any], _ANIPotentialCtor, _ANIPotentialCtor] | None = None


def _build_ani_classes() -> tuple[type[Any], _ANIPotentialCtor, _ANIPotentialCtor]:
    """Lazily construct Torch-dependent ANI runtime classes on first use."""
    global _ANI_CLASSES
    if _ANI_CLASSES is not None:
        return _ANI_CLASSES
    with _ANI_CLS_LOCK:
        if _ANI_CLASSES is not None:
            return _ANI_CLASSES
        import torch
        import torch.nn as nn

        from Auto3D.engines.potentials.protocol import BaseAutogradPotential, compile_callable

        class ANI2xt(nn.Module):
            """ANI-2xt potential with float64 self-atomic energy accumulation."""

            energy_shifts: torch.Tensor

            def __init__(
                self,
                device: torch.device,
                weights_path: Path | str | None = None,
            ) -> None:
                super().__init__()
                ANI_DEPENDENCY.require()
                import torchani

                resolved_weights = (
                    ANI2XT_WEIGHTS_PATH if weights_path is None else Path(weights_path)
                )
                radial = torchani.aev.ANIRadial(eta=16.0, shifts=_SHF_R, cutoff=5.2)
                angular = torchani.aev.ANIAngular(
                    eta=8.0,
                    zeta=32.0,
                    shifts=_SHF_A,
                    sections=_SHF_Z,
                    cutoff=3.5,
                )
                aev_computer = torchani.AEVComputer(radial, angular, NUM_ELEMENTS)
                aev_dim = int(aev_computer.out_dim)

                self.networks = nn.ModuleList([_atomic_mlp(aev_dim, widths) for widths in WIDTHS])
                checkpoint = torch.load(
                    str(resolved_weights), map_location=device, weights_only=True
                )
                self.networks.load_state_dict(checkpoint)
                self.networks = self.networks.to(device)

                self.register_buffer(
                    "energy_shifts",
                    torch.tensor(_ANI2XT_SHIFTS, device=device, dtype=torch.float64),
                )
                self.aev_computer = aev_computer.to(device)
                self._atom_energies_fn: Callable[..., torch.Tensor] = _atom_energies

            def forward(
                self,
                species: torch.Tensor,
                coords: torch.Tensor,
                elem_index: list[torch.Tensor] | None = None,
                self_energies: torch.Tensor | None = None,
            ) -> torch.Tensor:
                aev: torch.Tensor = self.aev_computer(species, coords)
                batch_size, num_atoms = int(species.shape[0]), int(species.shape[1])
                n_rows = batch_size * num_atoms
                if elem_index is None:
                    elem_index = element_indices(species, NUM_ELEMENTS)
                if self_energies is None:
                    self_energies = self_atomic_energies(species, self.energy_shifts, NUM_ELEMENTS)
                atom_e = self._atom_energies_fn(
                    self.networks,
                    aev.reshape(n_rows, int(aev.shape[-1])),
                    elem_index,
                    n_rows,
                )
                atomic_energies = atom_e.reshape(batch_size, num_atoms).sum(dim=1)
                return (atomic_energies + self_energies) * HARTREE_TO_EV

        class ANI2xtPotential(BaseAutogradPotential):
            """ANI-2xt backend with indexed species and selective MLP compilation."""

            def __init__(
                self,
                device: torch.device,
                *,
                compile_model: bool = False,
                weights_path: Path | str | None = None,
            ) -> None:
                self._ani_model = ANI2xt(device, weights_path=weights_path)
                super().__init__(ANI2XT_SPEC, self._ani_model, device, compile_model=compile_model)

            def _compile(self, model: nn.Module) -> nn.Module:
                # Compile only the per-element MLPs; compiling torchani's AEVComputer corrupts energies.
                compiled = compile_callable(self._ani_model._atom_energies_fn)
                self._ani_model._atom_energies_fn = _quantize_index_shapes(compiled)
                return model

            def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]:
                return to_ani2xt_species(atomic_numbers)

            def _energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
                elem_index = element_indices(batch.species, NUM_ELEMENTS)
                self_energies = self_atomic_energies(
                    batch.species,
                    self._ani_model.energy_shifts,
                    NUM_ELEMENTS,
                )
                out: torch.Tensor = self._ani_model(
                    batch.species,
                    batch.coords,
                    elem_index=elem_index,
                    self_energies=self_energies,
                )
                return out

        class ANI2xPotential(BaseAutogradPotential):
            """ANI-2x 8-model ensemble backend from TorchANI with float64 SAE accumulation."""

            def __init__(self, device: torch.device, *, compile_model: bool = False) -> None:
                ANI_DEPENDENCY.require()
                import torchani

                model: nn.Module = torchani.models.ANI2x(periodic_table_index=True).to(device)
                shifter = getattr(model, "energy_shifter", None)
                if isinstance(shifter, nn.Module):
                    shifter.double()
                super().__init__(ANI2X_SPEC, model, device, compile_model=compile_model)

            def _compile(self, model: nn.Module) -> nn.Module:
                logger.warning(
                    "compile_model=True is not supported for ani2x (torch.compile of torchani's AEV "
                    "path produces inaccurate energies); running eager."
                )
                self._compiled = False
                return model

            def _energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
                energies: torch.Tensor = (
                    self._model((batch.species, batch.coords)).energies * HARTREE_TO_EV
                )
                return energies

        ANI2xt.__qualname__ = "ANI2xt"
        ANI2xtPotential.__qualname__ = "ANI2xtPotential"
        ANI2xPotential.__qualname__ = "ANI2xPotential"
        _ANI_CLASSES = (ANI2xt, ANI2xtPotential, ANI2xPotential)
        return _ANI_CLASSES


def _load_ani2x(
    name: str,
    device: torch.device,
    *,
    compile_model: bool = False,
) -> Potential:
    del name
    _, _, ani2x_potential_cls = _build_ani_classes()
    return ani2x_potential_cls(device, compile_model=compile_model)


def _load_ani2xt(
    name: str,
    device: torch.device,
    *,
    compile_model: bool = False,
) -> Potential:
    del name
    _, ani2xt_potential_cls, _ = _build_ani_classes()
    return ani2xt_potential_cls(device, compile_model=compile_model)


def __getattr__(name: str) -> Any:
    if name == "ANI2xt":
        return _build_ani_classes()[0]
    if name == "ANI2xtPotential":
        return _build_ani_classes()[1]
    if name == "ANI2xPotential":
        return _build_ani_classes()[2]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_ANI_CAPS: Final[Capabilities] = Capabilities(
    elements=ANI_ELEMENTS,
    supports_charge=False,
    supports_spin=False,
    reject_open_shell=True,
    supports_fp64=True,
    has_analytic_hessian=False,
    coord_pad=0.0,
    species_pad=-1,
)

ANI2X_SPEC: Final[PotentialSpec] = PotentialSpec(
    name="ani2x",
    loader=_load_ani2x,
    capabilities=_ANI_CAPS,
    display=PotentialDisplay(
        title="ANI-2x",
        description="8-model neural network potential ensemble for neutral organic molecules.",
        networks_per_step="8 (ensemble)",
        accuracy="Excellent for covered neutral closed-shell elements",
        reference="https://github.com/aiqm/torchani",
        notes=(
            "Requires optional dependency: pip install 'Auto3D[ani]'",
            "Covers neutral closed-shell molecules with H, C, N, O, F, S, Cl.",
        ),
    ),
    dependency=ANI_DEPENDENCY,
    preflight=_preflight_ani2x,
    cache_checker=_cache_status_ani2x,
)

ANI2XT_SPEC: Final[PotentialSpec] = PotentialSpec(
    name="ani2xt",
    loader=_load_ani2xt,
    capabilities=_ANI_CAPS,
    display=PotentialDisplay(
        title="ANI-2xt",
        description="Single-model ANI potential retrained for conformer generation.",
        networks_per_step="1",
        accuracy="Fast single model for conformer search",
        reference="https://github.com/aiqm/torchani",
        notes=(
            "Requires optional dependency: pip install 'Auto3D[ani]'",
            "Uses bundled weights (ani2xt_no_repulsion.pt); no standalone repulsion term.",
        ),
    ),
    dependency=ANI_DEPENDENCY,
    preflight=_preflight_ani2xt,
    cache_checker=_cache_status_ani2xt,
)
