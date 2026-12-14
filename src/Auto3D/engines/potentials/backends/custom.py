"""User-supplied custom PyTorch NNP backend (canonical 4.0 ``(coords, species, charges)`` contract)."""

from __future__ import annotations

import functools
import inspect
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable

from Auto3D.engines.potentials.spec import (
    CacheStatus,
    Capabilities,
    PotentialDisplay,
    PotentialSpec,
)
from Auto3D.foundation.exceptions import PotentialLoadError

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

    from Auto3D.engines.potentials.batch import MolecularBatch
    from Auto3D.engines.potentials.protocol import Potential

    class _CustomPotentialCtor(Protocol):
        def __call__(
            self,
            model_path: str | Path,
            device: torch.device,
            *,
            compile_model: bool = False,
        ) -> Potential: ...


EXPECTED_CUSTOM_SIGNATURE: Final[str] = "forward(self, coords, species, charges) -> energies"

_COORDS_NAMES: Final[frozenset[str]] = frozenset(
    {"coords", "coord", "coordinates", "positions", "pos", "xyz"}
)
_SPECIES_NAMES: Final[frozenset[str]] = frozenset(
    {"species", "numbers", "atomic_numbers", "atomicnumbers", "z", "elements"}
)
_CHARGES_NAMES: Final[frozenset[str]] = frozenset({"charges", "charge", "q"})


@runtime_checkable
class CustomModule(Protocol):
    """Contract satisfied by user-supplied PyTorch custom potential modules in Auto3D 4.0.

    Matches :class:`Potential`'s argument order: ``coords`` first, then ``species`` and
    ``charges``, returning molecular energies of shape ``(batch,)`` in eV.
    """

    coord_pad: float
    species_pad: int

    def forward(
        self,
        coords: torch.Tensor,
        species: torch.Tensor,
        charges: torch.Tensor,
    ) -> torch.Tensor: ...


def _classify_param(name: str) -> str | None:
    low = name.lower()
    if low in _COORDS_NAMES:
        return "coords"
    if low in _SPECIES_NAMES:
        return "species"
    if low in _CHARGES_NAMES:
        return "charges"
    return None


def _has_inherited_stub_forward(model: nn.Module) -> bool:
    import torch
    import torch.nn as nn

    if isinstance(model, torch.jit.ScriptModule):
        return False
    try:
        return type(model).forward is nn.Module.forward
    except AttributeError:
        return False


def _validate_custom_module(model: nn.Module, path: Path) -> None:
    missing = [attr for attr in ("coord_pad", "species_pad") if not hasattr(model, attr)]
    if missing:
        raise PotentialLoadError(
            f"Custom model at {path} is missing required attribute(s): {', '.join(missing)}. "
            "Set self.coord_pad and self.species_pad in __init__ (or __constants__ for TorchScript).",
            potential_name=str(path),
        )

    if _has_inherited_stub_forward(model):
        raise PotentialLoadError(
            f"Custom model at {path} defines no forward method of its own. "
            f"Expected {EXPECTED_CUSTOM_SIGNATURE}.",
            potential_name=str(path),
        )

    forward = getattr(model, "forward", None)
    if forward is None:
        raise PotentialLoadError(
            f"Custom model at {path} defines no forward method. "
            f"Expected {EXPECTED_CUSTOM_SIGNATURE}.",
            potential_name=str(path),
        )

    try:
        signature = inspect.signature(forward)
    except (ValueError, TypeError):
        return

    params = list(signature.parameters.values())
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        return

    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required = [p for p in positional if p.default is inspect.Parameter.empty]
    rendered = str(signature.replace(return_annotation=inspect.Signature.empty))
    if len(positional) < 3 or len(required) > 3:
        raise PotentialLoadError(
            f"Custom model at {path} has forward{rendered}, which cannot be called with "
            f"three positional arguments. Expected {EXPECTED_CUSTOM_SIGNATURE}.",
            potential_name=str(path),
        )

    expected_roles = ("coords", "species", "charges")
    classified = [_classify_param(p.name) for p in positional[:3]]
    matched = sum(role is not None for role in classified)
    if matched >= 2 and any(
        role is not None and role != expected
        for role, expected in zip(classified, expected_roles, strict=True)
    ):
        raise PotentialLoadError(
            f"Custom model at {path} has forward{rendered}, but Auto3D 4.0 calls custom "
            f"models as {EXPECTED_CUSTOM_SIGNATURE} (coords first, species second, charges third).",
            potential_name=str(path),
        )


def load_custom_module(path: Path, device: torch.device) -> nn.Module:
    """Load and validate a user-supplied TorchScript archive or eager ``nn.Module``."""
    import torch
    import torch.nn as nn

    model_path = Path(path)
    if model_path.is_dir():
        raise PotentialLoadError(
            f"Custom model path {model_path} is a directory, not a model file.",
            potential_name=str(model_path),
        )
    if not model_path.is_file():
        raise PotentialLoadError(
            f"Custom model file {model_path} does not exist or is not a regular file.",
            potential_name=str(model_path),
        )

    try:
        model: nn.Module = torch.jit.load(str(model_path), map_location=device)
    except (ValueError, OSError) as exc:
        raise PotentialLoadError(
            f"Custom model at {model_path} failed to load as TorchScript: "
            f"{type(exc).__name__}: {exc}",
            potential_name=str(model_path),
        ) from exc
    except RuntimeError:
        warnings.warn(
            f"Loading custom model {str(model_path)!r} via torch.load(..., weights_only=False) "
            "because it is not a TorchScript archive; pickle deserialization can execute "
            "arbitrary code. Only load model files from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        try:
            loaded = torch.load(str(model_path), map_location=device, weights_only=False)
        except Exception as exc:
            raise PotentialLoadError(
                f"Custom model at {model_path} could not be loaded as TorchScript or an "
                f"eager nn.Module: {type(exc).__name__}: {exc}",
                potential_name=str(model_path),
            ) from exc
        if not isinstance(loaded, nn.Module):
            raise PotentialLoadError(
                f"Custom model at {model_path} did not deserialize to an nn.Module "
                f"(got {type(loaded).__name__}).",
                potential_name=str(model_path),
            )
        model = loaded.to(device)

    model.eval()
    _validate_custom_module(model, model_path)
    return model


@functools.lru_cache(maxsize=1)
def _build_custom_potential_cls() -> _CustomPotentialCtor:
    """Lazily construct Torch-dependent :class:`CustomPotential` on first use."""
    import torch

    from Auto3D.engines.potentials.protocol import BaseAutogradPotential

    class CustomPotential(BaseAutogradPotential):
        """Autograd potential wrapper for user-supplied PyTorch models."""

        def __init__(
            self,
            model_path: str | Path,
            device: torch.device,
            *,
            compile_model: bool = False,
        ) -> None:
            self._model_path = Path(model_path)
            model = load_custom_module(self._model_path, device)
            compile_custom = compile_model and not isinstance(model, torch.jit.ScriptModule)
            if compile_model and not compile_custom:
                warnings.warn(
                    "compile_model=True ignored for TorchScript custom model (already compiled); "
                    "save an eager nn.Module via torch.save to use torch.compile.",
                    UserWarning,
                    stacklevel=2,
                )
            custom_mod = cast(CustomModule, model)
            spec = make_custom_spec(
                str(self._model_path),
                coord_pad=float(custom_mod.coord_pad),
                species_pad=int(custom_mod.species_pad),
            )
            super().__init__(spec, model, device, compile_model=compile_custom)

        def _energy_graph(self, batch: MolecularBatch) -> torch.Tensor:
            energies: torch.Tensor = self._model(
                batch.coords,
                batch.species,
                batch.charges.to(batch.coords.dtype),
            )
            if tuple(energies.shape) != (batch.batch_size,):
                raise PotentialLoadError(
                    f"Custom model at {self._model_path} must return energies of shape "
                    f"({batch.batch_size},); got {tuple(energies.shape)}.",
                    potential_name=str(self._model_path),
                )
            return energies

    CustomPotential.__qualname__ = "CustomPotential"
    return CustomPotential


def _cache_status_custom(path: str) -> CacheStatus:
    model_path = Path(path)
    if model_path.is_file():
        return CacheStatus(cached=True, path=model_path, detail="local model file")
    return CacheStatus(cached=False, path=model_path, detail="local model file missing")


def _load_custom(
    name: str,
    device: torch.device,
    *,
    compile_model: bool = False,
) -> Potential:
    custom_cls = _build_custom_potential_cls()
    return custom_cls(name, device, compile_model=compile_model)


def __getattr__(name: str) -> Any:
    if name == "CustomPotential":
        return _build_custom_potential_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def make_custom_spec(
    path: str,
    *,
    coord_pad: float = 0.0,
    species_pad: int = -1,
) -> PotentialSpec:
    """Construct a :class:`PotentialSpec` describing a user-supplied custom model file."""
    return PotentialSpec(
        name=path,
        loader=_load_custom,
        capabilities=Capabilities(
            elements=None,
            supports_charge=True,
            supports_spin=False,
            reject_open_shell=False,
            supports_fp64=True,
            has_analytic_hessian=False,
            coord_pad=coord_pad,
            species_pad=species_pad,
        ),
        display=PotentialDisplay(
            title=Path(path).name or path,
            description="User-supplied custom PyTorch neural network potential.",
            networks_per_step="custom",
        ),
        cache_checker=_cache_status_custom,
    )
