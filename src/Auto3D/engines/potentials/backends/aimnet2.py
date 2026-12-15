"""AIMNet2 potential family, zero-torch/zero-requests warm-cache preflight, and backend."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from Auto3D.engines.potentials.spec import (
    CacheStatus,
    Capabilities,
    DependencySpec,
    PotentialDisplay,
    PotentialSpec,
)
from Auto3D.foundation.exceptions import ConfigurationError, NumericalError, PotentialLoadError
from Auto3D.foundation.logging import get_logger

if TYPE_CHECKING:
    import torch

    from Auto3D.engines.potentials.batch import MolecularBatch, RaggedBatch

logger = get_logger(__name__)

AIMNET2_ELEMENTS: Final[frozenset[int]] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 53}
)
AIMNET2_PD_ELEMENTS: Final[frozenset[int]] = frozenset(
    {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 46, 53}
)
AIMNET2_RXN_ELEMENTS: Final[frozenset[int]] = frozenset({1, 6, 7, 8})

AIMNET_DEPENDENCY: Final[DependencySpec] = DependencySpec(
    package="aimnet",
    install_hint="pip install aimnet",
    python_ceiling=(3, 15),
)

_CALCULATOR_REJECTIONS: Final[tuple[str, ...]] = (
    "are not in this model's implemented_species",
    "does not support net-charged systems",
)

_STANDARD_CAPS: Final[Capabilities] = Capabilities(
    elements=AIMNET2_ELEMENTS,
    supports_charge=True,
    supports_spin=False,
    reject_open_shell=False,
    supports_fp64=False,
    has_analytic_hessian=True,
    coord_pad=0.0,
    species_pad=0,
)
_NSE_CAPS: Final[Capabilities] = Capabilities(
    elements=AIMNET2_ELEMENTS,
    supports_charge=True,
    supports_spin=True,
    reject_open_shell=False,
    supports_fp64=False,
    has_analytic_hessian=True,
    coord_pad=0.0,
    species_pad=0,
)
_PD_CAPS: Final[Capabilities] = Capabilities(
    elements=AIMNET2_PD_ELEMENTS,
    supports_charge=True,
    supports_spin=False,
    reject_open_shell=False,
    supports_fp64=False,
    has_analytic_hessian=True,
    coord_pad=0.0,
    species_pad=0,
)
_RXN_CAPS: Final[Capabilities] = Capabilities(
    elements=AIMNET2_RXN_ELEMENTS,
    supports_charge=False,
    supports_spin=False,
    reject_open_shell=False,
    supports_fp64=False,
    has_analytic_hessian=True,
    coord_pad=0.0,
    species_pad=0,
)
_FALLBACK_CAPS: Final[Capabilities] = Capabilities(
    elements=None,
    supports_charge=True,
    supports_spin=False,
    reject_open_shell=False,
    supports_fp64=False,
    has_analytic_hessian=True,
    coord_pad=0.0,
    species_pad=0,
)

_DISPLAY_DEFAULT: Final[PotentialDisplay] = PotentialDisplay(
    title="AIMNet2",
    description="Neural network potential for organic and main-group chemistry (wB97M-D3).",
    networks_per_step="1",
    accuracy="Best for organic molecules",
    reference="https://github.com/isayevlab/AIMNet2",
    notes=(
        "Default potential (recommended); supports charged and neutral species.",
        "Weights auto-download into ~/.cache/aimnet on first use.",
    ),
)
_DISPLAY_2025: Final[PotentialDisplay] = PotentialDisplay(
    title="aimnet2-2025",
    description="AIMNet2 model trained on B97-3c with improved non-covalent interactions.",
    networks_per_step="1",
    accuracy="Improved non-covalent interactions over default aimnet2",
    reference="https://github.com/isayevlab/aimnetcentral",
    notes=("B97-3c level of theory; auto-downloaded into ~/.cache/aimnet.",),
)
_DISPLAY_NSE: Final[PotentialDisplay] = PotentialDisplay(
    title="aimnet2-nse",
    description="Spin-aware open-shell AIMNet2 neural network potential (NSE).",
    networks_per_step="1",
    accuracy="Best for radicals, triplets, and open-shell organic chemistry",
    reference="https://github.com/isayevlab/aimnetcentral",
    notes=(
        "Consumes per-molecule spin multiplicity across optimization, SPE, and thermo.",
        "Set explicit SDF 'multiplicity' for diradicals or closed-shell-drawn triplets.",
    ),
)
_DISPLAY_PD: Final[PotentialDisplay] = PotentialDisplay(
    title="aimnet2-pd",
    description="AIMNet2 model with palladium support for organometallic catalysis.",
    networks_per_step="1",
    accuracy="Best for Pd organometallic and catalytic systems",
    reference="https://github.com/isayevlab/aimnetcentral",
    notes=("Replaces As with Pd relative to the standard AIMNet2 element set.",),
)

_FAMILY_CAPABILITIES: Final[dict[str, Capabilities]] = {
    "wb97m-d3": _STANDARD_CAPS,
    "b973c-d3": _STANDARD_CAPS,
    "b973c-2025-d3": _STANDARD_CAPS,
    "nse": _NSE_CAPS,
    "pd": _PD_CAPS,
    "rxn": _RXN_CAPS,
}
_FAMILY_DISPLAY: Final[dict[str, PotentialDisplay]] = {
    "wb97m-d3": _DISPLAY_DEFAULT,
    "b973c-d3": _DISPLAY_DEFAULT,
    "b973c-2025-d3": _DISPLAY_2025,
    "nse": _DISPLAY_NSE,
    "pd": _DISPLAY_PD,
}


def _model_cache_dir() -> str:
    """Resolve AIMNet2 cache directory without creating it."""
    env_dir = os.environ.get("AIMNET_CACHE_DIR")
    if env_dir and env_dir.strip():
        return env_dir.strip()
    return str(Path.home() / ".cache" / "aimnet")


def _aimnet_registry_path() -> Path | None:
    """Locate ``aimnet``'s ``model_registry.yaml`` without executing ``aimnet`` imports."""
    if "aimnet" in sys.modules:
        mod = sys.modules["aimnet"]
        pkg_file = getattr(mod, "__file__", None) if mod is not None else None
        if not pkg_file:
            return None
        return Path(pkg_file).resolve().parent / "calculators" / "model_registry.yaml"

    try:
        spec = importlib.util.find_spec("aimnet")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    if spec.origin:
        return Path(spec.origin).resolve().parent / "calculators" / "model_registry.yaml"
    if spec.submodule_search_locations:
        first = next(iter(spec.submodule_search_locations), None)
        if first:
            return Path(first).resolve() / "calculators" / "model_registry.yaml"
    return None


def _load_aimnet_registry(path: Path | None = None) -> dict[str, Any] | None:
    """Read aimnet's model_registry.yaml directly without importing ``aimnet.calculators``."""
    import yaml

    try:
        reg_path = path if path is not None else _aimnet_registry_path()
        if reg_path is None:
            return None
        with reg_path.open(encoding="utf-8") as handle:
            registry = yaml.safe_load(handle)
    except (ImportError, OSError, yaml.YAMLError):
        return None
    if not isinstance(registry, dict):
        return None
    if not isinstance(registry.get("models"), dict) or not isinstance(
        registry.get("aliases"), dict
    ):
        return None
    return registry


def _resolve_in_registry(candidate: str, registry: dict[str, Any]) -> str | None:
    resolved = registry["aliases"].get(candidate, candidate)
    if isinstance(resolved, str) and resolved in registry["models"]:
        return resolved
    return None


def _cached_model_is_valid(cfg: dict[str, Any], cache_dir: str) -> bool:
    """Verify ``<cache_dir>/<cfg['file']>`` exists and matches ``cfg['sha256']``."""
    file_name = cfg.get("file")
    expected = cfg.get("sha256")
    if not cache_dir or not isinstance(file_name, str) or not isinstance(expected, str):
        return False
    path = Path(cache_dir) / file_name
    try:
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return False
    return digest.hexdigest() == expected


def _cache_status_aimnet2(name: str) -> CacheStatus:
    """Inspect local AIMNet2 weight cache readiness without importing torch or network code."""
    cache_dir = _model_cache_dir()
    cache_root = Path(cache_dir)
    if not AIMNET_DEPENDENCY.is_available():
        return CacheStatus(
            cached=False,
            path=cache_root,
            detail="aimnet package not installed",
        )
    registry = _load_aimnet_registry()
    if registry is None:
        return CacheStatus(
            cached=None,
            path=cache_root,
            detail="AIMNet2 model registry unavailable",
        )
    resolved_key = _resolve_in_registry(name, registry)
    if resolved_key is None:
        return CacheStatus(
            cached=None,
            path=cache_root,
            detail=f"model {name!r} not found in AIMNet2 registry",
        )
    cfg = registry["models"].get(resolved_key)
    file_name = cfg.get("file") if isinstance(cfg, dict) else None
    if not isinstance(file_name, str):
        return CacheStatus(
            cached=None,
            path=cache_root,
            detail="artifact filename missing from AIMNet2 registry",
        )
    artifact_path = cache_root / file_name
    if not artifact_path.is_file():
        return CacheStatus(
            cached=False,
            path=artifact_path,
            detail="not cached (auto-downloads on first use)",
        )
    if isinstance(cfg, dict) and _cached_model_is_valid(cfg, cache_dir):
        return CacheStatus(
            cached=True,
            path=artifact_path,
            detail="cached (SHA-256 verified)",
        )
    return CacheStatus(
        cached=False,
        path=artifact_path,
        detail="cached artifact failed SHA-256 verification",
    )


def _is_requests_exception(exc: BaseException) -> bool:
    """Detect ``requests`` exceptions without importing ``requests``."""
    return any(cls.__module__.startswith("requests") for cls in type(exc).__mro__)


def preflight_aimnet2(canonical: str, offline: bool = False) -> None:
    """Verify an AIMNet2 model artifact is cached (warm SHA-256) or downloadable.

    Warm caches are verified via YAML + SHA-256 without importing ``aimnet.calculators``
    or ``requests``.
    """
    cache_dir = _model_cache_dir()
    registry = _load_aimnet_registry()
    resolved_key = _resolve_in_registry(canonical, registry) if registry is not None else None
    cfg = (
        registry["models"].get(resolved_key)
        if registry is not None and resolved_key is not None
        else None
    )
    if isinstance(cfg, dict) and _cached_model_is_valid(cfg, cache_dir):
        return

    if offline:
        expected_file = cfg.get("file") if isinstance(cfg, dict) else None
        file_hint = f" (expected {expected_file!r})" if isinstance(expected_file, str) else ""
        raise PotentialLoadError(
            f"Offline mode is active and no verified cached artifact exists for {canonical!r}"
            f"{file_hint} in {cache_dir!r} (override with AIMNET_CACHE_DIR).",
            potential_name=canonical,
            cache_dir=cache_dir,
        )

    AIMNET_DEPENDENCY.require()
    from aimnet.calculators.model_registry import get_registry_model_path

    try:
        get_registry_model_path(canonical)
    except ValueError as exc:
        msg = str(exc)
        low = msg.lower()
        if "checksum" not in low:
            raise
        if "http://" in low or "https://" in low:
            raise PotentialLoadError(
                f"Downloaded artifact for {canonical!r} failed SHA-256 verification: {msg}. "
                f"Retry or pre-populate {cache_dir!r} (override with AIMNET_CACHE_DIR).",
                potential_name=canonical,
                cache_dir=cache_dir,
            ) from exc
        raise PotentialLoadError(
            f"Cached artifact for {canonical!r} failed SHA-256 verification: {msg}. "
            f"Remove the corrupted file from {cache_dir!r} (override with AIMNET_CACHE_DIR) "
            "and rerun to re-download it.",
            potential_name=canonical,
            cache_dir=cache_dir,
        ) from exc
    except (ConnectionError, TimeoutError) as exc:
        raise PotentialLoadError(
            f"Network error downloading {canonical!r}: {exc}. Check connectivity or "
            f"pre-populate {cache_dir!r} (override with AIMNET_CACHE_DIR).",
            potential_name=canonical,
            cache_dir=cache_dir,
        ) from exc
    except OSError as exc:
        if _is_requests_exception(exc):
            raise PotentialLoadError(
                f"Network error downloading {canonical!r}: {exc}. Check connectivity or "
                f"pre-populate {cache_dir!r} (override with AIMNET_CACHE_DIR).",
                potential_name=canonical,
                cache_dir=cache_dir,
            ) from exc
        raise PotentialLoadError(
            f"Cannot read or write AIMNet2 cache directory {cache_dir!r} for {canonical!r} "
            f"(override with AIMNET_CACHE_DIR): {exc}",
            potential_name=canonical,
            cache_dir=cache_dir,
        ) from exc
    except Exception as exc:
        if _is_requests_exception(exc):
            raise PotentialLoadError(
                f"Network error downloading {canonical!r}: {exc}. Check connectivity or "
                f"pre-populate {cache_dir!r} (override with AIMNET_CACHE_DIR).",
                potential_name=canonical,
                cache_dir=cache_dir,
            ) from exc
        raise


def _infer_family_tag(canonical: str) -> str | None:
    low = canonical.casefold()
    if low == "aimnet2":
        return "wb97m-d3"
    if "rxn" in low:
        return "rxn"
    if "pd" in low:
        return "pd"
    if "nse" in low:
        return "nse"
    if "2025" in low:
        return "b973c-2025-d3"
    if "wb97m" in low or "b973c" in low:
        return "wb97m-d3"
    return None


def _make_aimnet_spec(
    name: str,
    family_tag: str | None,
    *,
    aliases: tuple[str, ...] = (),
) -> PotentialSpec:
    caps = _FAMILY_CAPABILITIES.get(family_tag or "", _FALLBACK_CAPS)
    display = _FAMILY_DISPLAY.get(family_tag or "", _DISPLAY_DEFAULT)
    return PotentialSpec(
        name=name,
        loader=_load_aimnet2,
        capabilities=caps,
        display=display,
        aliases=aliases,
        dependency=AIMNET_DEPENDENCY,
        preflight=preflight_aimnet2,
        cache_checker=_cache_status_aimnet2,
    )


class AIMNet2Family:
    """Dynamic potential family backed by ``aimnet``'s model registry."""

    prefix: str = "aimnet2"

    def featured_specs(self) -> tuple[PotentialSpec, ...]:
        return tuple(_FEATURED_SPECS.values())

    def resolve(self, name: str) -> PotentialSpec | None:
        lowered = name.strip().casefold()
        featured = _FEATURED_SPECS.get(lowered)
        if featured is not None:
            return featured

        is_prefixed = lowered.startswith("aimnet2")
        if not AIMNET_DEPENDENCY.is_available():
            if is_prefixed:
                AIMNET_DEPENDENCY.require()
            return None

        registry = _load_aimnet_registry()
        if registry is not None:
            canonical = _resolve_in_registry(lowered, registry)
            if canonical is None:
                return None
            cfg = registry["models"].get(canonical)
            family_tag = cfg.get("family") if isinstance(cfg, dict) else None
            return _make_aimnet_spec(canonical, family_tag if isinstance(family_tag, str) else None)

        if not is_prefixed:
            return None
        from aimnet.calculators.model_registry import resolve_registry_model_name

        try:
            canonical = str(resolve_registry_model_name(lowered))
        except ValueError:
            return None
        return _make_aimnet_spec(canonical, _infer_family_tag(canonical))


class AIMNet2Potential:
    """AIMNet2 backend wrapping ``aimnet.calculators.AIMNet2Calculator`` via composition."""

    def __init__(
        self,
        model_name: str = "aimnet2",
        device: torch.device | None = None,
        *,
        compile_model: bool = False,
        spec: PotentialSpec | None = None,
    ) -> None:
        import torch

        AIMNET_DEPENDENCY.require()
        from aimnet.calculators import AIMNet2Calculator

        target = torch.device("cpu") if device is None else device
        calc_kwargs: dict[str, Any] = {
            "device": target,
            "compile_model": compile_model,
        }
        try:
            init_sig = inspect.signature(AIMNet2Calculator.__init__)
        except (TypeError, ValueError):
            init_sig = None
        if init_sig is not None and (
            "deterministic" in init_sig.parameters
            or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in init_sig.parameters.values())
        ):
            calc_kwargs["deterministic"] = bool(torch.are_deterministic_algorithms_enabled())
        calc: Any = AIMNet2Calculator(model_name, **calc_kwargs)
        for param in calc.model.parameters():
            param.requires_grad_(False)
        calc.model.eval()

        self._calc: Any = calc
        self._model_name = model_name
        self._device = target
        self._dtype = torch.float32
        self._spec = (
            spec
            if spec is not None
            else (
                AIMNet2Family().resolve(model_name)
                or _make_aimnet_spec(model_name, _infer_family_tag(model_name))
            )
        )
        self._warned_open_shell = False

    @property
    def spec(self) -> PotentialSpec:
        return self._spec

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode_species(self, atomic_numbers: Sequence[int]) -> list[int]:
        return [int(z) for z in atomic_numbers]

    def _with_spin(
        self,
        data: dict[str, torch.Tensor],
        mults: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        import torch

        charge = data["charge"]
        if mults is not None and mults.shape != charge.shape:
            raise ValueError(
                f"mults has shape {tuple(mults.shape)}, expected {tuple(charge.shape)}."
            )
        if bool(self._calc.is_nse):
            data["mult"] = (
                torch.ones_like(charge)
                if mults is None
                else mults.to(device=charge.device, dtype=charge.dtype)
            )
        elif mults is not None and not self._warned_open_shell and bool((mults > 1.0).any()):
            self._warned_open_shell = True
            logger.warning(
                "%s has one charge channel and evaluates open-shell molecules as closed-shell; "
                "select 'aimnet2-nse' to use spin multiplicity.",
                self._model_name,
            )
        return data

    def _run_calculator(
        self,
        data: dict[str, torch.Tensor],
        **kwargs: bool,
    ) -> dict[str, torch.Tensor]:
        try:
            result: dict[str, torch.Tensor] = self._calc(data, **kwargs)
        except ValueError as exc:
            if not any(phrase in str(exc) for phrase in _CALCULATOR_REJECTIONS):
                raise
            raise ConfigurationError(
                f"{self._model_name} cannot evaluate this input. {exc}"
            ) from exc
        return result

    @staticmethod
    def _require_nonempty_molecules(batch: MolecularBatch) -> None:
        if batch.batch_size > 0 and (
            batch.max_atoms == 0 or not bool(batch.atom_mask.any(dim=1).all())
        ):
            raise ValueError(
                "AIMNet2 requires every molecule in a batch to have at least one atom."
            )

    def _prepare_ragged(self, batch: MolecularBatch) -> tuple[dict[str, torch.Tensor], RaggedBatch]:
        self._require_nonempty_molecules(batch)
        ragged = batch.to_ragged()
        data = self._with_spin(
            {
                "coord": ragged.coords,
                "numbers": ragged.species,
                "charge": ragged.charges.to(ragged.coords.dtype),
                "mol_idx": ragged.mol_idx,
            },
            ragged.mults,
        )
        return data, ragged

    def energy_and_forces(self, batch: MolecularBatch) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        from Auto3D.engines.potentials.protocol import validate_outputs

        with torch.enable_grad():
            data, ragged = self._prepare_ragged(batch)
            result = self._run_calculator(data, forces=True)
        energies = result["energy"].reshape(-1).to(torch.float64)
        forces_flat = result["forces"].reshape(-1, 3)
        forces = batch.scatter_forces(forces_flat, flat_indices=ragged.flat_indices)
        validate_outputs(energies, forces, coords=ragged.coords)
        return energies.detach(), forces.detach()

    def energy(self, batch: MolecularBatch) -> torch.Tensor:
        """Compute energies (eV, float64) via ``forces=False`` preserving autograd connectivity."""
        import torch

        from Auto3D.engines.potentials.protocol import validate_energies

        data, ragged = self._prepare_ragged(batch)
        result = self._run_calculator(data, forces=False)
        energies = result["energy"].reshape(-1).to(torch.float64)
        validate_energies(energies, coords=ragged.coords)
        return energies

    def analytic_hessian(self, batch: MolecularBatch) -> torch.Tensor:
        """Compute AIMNet2's native analytic Hessian (eV/A^2) including external D3 and Coulomb."""
        import torch

        if batch.batch_size != 1:
            raise ValueError(
                f"analytic_hessian requires batch_size=1, got batch_size={batch.batch_size}."
            )
        self._require_nonempty_molecules(batch)
        with torch.enable_grad():
            coords = batch.coords
            species = batch.species
            if not bool(batch.atom_mask.all()):
                mask = batch.atom_mask[0].to(device=coords.device, dtype=torch.bool)
                coords = coords[:, mask, :]
                species = species[:, mask]
            data = self._with_spin(
                {"coord": coords, "numbers": species, "charge": batch.charges},
                batch.mults,
            )
            result = self._run_calculator(data, hessian=True)
        hessian = result["hessian"]
        if not bool(torch.isfinite(hessian).all()):
            raise NumericalError(f"{self._model_name} produced a non-finite analytic Hessian.")
        return hessian

    def to_double(self) -> None:
        raise ConfigurationError(
            "AIMNet2 has no float64 form: it runs in float32 and provides analytic_hessian()."
        )


def _load_aimnet2(
    name: str,
    device: torch.device,
    *,
    compile_model: bool = False,
) -> AIMNet2Potential:
    family = AIMNet2Family()
    spec = family.resolve(name)
    return AIMNet2Potential(name, device, compile_model=compile_model, spec=spec)


_FEATURED_SPECS: Final[dict[str, PotentialSpec]] = {
    "aimnet2": _make_aimnet_spec("aimnet2", "wb97m-d3"),
    "aimnet2-2025": _make_aimnet_spec("aimnet2-2025", "b973c-2025-d3"),
    "aimnet2-nse": _make_aimnet_spec("aimnet2-nse", "nse"),
    "aimnet2-pd": _make_aimnet_spec("aimnet2-pd", "pd"),
}
