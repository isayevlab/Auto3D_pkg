"""Public input validation API with optional potential-capability checking."""

from __future__ import annotations

from Auto3D.api._io import ConformerInput
from Auto3D.domain.validation import validate_input as _domain_validate_input
from Auto3D.engines.potentials.registry import get_potential_info
from Auto3D.engines.potentials.spec import PotentialSpec
from Auto3D.foundation.exceptions import ConfigurationError
from Auto3D.io.results import ValidationResult

__all__ = ["validate_input"]


def validate_input(
    inputs: ConformerInput,
    *,
    potential: str | PotentialSpec | None = None,
    require_3d: bool = False,
    allow_duplicate_names: bool = False,
) -> ValidationResult:
    """Validate a file :class:`pathlib.Path` (``.smi``/``.sdf``) or in-memory molecular input.

    When ``potential`` is supplied (as a potential name/path string or
    :class:`~Auto3D.plugins.PotentialSpec`), also verifies element coverage, formal
    charge support, and open-shell compatibility against the potential's capabilities
    without loading weights or importing PyTorch.
    """
    supported_elements: frozenset[int] | None = None
    supports_charge = True
    supports_open_shell = True

    if potential is not None:
        if isinstance(potential, PotentialSpec):
            spec = potential
        elif isinstance(potential, str):
            spec = get_potential_info(potential)
        else:
            raise ConfigurationError(
                f"potential must be a potential name string, PotentialSpec, or None, "
                f"got {type(potential).__name__}."
            )
        supported_elements = spec.capabilities.elements
        supports_charge = spec.capabilities.supports_charge
        supports_open_shell = not spec.capabilities.reject_open_shell

    return _domain_validate_input(
        inputs,
        require_3d=require_3d,
        supported_elements=supported_elements,
        supports_charge=supports_charge,
        supports_open_shell=supports_open_shell,
        allow_duplicate_names=allow_duplicate_names,
    )
