"""Domain exception hierarchy for Auto3D."""

from __future__ import annotations

from pathlib import Path


class Auto3DError(Exception):
    """Base exception for all Auto3D domain errors."""


class ConfigurationError(Auto3DError):
    """Invalid configuration values, schema violations, or incompatible options."""


class InputValidationError(Auto3DError):
    """Invalid input molecules, duplicate/blank identifiers, or unsafe output paths."""


class OutputExistsError(InputValidationError):
    """Output path already exists and overwrite is disabled."""

    def __init__(self, path: str | Path, message: str | None = None) -> None:
        self.path: Path = Path(path)
        msg = message or f"{self.path} already exists and will not be overwritten."
        super().__init__(msg)

    def __reduce__(self) -> tuple[type[OutputExistsError], tuple[Path, str]]:
        return (type(self), (self.path, str(self)))


class FileFormatError(Auto3DError):
    """Unsupported or unrecognized input/output file format."""


class DependencyError(Auto3DError):
    """Required or optional third-party package is not available."""

    def __init__(
        self,
        message: str,
        package: str = "unknown",
        install_hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.package: str = package
        self.install_hint: str | None = install_hint

    def __reduce__(self) -> tuple[type[DependencyError], tuple[str, str, str | None]]:
        return (type(self), (str(self), self.package, self.install_hint))


class GPUError(Auto3DError):
    """GPU unavailability, invalid device index, or CUDA memory error."""

    def __init__(self, message: str, reason: str | None = None) -> None:
        super().__init__(message)
        self.reason: str | None = reason

    def __reduce__(self) -> tuple[type[GPUError], tuple[str, str | None]]:
        return (type(self), (str(self), self.reason))


class PotentialError(Auto3DError):
    """Base exception for neural-network potential execution errors."""


class PotentialLoadError(PotentialError):
    """Potential weights failed to download, resolve, verify, or load."""

    def __init__(
        self,
        message: str,
        potential_name: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        super().__init__(message)
        self.potential_name: str | None = potential_name
        self.cache_dir: str | None = cache_dir

    def __reduce__(self) -> tuple[type[PotentialLoadError], tuple[str, str | None, str | None]]:
        return (type(self), (str(self), self.potential_name, self.cache_dir))


class NumericalError(PotentialError):
    """Non-finite (NaN/Inf) energy, force, or Hessian detected during evaluation."""


class OptimizationError(Auto3DError):
    """Geometry optimization produced no converged structures."""
