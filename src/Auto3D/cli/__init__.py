"""Command-line interface layer (L6) for Auto3D 4.0."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = ["app"]

if TYPE_CHECKING:
    from Auto3D.cli.app import app as app
else:

    def __getattr__(name: str) -> Any:
        if name == "app":
            from Auto3D.cli.app import app as cli_app

            globals()["app"] = cli_app
            return cli_app
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
