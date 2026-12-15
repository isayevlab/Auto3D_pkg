"""Interactive Textual TUI package for Auto3D 4.0 (lazy exports; optional ``Auto3D[tui]``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Auto3D.cli.tui.app import Auto3DApp, launch_tui

__all__ = ["Auto3DApp", "launch_tui"]


def __getattr__(name: str) -> Any:
    if name in ("Auto3DApp", "launch_tui"):
        try:
            from Auto3D.cli.tui import app as _app
        except ModuleNotFoundError as exc:
            if exc.name == "textual" or (exc.name is not None and exc.name.startswith("textual.")):
                from Auto3D.foundation.exceptions import DependencyError

                raise DependencyError(
                    "The interactive TUI requires 'textual', which is not installed.",
                    package="textual",
                    install_hint="Install: pip install 'Auto3D[tui]'",
                ) from exc
            raise

        return getattr(_app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
