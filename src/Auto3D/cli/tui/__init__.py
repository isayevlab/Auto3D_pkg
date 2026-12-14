"""Interactive Textual TUI package for Auto3D 4.0 (lazy exports; optional ``Auto3D[tui]``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from Auto3D.cli.tui.app import Auto3DApp, launch_tui

__all__ = ["Auto3DApp", "launch_tui"]


def __getattr__(name: str) -> Any:
    if name in ("Auto3DApp", "launch_tui"):
        from Auto3D.cli.tui import app as _app

        return getattr(_app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
