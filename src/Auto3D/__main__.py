"""Allow invoking the Auto3D CLI via ``python -m Auto3D``."""

from __future__ import annotations

if __name__ == "__main__":
    from Auto3D.cli.app import app

    app()
