"""Built-in potential backend registration."""

from __future__ import annotations

from Auto3D.engines.potentials.spec import PotentialRegistrar


def register_builtins(registry: PotentialRegistrar) -> None:
    """Register built-in AIMNet2 family and ANI2x/ANI2xt backends."""
    from Auto3D.engines.potentials.backends.aimnet2 import AIMNet2Family
    from Auto3D.engines.potentials.backends.ani import ANI2X_SPEC, ANI2XT_SPEC

    registry.register_family(AIMNet2Family())
    registry.register(ANI2X_SPEC)
    registry.register(ANI2XT_SPEC)
