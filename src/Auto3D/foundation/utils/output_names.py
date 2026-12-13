#!/usr/bin/env python
"""The one place that derives a property calculator's default output name.

Owns the ``"<input_stem>_<engine-or-userNNP>_<tag>.sdf"`` convention shared by
``SPE.calc_spe`` (tag ``"E"``), ``ASE.geometry.opt_geometry`` (tag ``"opt"``)
and ``ASE.thermo.calc_thermo`` (tag ``"G"``). :func:`default_output_path` is
the single implementation; the three call sites just name their tag.
"""

from __future__ import annotations

import os

from Auto3D.foundation.constants import MODEL_AIMNET, MODEL_ANI2X, MODEL_ANI2XT

__all__ = ["default_output_path"]

_BUILTIN_MODEL_NAMES = frozenset(
    {
        MODEL_AIMNET.upper(),
        MODEL_ANI2X.upper(),
        MODEL_ANI2XT.upper(),
    }
)


def _is_builtin_model_name(model_name: str) -> bool:
    """Return True for built-in model aliases and ``aimnet2*`` registry names."""
    return model_name.upper() in _BUILTIN_MODEL_NAMES or model_name.lower().startswith("aimnet2")


def default_output_path(
    input_path: str,
    model_name: str,
    tag: str,
    is_custom_path: bool | None = None,
) -> str:
    """Return ``"<input_stem>_<engine-or-userNNP>_<tag>.sdf"`` next to the input.

    Reproduces exactly what ``calc_spe``, ``opt_geometry`` and ``calc_thermo``
    each derived by hand: the input's basename with its extension stripped
    (``os.path.splitext``, not a ``"."`` split, so ``batch.v2.sdf`` keeps
    ``batch.v2`` rather than collapsing to ``batch``), joined back to the
    input's own directory -- never the caller's cwd, so a relative
    ``path/to/mols.sdf`` still writes its default output beside the input.

    Args:
        input_path: Path to the SDF the caller is reading. Only its directory
            and stem are used; the file itself is not touched.
        model_name: The engine name or model path passed to the calculator.
            When ``is_custom_path`` is ``None``, built-in names (``AIMNET``,
            ``ANI2x``, ``ANI2xt``) and ``aimnet2*`` registry names are always
            treated as engine names even if a same-named file or directory
            exists in the working directory; otherwise ``os.path.isfile``
            identifies a custom NNP file on disk and tags the output
            ``userNNP`` rather than embedding a filesystem-specific path.
        tag: The calculator's own suffix: ``"E"`` for ``calc_spe``, ``"opt"``
            for ``opt_geometry``, ``"G"`` for ``calc_thermo``.
        is_custom_path: Optional explicit override indicating whether
            ``model_name`` refers to a custom model path (``True`` ->
            ``userNNP``) or a named engine (``False`` -> ``model_name``).
            When ``None`` (default), inferred without importing ``engines/``.

    Returns:
        The derived output path, as a string.
    """
    directory = os.path.dirname(input_path)
    stem = os.path.splitext(os.path.basename(input_path))[0]
    if is_custom_path is None:
        use_custom = not _is_builtin_model_name(model_name) and os.path.isfile(model_name)
    else:
        use_custom = bool(is_custom_path)
    engine = "userNNP" if use_custom else model_name
    basename = f"{stem}_{engine}_{tag}.sdf"
    return os.path.join(directory, basename)
