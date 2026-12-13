"""Shared loader for user-provided custom NNP model files.

A single definition of the "TorchScript archive OR eager nn.Module" load
contract, used by every entry point that accepts a custom model path
(model_factory/CustomModelAdapter, input validation, and the thermo Hessian
path) so the accepted formats and error behavior stay identical everywhere.
"""

from __future__ import annotations

import os
import warnings

import torch

from Auto3D.engines.models.contract import validate_custom_nnp
from Auto3D.foundation.exceptions import ModelLoadError


def load_custom_nnp(
    model_path: str,
    device: torch.device,
    *,
    double: bool = False,
) -> torch.nn.Module:
    """Load a custom NNP from a file as a TorchScript archive or eager nn.Module.

    Tries ``torch.jit.load`` first (legacy TorchScript archives); falls back to
    ``torch.load`` for eager ``nn.Module`` checkpoints saved with
    ``torch.save`` -- modern AIMNet2-based models are no longer
    ``torch.jit.script``-able. Always returns an ``nn.Module`` on ``device``;
    any failure (corrupt file, or a payload that is not an ``nn.Module`` such as
    a bare ``state_dict``) is raised as :class:`~Auto3D.foundation.exceptions.ModelLoadError`.

    ``weights_only=False`` is required to deserialize a whole ``nn.Module`` and
    executes code from the file; these are trusted, user-supplied local paths
    the caller explicitly selected as the optimizing engine.

    Whatever the format, the loaded module is checked against the custom-NNP
    contract (:func:`Auto3D.engines.models.contract.validate_custom_nnp`) before it is
    returned, so a model with the wrong ``forward`` argument order or missing
    ``coord_pad``/``species_pad`` is refused here with a message naming the
    expected signature -- rather than producing a nonsense energy and failing
    deep inside ``torch.autograd.grad`` many steps later. The signature check
    cannot see the return VALUE, so it cannot catch a model that returns the
    wrong SHAPE (a bare scalar, say, rather than one energy per molecule) --
    that is caught at the model's first real forward instead (see
    :meth:`Auto3D.engines.models.adapter.custom.CustomModelAdapter._energy_graph`),
    not here. A synthetic forward at load time, on a
    degenerate two-atom probe geometry, would not be safe here: a real custom NNP's own calculator
    can build persistent per-instance state (neighbor lists, D3/Coulomb
    buffers) sized off whatever it is first called with, so that probe would leave
    such a calculator mis-sized for every real molecule that followed --
    trading one silent-corruption bug for another. Executing the user's model
    at all has side effects this loader cannot bound, so it does not.

    Args:
        model_path: Path to the model file.
        device: Target device for the loaded model.
        double: If True, cast the returned module to float64 before it is
            returned.

    Returns:
        The loaded model as an ``nn.Module`` on ``device``.

    Raises:
        ModelLoadError: If the file cannot be loaded as either supported form,
            or if the loaded module violates the custom-NNP contract.
    """
    if os.path.isdir(model_path):
        raise ModelLoadError(f"Custom NNP path {model_path!r} is a directory, not a model file.")
    try:
        model: torch.nn.Module = torch.jit.load(model_path, map_location=device)
    except (ValueError, OSError) as e:
        if not os.path.isfile(model_path):
            raise ModelLoadError(
                f"Custom NNP at {model_path!r} does not exist or is not a regular file."
            ) from e
        raise ModelLoadError(
            f"Custom NNP at {model_path} could not be loaded as a TorchScript archive: "
            f"{type(e).__name__}: {e}"
        ) from e
    except RuntimeError:
        if not os.path.isfile(model_path):
            raise ModelLoadError(
                f"Custom NNP at {model_path!r} does not exist or is not a regular file."
            ) from None
        # Not a TorchScript archive -> try an eager nn.Module checkpoint.
        warnings.warn(
            f"Loading custom NNP {model_path!r} via torch.load(..., weights_only=False) "
            "because it is not a TorchScript archive; pickle deserialization can execute "
            "arbitrary code. Only load model files from trusted sources.",
            UserWarning,
            stacklevel=2,
        )
        try:
            model = torch.load(model_path, map_location=device, weights_only=False)
        except Exception as e:  # corrupt / unpicklable file
            raise ModelLoadError(
                f"Custom NNP at {model_path} could not be loaded as a TorchScript "
                f"archive or an eager nn.Module: {type(e).__name__}: {e}"
            ) from e
        if not isinstance(model, torch.nn.Module):
            raise ModelLoadError(
                f"Custom NNP at {model_path} did not deserialize to an nn.Module "
                f"(got {type(model).__name__})."
            )
        model = model.to(device)
    # Both branches, not just the eager one: `torch.jit.save` records the
    # module's `training` flag, so a *scripted* archive saved before its author
    # called .eval() keeps dropout and batchnorm live at inference. That makes
    # the energy differ between identical calls, which FIRE cannot converge
    # against -- the run spends its whole step budget and reports
    # Converged=False, indistinguishable from a genuinely floppy molecule.
    #
    # This does not rescue a *traced* archive. `torch.jit.trace` bakes the
    # training-time branch into the graph as a constant, so `.eval()` clears
    # the flag while the recorded dropout keeps firing -- `model.training` is
    # then False and the energy is still stochastic. Nothing here can detect
    # that; a model author must call `.eval()` before tracing.
    model = model.eval()
    validate_custom_nnp(model, model_path)
    if double:
        model = model.double()
    return model
