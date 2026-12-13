"""Pydantic configuration schema for Auto3D CLI.

This module provides validated configuration using Pydantic, supporting
YAML file loading, CLI overrides, and conversion to Auto3DOptions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from Auto3D.engines.models.preflight import resolve_engine_name
from Auto3D.foundation.config import (
    SELECTOR_FIELDS,
    Auto3DOptions,
)
from Auto3D.foundation.exceptions import ConfigurationError

#: ``Auto3DOptions`` fields deliberately not exposed as a CLI flag or a
#: ``config init``-generated key, with the reason each is excluded. Read by
#: ``tests/test_cli_config_schema.py::test_shipped_parameters_yaml_is_complete``
#: and ``::test_config_init_tables_only_name_real_options``, so "not exposed
#: to the CLI" is stated once instead of once per consumer.
OPTIONS_ONLY_FIELDS: dict[str, str] = {
    "input_format": (
        "derived by the workflow from the input file's suffix, not something a user sets"
    ),
}


def build_cli_config_unresolved(**kwargs: Any) -> Auto3DOptions:
    """Construct an ``Auto3DOptions``, translating any failure into ``ConfigurationError``.

    Validates every value but does not resolve the engine name; use
    ``build_cli_config`` unless overrides are still to be merged in.

    This is the one construction path every site that builds an
    ``Auto3DOptions`` from external data (a YAML file, merged CLI overrides,
    a bare CLI invocation) should call, rather than constructing
    ``Auto3DOptions`` directly. Concentrating the translation here, rather
    than duplicating a try/except at each construction site, keeps every
    site in sync with no second edit: a bad value reaching ``Auto3DOptions``
    always raises ``ConfigurationError`` and so always reaches the same
    panel (exit 2, "run auto3d config init" hint) -- e.g. `auto3d run
    in.smi -c cfg.yaml` with `cfg.yaml` setting `k: 0` -- rather than a raw
    pydantic ``ValidationError`` escaping to the generic "Unexpected Error"
    panel at exit code 1.

    ``ValidationError`` is not the only way construction can fail.
    Pydantic converts a ``ValueError``/``AssertionError`` raised inside a
    validator into a field-named ``ValidationError``, but it re-raises any
    other exception unchanged -- and ``parse_gpu_idx`` above calls ``int(x)``,
    which raises ``TypeError`` on a value that is neither a string, a number,
    nor a list (``auto3d run in.smi -c cfg.yaml`` with ``gpu_idx: {a: 1}``).
    Catching only ``ValidationError`` would let that ``TypeError`` escape to
    ``cli/commands/run.py``'s ``except Exception`` clause, producing the
    generic "Unexpected Error" panel at exit code 1 for the same class of
    input (a bad value in a config file) this function otherwise handles
    correctly. A malformed configuration value is a configuration error
    whichever layer notices it, so it exits 2 with the "run auto3d config
    init" hint like every other one.
    """
    try:
        return Auto3DOptions(**kwargs)
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        # Raised out of a field validator's own coercion (see above) rather
        # than by pydantic, so it carries no field name -- say which layer
        # rejected it instead of surfacing a bare "int() argument must be...".
        raise ConfigurationError(f"Invalid configuration value: {exc}") from exc


def build_cli_config(**kwargs: Any) -> Auto3DOptions:
    """``build_cli_config_unresolved``, then resolve the engine name.

    The configuration a run will actually use goes through here. A *base*
    that CLI overrides will still be merged into does not: ``auto3d run``
    builds one from the defaults or a config file, then applies ``--engine``.
    Resolving the base's engine checked an engine the user may already have
    overridden -- the default AIMNET -- so ``--engine ANI2xt`` exited 3
    without aimnet, which is every conda-forge install. ``merge_configs``
    goes through here, so the merged configuration is resolved exactly once.

    This is a separate function rather than a keyword flag on purpose: every
    keyword here comes from user data (``load_yaml_config`` passes the YAML
    mapping straight through), so a flag in the same namespace would let a
    config-file key collide with it.
    """
    config = build_cli_config_unresolved(**kwargs)

    # Engine-name resolution happens HERE, not on the model, and the reason is
    # not only layering. `resolve_engine_name` lives in `Auto3D.engines.models`, so a
    # validator on `Auto3DOptions` (foundation layer) would point upward at the
    # engine layer. It would also run on *every*
    # construction, and resolving a registry name can reach the model
    # registry. A config object validates values; whether a name resolves
    # against a registry is a question for the layer that owns the registry.
    #
    # Doing it at this boundary means a typo
    # in `--engine` or a config file is refused while the user is still looking
    # at their terminal, rather than inside a worker where the error is
    # swallowed. `check_valid_configuration` checks it again on the run path.
    try:
        resolve_engine_name(config.optimizing_engine)
    except (ConfigurationError, ValueError) as exc:
        raise ConfigurationError(str(exc)) from exc
    return config


def require_input_path(config: Auto3DOptions) -> Auto3DOptions:
    """Refuse a settings-only config where a runnable one is needed.

    ``path`` is optional so a reusable config file -- settings only, input named
    per run -- is valid; ``auto3d run in.smi -c cfg.yaml`` supplies the input on
    the command line. But a config with no input is not runnable, so the
    entry points that need a runnable config call this function by name to
    enforce that.

    Returns ``config`` unchanged, so it reads as a gate at the call site.

    Raises:
        ConfigurationError: ``path`` is unset.
    """
    if config.path is None:
        raise ConfigurationError(
            "No input path: this configuration sets options only.",
            hint=(
                "Add a 'path:' key to the config file, or supply the input on "
                "the command line, e.g. 'auto3d run mols.smi -c config.yaml'."
            ),
        )
    return config


def load_yaml_config(yaml_path: Path, *, resolve_engine: bool = True) -> Auto3DOptions:
    """Load and validate configuration from a YAML file.

    Uses ``yaml.safe_load``, so Python-specific tags such as
    ``!!python/name:os.system`` are rejected rather than constructed.

    Raises:
        ConfigurationError: the file is empty, is not a YAML mapping, or is
            not parseable as YAML; or the mapping fails ``Auto3DOptions``
            validation (via ``build_cli_config``), or -- unless
            ``resolve_engine`` is False -- names an engine that does not
            resolve. Pass False when CLI overrides will be merged in later
            (see ``build_cli_config``); ``resolve_engine`` is a parameter of
            this function only, never forwarded with the file's keys.
    """
    try:
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        # A syntax error in the user's file is a configuration problem, not an
        # internal fault. Raised as ConfigurationError so the CLI reports it at
        # exit 2 with a hint rather than as "Unexpected Error" at exit 1.
        raise ConfigurationError(f"{yaml_path} is not valid YAML: {exc}") from exc

    # An empty file parses to None, and a top-level list or scalar parses to a
    # non-mapping. Checked explicitly here, rather than reaching `data.items()`
    # and surfacing as an internal-looking
    # `AttributeError: 'NoneType' object has no attribute 'items'` under the
    # generic "Unexpected Error" panel at exit 1, for what is an ordinary
    # mistake.
    if data is None:
        raise ConfigurationError(
            f"{yaml_path} is empty. A config file must contain a YAML mapping "
            "of option names to values, for example 'k: 1'."
        )
    if not isinstance(data, dict):
        raise ConfigurationError(
            f"{yaml_path} must contain a YAML mapping of option names to "
            f"values, but its top level is a {type(data).__name__}."
        )
    if not all(isinstance(k, str) for k in data):
        non_str_keys = [repr(k) for k in data if not isinstance(k, str)]
        raise ConfigurationError(
            f"{yaml_path} contains non-string config key(s): {', '.join(non_str_keys)}. "
            "All option names must be strings."
        )

    # Convert 'None' strings to actual None
    for key, val in list(data.items()):
        if val == "None":
            data[key] = None

    build = build_cli_config if resolve_engine else build_cli_config_unresolved
    return build(**data)


def merge_configs(base: Auto3DOptions, overrides: dict[str, Any]) -> Auto3DOptions:
    """Merge CLI overrides into base configuration.

    An override replaces the base's value for that field -- it does not
    accumulate alongside it. This matters most for the mutually-exclusive
    conformer-selection strategies in `Auto3D.foundation.config.SELECTOR_FIELDS` (`k`/
    `window`; see `Auto3D.foundation.config.check_selectors_mutually_exclusive`): an
    explicit `--k`/`--window` on the CLI is the user choosing *which*
    strategy to use, substituting for whatever the config file set -- not
    requesting both at once. When the CLI explicitly sets one selector and leaves the rest alone,
    every other selector is cleared here so only the explicit one survives;
    if the CLI explicitly sets more than one selector at once (a genuine
    conflict, not a merge artifact), none are cleared and the mutual-exclusion
    guard below still fires. Iterating `SELECTOR_FIELDS` -- rather than
    hardcoding `k`/`window` a second time here -- means a third selector added
    to that one tuple picks up this substitution behavior automatically.
    """
    base_dict = base.model_dump()

    explicit = [f for f in SELECTOR_FIELDS if overrides.get(f) is not None]
    if len(explicit) == 1:
        for f in SELECTOR_FIELDS:
            if f != explicit[0]:
                base_dict[f] = None

    # Only apply non-None overrides
    for key, value in overrides.items():
        if value is not None:
            base_dict[key] = value

    return build_cli_config(**base_dict)
