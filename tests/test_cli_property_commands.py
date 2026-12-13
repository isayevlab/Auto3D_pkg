# tests/test_cli_property_commands.py
"""Fast CLI tests for the new first-class property subcommands and the
modernization changes (exit codes, enums, path validation, --save-intermediate,
config init --force). The heavy API functions are mocked, except in the six
engine-name/GPU guard pins, which must run them for real to exercise the guard
at all and instead make reaching a device or a model the failure. No NNP runs
here either way.
"""

from __future__ import annotations

import contextlib
import sys
from unittest.mock import patch

import pytest
import torch
from typer.testing import CliRunner

import Auto3D.engines.model_factory
import Auto3D.entry._run_setup
import Auto3D.entry.ASE.geometry
import Auto3D.entry.ASE.thermo
import Auto3D.entry.ASE.thermo.calculator
import Auto3D.entry.ASE.thermo.driver
import Auto3D.entry.auto3D
import Auto3D.entry.SPE
import Auto3D.entry.tautomer
import Auto3D.orchestration.workflow
from Auto3D.presentation.cli.app import app

runner = CliRunner()


@pytest.fixture
def sdf(tmp_path):
    """An SDF that exists and holds nothing, which is all its consumers need.

    Most tests here mock the API function, so its contents are never read. The
    six engine-name/GPU guard pins below do NOT mock it -- they run the real
    `calc_spe`/`opt_geometry`/`calc_thermo` -- and the file is still empty on
    purpose: each of them is refused by the first or second step of the entry
    prologue, before anything opens the input.
    """
    p = tmp_path / "mols.sdf"
    p.write_text("")
    return p


@pytest.fixture
def smi(tmp_path):
    p = tmp_path / "mols.smi"
    p.write_text("CCO ethanol\n")
    return p


# --- parity: each new command reaches its API function ----------------------


# `energy`, and the hand-over to `calc_spe`.
@pytest.mark.smoke
def test_energy_invokes_calc_spe(sdf):
    with patch.object(Auto3D.entry.SPE, "calc_spe", return_value="out_E.sdf") as m:
        res = runner.invoke(app, ["energy", str(sdf), "--no-gpu", "--engine", "ANI2x"])
    assert res.exit_code == 0, res.output
    _, kwargs = m.call_args
    assert kwargs["use_gpu"] is False
    assert kwargs["allow_tf32"] is False
    assert kwargs["out_path"] is None


def test_energy_output_flag(sdf, tmp_path):
    out = tmp_path / "custom.sdf"
    with patch.object(Auto3D.entry.SPE, "calc_spe", return_value=str(out)) as m:
        res = runner.invoke(app, ["energy", str(sdf), "--no-gpu", "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert m.call_args.kwargs["out_path"] == str(out)


# `optimize`, and the hand-over to `opt_geometry`.
@pytest.mark.smoke
def test_optimize_invokes_opt_geometry(sdf):
    with patch.object(Auto3D.entry.ASE.geometry, "opt_geometry", return_value="out_opt.sdf") as m:
        res = runner.invoke(app, ["optimize", str(sdf), "--no-gpu", "--opt-steps", "5"])
    assert res.exit_code == 0, res.output
    assert m.call_args.kwargs["opt_steps"] == 5


# `tautomers`.
@pytest.mark.smoke
def test_tautomers_invokes_get_stable_tautomers(smi):
    with patch.object(
        Auto3D.entry.tautomer, "get_stable_tautomers", return_value="out_taut.sdf"
    ) as m:
        res = runner.invoke(app, ["tautomers", str(smi), "--no-gpu", "--tauto-k", "3"])
    assert res.exit_code == 0, res.output
    assert m.call_args.kwargs["tauto_k"] == 3


# --- error handling / exit codes --------------------------------------------


def test_missing_input_path_exits_2(tmp_path):
    res = runner.invoke(app, ["energy", str(tmp_path / "nope.sdf")])
    assert res.exit_code == 2  # Typer exists=True usage error
    assert "Traceback" not in res.output


def test_tautomers_k_and_window_mutually_exclusive(smi):
    res = runner.invoke(app, ["tautomers", str(smi), "--tauto-k", "1", "--tauto-window", "2"])
    assert res.exit_code == 2  # ConfigurationError -> exit 2
    assert "Traceback" not in res.output


def test_thermo_without_ase_raises_dependency_error(sdf, monkeypatch):
    # Make `from Auto3D.entry.ASE.thermo import calc_thermo` fail like a missing extra.
    monkeypatch.setitem(sys.modules, "Auto3D.entry.ASE.thermo", None)
    res = runner.invoke(app, ["thermo", str(sdf), "--no-gpu"])
    assert res.exit_code == 3  # DependencyError -> exit 3
    assert "Traceback" not in res.output
    # DependencyError used to carry no dependency_name, so this hint was
    # unreachable and every dependency failure showed "Install the missing
    # dependency: unknown" -- pin the actual install hint the user sees, not
    # just the exit code (which would still pass on that regression).
    assert "pip install ase" in res.output
    assert "unknown" not in res.output


# --- engine-name validation (M21 / C11) --------------------------------------
#
# Before this fix, none of these three commands rejected a typo'd registry name
# (e.g. 'aimnet2-2025x') until it failed deep inside model construction: the
# docstring comment above KNOWN_ENGINES claimed it was "validated downstream"
# without that ever being verified, and it was not.
#
# The guard now lives in exactly one place -- `resolve_engine_name` is the first
# of the nine steps of `Auto3D.entry._run_setup.prepare_single_file_run`, which
# `calc_spe`/`opt_geometry`/`calc_thermo` all open with -- so the wrapper in
# cli/commands/properties.py no longer carries its own copy. That is why these
# three tests do NOT mock the API function: mocking it would remove the only
# thing that validates anything, and the test would pass for whatever reason the
# mock made up. They run the real entry point and make reaching the device or a
# model the failure instead (`_nothing_may_be_built`), which is also what keeps
# a regression here from downloading an NNP.


@contextlib.contextmanager
def _nothing_may_be_built():
    """Patch every step a refused run must never reach, and yield the mocks.

    ``get_device`` is patched on ``Auto3D.entry._run_setup``, where the three
    entry points' shared prologue calls it, and it is the LAST of that
    prologue's nine steps -- so a mock that records no call is proof that one of
    the earlier guards refused the run before any device was resolved.
    ``create_model`` is patched on all four of its holders (each entry module
    plus the thermo calculator) so that even a regression cannot load or
    download a potential in this fast-tier test.

    A context manager rather than a function returning an open ``ExitStack``:
    the patches must not be live outside a ``with``. If the fourth or fifth
    ``patch.object`` ever raised -- an attribute renamed away -- the earlier
    ones would otherwise stay installed for the rest of the session with
    nothing to unwind them, and the damage would surface as unrelated tests
    mysteriously seeing a ``MagicMock`` ``create_model``.
    """
    with contextlib.ExitStack() as stack:
        yield [
            stack.enter_context(patch.object(Auto3D.entry._run_setup, "get_device")),
            stack.enter_context(patch.object(Auto3D.entry.SPE, "create_model")),
            stack.enter_context(patch.object(Auto3D.entry.ASE.geometry, "create_model")),
            stack.enter_context(patch.object(Auto3D.entry.ASE.thermo.driver, "create_model")),
            stack.enter_context(patch.object(Auto3D.entry.ASE.thermo.calculator, "create_model")),
        ]


def _assert_refused_before_any_work(sentinels):
    for sentinel in sentinels:
        sentinel.assert_not_called()


def test_energy_rejects_unknown_engine_before_doing_any_work(sdf):
    with _nothing_may_be_built() as sentinels:
        res = runner.invoke(app, ["energy", str(sdf), "--no-gpu", "--engine", "aimnet2-2025x"])
    assert res.exit_code == 2, res.output  # ConfigurationError -> exit 2
    assert "aimnet2-2025x" in res.output
    _assert_refused_before_any_work(sentinels)


def test_optimize_rejects_unknown_engine_before_doing_any_work(sdf):
    with _nothing_may_be_built() as sentinels:
        res = runner.invoke(app, ["optimize", str(sdf), "--no-gpu", "--engine", "aimnet2-2025x"])
    assert res.exit_code == 2, res.output  # ConfigurationError -> exit 2
    assert "aimnet2-2025x" in res.output
    _assert_refused_before_any_work(sentinels)


def test_thermo_rejects_unknown_engine_before_doing_any_work(sdf):
    with _nothing_may_be_built() as sentinels:
        res = runner.invoke(app, ["thermo", str(sdf), "--no-gpu", "--engine", "aimnet2-2025x"])
    assert res.exit_code == 2, res.output  # ConfigurationError -> exit 2
    assert "aimnet2-2025x" in res.output
    _assert_refused_before_any_work(sentinels)


def test_tautomers_rejects_unknown_engine_before_doing_any_work(smi):
    """tautomers already routes optimizing_engine through CLIConfig, so this
    was not part of the M21 gap -- confirming it stays closed.

    This is also a CLIConfig construction site (execute_tautomers builds one
    directly from CLI args): before build_cli_config existed, the
    ValueError->pydantic ValidationError this raises fell through
    execute_tautomers's blanket `except Exception` as an unmapped exit code 1
    "Unexpected Error" instead of exit 2 with a hint -- the same divergence
    fixed for load_yaml_config/merge_configs, just not previously pinned here
    (this test only asserted `exit_code != 0` before this fix).
    """
    with patch.object(Auto3D.entry.tautomer, "get_stable_tautomers") as m:
        res = runner.invoke(app, ["tautomers", str(smi), "--no-gpu", "--engine", "aimnet2-2025x"])
    assert res.exit_code == 2  # ConfigurationError -> exit 2
    assert "aimnet2-2025x" in res.output
    assert "Unexpected Error" not in res.output
    m.assert_not_called()


# --- GPU policy: fatal, not a silent CPU fallback (M23) ---------------------
#
# calc_spe/opt_geometry/calc_thermo reach `get_device` directly and never went
# through check_input/check_valid_configuration, so a CPU-only box used to fall
# back to CPU silently -- no error, no warning -- while `auto3d
# run`/smiles2mols raised (a ConfigurationError with an unrelated "config
# init" hint, or GPUError, depending on entry point). This dev box has 8 CUDA
# devices (see task-7 brief), so the no-CUDA case is simulated by patching
# torch.cuda.is_available where check_gpu_requested (the single source of
# truth for this check, Auto3D.engines.models.policy) reads it.
#
# `check_gpu_requested` is the SECOND of the prologue's nine steps, so these
# three run the real entry point for the same reason the engine-name tests above
# do -- the wrapper has no copy of the check left to exercise -- and the
# sentinels prove the refusal lands before the device is resolved and before any
# model is built.


def test_energy_rejects_when_gpu_requested_without_cuda(sdf):
    with (
        _nothing_may_be_built() as sentinels,
        patch.object(torch.cuda, "is_available", return_value=False),
    ):
        res = runner.invoke(app, ["energy", str(sdf)])  # gpu defaults to True
    assert res.exit_code == 4, res.output  # GPUError -> exit 4
    assert "--no-gpu" in res.output
    _assert_refused_before_any_work(sentinels)


def test_optimize_rejects_when_gpu_requested_without_cuda(sdf):
    with (
        _nothing_may_be_built() as sentinels,
        patch.object(torch.cuda, "is_available", return_value=False),
    ):
        res = runner.invoke(app, ["optimize", str(sdf)])
    assert res.exit_code == 4, res.output
    assert "--no-gpu" in res.output
    _assert_refused_before_any_work(sentinels)


def test_thermo_rejects_when_gpu_requested_without_cuda(sdf):
    with (
        _nothing_may_be_built() as sentinels,
        patch.object(torch.cuda, "is_available", return_value=False),
    ):
        res = runner.invoke(app, ["thermo", str(sdf)])
    assert res.exit_code == 4, res.output
    assert "--no-gpu" in res.output
    _assert_refused_before_any_work(sentinels)


def test_energy_no_gpu_still_works_without_cuda(sdf):
    """--no-gpu must keep working on a CPU-only box (not a blanket failure)."""
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(Auto3D.entry.SPE, "calc_spe", return_value="out_E.sdf") as m,
    ):
        res = runner.invoke(app, ["energy", str(sdf), "--no-gpu"])
    assert res.exit_code == 0, res.output
    m.assert_called_once()


def test_run_rejects_when_gpu_requested_without_cuda(smi):
    """`auto3d run` must fail the same way, before any worker is forked or any
    model is touched: check_valid_configuration (called from
    WorkflowOrchestrator._validate_input) raises before check_input or
    preflight_model run.

    `check_input` also calls `check_gpu_requested` (a second, redundant GPU
    guard), and it runs later in the same `_validate_input` method -- so if
    check_valid_configuration's own guard were ever deleted, check_input's
    guard would raise the identical GPUError with the identical "--no-gpu"
    hint, and exit_code/output-substring assertions alone could not tell the
    two apart. Patching only `preflight_model` (mirroring the three sibling
    GPU tests) does not resolve that either: preflight_model runs after BOTH
    guards regardless of which one fires, so `not_called()` on it would stay
    green either way. Patching `check_input` and asserting it was never
    called is what actually pins "check_valid_configuration's guard fired
    first" rather than "something eventually raised."
    """
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(Auto3D.orchestration.workflow, "check_input") as mock_check_input,
        patch.object(Auto3D.orchestration.workflow, "preflight_model") as mock_preflight,
    ):
        res = runner.invoke(app, ["run", str(smi), "--k", "1"])
    assert res.exit_code == 4  # GPUError -> exit 4, not 2 (ConfigurationError)
    assert "--no-gpu" in res.output
    mock_check_input.assert_not_called()
    mock_preflight.assert_not_called()


def test_exit_code_mapping():
    from Auto3D.foundation.exceptions import (
        ConfigurationError,
        DependencyError,
        GPUError,
        InputValidationError,
        ModelLoadError,
        OptimizationError,
    )
    from Auto3D.presentation.cli.errors import exit_code_for

    assert exit_code_for(ConfigurationError("x")) == 2
    assert exit_code_for(InputValidationError("x")) == 2
    assert exit_code_for(DependencyError("x")) == 3
    assert exit_code_for(GPUError("x")) == 4
    assert exit_code_for(ModelLoadError("x")) == 5  # ModelError subclass -> 5
    assert exit_code_for(OptimizationError("x")) == 7
    assert exit_code_for(RuntimeError("x")) == 1  # unmapped -> generic


# --- modernization ----------------------------------------------------------


def test_engine_autocomplete():
    from Auto3D.presentation.cli.commands.properties import engine_autocomplete

    assert "aimnet2-2025" in engine_autocomplete("aimnet2")
    assert "ANI2x" in engine_autocomplete("ANI")
    assert engine_autocomplete("ZZZ") == []


def test_run_save_intermediate_sets_verbose(smi):
    """--save-intermediate must propagate to Auto3DOptions.verbose."""
    from Auto3D.foundation.results import WorkflowResult

    captured = {}

    def fake_main(options, progress_callback=None):
        captured["verbose"] = options.verbose
        return WorkflowResult("nonexistent_out.sdf")  # counts -> 0 (missing file)

    with patch.object(Auto3D.entry.auto3D, "main", side_effect=fake_main):
        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--no-gpu", "--save-intermediate"])
    assert res.exit_code == 0, res.output
    assert captured.get("verbose") is True


def test_run_without_save_intermediate_keeps_verbose_false(smi):
    from Auto3D.foundation.results import WorkflowResult

    captured = {}

    def fake_main(options, progress_callback=None):
        captured["verbose"] = options.verbose
        return WorkflowResult("nonexistent_out.sdf")

    with patch.object(Auto3D.entry.auto3D, "main", side_effect=fake_main):
        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--no-gpu"])
    assert res.exit_code == 0, res.output
    assert captured.get("verbose") is False


def test_config_init_force(tmp_path):
    target = tmp_path / "cfg.yaml"
    sentinel = "path: x.smi\n"
    target.write_text(sentinel)
    # Without --force: refuse to clobber (exit 2, file left untouched). Exit 2
    # and not the 1 this used to hard-code: the refusal is a ConfigurationError
    # like every other overwrite refusal in the CLI (check_output_overwrite),
    # and the CHANGELOG already described the two as behaving the same way.
    res = runner.invoke(app, ["config", "init", "-o", str(target)])
    assert res.exit_code == 2
    assert target.read_text() == sentinel  # not overwritten
    # With --force: overwrite.
    res2 = runner.invoke(app, ["config", "init", "-o", str(target), "--force"])
    assert res2.exit_code == 0, res2.output
    assert target.read_text() != sentinel  # regenerated


def test_config_init_preset_enum_valid(tmp_path):
    target = tmp_path / "cfg.yaml"
    res = runner.invoke(app, ["config", "init", "-o", str(target), "-p", "thorough"])
    assert res.exit_code == 0, res.output
    assert target.exists()


# `models test`, the one `models` subcommand that loads a model.
@pytest.mark.smoke
def test_models_test_success(monkeypatch):
    """`models test` loads the engine and runs a forward; reports success."""
    import torch

    # AdapterModuleMixin supplies the ModelAdapter members this stub does not
    # care about; `models test` asks the adapter for the species convention now
    # instead of resolving it from the engine name separately (audit C4).
    import Auto3D.presentation.cli.commands.models as models_cmd
    from tests.helpers_adapter import AdapterModuleMixin

    class _StubAdapter(AdapterModuleMixin):
        def forward(self, coords, species, charges):
            return torch.zeros(1), torch.zeros(1, 5, 3)

    monkeypatch.setattr(models_cmd, "preflight_model", lambda *a, **k: None)
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "get_device", lambda *a, **k: torch.device("cpu")
    )
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "create_model", lambda *a, **k: _StubAdapter()
    )
    res = runner.invoke(app, ["models", "test", "AIMNET", "--no-gpu"])
    assert res.exit_code == 0, res.output
    assert "working" in res.output


def test_models_test_load_failure_exit_code(monkeypatch):
    """A load failure (e.g. missing dependency) exits with the mapped code."""
    from Auto3D.foundation.exceptions import DependencyError

    def _boom(*a, **k):
        raise DependencyError("torchani not installed")

    monkeypatch.setattr(
        Auto3D.engines.model_factory,
        "get_device",
        lambda *a, **k: __import__("torch").device("cpu"),
    )
    monkeypatch.setattr(Auto3D.engines.model_factory, "create_model", _boom)
    res = runner.invoke(app, ["models", "test", "ANI2x", "--no-gpu"])
    assert res.exit_code == 3  # DependencyError -> 3
    assert "Traceback" not in res.output


def test_models_test_non_finite_exit_code(monkeypatch):
    """Non-finite outputs are reported as a model (numerical) error -> exit 5."""
    import torch

    # AdapterModuleMixin supplies the ModelAdapter members this stub does not
    # care about; `models test` asks the adapter for the species convention now
    # instead of resolving it from the engine name separately (audit C4).
    import Auto3D.presentation.cli.commands.models as models_cmd
    from tests.helpers_adapter import AdapterModuleMixin

    class _NanAdapter(AdapterModuleMixin):
        def forward(self, coords, species, charges):
            return torch.tensor([float("nan")]), torch.zeros(1, 5, 3)

    monkeypatch.setattr(models_cmd, "preflight_model", lambda *a, **k: None)
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "get_device", lambda *a, **k: torch.device("cpu")
    )
    monkeypatch.setattr(Auto3D.engines.model_factory, "create_model", lambda *a, **k: _NanAdapter())
    res = runner.invoke(app, ["models", "test", "AIMNET", "--no-gpu"])
    assert res.exit_code == 5  # NumericalError (ModelError) -> 5


def test_models_test_rejects_when_gpu_requested_without_cuda(monkeypatch):
    """`models test` reached model_factory.get_device directly and never went
    through check_gpu_requested, so it silently fell back to CPU on a CPU-only
    box instead of failing like `energy`/`optimize`/`thermo` -- the last M23
    gap (see cli/commands/models.py). Simulate the CPU-only box by patching
    torch.cuda.is_available where check_gpu_requested reads it, and confirm
    create_model is never reached: the check must happen before any real work
    (before the model would even be constructed, let alone downloaded)."""
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(Auto3D.engines.model_factory, "create_model") as m,
    ):
        res = runner.invoke(app, ["models", "test", "AIMNET"])  # gpu defaults to True
    assert res.exit_code == 4  # GPUError -> exit 4
    assert "--no-gpu" in res.output
    m.assert_not_called()


def test_models_test_no_gpu_still_works_without_cuda(monkeypatch):
    """--no-gpu must keep working on a CPU-only box (not a blanket failure)."""
    import torch

    # AdapterModuleMixin supplies the ModelAdapter members this stub does not
    # care about; `models test` asks the adapter for the species convention now
    # instead of resolving it from the engine name separately (audit C4).
    import Auto3D.presentation.cli.commands.models as models_cmd
    from tests.helpers_adapter import AdapterModuleMixin

    class _StubAdapter(AdapterModuleMixin):
        def forward(self, coords, species, charges):
            return torch.zeros(1), torch.zeros(1, 5, 3)

    monkeypatch.setattr(models_cmd, "preflight_model", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "get_device", lambda *a, **k: torch.device("cpu")
    )
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "create_model", lambda *a, **k: _StubAdapter()
    )
    res = runner.invoke(app, ["models", "test", "AIMNET", "--no-gpu"])
    assert res.exit_code == 0, res.output


def test_models_test_gpu_works_when_cuda_present(monkeypatch):
    """--gpu (the default) must still succeed when CUDA is actually available."""
    import torch

    # AdapterModuleMixin supplies the ModelAdapter members this stub does not
    # care about; `models test` asks the adapter for the species convention now
    # instead of resolving it from the engine name separately (audit C4).
    import Auto3D.presentation.cli.commands.models as models_cmd
    from tests.helpers_adapter import AdapterModuleMixin

    class _StubAdapter(AdapterModuleMixin):
        def forward(self, coords, species, charges):
            return torch.zeros(1), torch.zeros(1, 5, 3)

    monkeypatch.setattr(models_cmd, "preflight_model", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "get_device", lambda *a, **k: torch.device("cpu")
    )
    monkeypatch.setattr(
        Auto3D.engines.model_factory, "create_model", lambda *a, **k: _StubAdapter()
    )
    res = runner.invoke(app, ["models", "test", "AIMNET"])  # gpu defaults to True
    assert res.exit_code == 0, res.output


def test_run_interactive_forwards_progress_callback(smi, monkeypatch):
    """Interactive TTY `auto3d run` supplies a live-progress callback to main()."""
    from Auto3D.foundation.results import WorkflowResult
    from Auto3D.presentation.cli.console import error_console

    captured = {}

    def fake_main(options, progress_callback=None):
        captured["cb"] = progress_callback
        if progress_callback:  # exercise the render path with a sample event
            progress_callback(
                {"job": 1, "step": 10, "total": 2, "converged": 1, "dropped": 0, "active": 1}
            )
        return WorkflowResult("nonexistent_out.sdf")

    monkeypatch.setattr(error_console, "_force_terminal", True)
    with patch.object(Auto3D.entry.auto3D, "main", side_effect=fake_main):
        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--no-gpu"])
    assert res.exit_code == 0, res.output
    assert callable(captured["cb"])


def test_run_non_tty_passes_no_progress_callback(smi, monkeypatch):
    """Non-TTY `auto3d run` (e.g. HPC batch jobs) omits Live and progress_callback."""
    from Auto3D.foundation.results import WorkflowResult
    from Auto3D.presentation.cli.console import error_console

    captured = {}

    def fake_main(options, progress_callback=None):
        captured["cb"] = progress_callback
        return WorkflowResult("nonexistent_out.sdf")

    monkeypatch.setattr(error_console, "_force_terminal", False)
    with patch.object(Auto3D.entry.auto3D, "main", side_effect=fake_main):
        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--no-gpu"])
    assert res.exit_code == 0, res.output
    assert captured["cb"] is None


def test_run_quiet_passes_no_progress_callback(smi):
    """--quiet keeps stdout clean: no live display, callback is None."""
    from Auto3D.foundation.results import WorkflowResult

    captured = {}

    def fake_main(options, progress_callback=None):
        captured["cb"] = progress_callback
        return WorkflowResult("nonexistent_out.sdf")

    with patch.object(Auto3D.entry.auto3D, "main", side_effect=fake_main):
        res = runner.invoke(app, ["run", str(smi), "--k", "1", "--no-gpu", "--quiet"])
    assert res.exit_code == 0
    assert captured["cb"] is None


def test_api_functions_expose_new_params():
    """calc_spe/opt_geometry/calc_thermo must accept out_path/use_gpu/allow_tf32
    so the CLI can drive output location, GPU choice, and TF32 uniformly."""
    import inspect

    from Auto3D.entry.ASE.geometry import opt_geometry
    from Auto3D.entry.ASE.thermo import calc_thermo
    from Auto3D.entry.SPE import calc_spe

    for fn in (calc_spe, opt_geometry, calc_thermo):
        params = inspect.signature(fn).parameters
        assert {"out_path", "use_gpu", "allow_tf32"} <= set(params), fn.__name__


def test_tautomers_refuses_output_equal_to_input(smi):
    """`auto3d tautomers mols.smi -o mols.smi` must not destroy the input.

    This command does not get the same-file guard for free the way `energy`,
    `optimize` and `thermo` do: those forward --output to calc_spe /
    opt_geometry / calc_thermo, which call `check_output_not_input`
    themselves. The tautomer pipeline instead derives its own output name and
    honors -o with a `shutil.move`, so before this guard the move renamed the
    result over the user's input file.

    `get_stable_tautomers` is patched to prove the guard fires FIRST -- if it
    is ever reordered below the pipeline, the mock records a call and this
    test fails rather than silently permitting the destructive move.
    """
    original = smi.read_bytes()
    with patch.object(Auto3D.entry.tautomer, "get_stable_tautomers") as m:
        res = runner.invoke(app, ["tautomers", str(smi), "--no-gpu", "-o", str(smi)])
    assert res.exit_code == 2, res.output
    assert "same file" in res.output
    assert "Traceback" not in res.output
    assert not m.called, "the guard ran after the pipeline, not before it"
    assert smi.read_bytes() == original, "the input file was modified"


# --- --force: the CLI refuses to clobber an existing output -----------------
#
# `auto3d energy junk.sdf --no-gpu -o precious.sdf` used to exit 0, print
# "Wrote precious.sdf", and leave precious.sdf at 0 bytes. `config init` has
# had -f/--force since it shipped; these four commands did not. The guard
# itself (`Auto3D.foundation.utils.output_guard.check_output_overwrite`) is exercised per
# API function in tests/test_durability.py; what is pinned here is the CLI
# half -- that each command actually *passes* its flag down, which is the part
# a refactor drops silently.
#
# The API parameter defaults to True (permissive) so no existing Python caller
# breaks; the CLI must supply False unless --force is given. A test asserting
# only `res.exit_code == 0` would pass with the flag never forwarded at all,
# so both directions of the mapping are asserted.


@pytest.mark.parametrize(
    ("argv", "expected_overwrite"),
    [([], False), (["--force"], True), (["-f"], True)],
)
def test_energy_maps_force_to_calc_spe_overwrite(sdf, argv, expected_overwrite):
    with patch.object(Auto3D.entry.SPE, "calc_spe", return_value="out_E.sdf") as m:
        res = runner.invoke(app, ["energy", str(sdf), "--no-gpu", *argv])
    assert res.exit_code == 0, res.output
    assert m.call_args.kwargs["overwrite"] is expected_overwrite


@pytest.mark.parametrize(("argv", "expected_overwrite"), [([], False), (["--force"], True)])
def test_optimize_maps_force_to_opt_geometry_overwrite(sdf, argv, expected_overwrite):
    with patch.object(Auto3D.entry.ASE.geometry, "opt_geometry", return_value="out_opt.sdf") as m:
        res = runner.invoke(app, ["optimize", str(sdf), "--no-gpu", *argv])
    assert res.exit_code == 0, res.output
    assert m.call_args.kwargs["overwrite"] is expected_overwrite


@pytest.mark.parametrize(("argv", "expected_overwrite"), [([], False), (["--force"], True)])
def test_thermo_maps_force_to_calc_thermo_overwrite(sdf, argv, expected_overwrite):
    with patch.object(Auto3D.entry.ASE.thermo, "calc_thermo", return_value="out_G.sdf") as m:
        res = runner.invoke(app, ["thermo", str(sdf), "--no-gpu", *argv])
    assert res.exit_code == 0, res.output
    assert m.call_args.kwargs["overwrite"] is expected_overwrite


def test_energy_refuses_to_overwrite_an_existing_output(sdf, tmp_path):
    """End-to-end: the real calc_spe, reached through the real CLI.

    The three tests above mock calc_spe, so they cannot show that the guard
    inside it ever fires; this one runs calc_spe for real and only stubs the
    model machinery -- as an assertion failure, since the guard is specified
    to refuse before any model is constructed. Nothing is loaded either way.
    """
    precious = tmp_path / "precious.sdf"
    precious.write_bytes(b"IRREPLACEABLE USER DATA\n")

    def never(*args, **kwargs):
        raise AssertionError("calc_spe built a model before checking --force")

    with (
        patch.object(Auto3D.entry._run_setup, "get_device", never),
        patch.object(Auto3D.entry.SPE, "create_model", never),
    ):
        res = runner.invoke(app, ["energy", str(sdf), "--no-gpu", "-o", str(precious)])

    assert res.exit_code == 2, res.output  # ConfigurationError -> exit 2
    assert "already exists" in res.output
    assert "--force" in res.output
    assert "Traceback" not in res.output
    # The panel must not carry ConfigurationError's generic class hint here;
    # "run auto3d config init" is a non-sequitur for an -o collision. Checked
    # on the whitespace-collapsed output because Rich wraps the panel and a
    # hint that IS printed can arrive split across two lines.
    assert "config init" not in " ".join(res.output.split())
    assert precious.read_bytes() == b"IRREPLACEABLE USER DATA\n"


def test_tautomers_refuses_to_overwrite_an_existing_output(smi, tmp_path):
    """`tautomers` has no API parameter to forward --force to.

    It derives its own output name inside the pipeline and honors -o with a
    `shutil.move`, which replaces the destination silently -- so its wrapper
    calls the shared guard itself, before the (expensive) pipeline runs.
    `get_stable_tautomers` is patched to prove that ordering: if the check
    ever moves below the pipeline, the mock records a call and this fails.
    """
    precious = tmp_path / "precious.sdf"
    precious.write_bytes(b"IRREPLACEABLE USER DATA\n")

    with patch.object(Auto3D.entry.tautomer, "get_stable_tautomers") as m:
        res = runner.invoke(app, ["tautomers", str(smi), "--no-gpu", "-o", str(precious)])

    assert res.exit_code == 2, res.output
    assert "already exists" in res.output
    assert not m.called, "the guard ran after the pipeline, not before it"
    assert precious.read_bytes() == b"IRREPLACEABLE USER DATA\n"


def test_tautomers_force_allows_the_overwrite(smi, tmp_path):
    """Negative control: with --force the pipeline runs and the move happens."""
    precious = tmp_path / "precious.sdf"
    precious.write_bytes(b"OLD RESULTS\n")
    produced = tmp_path / "derived_out.sdf"
    produced.write_bytes(b"NEW RESULTS\n")

    with patch.object(
        Auto3D.entry.tautomer, "get_stable_tautomers", return_value=str(produced)
    ) as m:
        res = runner.invoke(
            app, ["tautomers", str(smi), "--no-gpu", "--force", "-o", str(precious)]
        )

    assert res.exit_code == 0, res.output
    assert m.called
    assert precious.read_bytes() == b"NEW RESULTS\n"


def test_execute_optimize_rejects_a_positional_call(tmp_path):
    """`execute_optimize` is keyword-only after `input_file`; a flat
    positional call -- the shape every argument used to be accepted in --
    must now raise `TypeError` instead of silently working."""
    from Auto3D.presentation.cli.commands.properties import execute_optimize

    with pytest.raises(TypeError):
        execute_optimize(
            str(tmp_path / "in.sdf"), "ANI2xt", False, 0, None, 0.01, 2000, 1024, False, False
        )
