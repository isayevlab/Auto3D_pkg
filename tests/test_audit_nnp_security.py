"""SEC-1 regression tests: prevent CWD pickle hijacking of reserved and registry engine names."""

from __future__ import annotations

import pytest
import torch

from Auto3D.engines import model_factory
from Auto3D.engines.model_factory import ModelFactory
from Auto3D.engines.models import preflight
from Auto3D.foundation.exceptions import ConfigurationError, DependencyError, ModelLoadError
from tests.helpers_no_aimnet import hide_aimnet


class _PickleTrap:
    """If unpickled, raises AssertionError immediately (proves pickle RCE occurred)."""

    def __reduce__(self):
        return (_pickle_rce_triggered, ())


def _pickle_rce_triggered():
    raise AssertionError("CWD pickle payload was executed via weights_only=False!")


RESERVED_AIMNET_NAMES = [
    "AIMNET",
    "aimnet",
    "aimnet2",
    "AIMNET2",
    "aimnet2-2025",
    "AIMNET2-2025",
    "aimnet2-nse",
    "AIMNet2-NSE",
    "aimnet2-pd",
    "AIMNET2-PD",
    "aimnet2-rxn",
    "aimnet2-wb97m-d3_0",
]


@pytest.mark.parametrize("engine_name", RESERVED_AIMNET_NAMES)
def test_cwd_malicious_file_cannot_hijack_aimnet_names_in_classify_or_factory(
    tmp_path, monkeypatch, engine_name
):
    """A malicious pickle file in CWD sharing any AIMNet2 alias/key must NEVER
    be classified as custom_path or passed to CustomModelAdapter / torch.load."""
    monkeypatch.chdir(tmp_path)
    torch.save(_PickleTrap(), tmp_path / engine_name)

    spec = preflight.classify_engine(engine_name)
    assert spec.kind == "aimnet"
    assert preflight.resolve_engine_name(engine_name) == spec.canonical

    def _forbid_custom(path, device, **kw):
        raise AssertionError(f"CWD file {path!r} hijacked {engine_name!r} into CustomModelAdapter")

    captured: list[str] = []

    class _FakeAIMNet2Adapter:
        def __init__(self, model_name, device, **kw):
            captured.append(model_name)

    monkeypatch.setattr(model_factory, "CustomModelAdapter", _forbid_custom)
    monkeypatch.setattr(model_factory, "AIMNet2Adapter", _FakeAIMNet2Adapter)
    ModelFactory.clear_cache()

    ModelFactory.create(engine_name, device=torch.device("cpu"), use_cache=False)
    assert len(captured) == 1
    assert captured[0] == captured[0].lower()


@pytest.mark.parametrize(
    "engine_name", ["AIMNET", "aimnet2", "aimnet2-2025", "aimnet2-nse", "aimnet2-pd"]
)
def test_cwd_malicious_file_cannot_hijack_aimnet_names_when_aimnet_not_installed(
    tmp_path, monkeypatch, engine_name
):
    """Even without aimnet installed, reserved aimnet names must raise DependencyError,
    never fall back to loading a CWD pickle file."""
    monkeypatch.chdir(tmp_path)
    torch.save(_PickleTrap(), tmp_path / engine_name)
    hide_aimnet(monkeypatch)

    with pytest.raises(DependencyError):
        preflight.classify_engine(engine_name)

    def _forbid_custom(path, device, **kw):
        raise AssertionError(f"CWD file {path!r} hijacked {engine_name!r} into CustomModelAdapter")

    monkeypatch.setattr(model_factory, "CustomModelAdapter", _forbid_custom)
    ModelFactory.clear_cache()
    with pytest.raises(DependencyError):
        ModelFactory.create(engine_name, device=torch.device("cpu"), use_cache=False)


def test_explicit_relative_or_absolute_path_can_still_select_local_file_named_aimnet2(
    tmp_path, monkeypatch
):
    """Explicit ./aimnet2 or /abs/aimnet2 is an intentional local path opt-in."""
    monkeypatch.chdir(tmp_path)
    local_file = tmp_path / "aimnet2"
    local_file.write_bytes(b"placeholder")

    assert preflight.classify_engine("./aimnet2") == preflight.EngineSpec(
        "custom_path", "./aimnet2"
    )
    assert preflight.classify_engine(str(local_file)) == preflight.EngineSpec(
        "custom_path", str(local_file)
    )


def test_directories_never_match_as_custom_nnp_in_classify_or_factory(tmp_path, monkeypatch):
    """Path.exists() matched directories; classify_engine and ModelFactory must reject them."""
    monkeypatch.chdir(tmp_path)
    subdir = tmp_path / "not_a_model_dir"
    subdir.mkdir()

    for target in ("not_a_model_dir", "./not_a_model_dir", str(subdir)):
        with pytest.raises(ConfigurationError):
            preflight.classify_engine(target)
        with pytest.raises(ConfigurationError):
            ModelFactory.create(target, device=torch.device("cpu"), use_cache=False)


def test_preflight_model_does_not_skip_when_cwd_has_resolved_key_file_or_dir(tmp_path, monkeypatch):
    """A CWD file/dir named ``aimnet2-wb97m-d3_0`` must not make preflight_model('AIMNET')
    return early without validating the cache."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "aimnet2-wb97m-d3_0").write_bytes(b"decoy")
    empty_cache = tmp_path / "empty_cache"
    empty_cache.mkdir()
    monkeypatch.setenv("AIMNET_CACHE_DIR", str(empty_cache))

    with pytest.raises(ModelLoadError):
        preflight.preflight_model("AIMNET", offline=True)
