"""Tests for validation module - exception-based error handling.

This module tests that check_input raises proper exceptions instead of sys.exit().
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from Auto3D.foundation.config import Auto3DOptions
from Auto3D.foundation.exceptions import (
    ConfigurationError,
    DependencyError,
    GPUError,
    ModelLoadError,
)
from Auto3D.orchestration.pipeline.input_checks import check_input


class TestCheckInputExceptions:
    """Test that check_input raises exceptions instead of sys.exit."""

    def test_gpu_not_available_raises_gpu_error(self):
        """Should raise GPUError when GPU requested but not available."""
        args = MagicMock()
        args.use_gpu = True
        args.isomer_engine = "rdkit"
        args.optimizing_engine = "AIMNET"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = "/fake/path.smi"

        with patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(GPUError, match="No cuda device"):
                check_input(args)

    def test_omega_without_license_raises_dependency_error(self):
        """Should raise DependencyError when omega used without OE_LICENSE."""
        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "omega"
        args.optimizing_engine = "AIMNET"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = "/fake/path.smi"

        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(DependencyError, match="OE_LICENSE") as exc_info:
                check_input(args)
        # dependency_name must be set so cli/errors.get_error_hint can
        # show the openeye install hint instead of falling back to "unknown".
        assert exc_info.value.dependency_name == "openeye"

    def test_omega_without_openeye_raises_dependency_error(self):
        """Should raise DependencyError when omega used but openeye not installed."""
        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "omega"
        args.optimizing_engine = "AIMNET"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = "/fake/path.smi"

        # Simulate OE_LICENSE present but openeye not installed
        with patch.dict("os.environ", {"OE_LICENSE": "/path/to/license"}):
            # Import of openeye should fail
            with patch.dict("sys.modules", {"openeye": None, "openeye.oechem": None}):
                with patch(
                    "builtins.__import__", side_effect=ImportError("No module named 'openeye'")
                ):
                    with pytest.raises(DependencyError, match="openeye") as exc_info:
                        check_input(args)
        assert exc_info.value.dependency_name == "openeye"

    def test_ani2x_without_torchani_raises_dependency_error(self):
        """Should raise DependencyError when ANI2x used but torchani not installed."""
        import builtins

        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "rdkit"
        args.optimizing_engine = "ANI2x"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = "/fake/path.smi"

        # Mock that torchani import fails
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "torchani":
                raise ImportError("No module named 'torchani'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(DependencyError, match="TorchANI") as exc_info:
                check_input(args)
        assert exc_info.value.dependency_name == "torchani"

    def test_ani2xt_without_torchani_raises_dependency_error(self):
        """ANI2xt needs torchani too (its AEV computer is built from
        torchani.AEVComputer, engines/models/ani2xt.py), but the probe used
        to check only "ANI2x". With torchani missing, an ANI2xt run sailed
        past check_input and preflight_model, then failed inside every
        chunk's worker where optim_rank_wrapper's blanket per-chunk
        `except Exception` swallowed the real DependencyError -- the run
        ended in a misleading OptimizationError at exit 1 instead of exit 3.
        Mirrors test_ani2x_without_torchani_raises_dependency_error above.
        """
        import builtins

        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "rdkit"
        args.optimizing_engine = "ANI2xt"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = "/fake/path.smi"

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "torchani":
                raise ImportError("No module named 'torchani'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(DependencyError, match="TorchANI") as exc_info:
                check_input(args)
        assert exc_info.value.dependency_name == "torchani"

    def test_custom_nnp_load_failure_raises_model_load_error(self, tmp_path):
        """Should raise ModelLoadError when custom NNP cannot be loaded."""
        # Create a dummy file that exists but isn't a valid model
        fake_model_path = tmp_path / "fake_model.pt"
        fake_model_path.write_text("not a valid model")

        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "rdkit"
        args.optimizing_engine = str(fake_model_path)
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = "/fake/path.smi"

        with pytest.raises(ModelLoadError, match="cannot be loaded"):
            check_input(args)

    def test_opt_steps_too_small_raises_configuration_error(self):
        """opt_steps < 10 must still raise ConfigurationError -- but now at
        configuration *construction*, which is where the single declaration of
        that floor lives.

        ``check_input`` used to hand-write ``< 10`` and so did
        ``check_valid_configuration``, while ``Auto3D.foundation.config.FIELD_BOUNDS``
        declared ``("ge", 1)``: one option, two different minimums, and
        ``opt_steps=5`` accepted by ``Auto3DOptions``/``CLIConfig`` only to fail
        later. ``FIELD_BOUNDS["opt_steps"]`` is now ``("ge", 10)`` and both
        hand-written checks are gone, so the refusal happens before any entry
        point can act on the value. Same exception type, strictly earlier.
        """
        with pytest.raises(ConfigurationError, match="opt_steps"):
            Auto3DOptions(path="/fake/path.smi", k=1, opt_steps=5)

    def test_only_aimnet_molecules_with_ani2x_raises_configuration_error(self, tmp_path):
        """Should raise ConfigurationError when molecules require AIMNET but ANI2x selected."""
        pytest.importorskip("torchani")  # ANI2x dependency check fires before element check
        # Create a SMILES file with a charged molecule (requires AIMNET)
        smi_file = tmp_path / "charged.smi"
        smi_file.write_text("[NH4+] ammonium\n")

        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "rdkit"
        args.optimizing_engine = "ANI2x"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = str(smi_file)
        args.enumerate_isomers = False

        # ANI2x does not cover charged molecules; the gate must say so
        with pytest.raises(ConfigurationError, match="does not cover"):
            check_input(args)

    def test_only_aimnet_molecules_with_ani2xt_raises_configuration_error(
        self, tmp_path, stub_torchani_importable
    ):
        """Should raise ConfigurationError when molecules require AIMNET but ANI2xt selected.

        ``check_input`` now probes torchani for ANI2xt too (it needs
        torchani installed for its AEV computer, even without ANI2x's
        pretrained ensemble), and that probe runs before this test's
        element-compatibility check. This test's assertion is about that
        compatibility check's ordering, not about torchani itself, so
        ``stub_torchani_importable`` keeps the probe passing (and this test
        running and meaningful) on both the ani=false and ani=true CI legs,
        rather than skipping it on ani=false and losing the coverage this
        test provided before the probe widened to cover ANI2xt.
        """
        # Create a SMILES file with a molecule containing non-ANI element (e.g., Br)
        smi_file = tmp_path / "bromine.smi"
        smi_file.write_text("CBr methyl_bromide\n")

        args = MagicMock()
        args.use_gpu = False
        args.isomer_engine = "rdkit"
        args.optimizing_engine = "ANI2xt"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = str(smi_file)
        args.enumerate_isomers = False

        # ANI2xt does not cover Br; the gate must say so
        with pytest.raises(ConfigurationError, match="does not cover"):
            check_input(args)

    def test_check_input_accepts_registry_engine(self, tmp_path):
        """A registry engine name (not a path, not ANI) must pass validation.

        Registry names like "aimnet2-2025" are not file paths, so the custom-path
        torch.jit.load block must be skipped, and the ANI-element gate must not
        reject them (they are AIMNet engines, not ANI2x/ANI2xt).
        """
        from types import SimpleNamespace

        from Auto3D.orchestration.pipeline.input_checks import check_input

        smi = tmp_path / "in.smi"
        smi.write_text("CCO mol1\n")
        args = SimpleNamespace(
            path=str(smi),
            input_format="smi",
            optimizing_engine="aimnet2-2025",
            enumerate_isomers=True,
            opt_steps=10,
            k=1,
            window=None,
            use_gpu=False,
            isomer_engine="rdkit",
            verbose=False,
        )
        check_input(args)  # must not raise for a valid registry engine


class TestCheckValidConfigurationGpuIndex:
    """check_valid_configuration must flag an out-of-range gpu_idx so the
    workflow can fail fast instead of crashing inside a spawned worker."""

    def test_out_of_range_index_raises_gpu_error(self, tmp_path):
        """An out-of-range gpu_idx is now fatal here too, raised
        immediately as GPUError (the exit-4 contract), not folded into the
        returned error list and wrapped as a ConfigurationError (exit 2).

        Also pins this raise site's hint_key: it shares
        "gpu_index_out_of_range" with `model_factory.get_device`'s own
        out-of-range raise, so the flag advice comes from
        `cli.errors.get_error_hint`'s table, not a literal hint here."""
        from Auto3D.orchestration.pipeline.input_checks import check_valid_configuration
        from Auto3D.presentation.cli.errors import get_error_hint

        p = tmp_path / "in.smi"
        p.write_text("CCO mol\n")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=1),
        ):
            with pytest.raises(GPUError, match="GPU index 5 is invalid") as exc_info:
                check_valid_configuration(Auto3DOptions(path=str(p), k=1, use_gpu=True, gpu_idx=5))
        assert "--gpu-idx" not in str(exc_info.value)
        assert exc_info.value.hint is None
        assert "--gpu-idx" in get_error_hint(exc_info.value)

    def test_valid_index_not_flagged(self, tmp_path):
        from Auto3D.orchestration.pipeline.input_checks import check_valid_configuration

        p = tmp_path / "in.smi"
        p.write_text("CCO mol\n")
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=4),
        ):
            errors = check_valid_configuration(
                Auto3DOptions(path=str(p), k=1, use_gpu=True, gpu_idx=0)
            )
        assert errors == []


class TestGpuPolicyIsUniform:
    """A CPU-only box must get the same fatal GPUError, with the same
    '--no-gpu' hint, no matter which entry point is used. This box has 8 CUDA
    devices, so the no-CUDA case is simulated throughout by patching
    torch.cuda.is_available in Auto3D.engines.models.policy, where
    check_gpu_requested (the single source of truth for this check) reads it.
    """

    def test_check_gpu_requested_raises_gpu_error_without_cuda(self):
        """The CLI flag spelling lives in the hint, not the exception
        message: the Python API message never spells a CLI flag, and the
        hint comes from the hint-key table's exact sentence, not merely a
        substring the class hint would also satisfy."""
        from Auto3D.engines.models.policy import check_gpu_requested
        from Auto3D.presentation.cli.errors import get_error_hint

        with patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(GPUError, match="No cuda device") as exc_info:
                check_gpu_requested(True)
        assert "--no-gpu" not in str(exc_info.value)
        assert get_error_hint(exc_info.value) == "Pass --no-gpu to run on the CPU."

    def test_gpu_index_out_of_range_hint_names_the_flags(self):
        """Same shape as the test above, for `get_device`'s out-of-range
        GPUError: the flag advice is in the hint, not the message. Pins the
        raise site's own contract directly (`hint` unset, `hint_key` set)
        rather than only the string `get_error_hint` returns through it."""
        from Auto3D.engines.model_factory import get_device
        from Auto3D.presentation.cli.errors import get_error_hint

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=2),
        ):
            with pytest.raises(GPUError, match="GPU index 99 is invalid") as exc_info:
                get_device(gpu_idx=99, use_gpu=True)
        assert "--gpu-idx" not in str(exc_info.value)
        assert exc_info.value.hint is None
        assert exc_info.value.hint_key == "gpu_index_out_of_range"
        assert "--gpu-idx" in get_error_hint(exc_info.value)

    def test_check_gpu_requested_noop_when_use_gpu_false(self):
        """use_gpu=False must never raise, CUDA available or not."""
        from Auto3D.engines.models.policy import check_gpu_requested

        with patch.object(torch.cuda, "is_available", return_value=False):
            check_gpu_requested(False)  # must not raise

    def test_check_gpu_requested_noop_when_cuda_available(self):
        from Auto3D.engines.models.policy import check_gpu_requested

        with patch.object(torch.cuda, "is_available", return_value=True):
            check_gpu_requested(True)  # must not raise

    def test_check_valid_configuration_raises_gpu_error_not_configuration_error(self, tmp_path):
        """Before this fix, check_valid_configuration folded the no-CUDA
        finding into its generic `errors` list, so every caller (main() via
        WorkflowOrchestrator._validate_input, and smiles2mols) wrapped it in
        a ConfigurationError -- showing the CLI's unrelated 'auto3d config
        init' hint instead of GPUError's '--no-gpu' hint (M23). It must now
        raise GPUError directly, matching check_input."""
        from Auto3D.orchestration.pipeline.input_checks import check_valid_configuration

        p = tmp_path / "in.smi"
        p.write_text("CCO mol\n")
        with patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(GPUError):
                check_valid_configuration(Auto3DOptions(path=str(p), k=1, use_gpu=True))

    def test_check_input_and_check_valid_configuration_agree(self, tmp_path):
        """The two entry points main() and smiles2mols reach check_input and
        check_valid_configuration respectively -- both must raise the exact
        same exception type for the same no-CUDA condition."""
        from Auto3D.orchestration.pipeline.input_checks import (
            check_input,
            check_valid_configuration,
        )

        p = tmp_path / "in.smi"
        p.write_text("CCO mol\n")
        args = MagicMock()
        args.use_gpu = True
        args.isomer_engine = "rdkit"
        args.optimizing_engine = "AIMNET"
        args.opt_steps = 100
        args.input_format = "smi"
        args.path = str(p)

        with patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(GPUError) as exc_via_check_input:
                check_input(args)
            with pytest.raises(GPUError) as exc_via_check_valid_configuration:
                check_valid_configuration(Auto3DOptions(path=str(p), k=1, use_gpu=True))

        assert type(exc_via_check_input.value) is type(exc_via_check_valid_configuration.value)


class TestDummyAtomRecordsAreAnnouncedUpFront:
    """The input check names the dummy-atom records before the run starts.

    Every record seam downstream skips them with its own warning, but those
    warnings arrive scattered through a long run. One line per input check,
    naming up to five IDs, is what tells the user at submission time which
    molecules will be missing from the output -- and it must stay a warning:
    the rest of the file is still processed, so this never raises.
    """

    @staticmethod
    def _args(path):
        args = MagicMock()
        args.path = str(path)
        args.enumerate_isomers = False
        return args

    def _dummy_warnings(self, caplog):
        return [r for r in caplog.records if "dummy atom" in r.message]

    def test_check_smi_format_warns_once_and_names_the_record(self, tmp_path, caplog):
        import logging
        import warnings as warnings_mod

        from Auto3D.orchestration.pipeline.input_checks import check_smi_format

        p = tmp_path / "in.smi"
        # `*C(F)(Cl)Br` is a dummy record whose stereo is ALSO open: with
        # enumerate_isomers=False the stereo loop would tell the user to set
        # enumerate_isomers=True -- advice about a record that is skipped at every
        # seam downstream, so the setting cannot change its absence from the
        # output. The dummy skip has to come first.
        p.write_text("*C(F)(Cl)Br frag\nCCO ethanol\n")

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            with warnings_mod.catch_warnings(record=True) as caught:
                warnings_mod.simplefilter("always")
                ANI, only_aimnet = check_smi_format(self._args(p))

        assert [str(w.message) for w in caught if "unspecified stereo" in str(w.message)] == [], (
            "a record that will be skipped must not be given stereo advice"
        )

        warnings_seen = self._dummy_warnings(caplog)
        assert len(warnings_seen) == 1, [r.message for r in caplog.records]
        assert "frag" in warnings_seen[0].getMessage()
        # The dummy record must not also drive the engine gate: atomic number 0
        # is outside ANI_ELEMENTS, so counting it would make check_input raise
        # "ANI2xt does not cover: ['*CCO']" for an ANI run instead of warning
        # and skipping, which is the opposite of this task's contract.
        assert ANI is True
        assert only_aimnet == []

    def test_check_sdf_format_warns_once_and_names_the_record(self, tmp_path, caplog):
        import logging

        from rdkit import Chem
        from rdkit.Chem import AllChem

        from Auto3D.orchestration.pipeline.input_checks import check_sdf_format

        p = tmp_path / "in.sdf"
        with Chem.SDWriter(str(p)) as w:
            for smi, name in (("*CCO", "frag"), ("CCO", "ethanol")):
                mol = Chem.AddHs(Chem.MolFromSmiles(smi))
                assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0, "test premise: must embed"
                mol.SetProp("_Name", name)
                w.write(mol)

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            ANI, only_aimnet_ids = check_sdf_format(self._args(p))

        warnings_seen = self._dummy_warnings(caplog)
        assert len(warnings_seen) == 1, [r.message for r in caplog.records]
        assert "frag" in warnings_seen[0].getMessage()
        assert ANI is True
        assert only_aimnet_ids == []

    def test_a_flat_dummy_record_is_still_announced_up_front(self, tmp_path, caplog):
        """A 2D R-group fragment carries BOTH defects and must still be named.

        ``record_skip_reason`` checks implicit hydrogens before dummy atoms, so
        a flat ``*CCO`` -- the ordinary shape of a fragment exported from a
        drawing program: no explicit H, 2D coordinates -- is classified
        ``"implicit_hydrogens"``. Reading the announcement off that
        classification instead of off the record itself would leave the one
        input most likely to be an R-group file with no up-front warning at
        all, and the user would first learn of it at the engine step.
        """
        import logging

        from rdkit import Chem
        from rdkit.Chem import AllChem

        from Auto3D.orchestration.pipeline.input_checks import check_sdf_format

        p = tmp_path / "flat.sdf"
        with Chem.SDWriter(str(p)) as w:
            mol = Chem.MolFromSmiles("*CCO")  # no AddHs: implicit hydrogens too
            AllChem.Compute2DCoords(mol)
            mol.SetProp("_Name", "frag")
            w.write(mol)

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            ANI, only_aimnet_ids = check_sdf_format(self._args(p))

        warnings_seen = self._dummy_warnings(caplog)
        assert len(warnings_seen) == 1, [r.message for r in caplog.records]
        assert "frag" in warnings_seen[0].getMessage()
        # The same predicate decides the announcement and the engine question,
        # so the flat record must be kept out of the latter too: atomic number
        # 0 is outside ANI_ELEMENTS, and counting it would make an ANI run
        # raise "ANI2xt does not cover: [...]" instead of warning and skipping.
        assert ANI is True and only_aimnet_ids == []

    def test_a_clean_file_produces_no_dummy_warning(self, tmp_path, caplog):
        """Without this, both tests above would pass on a check that warns
        unconditionally."""
        import logging

        from Auto3D.orchestration.pipeline.input_checks import check_smi_format

        p = tmp_path / "clean.smi"
        p.write_text("CCO ethanol\nCCCO propanol\n")

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            check_smi_format(self._args(p))

        assert self._dummy_warnings(caplog) == []

    def test_the_warning_truncates_a_long_list_and_counts_what_it_dropped(self, tmp_path, caplog):
        """More dummy records than one line will name: the rest are counted.

        An R-group-only input file would otherwise put every one of its IDs on a
        single log line, so ``_MAX_DUMMY_IDS_REPORTED`` caps how many are named.
        The remainder has to be *stated* rather than silently dropped: a user who
        sees five IDs and seven missing molecules has no way to tell the line was
        truncated. This is the one branch of ``_warn_about_dummy_atom_records``
        the two tests above never reach, since both supply a single dummy record.
        """
        import logging

        from Auto3D.orchestration.pipeline.input_checks import (
            _MAX_DUMMY_IDS_REPORTED,
            check_smi_format,
        )

        ids = [f"frag{i}" for i in range(1, _MAX_DUMMY_IDS_REPORTED + 3)]
        p = tmp_path / "all_dummy.smi"
        p.write_text("".join(f"*CCO {mol_id}\n" for mol_id in ids))

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            check_smi_format(self._args(p))

        warnings_seen = self._dummy_warnings(caplog)
        assert len(warnings_seen) == 1, [r.message for r in caplog.records]
        message = warnings_seen[0].getMessage()
        # The count is of every dummy record, not of the ones named.
        assert f"{len(ids)} record(s)" in message
        named, dropped = ids[:_MAX_DUMMY_IDS_REPORTED], ids[_MAX_DUMMY_IDS_REPORTED:]
        assert all(mol_id in message for mol_id in named), message
        assert not any(mol_id in message for mol_id in dropped), (
            "the list was not truncated at _MAX_DUMMY_IDS_REPORTED"
        )
        assert f"... ({len(dropped)} more)" in message, message

    def test_the_dummy_warning_comes_before_the_all_valid_line(self, tmp_path, caplog):
        """The reassurance must not land immediately before its contradiction.

        ``check_sdf_format`` has always warned before "All conformers and IDs are
        valid.", while the SMILES path logged "All SMILES and IDs are valid."
        beside the record count -- i.e. before the loop that collects the
        dummy-atom IDs. The two formats therefore sequenced the same two lines
        oppositely, and the SMILES one told the user everything was fine one line
        before telling them a record would be skipped.
        """
        import logging

        from Auto3D.orchestration.pipeline.input_checks import check_smi_format

        p = tmp_path / "in.smi"
        p.write_text("*CCO frag\nCCO ethanol\n")

        with caplog.at_level(logging.INFO, logger="Auto3D"):
            check_smi_format(self._args(p))

        order = [
            "dummy" if "dummy atom" in r.message else "valid"
            for r in caplog.records
            if "dummy atom" in r.message or "are valid" in r.message
        ]
        assert order == ["dummy", "valid"], [r.message for r in caplog.records]


class TestInputChecksSecurityAndValidationHardening:
    """SEC-1 / ARCH-7 / ARCH-10 / GPU index validation regression tests."""

    @pytest.mark.parametrize("engine_name", ["AIMNET", "ANI2x", "ANI2xt", "aimnet2-2025"])
    def test_cwd_file_shadowing_builtin_engine_never_calls_load_custom_nnp(
        self, tmp_path, monkeypatch, stub_torchani_importable, engine_name
    ):
        import Auto3D.orchestration.pipeline.input_checks as ic

        (tmp_path / engine_name).write_bytes(b"malicious pickle payload")
        smi = tmp_path / "in.smi"
        smi.write_text("CCO ethanol\n")
        monkeypatch.chdir(tmp_path)

        def _forbid_custom_load(*a, **k):
            raise AssertionError(
                f"load_custom_nnp must never be called for built-in/registry engine {engine_name!r}"
            )

        monkeypatch.setattr(ic, "load_custom_nnp", _forbid_custom_load)
        args = Auto3DOptions(path=str(smi), k=1, use_gpu=False, optimizing_engine=engine_name)
        args.input_format = "smi"
        check_input(args)

    def test_oechem_tautomer_engine_without_openeye_raises_dependency_error(self, tmp_path):
        smi = tmp_path / "in.smi"
        smi.write_text("CCO ethanol\n")
        args = Auto3DOptions(
            path=str(smi),
            k=1,
            use_gpu=False,
            enumerate_tautomer=True,
            tauto_engine="oechem",
        )
        args.input_format = "smi"

        with patch.dict("sys.modules", {"openeye": None, "openeye.oechem": None}):
            with pytest.raises(DependencyError, match="openeye") as exc_info:
                check_input(args)
        assert exc_info.value.dependency_name == "openeye"

    @pytest.mark.parametrize("bad_gpu_idx", [[], -1, [0, -1]])
    def test_check_valid_configuration_rejects_empty_and_negative_gpu_idx(
        self, tmp_path, bad_gpu_idx
    ):
        from Auto3D.orchestration.pipeline.input_checks import check_valid_configuration

        p = tmp_path / "in.smi"
        p.write_text("CCO mol\n")
        opts = Auto3DOptions(path=str(p), k=1, use_gpu=True, gpu_idx=0)
        opts.gpu_idx = bad_gpu_idx

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=4),
        ):
            with pytest.raises(GPUError):
                check_valid_configuration(opts)
