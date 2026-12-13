"""Tests for Auto3D.domain.id_mapping module (encode_ids / decode_ids)."""

from pathlib import Path

import pytest
from rdkit import Chem  # noqa: F401  (several tests import it locally too)

from Auto3D.domain.id_mapping import decode_ids, encode_ids
from Auto3D.foundation.utils.sdf_io import iter_conformer_records

# Get the test files directory
TEST_DIR = Path(__file__).parent
FILES_DIR = TEST_DIR / "files"


class TestEncodeIdsSmiDenseIndex:
    """encode_ids must use a dense, gap-free index for .smi inputs."""

    def test_blank_lines_do_not_create_index_gaps(self, tmp_path):
        smi = tmp_path / "in.smi"
        # Blank lines interspersed: the old code used the file line number as the
        # index, leaving gaps. The dense record counter must yield 0,1,2.
        smi.write_text("CCO a\n\nCCC b\n\n\nCCCC c\n")

        new_path, mapping = encode_ids(str(smi))

        assert sorted(mapping.values()) == [0, 1, 2]
        ids = [line.split()[1] for line in Path(new_path).read_text().strip().split("\n")]
        assert ids == ["0", "1", "2"]


class TestEncodeDecodeIds:
    """Tests for encode_ids and decode_ids functions."""

    def test_encode_smi_file(self, tmp_path):
        """Test encoding IDs in a SMILES file."""
        input_file = tmp_path / "input.smi"
        input_file.write_text("CCO mol_alpha\nCC mol_beta\nCCC mol_gamma\n")

        new_path, mapping = encode_ids(str(input_file))

        assert mapping == {"mol_alpha": 0, "mol_beta": 1, "mol_gamma": 2}
        assert Path(new_path).name == "input_encoded.smi"

        # Check encoded file content
        content = Path(new_path).read_text()
        assert "CCO 0" in content
        assert "CC 1" in content
        assert "CCC 2" in content

    def test_encode_accepts_an_uppercase_extension(self, tmp_path):
        """A chemically valid ``mols.SMI`` must not be refused the way
        an unsupported extension is; the check is case-insensitive."""
        input_file = tmp_path / "input.SMI"
        input_file.write_text("CCO mol_alpha\n")

        new_path, mapping = encode_ids(str(input_file))

        assert mapping == {"mol_alpha": 0}
        assert "CCO 0" in Path(new_path).read_text()

    def test_encode_sdf_file(self):
        """Test encoding IDs in an SDF file."""
        sdf_path = str(FILES_DIR / "example.sdf")

        new_path, mapping = encode_ids(sdf_path)

        assert "mol1" in mapping
        assert "mol2" in mapping
        assert mapping["mol1"] == 0
        assert mapping["mol2"] == 1

        # Clean up
        Path(new_path).unlink(missing_ok=True)

    def test_encode_invalid_extension_raises(self, tmp_path):
        """An unsupported extension raises FileFormatError, not a bare ValueError."""
        from Auto3D.foundation.exceptions import FileFormatError

        input_file = tmp_path / "input.xyz"
        input_file.write_text("invalid")

        with pytest.raises(FileFormatError, match="smi or sdf"):
            encode_ids(str(input_file))

    def test_encode_skips_blank_lines(self, tmp_path):
        """Test that blank lines in SMILES file are skipped."""
        input_file = tmp_path / "input.smi"
        input_file.write_text("CCO mol1\n\n   \nCC mol2\n")

        new_path, mapping = encode_ids(str(input_file))

        # mapping indices may not be sequential if blank lines are in between
        assert len(mapping) == 2

        # Clean up
        Path(new_path).unlink(missing_ok=True)

    def test_encode_ids_rejects_duplicate_ids(self, tmp_path):
        """Duplicate molecule IDs in a .smi file are rejected up front."""
        from Auto3D.foundation.exceptions import InputValidationError

        p = tmp_path / "dup.smi"
        p.write_text("CCO mol1\nCCC mol1\n")
        with pytest.raises(InputValidationError, match="[Dd]uplicate"):
            encode_ids(str(p))

    def test_encode_ids_rejects_missing_id(self, tmp_path):
        """A .smi row without a whitespace-separated ID is rejected."""
        from Auto3D.foundation.exceptions import InputValidationError

        p = tmp_path / "noid.smi"
        p.write_text("CCO\n")  # no whitespace-separated ID
        with pytest.raises(InputValidationError, match="ID"):
            encode_ids(str(p))

    def test_encode_ids_roundtrip_unique(self, tmp_path):
        """Unique IDs encode cleanly and appear in the mapping."""
        p = tmp_path / "ok.smi"
        p.write_text("CCO a\nCCC b\n")
        _, mapping = encode_ids(str(p))
        assert set(mapping) == {"a", "b"}

    def test_encode_ids_rejects_blank_sdf_name(self, tmp_path):
        """A molecule with a blank _Name in a .sdf file is rejected."""
        from rdkit.Chem import AllChem

        from Auto3D.foundation.exceptions import InputValidationError

        sdf = tmp_path / "blank.sdf"
        with Chem.SDWriter(str(sdf)) as w:
            m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", "")  # blank name
            w.write(m)
        with pytest.raises(InputValidationError):
            encode_ids(str(sdf))

    def test_encode_ids_refuses_to_overwrite_an_existing_file(self, tmp_path):
        """The `<stem>_encoded.<ext>` name belongs to the user until proven
        otherwise.

        The name is derived from the input, so `mols_encoded.smi` beside
        `mols.smi` is an ordinary thing for a user to own -- and this function
        used to open it for writing without a word. `WorkflowOrchestrator`
        now redirects the encoded copy into its own job directory (see
        `out_dir` below), but this check keeps the guarantee attached to the
        function itself, so a caller taking the default location cannot
        reintroduce the defect.

        The refusal now comes from the shared
        `Auto3D.foundation.utils.output_guard.check_output_overwrite` (hence the
        "already exists" wording) rather than a bespoke message here, so
        `encode_ids`, `decode_ids` and `tautomer.select_tautomers` state the
        same policy the same way -- and `overwrite=True` can lift it, which the
        unconditional refusal this replaced offered no way to do.
        `tests/test_output_overwrite_gates.py` covers both directions.
        """
        from Auto3D.foundation.exceptions import ConfigurationError

        p = tmp_path / "mols.smi"
        p.write_text("CCO a\n")
        users_file = tmp_path / "mols_encoded.smi"
        users_file.write_bytes(b"IRREPLACEABLE USER DATA\n")

        with pytest.raises(ConfigurationError, match="already exists"):
            encode_ids(str(p))

        assert users_file.read_bytes() == b"IRREPLACEABLE USER DATA\n"

    def test_encode_ids_writes_into_out_dir_when_given_one(self, tmp_path):
        """`out_dir` moves the encoded copy somewhere the caller owns.

        This is how the run pipeline avoids the collision above entirely: it
        passes the job directory it just created. The file name is unchanged,
        only its directory -- downstream code (`_setup_job_directory`,
        `decode_ids`) parses that name.
        """
        p = tmp_path / "mols.smi"
        p.write_text("CCO a\nCCC b\n")
        staging = tmp_path / "staging"
        staging.mkdir()

        new_path, mapping = encode_ids(str(p), out_dir=staging)

        assert Path(new_path).parent == staging
        assert Path(new_path).name == "mols_encoded.smi"
        assert mapping == {"a": 0, "b": 1}
        assert not (tmp_path / "mols_encoded.smi").exists()


class TestNoneMolHardening:
    """A None record yielded by SDMolSupplier must not crash decode_ids."""

    def test_decode_ids_skips_none_records(self, tmp_path, monkeypatch):
        """decode_ids must skip None records without raising."""

        from rdkit.Chem import AllChem

        import Auto3D.domain.id_mapping as id_mapping

        valid = Chem.AddHs(Chem.MolFromSmiles("C"))
        AllChem.EmbedMolecule(valid, randomSeed=1)
        valid.SetProp("_Name", "0")
        valid.SetProp("ID", "0_conf1")

        monkeypatch.setattr(id_mapping.Chem, "SDMolSupplier", lambda *a, **k: [valid, None])

        # decode_ids expects a stem with at least two underscore parts.
        sdf = tmp_path / "mols_3d_encoded.sdf"
        sdf.write_text("placeholder")

        out = decode_ids(str(sdf), {"mol_a": 0})
        # Only the valid record is written; no AttributeError on the None.
        # count_sdf is gone; iter_conformer_records is the
        # production-equivalent reader (the same monkeypatched
        # SDMolSupplier backs this call too, like count_sdf's did).
        written = len(list(iter_conformer_records(out)))
        assert written == 1


class TestEncodeDecodeHardening:
    """ARCH-3, ARCH-8, and THERMO-8 regressions for id_mapping."""

    def test_encode_sdf_uses_dense_counter_when_unparseable_records_exist(
        self, tmp_path, monkeypatch
    ):
        """THERMO-8: SDF branch uses a dense counter incremented only for
        parseable molecules, matching the .smi branch."""
        from rdkit.Chem import AllChem

        import Auto3D.domain.id_mapping as id_mapping

        def _mol(name: str):
            m = Chem.AddHs(Chem.MolFromSmiles("C"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", name)
            return m

        m_a = _mol("mol_a")
        m_b = _mol("mol_b")
        monkeypatch.setattr(id_mapping.Chem, "SDMolSupplier", lambda *a, **k: [m_a, None, m_b])

        src = tmp_path / "in.sdf"
        src.write_text("placeholder")

        new_path, mapping = encode_ids(str(src))
        assert mapping == {"mol_a": 0, "mol_b": 1}

        # Restore real supplier to inspect written file
        monkeypatch.undo()
        written = [m.GetProp("_Name") for m in Chem.SDMolSupplier(new_path, removeHs=False) if m]
        assert written == ["0", "1"]

    @pytest.mark.parametrize(
        ("input_name", "expected_output_name"),
        [
            ("encoded_3d.sdf", "encoded_out.sdf"),
            ("mols_encoded_3d.sdf", "mols_out.sdf"),
            ("mols_encoded_out.sdf", "mols_out.sdf"),
            ("mols_3d_encoded.sdf", "mols_out.sdf"),
            ("mols_3d.sdf", "mols_out.sdf"),
            ("plain.sdf", "plain_out.sdf"),
            ("_3d.sdf", "_3d_out.sdf"),
        ],
    )
    def test_decode_ids_stem_slicing_never_produces_empty_stem(
        self, tmp_path, input_name, expected_output_name
    ):
        """ARCH-8: explicit suffix stripping avoids turning 'encoded_3d.sdf' into '_out.sdf'."""
        from rdkit.Chem import AllChem

        sdf = tmp_path / input_name
        with Chem.SDWriter(str(sdf)) as w:
            m = Chem.AddHs(Chem.MolFromSmiles("C"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", "0")
            m.SetProp("ID", "0_0")
            w.write(m)

        out = decode_ids(str(sdf), {"mol_a": 0})
        assert Path(out).name == expected_output_name
        assert not Path(out).name.startswith("_out.")

    def test_decode_ids_handles_missing_id_property_without_keyerror(self, tmp_path, caplog):
        """ARCH-8: missing 'ID' property falls back cleanly instead of bare RDKit KeyError."""
        import logging

        from rdkit.Chem import AllChem

        sdf = tmp_path / "mols_encoded_3d.sdf"
        with Chem.SDWriter(str(sdf)) as w:
            m = Chem.AddHs(Chem.MolFromSmiles("C"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", "0")
            # Deliberately omit the 'ID' property.
            w.write(m)

        with caplog.at_level(logging.WARNING, logger="Auto3D.domain.id_mapping"):
            out = decode_ids(str(sdf), {"mol_a": 0})

        mols = [m for m in Chem.SDMolSupplier(out, removeHs=False) if m is not None]
        assert len(mols) == 1
        assert mols[0].GetProp("_Name") == "mol_a"
        assert mols[0].GetProp("ID") == "mol_a"
        assert any("ID" in r.message for r in caplog.records)

    def test_encode_and_decode_close_suppliers_via_context_manager(self, tmp_path, monkeypatch):
        """ARCH-8: both encode_ids (SDF) and decode_ids exit SDMolSupplier."""
        from rdkit.Chem import AllChem

        import Auto3D.domain.id_mapping as id_mapping

        exits: list[str] = []

        def _make_enc_mol():
            m = Chem.AddHs(Chem.MolFromSmiles("C"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", "mol_a")
            return m

        def _make_dec_mol():
            m = Chem.AddHs(Chem.MolFromSmiles("C"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", "0")
            m.SetProp("ID", "0_0")
            return m

        class _TrackingSupplier:
            def __init__(self, path, *a, **k):
                self._path = str(path)
                self._items = [_make_dec_mol() if "encoded_3d" in self._path else _make_enc_mol()]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                exits.append(self._path)
                return False

            def __iter__(self):
                return iter(self._items)

        monkeypatch.setattr(id_mapping.Chem, "SDMolSupplier", _TrackingSupplier)

        src = tmp_path / "src.sdf"
        src.write_text("p")
        encode_ids(str(src))
        assert exits == [str(src)]

        exits.clear()
        dec = tmp_path / "mols_encoded_3d.sdf"
        dec.write_text("p")
        decode_ids(str(dec), {"mol_a": 0})
        assert exits == [str(dec)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
