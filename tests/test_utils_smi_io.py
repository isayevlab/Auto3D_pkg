"""Tests for Auto3D.foundation.utils.smi_io module."""

from pathlib import Path

import pytest
from rdkit import Chem  # noqa: F401  (kept for parity with the sibling io tests)

from Auto3D.foundation.utils.smi_io import (
    combine_smi,
    hash_enumerated_smi_IDs,
    hash_taut_smi,
    iter_smi_records,
    smiles2smi,
    strip_taut_suffix,
    write_smi_records,
)

# Get the test files directory
TEST_DIR = Path(__file__).parent
FILES_DIR = TEST_DIR / "files"


class TestSmiles2Smi:
    """Tests for smiles2smi function."""

    def test_creates_file_with_inchikeys(self, tmp_path):
        """smiles2smi should create a .smi file with SMILES and InChIKey IDs."""
        smiles = ["CCO", "CCC"]
        output = tmp_path / "test.smi"

        result = smiles2smi(smiles, str(output))

        assert result == str(output)
        assert output.exists()
        content = output.read_text()
        lines = content.strip().split("\n")
        assert len(lines) == 2
        # Each line should have SMILES and InChIKey
        for line in lines:
            parts = line.split()
            assert len(parts) == 2

    def test_returns_output_path(self, tmp_path):
        """smiles2smi should return the output file path."""
        smiles = ["CCO"]
        output = tmp_path / "output.smi"

        result = smiles2smi(smiles, str(output))

        assert result == str(output)

    def test_inchikey_format(self, tmp_path):
        """InChIKeys should have the standard 27-character format."""
        smiles = ["CCO"]
        output = tmp_path / "test.smi"

        smiles2smi(smiles, str(output))

        content = output.read_text().strip()
        parts = content.split()
        inchikey = parts[1]
        # InChIKey format: 14 chars + hyphen + 10 chars + hyphen + 1 char = 27 chars
        assert len(inchikey) == 27
        assert inchikey.count("-") == 2

    def test_preserves_smiles_string(self, tmp_path):
        """Original SMILES strings should be preserved in output."""
        smiles = ["C#N", "C=C", "[NH4+]"]
        output = tmp_path / "test.smi"

        smiles2smi(smiles, str(output))

        content = output.read_text()
        for smi in smiles:
            assert smi in content

    def test_empty_list(self, tmp_path):
        """Empty input list should create empty file."""
        output = tmp_path / "test.smi"

        result = smiles2smi([], str(output))

        assert result == str(output)
        assert output.exists()
        assert output.read_text() == ""

    def test_colliding_inchikeys_get_distinct_ids(self, tmp_path):
        """Two inputs that share an InChIKey must keep distinct IDs.

        The same molecule written two ways (here benzene) yields one InChIKey;
        without disambiguation reorder_sdf would collapse the duplicate IDs and
        silently drop the second input. Each input must get its own line/ID.
        """
        output = tmp_path / "test.smi"

        smiles2smi(["c1ccccc1", "C1=CC=CC=C1"], str(output))

        lines = output.read_text().strip().split("\n")
        assert len(lines) == 2
        ids = [line.split()[1] for line in lines]
        assert ids[0] != ids[1], "colliding InChIKeys must be disambiguated"
        # First keeps the bare InChIKey; the repeat is suffixed.
        assert ids[1] == f"{ids[0]}_2"

    def test_distinct_inputs_keep_bare_inchikeys(self, tmp_path):
        """Non-colliding inputs must keep their plain InChIKey IDs (no suffix)."""
        output = tmp_path / "test.smi"

        smiles2smi(["CCO", "CCC"], str(output))

        ids = [line.split()[1] for line in output.read_text().strip().split("\n")]
        assert ids[0] != ids[1]
        assert all("_" not in i for i in ids)


class TestCombineSmiOrderPreservingDedup:
    """Tests for combine_smi (order-preserving dedup).

    Named distinctly from the ``TestCombineSmi`` class below -- both defined
    ``TestCombineSmi`` until a lint audit found the second definition was
    silently shadowing this one, so pytest never collected the test below.
    """

    def test_preserves_order_and_dedups(self, tmp_path):
        f1 = tmp_path / "a.smi"
        f2 = tmp_path / "b.smi"
        f1.write_text("CCO ethanol\nCCC propane\n")
        f2.write_text("CCC propane\nCCCC butane\n")  # propane duplicated
        out = tmp_path / "combined.smi"

        combine_smi([str(f1), str(f2)], str(out))

        lines = out.read_text().strip().split("\n")
        # Deduped (propane once) and in first-seen input order.
        assert lines == ["CCO ethanol", "CCC propane", "CCCC butane"]


class TestHashEnumeratedSmiIDs:
    """Tests for hash_enumerated_smi_IDs function."""

    def test_basic_hashing(self, tmp_path):
        """Test basic hashing with simple SMILES file."""
        input_file = tmp_path / "input.smi"
        output_file = tmp_path / "output.smi"

        # Create input file with unsorted IDs
        input_file.write_text("CCO mol_b\nCC mol_a\nCCC mol_c\n")

        hash_enumerated_smi_IDs(str(input_file), str(output_file))

        # Read and verify output
        lines = output_file.read_text().strip().split("\n")
        assert len(lines) == 3
        # Should be sorted by ID
        assert "mol_a" in lines[0]
        assert "mol_b" in lines[1]
        assert "mol_c" in lines[2]

    def test_duplicate_id_handling(self, tmp_path):
        """Test that duplicate IDs get '_0' suffix."""
        input_file = tmp_path / "input.smi"
        output_file = tmp_path / "output.smi"

        # Create input file with duplicate IDs
        input_file.write_text("CCO mol1\nCC mol1\nCCC mol1\n")

        hash_enumerated_smi_IDs(str(input_file), str(output_file))

        lines = output_file.read_text().strip().split("\n")
        assert len(lines) == 3

        # Check that duplicates were renamed
        ids = [line.split()[1] for line in lines]
        assert "mol1" in ids
        assert "mol1_0" in ids
        assert "mol1_0_0" in ids

    def test_preserves_smiles(self, tmp_path):
        """Test that SMILES strings are preserved correctly."""
        input_file = tmp_path / "input.smi"
        output_file = tmp_path / "output.smi"

        input_file.write_text("C#N id1\nC=C id2\n")

        hash_enumerated_smi_IDs(str(input_file), str(output_file))

        content = output_file.read_text()
        assert "C#N" in content
        assert "C=C" in content


class TestHashTautSmi:
    """Tests for hash_taut_smi function."""

    def test_tautomer_suffix_added(self, tmp_path):
        """Test that @taut suffix is added to IDs."""
        input_file = tmp_path / "input.smi"
        output_file = tmp_path / "output.smi"

        input_file.write_text("CCO mol1\nCC mol2\n")

        hash_taut_smi(str(input_file), str(output_file))

        content = output_file.read_text()
        assert "@taut" in content

    def test_incremental_taut_suffix(self, tmp_path):
        """Test that duplicate base IDs get incrementing taut numbers."""
        input_file = tmp_path / "input.smi"
        output_file = tmp_path / "output.smi"

        # Same ID for multiple SMILES
        input_file.write_text("CCO mol1\nCC mol1\n")

        hash_taut_smi(str(input_file), str(output_file))

        lines = output_file.read_text().strip().split("\n")
        ids = [line.split()[1] for line in lines]

        # Should have different taut numbers
        assert len(set(ids)) == 2
        assert all("@taut" in id for id in ids)


class TestStripTautSuffix:
    """``@taut`` only starts a suffix to strip when at least one
    digit immediately follows it -- exactly the shape ``hash_taut_smi``
    writes (``id + f"@taut{c}"``), optionally followed by exactly ONE
    ``_<isomer>_<conformer>`` suffix of its own
    (``id@tautN_<isomer>_<conformer>``, the shape ``select_tautomers``
    reads). The pattern was tightened from an unbounded ``@taut\\d+.*$`` to
    ``@taut\\d+(?:_\\d+_\\d+)?$`` -- the two producer-exact shapes only --
    so an id whose own text happens to continue past one of those two shapes
    is left alone rather than truncated.

    Splitting on the first occurrence of the bare substring ``"@taut"``
    anywhere in the id, the original behavior, truncated a legitimate id
    that merely contains that text (``"sample@tautonomy_1"``) as if it were
    a hashed suffix.
    """

    def test_strip_taut_suffix_only_strips_a_digit_led_suffix(self):
        assert strip_taut_suffix("sample@tautonomy_1") == "sample@tautonomy_1"
        assert strip_taut_suffix("mol_a@taut0") == "mol_a"
        assert strip_taut_suffix("cmpd@1") == "cmpd@1"

    def test_strip_taut_suffix_removes_a_trailing_isomer_conformer_suffix_too(self):
        """Two tautomers of "id1", enumerated into different isomers and
        conformers, must strip to the SAME base id so they group together --
        the real shape `select_tautomers` reads
        (`tests/test_e_tot_units.py::test_relative_tautomer_energy_is_kcal_per_mol`
        pins this at the integration level)."""
        assert strip_taut_suffix("id1@taut0_0_0") == "id1"
        assert strip_taut_suffix("id1@taut1_2_3") == "id1"
        assert strip_taut_suffix("id@taut3_1_7") == "id"

    def test_strip_taut_suffix_leaves_a_non_isomer_conformer_tail_intact(self):
        """The pattern matches exactly the two producer shapes, not
        '@taut<digits>' plus arbitrary trailing text -- an id whose own
        text continues past the digit run with anything other than one
        '_<isomer>_<conformer>' pair is left alone."""
        assert strip_taut_suffix("sample@taut3x") == "sample@taut3x"


class TestCombineSmi:
    """Tests for combine_smi function."""

    def test_combines_files(self, tmp_path):
        """Test that multiple SMILES files are combined."""
        file1 = tmp_path / "file1.smi"
        file2 = tmp_path / "file2.smi"
        output = tmp_path / "combined.smi"

        file1.write_text("CCO mol1\nCC mol2\n")
        file2.write_text("CCC mol3\nCCCC mol4\n")

        combine_smi([str(file1), str(file2)], str(output))

        content = output.read_text()
        assert "mol1" in content
        assert "mol2" in content
        assert "mol3" in content
        assert "mol4" in content

    def test_removes_duplicates(self, tmp_path):
        """Test that duplicate entries are removed."""
        file1 = tmp_path / "file1.smi"
        file2 = tmp_path / "file2.smi"
        output = tmp_path / "combined.smi"

        file1.write_text("CCO mol1\n")
        file2.write_text("CCO mol1\n")  # Same entry

        combine_smi([str(file1), str(file2)], str(output))

        lines = output.read_text().strip().split("\n")
        assert len(lines) == 1

    def test_ignores_blank_lines(self, tmp_path):
        """Test that blank lines are ignored."""
        file1 = tmp_path / "file1.smi"
        output = tmp_path / "combined.smi"

        file1.write_text("CCO mol1\n\n\nCC mol2\n   \n")

        combine_smi([str(file1)], str(output))

        lines = output.read_text().strip().split("\n")
        assert len(lines) == 2


class TestSmiles2SmiInvalidInput:
    """FIX 4: smiles2smi must raise a clear error on an invalid SMILES."""

    def test_invalid_smiles_raises_input_validation_error(self, tmp_path):
        """An unparseable SMILES raises InputValidationError naming the SMILES."""
        from Auto3D.foundation.exceptions import InputValidationError

        out = tmp_path / "out.smi"
        with pytest.raises(InputValidationError, match=r"C\(C"):
            smiles2smi(["CCO", "C(C"], str(out))


class TestSmiles2SmiSkipsDummyAtoms:
    """`smiles2smi` is a record seam too, and it is the ID-minting one.

    `MolToInchiKey` returns the empty string for a dummy-atom molecule (RDKit
    logs "Invalid InChI prefix in generating InChI Key"), so such an input used
    to be written with an EMPTY id -- and two different placeholders collided on
    it. `smiles2mols` then handed that file to `check_input`, whose parser
    refused the whole call with "Line 1 is missing a molecule ID", pointing the
    user at an ID problem rather than at the dummy atom and refusing the healthy
    molecules along with it. Skipping before minting is what makes this seam
    behave like the others: warn, drop that record, keep the rest.
    """

    def test_a_dummy_atom_smiles_is_skipped_and_named(self, tmp_path, caplog):
        import logging

        out = tmp_path / "out.smi"

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            smiles2smi(["*CCO", "CCO"], str(out))

        lines = out.read_text().strip().split("\n")
        assert len(lines) == 1, f"the dummy-atom input must not be written: {lines}"
        smi, mol_id = lines[0].split()
        assert smi == "CCO"
        assert mol_id, "the surviving record must still carry a non-empty InChIKey id"
        dummy_warnings = [r for r in caplog.records if "dummy atom" in r.message]
        assert len(dummy_warnings) == 1, [r.message for r in caplog.records]

    def test_a_clean_list_is_written_in_full_and_warns_about_nothing(self, tmp_path, caplog):
        """Without this, the test above would pass on a function that dropped
        every input and warned unconditionally."""
        import logging

        out = tmp_path / "out.smi"

        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            smiles2smi(["CCO", "CCC"], str(out))

        assert len(out.read_text().strip().split("\n")) == 2
        assert [r for r in caplog.records if "dummy atom" in r.message] == []


class TestHashHelpersBlankLines:
    """FIX 5: blank / malformed lines must not crash the hashing helpers."""

    def test_hash_enumerated_skips_blank_and_extra_token_lines(self, tmp_path):
        """hash_enumerated_smi_IDs tolerates blank lines and extra tokens."""
        inp = tmp_path / "in.smi"
        inp.write_text("CCO mol1\n\n   \nCC mol2 extra_token\n")
        out = tmp_path / "out.smi"

        # Must not raise ValueError.
        hash_enumerated_smi_IDs(str(inp), str(out))

        lines = [ln for ln in out.read_text().splitlines() if ln.strip()]
        ids = [ln.split()[1] for ln in lines]
        assert "mol1" in ids
        assert "mol2" in ids

    def test_hash_taut_skips_blank_and_extra_token_lines(self, tmp_path):
        """hash_taut_smi tolerates blank lines and extra tokens."""
        inp = tmp_path / "in.smi"
        inp.write_text("CCO mol1\n\nCC mol2 extra_token\n")
        out = tmp_path / "out.smi"

        hash_taut_smi(str(inp), str(out))

        lines = [ln for ln in out.read_text().splitlines() if ln.strip()]
        assert len(lines) == 2
        assert all("@taut" in ln.split()[1] for ln in lines)


class TestIterSmiRecords:
    """FIX A: shared lenient .smi parser used by all 7 call sites."""

    def test_blank_lines_skipped(self, tmp_path):
        """Blank and whitespace-only lines yield no records."""
        p = tmp_path / "in.smi"
        p.write_text("CCO mol1\n\n   \nCC mol2\n")
        records = list(iter_smi_records(str(p)))
        assert [(s, i) for _ln, s, i in records] == [("CCO", "mol1"), ("CC", "mol2")]
        # line_no is 1-based and reflects the original line position.
        assert records[0][0] == 1
        assert records[1][0] == 4

    def test_three_token_line_yields_first_two(self, tmp_path):
        """A 3-token line yields only the first two tokens (extras ignored)."""
        p = tmp_path / "in.smi"
        p.write_text("CCN extra_a extra_b\n")
        records = list(iter_smi_records(str(p)))
        assert len(records) == 1
        line_no, smiles, mol_id = records[0]
        assert (smiles, mol_id) == ("CCN", "extra_a")

    def test_on_malformed_skip_skips_one_token_line_with_warning(self, tmp_path, caplog):
        """on_malformed='skip' (default) skips a 1-token line and warns."""
        import logging

        p = tmp_path / "in.smi"
        p.write_text("CCO mol1\nC1CCCCC1\nCC mol2\n")
        with caplog.at_level(logging.WARNING):
            records = list(iter_smi_records(str(p), on_malformed="skip"))
        assert [(s, i) for _ln, s, i in records] == [("CCO", "mol1"), ("CC", "mol2")]
        assert any("failed to parse" in r.message for r in caplog.records)

    def test_on_malformed_raise_raises_on_one_token_line(self, tmp_path):
        """on_malformed='raise' raises InputValidationError naming the line."""
        from Auto3D.foundation.exceptions import InputValidationError

        p = tmp_path / "in.smi"
        p.write_text("CCO mol1\nC1CCCCC1\n")
        with pytest.raises(InputValidationError, match="Line 2"):
            list(iter_smi_records(str(p), on_malformed="raise"))

    def test_invalid_on_malformed_value_raises(self, tmp_path):
        """An unknown on_malformed value raises ValueError."""
        p = tmp_path / "in.smi"
        p.write_text("CCO mol1\n")
        with pytest.raises(ValueError, match="on_malformed"):
            list(iter_smi_records(str(p), on_malformed="bogus"))

    def test_streams_lines_without_calling_readlines(self, tmp_path, monkeypatch):
        """ARCH-8: ``iter_smi_records`` must stream line-by-line instead of
        buffering the entire file with ``f.readlines()``."""
        import builtins

        p = tmp_path / "stream.smi"
        p.write_text("CCO mol1\nCCC mol2\nCCCC mol3\n")

        real_open = builtins.open

        class _NoReadlinesWrapper:
            def __init__(self, fh):
                self._fh = fh
                self.lines_read = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self._fh.__exit__(*args)

            def __iter__(self):
                return self

            def __next__(self):
                line = next(self._fh)
                self.lines_read += 1
                return line

            def readlines(self, *args, **kwargs):
                raise AssertionError("iter_smi_records must stream instead of calling readlines()")

        wrappers: list[_NoReadlinesWrapper] = []

        def _spy_open(file, *args, **kwargs):
            fh = real_open(file, *args, **kwargs)
            if str(file) == str(p):
                wrapper = _NoReadlinesWrapper(fh)
                wrappers.append(wrapper)
                return wrapper
            return fh

        monkeypatch.setattr(builtins, "open", _spy_open)

        gen = iter_smi_records(str(p))
        first = next(gen)
        assert first == (1, "CCO", "mol1")
        assert wrappers and wrappers[0].lines_read == 1
        rest = list(gen)
        assert rest == [(2, "CCC", "mol2"), (3, "CCCC", "mol3")]
        assert wrappers[0].lines_read == 3


class TestWriteSmiRecords:
    """The writer side of ``iter_smi_records``."""

    def test_write_smi_records_round_trips_through_iter_smi_records(self, tmp_path):
        path = tmp_path / "x.smi"
        write_smi_records(path, [("CCO", "a"), ("c1ccccc1", "b_2")])
        assert path.read_text() == "CCO a\nc1ccccc1 b_2\n"
        assert [(smi, mol_id) for _line_no, smi, mol_id in iter_smi_records(str(path))] == [
            ("CCO", "a"),
            ("c1ccccc1", "b_2"),
        ]

    def test_write_smi_records_accepts_a_str_path(self, tmp_path):
        """``path`` may be a plain string, not only a ``Path``."""
        path = str(tmp_path / "x.smi")
        write_smi_records(path, [("CCO", "a")])
        assert Path(path).read_text() == "CCO a\n"

    def test_write_smi_records_empty_iterable_writes_empty_file(self, tmp_path):
        path = tmp_path / "x.smi"
        write_smi_records(path, [])
        assert path.read_text() == ""


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
