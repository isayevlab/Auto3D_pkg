"""Tests for Auto3D.foundation.utils.sdf_io module."""

from pathlib import Path

import pytest  # noqa: F401  (used by the __main__ guard below)
from rdkit import Chem

from Auto3D.foundation.utils.sdf_io import (
    SDF2chunks,
    guess_file_type,
    iter_conformer_records,
    record_skip_reason,
    reorder_sdf,
)

# Get the test files directory
TEST_DIR = Path(__file__).parent
FILES_DIR = TEST_DIR / "files"


def _make_mol(name):
    """Build a tiny named RDKit mol for SDF round-trips."""

    mol = Chem.MolFromSmiles("C")
    mol.SetProp("_Name", name)
    return mol


class TestGuessFileType:
    """Tests for guess_file_type function."""

    def test_smi_extension(self):
        """Test detection of .smi files."""
        assert guess_file_type("molecules.smi") == "smi"
        assert guess_file_type("/path/to/input.smi") == "smi"

    def test_sdf_extension(self):
        """Test detection of .sdf files."""
        assert guess_file_type("molecules.sdf") == "sdf"
        assert guess_file_type("/data/output/result.sdf") == "sdf"

    def test_mol2_extension(self):
        """Test detection of .mol2 files."""
        assert guess_file_type("molecule.mol2") == "mol2"

    def test_xyz_extension(self):
        """Test detection of .xyz files."""
        assert guess_file_type("geometry.xyz") == "xyz"

    def test_complex_path(self):
        """Test with complex file paths."""
        assert guess_file_type("/home/user/data.2024/molecules.sdf") == "sdf"
        assert guess_file_type("./relative/path/file.smi") == "smi"

    def test_no_extension(self):
        """Test file without extension returns empty string."""
        assert guess_file_type("filename") == ""

    def test_hidden_file(self):
        """Test hidden files with extension."""
        assert guess_file_type(".hidden.sdf") == "sdf"

    def test_uppercase_extensions_are_casefolded(self):
        """ARCH-8: uppercase/mixed-case extensions normalize to lowercase."""
        assert guess_file_type("MOLECULES.SDF") == "sdf"
        assert guess_file_type("/path/to/INPUT.SMI") == "smi"
        assert guess_file_type("sample.Mol2") == "mol2"


class TestSDF2chunks:
    """Tests for SDF2chunks function."""

    def test_splits_sdf_into_chunks(self):
        """Test that SDF file is split into molecule chunks."""
        sdf_path = str(FILES_DIR / "example.sdf")

        chunks = SDF2chunks(sdf_path)

        # example.sdf has 2 molecules
        assert len(chunks) == 2

        # Each chunk should end with $$$$
        for chunk in chunks:
            assert chunk[-1].strip() == "$$$$"

    def test_chunk_contains_molecule_lines(self):
        """Test that chunks contain all molecule lines."""
        sdf_path = str(FILES_DIR / "example.sdf")

        chunks = SDF2chunks(sdf_path)

        # First chunk should start with molecule name
        assert chunks[0][0].strip() == "mol1"
        assert chunks[1][0].strip() == "mol2"

    def test_preserves_all_content(self):
        """Test that all content from original file is preserved."""
        sdf_path = str(FILES_DIR / "example.sdf")

        chunks = SDF2chunks(sdf_path)

        # Reconstruct file from chunks
        reconstructed = "".join(line for chunk in chunks for line in chunk)

        with open(sdf_path) as f:
            original = f.read()

        assert reconstructed == original

    def test_sdf2chunks_does_not_split_on_a_dollar_line_inside_a_property(self, tmp_path):
        """A `$$$$` line inside an SD property VALUE is not the record
        terminator. A real terminator is preceded by `M  END` (directly, when
        the record carries no properties) or by the blank line that ends the
        last property's value -- not by arbitrary property text, which is
        exactly what an embedded `$$$$` line is preceded by.
        """
        mol = _make_mol("CCO")
        mol.SetProp("note", "line one\n$$$$\nline three")
        path = tmp_path / "x.sdf"
        with Chem.SDWriter(str(path)) as w:
            w.write(mol)
        assert len(SDF2chunks(str(path))) == 1

    def test_sdf2chunks_still_splits_two_well_formed_records(self, tmp_path):
        """The fix above must not stop SDF2chunks from splitting at all."""
        path = tmp_path / "two.sdf"
        with Chem.SDWriter(str(path)) as w:
            w.write(_make_mol("one"))
            w.write(_make_mol("two"))
        chunks = SDF2chunks(str(path))
        assert len(chunks) == 2
        assert chunks[0][-1].strip() == "$$$$"
        assert chunks[1][-1].strip() == "$$$$"


class TestReorderSdf:
    """Tests for reorder_sdf function."""

    def test_reorder_sdf_from_smi(self, tmp_path):
        """Test reordering SDF file based on SMILES file order."""

        # Create source SMILES file with specific order
        smi_file = tmp_path / "source.smi"
        smi_file.write_text("CCO mol_b\nCC mol_a\nCCC mol_c\n")

        # Create SDF file with different order
        sdf_file = tmp_path / "mols.sdf"
        writer = Chem.SDWriter(str(sdf_file))
        for name in ["mol_a", "mol_c", "mol_b"]:
            mol = Chem.MolFromSmiles("C")
            mol.SetProp("_Name", name)
            writer.write(mol)
        writer.close()

        # Reorder
        result = reorder_sdf(str(sdf_file), str(smi_file))

        # Verify order matches source
        assert len(result) == 3
        assert result[0].GetProp("_Name") == "mol_b"
        assert result[1].GetProp("_Name") == "mol_a"
        assert result[2].GetProp("_Name") == "mol_c"

    def test_reorder_sdf_from_sdf(self, tmp_path):
        """Test reordering SDF file based on another SDF file order."""

        # Create source SDF file with specific order
        source_sdf = tmp_path / "source.sdf"
        writer = Chem.SDWriter(str(source_sdf))
        for name in ["mol_x", "mol_y", "mol_z"]:
            mol = Chem.MolFromSmiles("C")
            mol.SetProp("_Name", name)
            writer.write(mol)
        writer.close()

        # Create target SDF file with different order
        target_sdf = tmp_path / "target.sdf"
        writer = Chem.SDWriter(str(target_sdf))
        for name in ["mol_z", "mol_x", "mol_y"]:
            mol = Chem.MolFromSmiles("C")
            mol.SetProp("_Name", name)
            writer.write(mol)
        writer.close()

        # Reorder
        result = reorder_sdf(str(target_sdf), str(source_sdf))

        # Verify order matches source
        assert len(result) == 3
        assert result[0].GetProp("_Name") == "mol_x"
        assert result[1].GetProp("_Name") == "mol_y"
        assert result[2].GetProp("_Name") == "mol_z"

    def test_reorder_sdf_with_tautomers(self, tmp_path):
        """Test reordering handles tautomer IDs correctly."""

        # Create source SMILES file
        smi_file = tmp_path / "source.smi"
        smi_file.write_text("CCO mol1\nCC mol2\n")

        # Create SDF file with tautomer variants
        sdf_file = tmp_path / "mols.sdf"
        writer = Chem.SDWriter(str(sdf_file))
        for name in ["mol2@taut1", "mol1@taut1", "mol1@taut2"]:
            mol = Chem.MolFromSmiles("C")
            mol.SetProp("_Name", name)
            writer.write(mol)
        writer.close()

        # Reorder
        result = reorder_sdf(str(sdf_file), str(smi_file))

        # Verify mol1 variants come before mol2 variants
        assert len(result) == 3
        # mol1 should be first (2 tautomers)
        assert "mol1" in result[0].GetProp("_Name")
        assert "mol1" in result[1].GetProp("_Name")
        # mol2 should be last
        assert "mol2" in result[2].GetProp("_Name")

    def test_reorder_sdf_unsupported_format(self, tmp_path, caplog):
        """Test that unsupported format returns None."""
        import logging

        xyz_file = tmp_path / "source.xyz"
        xyz_file.write_text("invalid")

        sdf_file = tmp_path / "mols.sdf"
        sdf_file.write_text("dummy")

        with caplog.at_level(logging.WARNING):
            result = reorder_sdf(str(sdf_file), str(xyz_file))

        assert result is None
        assert "Unsupported file format" in caplog.text

    def test_reorder_sdf_accepts_uppercase_source_extensions(self, tmp_path):
        """ARCH-8: .SMI and .SDF source files work directly in reorder_sdf."""
        smi_file = tmp_path / "SOURCE.SMI"
        smi_file.write_text("CCO mol_b\nCC mol_a\n")

        sdf_file = tmp_path / "mols.sdf"
        with Chem.SDWriter(str(sdf_file)) as w:
            for name in ("mol_a", "mol_b"):
                w.write(_make_mol(name))

        result = reorder_sdf(str(sdf_file), str(smi_file))
        assert [m.GetProp("_Name") for m in result] == ["mol_b", "mol_a"]

        source_sdf = tmp_path / "SOURCE.SDF"
        with Chem.SDWriter(str(source_sdf)) as w:
            for name in ("mol_a", "mol_b"):
                w.write(_make_mol(name))

        result2 = reorder_sdf(str(sdf_file), str(source_sdf))
        assert [m.GetProp("_Name") for m in result2] == ["mol_a", "mol_b"]

    def test_reorder_sdf_strips_whitespace_before_taut_suffix(self, tmp_path, monkeypatch):
        """ARCH-4: trailing whitespace after ``@tautN`` must be stripped before
        matching against source IDs so records stay ordered, not appended as unmatched."""
        import Auto3D.foundation.utils.sdf_io as sdf_io

        smi_file = tmp_path / "source.smi"
        smi_file.write_text("CCO mol1\nCC mol2\n")

        m2 = _make_mol("mol2@taut1  ")
        m1 = _make_mol(" mol1@taut2 ")
        monkeypatch.setattr(sdf_io.Chem, "SDMolSupplier", lambda *a, **k: [m2, m1])

        sdf_file = tmp_path / "mols.sdf"
        sdf_file.write_text("placeholder")

        result = reorder_sdf(str(sdf_file), str(smi_file))
        assert [m.GetProp("_Name").strip() for m in result] == ["mol1@taut2", "mol2@taut1"]

    def test_suppliers_closed_via_context_manager(self, tmp_path, monkeypatch):
        """ARCH-8: classify_records and reorder_sdf exit SDMolSupplier cleanly."""
        import Auto3D.foundation.utils.sdf_io as sdf_io
        from Auto3D.foundation.utils.sdf_io import classify_records

        exits: list[str] = []

        class _TrackingSupplier:
            def __init__(self, path, *a, **k):
                self._path = str(path)
                self._items = [_make_mol("mol_a")]

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                exits.append(self._path)
                return False

            def __iter__(self):
                return iter(self._items)

        monkeypatch.setattr(sdf_io.Chem, "SDMolSupplier", _TrackingSupplier)

        src_sdf = tmp_path / "src.sdf"
        tgt_sdf = tmp_path / "tgt.sdf"
        src_sdf.write_text("p")
        tgt_sdf.write_text("p")

        classify_records(str(tgt_sdf))
        assert exits == [str(tgt_sdf)]

        exits.clear()
        reorder_sdf(str(tgt_sdf), str(src_sdf))
        assert exits == [str(src_sdf), str(tgt_sdf)]


class TestNoneMolHardening:
    """FIX 1: None records yielded by SDMolSupplier must not crash these helpers.

    A single unparseable SDF record makes SDMolSupplier yield ``None``. The
    iterating helpers previously called ``mol.GetProp(...)`` / ``mol.GetNumAtoms()``
    on it and raised ``AttributeError``. They must skip ``None`` instead.
    """

    def test_iter_conformer_records_skips_none_records(self, tmp_path, monkeypatch):
        """`count_sdf` is gone (zero production callers); its
        production-equivalent reader, `iter_conformer_records`, must not
        count (or crash on) a None record either."""

        from rdkit.Chem import AllChem

        import Auto3D.foundation.utils.sdf_io as sdf_io

        valid = Chem.AddHs(Chem.MolFromSmiles("C"))
        AllChem.EmbedMolecule(valid, randomSeed=1)
        valid.SetProp("_Name", "mol_a")
        monkeypatch.setattr(sdf_io.Chem, "SDMolSupplier", lambda *a, **k: [valid, None])

        sdf = tmp_path / "mols.sdf"
        sdf.write_text("placeholder")  # path only needs to exist for the call

        assert len(list(iter_conformer_records(str(sdf)))) == 1

    def test_reorder_sdf_skips_none_records(self, tmp_path, monkeypatch):
        """reorder_sdf must skip None records in the target SDF."""

        import Auto3D.foundation.utils.sdf_io as sdf_io

        smi = tmp_path / "source.smi"
        smi.write_text("C mol_a\nC mol_b\n")

        valid_a = _make_mol("mol_a")
        valid_b = _make_mol("mol_b")
        monkeypatch.setattr(sdf_io.Chem, "SDMolSupplier", lambda *a, **k: [valid_a, None, valid_b])

        sdf = tmp_path / "target.sdf"
        sdf.write_text("placeholder")

        result = reorder_sdf(str(sdf), str(smi))
        names = [m.GetProp("_Name") for m in result]
        assert names == ["mol_a", "mol_b"]


class TestReorderSdfDataPreservation:
    """FIX 2: reorder_sdf must not drop unmatched molecules or truncate input."""

    def test_unmatched_mol_is_preserved(self, tmp_path):
        """A mol whose id is not in the source must still survive to disk."""

        smi = tmp_path / "source.smi"
        # source lists only mol_a and mol_b; mol_c is unmatched.
        smi.write_text("C mol_a\nC mol_b\n")

        sdf = tmp_path / "target.sdf"
        writer = Chem.SDWriter(str(sdf))
        for name in ["mol_c", "mol_b", "mol_a"]:
            writer.write(_make_mol(name))
        writer.close()

        result = reorder_sdf(str(sdf), str(smi))

        # All three mols preserved (no silent data loss).
        result_names = [m.GetProp("_Name") for m in result]
        assert set(result_names) == {"mol_a", "mol_b", "mol_c"}
        assert len(result_names) == 3
        # Matched ids appear first, in source order.
        assert result_names[0] == "mol_a"
        assert result_names[1] == "mol_b"

        # And the on-disk file must contain all three as well.
        on_disk = [m.GetProp("_Name") for m in Chem.SDMolSupplier(str(sdf))]
        assert set(on_disk) == {"mol_a", "mol_b", "mol_c"}

    def test_normal_all_matched_ordering_unchanged(self, tmp_path):
        """When every id is matched, ordering is exactly the source order."""

        smi = tmp_path / "source.smi"
        smi.write_text("C mol_b\nC mol_a\nC mol_c\n")

        sdf = tmp_path / "target.sdf"
        writer = Chem.SDWriter(str(sdf))
        for name in ["mol_a", "mol_c", "mol_b"]:
            writer.write(_make_mol(name))
        writer.close()

        result = reorder_sdf(str(sdf), str(smi))
        names = [m.GetProp("_Name") for m in result]
        assert names == ["mol_b", "mol_a", "mol_c"]


class TestSDF2chunksTrailingRecord:
    """FIX 3: a final record lacking the $$$$ terminator must not be dropped."""

    def test_trailing_record_without_terminator_preserved(self, tmp_path):
        """SDF2chunks keeps a terminator-less trailing record as its own chunk."""
        sdf = tmp_path / "ragged.sdf"
        # First record is well-formed (M  END precedes its $$$$);
        # second record lacks both.
        sdf.write_text("mol1\n  line1\nM  END\n$$$$\nmol2\n  line2\n  line3\n")

        chunks = SDF2chunks(str(sdf))

        assert len(chunks) == 2
        assert chunks[0][0].strip() == "mol1"
        # The trailing record's lines must be present in the final chunk.
        assert chunks[1][0].strip() == "mol2"
        joined = "".join(chunks[1])
        assert "line2" in joined
        assert "line3" in joined

    def test_a_file_with_no_m_end_at_all_warns_about_the_real_cause(self, tmp_path, caplog):
        """Under the `M  END` gate, a file that contains `$$$$`
        lines but no `M  END` anywhere can never have any of them accepted
        as a terminator -- every one is data, not a record boundary -- so
        the whole file falls back to one unsplit chunk (current fallback
        behavior, unchanged). The generic "ends without a '$$$$' terminator"
        message would be misleading here (the file is full of them); the
        real cause -- no molfile terminator was ever seen -- must be named.
        """
        import logging

        sdf = tmp_path / "no_m_end.sdf"
        # Two "$$$$" lines, neither ever accepted: no "M  END" anywhere.
        sdf.write_text("mol1\n  line1\n$$$$\nmol2\n  line2\n$$$$\n")

        with caplog.at_level(logging.WARNING):
            chunks = SDF2chunks(str(sdf))

        # Current fallback behavior preserved: one chunk, the whole file.
        assert len(chunks) == 1
        joined = "".join(chunks[0])
        assert "mol1" in joined and "mol2" in joined

        messages = [r.getMessage() for r in caplog.records]
        assert any("M  END" in m for m in messages), messages
        assert not any("ends without a '$$$$' terminator" in m for m in messages), messages


class TestIterConformerRecords:
    """The one filter every single-file reader goes through -- `calc_spe`,
    `opt_geometry`, `select_tautomers` and the batch optimizer: skip a record
    RDKit could not parse, a parsed record with no conformer, and a record
    with implicit hydrogens, so no caller aborts a whole batch on one bad
    record (issue 32) or scores a heavy-atom skeleton. `calc_thermo` is the
    one reader that does not call this function -- it applies
    `record_skip_reason` (covered by ``TestRecordSkipReason`` below) directly,
    so it can mark a defective record ``Thermo_failed`` instead of dropping it.

    Fakes ``Chem.SDMolSupplier`` at the module level, the same pattern
    ``TestNoneMolHardening`` above uses -- `iter_conformer_records` opens the
    path itself, so the fake replaces what that open would yield rather than
    needing a real (or real-looking) SDF on disk.
    """

    def _mol_with_conformer(self, name):
        from rdkit.Chem import AllChem

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(mol, randomSeed=42)
        mol.SetProp("_Name", name)
        return mol

    def _fake_supplier(self, records, monkeypatch):
        import Auto3D.foundation.utils.sdf_io as sdf_io

        monkeypatch.setattr(sdf_io.Chem, "SDMolSupplier", lambda *a, **k: records)

    def test_a_none_record_between_valid_ones_is_skipped(self, tmp_path, monkeypatch):
        good1 = self._mol_with_conformer("first")
        good2 = self._mol_with_conformer("second")
        self._fake_supplier([good1, None, good2], monkeypatch)

        kept = list(iter_conformer_records(str(tmp_path / "unused.sdf")))
        assert [m.GetProp("_Name") for m in kept] == ["first", "second"]

    def test_a_conformerless_record_is_skipped(self, tmp_path, monkeypatch):
        flat = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        flat.SetProp("_Name", "no_conformer")
        good = self._mol_with_conformer("ok")
        self._fake_supplier([flat, good], monkeypatch)

        kept = list(iter_conformer_records(str(tmp_path / "unused.sdf")))
        assert [m.GetProp("_Name") for m in kept] == ["ok"]

    def test_skipping_is_reported(self, tmp_path, monkeypatch, caplog):
        import logging

        self._fake_supplier([None, self._mol_with_conformer("ok")], monkeypatch)

        with caplog.at_level(logging.WARNING, logger="Auto3D.foundation.utils.sdf_io"):
            list(iter_conformer_records(str(tmp_path / "unused.sdf")))
        assert any("Skipping record" in r.message for r in caplog.records), (
            f"a dropped record was not reported: {[r.message for r in caplog.records]}"
        )

    def test_an_all_valid_batch_is_untouched(self, tmp_path, monkeypatch):
        mols = [self._mol_with_conformer(f"m{i}") for i in range(3)]
        self._fake_supplier(mols, monkeypatch)

        assert len(list(iter_conformer_records(str(tmp_path / "unused.sdf")))) == 3

    def test_iter_conformer_records_skips_records_with_implicit_hydrogens(self, tmp_path, caplog):
        """A heavy-atom-only 3D record would be scored as a different species."""
        import logging

        from rdkit.Chem import AllChem

        m = Chem.MolFromSmiles("CCO")  # no AddHs: 6 implicit H
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", "ethanol_noH")
        full = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(full, randomSeed=1)
        full.SetProp("_Name", "ethanol")
        p = tmp_path / "in.sdf"
        with Chem.SDWriter(str(p)) as w:
            w.write(m)
            w.write(full)
        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            kept = [x.GetProp("_Name") for x in iter_conformer_records(str(p))]
        assert kept == ["ethanol"]
        assert any("implicit hydrogen" in r.message for r in caplog.records)

    def test_iter_conformer_records_skips_dummy_atom_records(self, tmp_path, caplog):
        """A record carrying an R-group placeholder is not a species.

        AIMNet2 would score the dummy atom as a zero-feature ghost (its
        embedding index 0 is the padding slot), so the record must be dropped
        and named rather than silently given a number.
        """
        import logging

        from rdkit.Chem import AllChem

        bad = Chem.AddHs(Chem.MolFromSmiles("*CCO"))
        assert AllChem.EmbedMolecule(bad, randomSeed=1) == 0, "test premise: must embed"
        bad.SetProp("_Name", "frag")
        good = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        assert AllChem.EmbedMolecule(good, randomSeed=1) == 0, "test premise: must embed"
        good.SetProp("_Name", "ethanol")
        p = tmp_path / "in.sdf"
        with Chem.SDWriter(str(p)) as w:
            w.write(bad)
            w.write(good)
        with caplog.at_level(logging.WARNING, logger="Auto3D"):
            kept = [m.GetProp("_Name") for m in iter_conformer_records(str(p))]
        assert kept == ["ethanol"]
        assert any("dummy atom" in r.message for r in caplog.records)


class TestRecordSkipReason:
    """The predicate itself, pinned reason by reason.

    `iter_conformer_records` can only be driven through a file or a faked
    supplier, and ``"no_conformer"`` is unreachable that way:
    ``SDMolSupplier`` attaches a conformer to every record it parses, so no
    SDF on disk can produce a conformerless ``Mol``. That branch exists for
    the in-memory callers (`calc_thermo` applies this predicate to its own
    already-read list, where a caller-supplied ``Mol`` really can have none),
    and this table is what covers it.
    """

    def _embedded(self, mol):
        from rdkit.Chem import AllChem

        AllChem.EmbedMolecule(mol, randomSeed=42)
        return mol

    def test_none_is_unparseable(self):
        assert record_skip_reason(None) == "unparseable"

    def test_a_mol_without_a_conformer_has_no_conformer(self):
        # Explicit H, so only the missing conformer can be the reason.
        assert record_skip_reason(Chem.AddHs(Chem.MolFromSmiles("CCO"))) == "no_conformer"

    def test_an_embedded_mol_with_implicit_hydrogens_is_reported_as_such(self):
        # No AddHs: a 3D heavy-atom skeleton.
        mol = self._embedded(Chem.MolFromSmiles("CCO"))
        assert record_skip_reason(mol) == "implicit_hydrogens"

    def test_an_embedded_mol_with_a_dummy_atom_is_reported_as_such(self):
        # Explicit H and a conformer, so only the dummy atom (atomic number 0)
        # can be the reason -- and it is checked after implicit hydrogens.
        mol = self._embedded(Chem.AddHs(Chem.MolFromSmiles("*CCO")))
        assert mol.GetNumConformers() == 1, "test premise: must embed"
        assert record_skip_reason(mol) == "dummy_atoms"

    def test_an_embedded_mol_with_explicit_hydrogens_is_accepted(self):
        mol = self._embedded(Chem.AddHs(Chem.MolFromSmiles("CCO")))
        assert record_skip_reason(mol) is None


def test_classify_records_partitions_the_mixed_fixture(tmp_path):
    """One read of the shared fixture, split four ways with file order kept."""
    from Auto3D.foundation.utils.sdf_io import classify_records
    from tests.helpers_records import write_mixed_sdf

    c = classify_records(str(write_mixed_sdf(tmp_path / "mixed.sdf")))
    assert c.names() == ["ethanol", "ethane"]
    assert [(m.GetProp("_Name"), r) for m, r in c.skipped] == [
        ("skeleton", "implicit_hydrogens"),
        ("frag", "dummy_atoms"),
    ]
    assert c.unparseable == [1]
    assert [m.GetProp("_Name") for m in c.parsed] == ["ethanol", "skeleton", "frag", "ethane"]


def test_classify_records_logs_nothing_until_asked(tmp_path, caplog):
    """Classifying is silent; reporting is a separate call.

    ``check_sdf_format`` reports a *subset* of the defects (an implicit-H
    record is legitimate input for ``main()``'s SDF engine, which adds
    hydrogens and re-embeds every record), so the classifier cannot log on
    the caller's behalf.
    """
    import logging

    from Auto3D.foundation.utils.sdf_io import classify_records
    from tests.helpers_records import write_mixed_sdf

    path = str(write_mixed_sdf(tmp_path / "mixed.sdf"))
    with caplog.at_level(logging.WARNING, logger="Auto3D"):
        c = classify_records(path)
        assert caplog.records == []
        c.log_skipped()
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "Skipping record 1: RDKit could not parse it.",
        "Skipping skeleton: it has implicit hydrogens; add explicit H first.",
        "Skipping frag: it contains a dummy atom (atomic number 0); "
        "an R-group placeholder is not a species.",
    ]


def test_iter_conformer_records_is_the_logging_view_of_classify(tmp_path, caplog):
    """The iterator is `classify_records` + `log_skipped`, nothing else."""
    import logging

    from Auto3D.foundation.utils.sdf_io import classify_records, iter_conformer_records
    from tests.helpers_records import write_mixed_sdf

    path = str(write_mixed_sdf(tmp_path / "mixed.sdf"))
    with caplog.at_level(logging.WARNING, logger="Auto3D"):
        names = [m.GetProp("_Name") for m in iter_conformer_records(path)]
    assert names == classify_records(path).names()
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 3


def test_log_skipped_uses_the_table_it_is_given(tmp_path, caplog):
    """`calc_thermo` reports the same defects in its own words."""
    import logging

    from Auto3D.foundation.utils.sdf_io import classify_records
    from tests.helpers_records import write_mixed_sdf

    table = {
        "unparseable": "U %d",
        "implicit_hydrogens": "H %s",
        "dummy_atoms": "D %s",
        "no_conformer": "C %s",
    }
    path = str(write_mixed_sdf(tmp_path / "mixed.sdf"))
    with caplog.at_level(logging.WARNING, logger="Auto3D"):
        classify_records(path).log_skipped(table)
    assert [r.getMessage() for r in caplog.records] == ["U 1", "H skeleton", "D frag"]

    # A partial table overrides only the reasons it names: `calc_thermo`'s
    # table has no "unparseable" key -- it reports that case with the shared
    # sentence, since an unreadable record is not a thermochemistry outcome --
    # so a plain lookup would raise KeyError on this fixture's record 1.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="Auto3D"):
        classify_records(path).log_skipped({"implicit_hydrogens": "H %s"})
    assert [r.getMessage() for r in caplog.records] == [
        "Skipping record 1: RDKit could not parse it.",
        "H skeleton",
        "Skipping frag: it contains a dummy atom (atomic number 0); "
        "an R-group placeholder is not a species.",
    ]


def test_classified_records_rejects_a_partition_that_does_not_add_up():
    """An inconsistent instance must name the broken invariant, not fail in a helper.

    `classify_records` cannot build one, but a caller assembling a
    `ClassifiedRecords` by hand can: `parsed` is `kept` + `skipped` in file
    order, and when it is not, the positions `names()` and `log_skipped()`
    derive no longer line up with it. Without this check the first symptom is
    a `zip() argument 2 is longer than argument 1` from a private method,
    which names neither the type nor what is actually wrong.
    """
    from Auto3D.foundation.utils.sdf_io import ClassifiedRecords

    mol = _make_mol("lonely")
    with pytest.raises(ValueError, match="ClassifiedRecords"):
        ClassifiedRecords(kept=[mol], skipped=[], unparseable=[], parsed=[])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
