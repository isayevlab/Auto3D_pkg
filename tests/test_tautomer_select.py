"""Fast tests for tautomer selection (no NN, no GPU).

These live in a separate module from test_tauto.py because that module carries
a module-level ``pytestmark = pytest.mark.slow``; tests here must run in the
default fast suite.
"""


def test_select_tautomers_groups_by_id_with_whitespace_after_the_taut_suffix(tmp_path):
    """`strip_taut_suffix`'s regex is end-anchored, so
    `strip_taut_suffix(title).strip()` -- strip AFTER the regex -- leaves a
    trailing-whitespace title's "@tautN" suffix unstripped (the regex never
    matches when something follows the suffix). Strip whitespace FIRST (the
    order `id_mapping.decode_ids` already uses), so "molA@taut2 " (trailing
    space) still groups with "molA@taut1" under their shared base id,
    instead of becoming its own one-member group and surviving selection as
    a second, spurious "molecule"."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        for name, e in [("molA@taut1", -1.0), ("molA@taut2 ", -0.5)]:
            m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", name)
            m.SetProp("E_tot", str(e))
            w.write(m)

    out = select_tautomers(str(sdf), k=1)
    mols = list(Chem.SDMolSupplier(out, removeHs=False))
    names = [m.GetProp("_Name") for m in mols]
    assert names == ["molA"], names  # one group, one winner -- not two


def test_select_tautomers_groups_by_id(tmp_path):
    """select_tautomers must not crash on pandas 3.x and must keep top-k per id."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        for name, e in [("molA@taut1", -1.0), ("molA@taut2", -0.5), ("molB@taut1", -2.0)]:
            m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", name)
            m.SetProp("E_tot", str(e))
            m.SetProp("E_rel(kcal/mol)", "0.0")
            w.write(m)

    out = select_tautomers(str(sdf), k=1)
    mols = list(Chem.SDMolSupplier(out, removeHs=False))
    names = sorted(m.GetProp("_Name") for m in mols)
    assert names == ["molA", "molB"]  # one top tautomer per id
    assert not any(m.HasProp("E_rel(kcal/mol)") for m in mols)

    # Names alone don't prove *which* tautomer survived: after selection both
    # groups are renamed to their bare id, so a reversed sort (highest energy
    # kept instead of lowest) would still produce ["molA", "molB"] here. E_tot
    # is not cleared on write, so check it directly: molA must keep taut1
    # (-1.0, the lower/more stable energy), not taut2 (-0.5).
    by_name = {m.GetProp("_Name"): m for m in mols}
    assert float(by_name["molA"].GetProp("E_tot")) == -1.0
    assert float(by_name["molB"].GetProp("E_tot")) == -2.0
    # The kept tautomer is each group's own reference, so its relative energy
    # to itself must be exactly zero.
    assert float(by_name["molA"].GetProp("E_tautomer_relative(kcal/mol)")) == 0.0
    assert float(by_name["molB"].GetProp("E_tautomer_relative(kcal/mol)")) == 0.0


def test_select_tautomers_does_not_cross_rank_different_species_sharing_an_id(tmp_path, caplog):
    """Issue 12: acetic acid and acetate sharing one base id must both survive
    selection, each ranked against its own species/charge partition -- not
    cross-ranked, which always let the neutral member "win" by hundreds of
    kcal/mol and silently defeated tautomer/pKa enumeration's whole point.
    """
    import logging

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        # Neutral acetic acid: much higher (less negative) E_tot than the
        # anion below, exactly the "always wins on a raw energy comparison"
        # shape the review flagged.
        acid = Chem.AddHs(Chem.MolFromSmiles("CC(=O)O"))
        AllChem.EmbedMolecule(acid, randomSeed=1)
        acid.SetProp("_Name", "acetic_acid@taut1")
        acid.SetProp("E_tot", "-227.0")
        w.write(acid)

        # Acetate anion, same base id -- a pKa-normalized conjugate base kept
        # under one id by tautomer enumeration.
        acetate = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
        AllChem.EmbedMolecule(acetate, randomSeed=1)
        acetate.SetProp("_Name", "acetic_acid@taut2")
        acetate.SetProp("E_tot", "-226.5")  # higher electronic energy than the acid
        w.write(acetate)

    with caplog.at_level(logging.WARNING, logger="Auto3D.entry.tautomer"):
        out = select_tautomers(str(sdf), k=1)

    mols = list(Chem.SDMolSupplier(out, removeHs=False))
    charges = sorted(Chem.GetFormalCharge(m) for m in mols)
    assert charges == [-1, 0], (
        f"both species must survive selection under separate partitions, got charges {charges}"
    )
    # Each partition is its own reference (only one member per partition
    # here), so both keep a relative energy of exactly zero.
    assert all(float(m.GetProp("E_tautomer_relative(kcal/mol)")) == 0.0 for m in mols)
    assert any("distinct species" in r.message for r in caplog.records), (
        "the species split must be logged, naming the group"
    )


def test_select_tautomers_same_species_case_is_unchanged(tmp_path):
    """Negative control for the fix above: a group that is genuinely one
    species/charge state must still be ranked and truncated to top-k exactly
    as before (see test_select_tautomers_groups_by_id for the full check)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        for name, e in [("molA@taut1", -1.0), ("molA@taut2", -0.5)]:
            m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", name)
            m.SetProp("E_tot", str(e))
            w.write(m)

    out = select_tautomers(str(sdf), k=1)
    mols = list(Chem.SDMolSupplier(out, removeHs=False))
    assert len(mols) == 1  # top-1 within the single (same-species) partition
    assert float(mols[0].GetProp("E_tot")) == -1.0


def test_select_tautomers_skips_implicit_hydrogen_records(tmp_path, caplog):
    """An implicit-H record is a heavy-atom skeleton: ranking it
    against an explicit-H tautomer by electronic energy would compare two
    different species, so it must not reach the output at all. Routed through
    `iter_conformer_records`, the same filter `calc_spe`/`opt_geometry` apply.
    """
    import logging

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.domain.energy import set_e_tot_from_ev
    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        no_h = Chem.MolFromSmiles("CCO")
        AllChem.EmbedMolecule(no_h, randomSeed=1)
        no_h.SetProp("_Name", "mol@taut1")
        set_e_tot_from_ev(no_h, -1.0)
        w.write(no_h)

        with_h = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(with_h, randomSeed=1)
        with_h.SetProp("_Name", "mol@taut2")
        set_e_tot_from_ev(with_h, -2.0)
        w.write(with_h)

    with caplog.at_level(logging.WARNING, logger="Auto3D"):
        out = select_tautomers(str(sdf), k=1)

    mols = list(Chem.SDMolSupplier(out, removeHs=False))
    # Both messages name the same defect from the two sides it can show up on.
    # Unfiltered, the implicit-H record does NOT lose a head-to-head ranking to
    # the explicit-H one: the two have different formulas, so `formula_key`
    # puts each in a group of its own and k=1 keeps a winner from each -- both
    # records survive, which is the length assertion below.
    assert len(mols) == 1, (
        "both records survived: the implicit-H record was not filtered out, "
        "and it partitions separately from the explicit-H one rather than "
        "being ranked against it"
    )
    assert not any(a.GetTotalNumHs() > 0 for a in mols[0].GetAtoms()), (
        "the one surviving record is the implicit-H one, not the explicit-H one"
    )
    assert any("implicit hydrogen" in r.message for r in caplog.records)


def test_select_tautomers_ranks_across_genuine_tautomers(tmp_path):
    """Regression for the slow-suite failure in test_tauto.py::test_get_stable_tautomers2.

    Keto (``CC(=O)C``, acetone) and enol (``CC(O)=C``, prop-1-en-2-ol) share
    one base id, as real tautomer enumeration output does. They are
    constitutional isomers of each other by definition -- same formula
    (C3H6O), same formal charge (0), different connectivity -- which is
    exactly the case a connectivity-sensitive partition key (a canonical
    SMILES, e.g. ``species_key``) gets wrong: it would put each in its own
    singleton partition, so *both* survive a ``k=1`` selection instead of only
    the lower-energy one. That silently turns "select the most stable
    tautomer" into "keep every tautomer", and is what let a bare enol (no
    C=O) reach test_tauto.py's output alongside its keto partner.

    The partition key must instead be (element composition, formal charge)
    only, so these two stay comparable and only the keto form (given the
    lower energy here) survives.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        keto = Chem.AddHs(Chem.MolFromSmiles("CC(=O)C"))
        AllChem.EmbedMolecule(keto, randomSeed=1)
        keto.SetProp("_Name", "acetone@taut1")
        keto.SetProp("E_tot", "-1.0")  # lower (more stable)
        w.write(keto)

        enol = Chem.AddHs(Chem.MolFromSmiles("CC(O)=C"))
        AllChem.EmbedMolecule(enol, randomSeed=1)
        enol.SetProp("_Name", "acetone@taut2")
        enol.SetProp("E_tot", "-0.5")  # higher (less stable)
        w.write(enol)

    out = select_tautomers(str(sdf), k=1)
    mols = list(Chem.SDMolSupplier(out, removeHs=False))
    assert len(mols) == 1, (
        "keto and enol share formula and charge and must be ranked against "
        "each other, not each kept as its own partition's sole survivor"
    )
    substructure = Chem.MolFromSmarts("C=O")
    assert mols[0].HasSubstructMatch(substructure), (
        "the surviving tautomer must be the lower-energy keto form"
    )
    assert float(mols[0].GetProp("E_tautomer_relative(kcal/mol)")) == 0.0


def test_select_tautomers_rejects_nonpositive_k(tmp_path):
    """k < 1 used to silently drop every tautomer (out_mols0[:0]); now rejected."""
    import pytest
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers
    from Auto3D.foundation.exceptions import ConfigurationError

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", "molA@taut1")
        m.SetProp("E_tot", "-1.0")
        w.write(m)

    with pytest.raises(ConfigurationError, match="tauto_k"):
        select_tautomers(str(sdf), k=0)


def test_select_tautomers_rejects_k_and_window_together(tmp_path):
    """This used to be a bare ValueError, not an Auto3DError -- so the
    CLI's differentiated exit code/hint never applied to a direct Python API
    call, only to the CLI's own pre-check in execute_tautomers."""
    import pytest
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers
    from Auto3D.foundation.exceptions import ConfigurationError

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", "molA@taut1")
        m.SetProp("E_tot", "-1.0")
        w.write(m)

    with pytest.raises(ConfigurationError, match="Only one of k or window"):
        select_tautomers(str(sdf), k=1, window=2.0)


def test_select_tautomers_rejects_neither_k_nor_window(tmp_path):
    """Same M29 gap as above, for the neither-given branch."""
    import pytest
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.entry.tautomer import select_tautomers
    from Auto3D.foundation.exceptions import ConfigurationError

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", "molA@taut1")
        m.SetProp("E_tot", "-1.0")
        w.write(m)

    with pytest.raises(ConfigurationError, match="Either k or window needs to be specified"):
        select_tautomers(str(sdf))


def test_select_tautomers_docstring_states_the_partition_rule():
    """``k``/``window`` apply within each ``(formula, formal charge, multiplicity)``
    partition of an id group, not across one -- the docstring must say so."""
    from Auto3D.entry.tautomer import select_tautomers

    assert "partition" in select_tautomers.__doc__.lower()


def test_select_tautomers_keeps_distinct_tautomers_not_conformers_of_one_tautomer(tmp_path):
    """CHEM-3: 2-pyridone and 2-hydroxypyridine with 3 conformers each and k=2
    must return the lowest-energy conformer of EACH distinct tautomer, not 2
    conformers of 2-pyridone and 0 of 2-hydroxypyridine.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.domain.energy import E_TOT_PROP
    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "pyridone.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        # 3 conformers of 2-pyridone (all lower in energy than 2-hydroxypyridine)
        for idx, e_ha in enumerate((-323.500, -323.499, -323.498)):
            m = Chem.AddHs(Chem.MolFromSmiles("O=c1cccc[nH]1"))
            AllChem.EmbedMolecule(m, randomSeed=10 + idx)
            m.SetProp("_Name", "pyridone@taut1")
            m.SetProp(E_TOT_PROP, str(e_ha))
            w.write(m)
        # 3 conformers of 2-hydroxypyridine
        for idx, e_ha in enumerate((-323.495, -323.494, -323.493)):
            m = Chem.AddHs(Chem.MolFromSmiles("Oc1ccccn1"))
            AllChem.EmbedMolecule(m, randomSeed=20 + idx)
            m.SetProp("_Name", "pyridone@taut2")
            m.SetProp(E_TOT_PROP, str(e_ha))
            w.write(m)

    out = select_tautomers(str(sdf), k=2)
    mols = [m for m in Chem.SDMolSupplier(out, removeHs=False) if m is not None]
    assert len(mols) == 2, f"expected 2 distinct tautomers, got {len(mols)}"
    smiles_set = {Chem.MolToSmiles(Chem.RemoveHs(m), isomericSmiles=False) for m in mols}
    assert smiles_set == {
        Chem.MolToSmiles(Chem.MolFromSmiles("O=c1cccc[nH]1"), isomericSmiles=False),
        Chem.MolToSmiles(Chem.MolFromSmiles("Oc1ccccn1"), isomericSmiles=False),
    }, f"both distinct tautomers must be selected, got {smiles_set}"
    energies = [float(m.GetProp(E_TOT_PROP)) for m in mols]
    assert energies == [-323.500, -323.495]


def test_select_tautomers_distinct_tautomers_without_taut_suffix(tmp_path):
    """When input records carry no ``@tautN`` tag, conformers still collapse by
    canonical tautomer connectivity before top-k selection."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.domain.energy import E_TOT_PROP
    from Auto3D.entry.tautomer import select_tautomers

    sdf = tmp_path / "pyridone_notags.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        for idx, e_ha in enumerate((-323.500, -323.499, -323.498)):
            m = Chem.AddHs(Chem.MolFromSmiles("O=c1cccc[nH]1"))
            AllChem.EmbedMolecule(m, randomSeed=30 + idx)
            m.SetProp("_Name", "pyridone")
            m.SetProp(E_TOT_PROP, str(e_ha))
            w.write(m)
        for idx, e_ha in enumerate((-323.495, -323.494, -323.493)):
            m = Chem.AddHs(Chem.MolFromSmiles("Oc1ccccn1"))
            AllChem.EmbedMolecule(m, randomSeed=40 + idx)
            m.SetProp("_Name", "pyridone")
            m.SetProp(E_TOT_PROP, str(e_ha))
            w.write(m)

    out = select_tautomers(str(sdf), k=2)
    mols = [m for m in Chem.SDMolSupplier(out, removeHs=False) if m is not None]
    assert len(mols) == 2
    assert [float(m.GetProp(E_TOT_PROP)) for m in mols] == [-323.500, -323.495]


def test_select_tautomers_rejects_invalid_window_and_booleans(tmp_path):
    """CHEM-3 / API-5: reject negative/zero/non-finite window and bools explicitly."""
    import pytest
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.domain.energy import E_TOT_PROP
    from Auto3D.entry.tautomer import select_tautomers
    from Auto3D.foundation.exceptions import ConfigurationError

    sdf = tmp_path / "in.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", "molA@taut1")
        m.SetProp(E_TOT_PROP, "-1.0")
        w.write(m)

    for bad_kwargs in (
        {"window": 0.0},
        {"window": -1.5},
        {"window": float("nan")},
        {"window": float("inf")},
        {"window": True},
        {"window": False},
        {"k": True},
        {"k": False},
        {"k": -2},
    ):
        with pytest.raises(ConfigurationError):
            select_tautomers(str(sdf), **bad_kwargs)


def test_get_stable_tautomers_validates_selectors_before_calling_main(tmp_path, monkeypatch):
    """API-5: get_stable_tautomers must reject invalid selectors BEFORE running main()."""
    import pytest

    import Auto3D.entry.tautomer as taut_mod
    from Auto3D.foundation.config import Auto3DOptions
    from Auto3D.foundation.exceptions import ConfigurationError

    main_called = []

    def fail_main(_args):
        main_called.append(True)
        raise AssertionError("main() must not be called when tauto_k/tauto_window is invalid")

    monkeypatch.setattr(taut_mod, "main", fail_main)
    args = Auto3DOptions(path=str(tmp_path / "in.smi"), k=1, enumerate_tautomer=True)

    for bad_kwargs in (
        {},
        {"tauto_k": 0},
        {"tauto_k": True},
        {"tauto_window": 0.0},
        {"tauto_window": -1.0},
        {"tauto_window": False},
        {"tauto_k": 1, "tauto_window": 2.0},
    ):
        with pytest.raises(ConfigurationError):
            taut_mod.get_stable_tautomers(args, **bad_kwargs)

    assert main_called == []


def test_get_stable_tautomers_warns_when_enumerate_tautomer_is_false(tmp_path, monkeypatch, caplog):
    """API-5: warn clearly if get_stable_tautomers is called with enumerate_tautomer=False."""
    import logging

    from rdkit import Chem
    from rdkit.Chem import AllChem

    import Auto3D.entry.tautomer as taut_mod
    from Auto3D.domain.energy import E_TOT_PROP
    from Auto3D.foundation.config import Auto3DOptions

    sdf = tmp_path / "main_out.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        AllChem.EmbedMolecule(m, randomSeed=1)
        m.SetProp("_Name", "molA@taut1")
        m.SetProp(E_TOT_PROP, "-1.0")
        w.write(m)

    monkeypatch.setattr(taut_mod, "main", lambda _args: str(sdf))
    args = Auto3DOptions(path=str(tmp_path / "in.smi"), k=1, enumerate_tautomer=False)

    with caplog.at_level(logging.WARNING, logger="Auto3D.entry.tautomer"):
        out = taut_mod.get_stable_tautomers(args, tauto_k=1)

    assert out.endswith("_top_tautomers.sdf")
    assert any("enumerate_tautomer=False" in r.message for r in caplog.records)


def test_select_tautomers_partitions_by_multiplicity_and_skips_unconverged(tmp_path, caplog):
    """CHEM-3: records with different multiplicities stay in separate partitions,
    unconverged records are skipped, input base-ID order is preserved, and window
    boundary uses Hartree subtraction with ULP tolerance.
    """
    import logging

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from Auto3D.domain.convergence import set_converged
    from Auto3D.domain.energy import E_TOT_PROP
    from Auto3D.entry.tautomer import select_tautomers
    from Auto3D.foundation.constants import HARTREE_TO_KCAL_PER_MOL

    sdf = tmp_path / "multi.sdf"
    ref_ha = -150.0
    exact_window_ha = ref_ha + 2.0 / HARTREE_TO_KCAL_PER_MOL
    with Chem.SDWriter(str(sdf)) as w:
        # Base ID 'zeta' written first to verify input base-ID order is preserved
        for name, e_ha, mult, conv in (
            ("zeta@taut1", ref_ha, "1", True),
            ("zeta@taut2", exact_window_ha, "1", True),
            ("zeta@taut3", -155.0, "1", False),  # lower energy, but unconverged -> must skip!
            ("zeta@taut4", -149.0, "3", True),  # different multiplicity -> separate partition!
            ("alpha@taut1", -100.0, "1", True),
        ):
            m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
            AllChem.EmbedMolecule(m, randomSeed=1)
            m.SetProp("_Name", name)
            m.SetProp(E_TOT_PROP, repr(e_ha))
            m.SetProp("multiplicity", mult)
            set_converged(m, conv)
            w.write(m)

    with caplog.at_level(logging.WARNING, logger="Auto3D.entry.tautomer"):
        out = select_tautomers(str(sdf), window=2.0)

    mols = [m for m in Chem.SDMolSupplier(out, removeHs=False) if m is not None]
    names = [m.GetProp("_Name") for m in mols]
    # 'zeta' comes before 'alpha' (input order preserved, not alphabetically sorted)
    assert names == ["zeta", "zeta", "zeta", "alpha"]
    # Unconverged -155.0 record was skipped; exact 2.0 kcal/mol window tautomer kept;
    # triplet partition kept separately.
    energies = [float(m.GetProp(E_TOT_PROP)) for m in mols]
    assert -155.0 not in energies
    assert len([m for m in mols if m.GetProp("_Name") == "zeta"]) == 3
    assert any("unconverged" in r.message.lower() for r in caplog.records)
