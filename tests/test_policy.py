# tests/test_policy.py
"""``Auto3D.engines.models.policy``: the open-shell gate and the CLI import cost.

Two properties pinned here, both from issue #10/#14 in the multi-review audit:

* ``_requires_aimnet`` / ``check_engine_supports_molecules`` used to test
  elements and net charge only. A radical (``[CH3]``, benzyl, ...) requested
  through ANI2x/ANI2xt passed silently and was scored as a different,
  closed-shell species -- wrong energy AND wrong geometry, with nothing in the
  output to notice by. The fix routes radicals through the SAME hard-error
  mechanism charged species already trigger, and adds a warning (once per
  call, not once per molecule) on the AIMNET/custom-NNP path, which has no
  element/charge restriction but is still closed-shell by default.
* ``policy.py`` sits on the CLI's ``--help`` path
  (``presentation.cli.app`` -> ``commands/properties.py`` -> here), so ``torch``
  and ``rdkit`` must not load merely by importing this module -- see
  ``tests/test_import_boundaries.py::test_cli_app_import_does_not_load_torch_or_rdkit``
  for the module-level assertion; the mol-shaped tests below only need rdkit
  because THEY construct molecules, not because importing the module cost it.

Nothing here loads torch models or an NNP: `_requires_aimnet` and
`check_engine_supports_molecules` are pure RDKit + policy logic.
"""

from __future__ import annotations

import logging

import pytest
from rdkit import Chem

from Auto3D.engines.models.policy import (
    _requires_aimnet,
    check_engine_supports_molecules,
    has_dummy_atoms,
)
from Auto3D.foundation.exceptions import ConfigurationError


def _mol(smiles: str, name: str | None = None) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, f"test premise: {smiles!r} must parse"
    if name is not None:
        mol.SetProp("_Name", name)
    return mol


# Methyl radical: a single unpaired electron, net charge 0, every atom inside
# the ANI element set -- so if this molecule requires AIMNET, the ONLY
# possible reason is the radical-electron gate, not charge or element.
METHYL_RADICAL = "[CH3]"
BENZYL_RADICAL = "c1ccccc1[CH2]"


class TestRequiresAimnetCountsRadicalElectrons:
    def test_a_radical_with_in_set_elements_and_no_charge_requires_aimnet(self):
        mol = _mol(METHYL_RADICAL)
        assert Chem.rdmolops.GetFormalCharge(mol) == 0, "test premise: charge must be zero"
        assert _requires_aimnet(mol) is True

    def test_a_closed_shell_in_set_neutral_molecule_does_not_require_aimnet(self):
        assert _requires_aimnet(_mol("CCO")) is False

    def test_charge_alone_still_requires_aimnet(self):
        """The pre-existing gate (C11) must survive the radical addition."""
        assert _requires_aimnet(_mol("[O-]C(=O)C")) is True

    def test_out_of_set_element_alone_still_requires_aimnet(self):
        """Same: phosphorus is outside ANI_ELEMENTS regardless of spin state."""
        assert _requires_aimnet(_mol("CP(C)C")) is True


class TestRequiresAimnetIsPublic:
    """`requires_aimnet` is a public name in the engine policy module,
    not an underscore-prefixed one -- it is a model precondition other
    modules (orchestration's input checks) have to ask about, not an
    implementation detail private to this one."""

    def test_public_name_is_importable_and_behaves_like_the_alias(self):
        from Auto3D.engines.models.policy import requires_aimnet

        assert requires_aimnet(_mol("CCO")) is False
        assert requires_aimnet is _requires_aimnet


class TestCheckEngineSupportsMoleculesRadicalGate:
    """The three cases issue #10 names explicitly."""

    @pytest.mark.parametrize("engine", ["ANI2x", "ANI2xt", "ani2x", "ANI2XT"])
    def test_radical_requested_for_ani_raises_naming_radicals(self, engine):
        """Same hard error charged species already get (issue #10), and the
        message now names radicals as a possible cause -- not just the
        molecule list charged species already produced."""
        mol = _mol(METHYL_RADICAL, name="methyl_radical")

        with pytest.raises(ConfigurationError) as exc_info:
            check_engine_supports_molecules(mol, engine)

        message = str(exc_info.value)
        assert "methyl_radical" in message
        assert "radical" in message.lower()

    def test_radical_requested_for_aimnet_warns_and_does_not_raise(self, caplog):
        mol = _mol(METHYL_RADICAL, name="methyl_radical")

        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mol, "AIMNET")  # must not raise

        assert "open-shell" in caplog.text.lower()

    def test_closed_shell_molecule_is_unaffected_on_either_path(self, caplog):
        mol = _mol("CCO", name="ethanol")

        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mol, "ANI2x")  # must not raise
            check_engine_supports_molecules(mol, "AIMNET")  # must not raise

        assert caplog.text == ""


class TestOpenShellWarningIsBatchedOncePerCall:
    """One warning line per ``check_engine_supports_molecules`` call, not one
    per molecule -- a run over a large SDF must not turn into a wall of
    near-identical log lines (issue #10)."""

    def test_multiple_radicals_in_one_call_produce_exactly_one_warning(self, caplog):
        mols = [
            _mol(METHYL_RADICAL, name="a"),
            _mol(BENZYL_RADICAL, name="b"),
            _mol("CCO", name="c"),  # closed-shell, must not add a second warning
        ]

        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mols, "AIMNET")

        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1

    def test_custom_nnp_path_also_warns_like_aimnet(self, caplog):
        """Any name outside BUILTIN_ANI_MODELS is the same no-restriction,
        closed-shell-by-default path -- a custom NNP path string included."""
        mol = _mol(METHYL_RADICAL, name="methyl_radical")

        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mol, "/path/to/my_model.pt")

        assert "open-shell" in caplog.text.lower()


class TestZwitterionWarning:
    """A net-zero zwitterion passes the charge/element/radical gate (its net
    formal charge is 0), so it reaches ANI2x/ANI2xt silently -- the ANI
    networks take no total-charge input and were parameterized on
    net-neutral, closed-shell molecules, so a zwitterion's internal charge
    separation is an extrapolation for them."""

    def test_net_zero_zwitterion_under_ani_warns(self, caplog):
        mol = _mol("[NH3+]CC(=O)[O-]")
        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mol, "ANI2x")
        assert "zwitterion" in caplog.text.lower()

    @pytest.mark.parametrize(
        "smiles",
        [
            "[O-][N+](=O)c1ccccc1",  # nitrobenzene: the cation is bonded to the anion
            "[O-][n+]1ccccc1",  # pyridine N-oxide: same adjacency, aromatic
        ],
    )
    def test_a_charge_pair_drawn_on_adjacent_atoms_is_not_a_zwitterion(self, caplog, smiles):
        """A cation directly bonded to an anion is one functional group drawn
        with formal charges, not two charge-separated sites (R54, chemistry
        review I1/M3): each has a directly-bonded neighbor of the opposite
        sign, so neither is "free" and the warning must stay silent."""
        mol = _mol(smiles)
        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mol, "ANI2x")
        assert caplog.text == ""


class TestHasDummyAtoms:
    """An R-group placeholder (``*``, ``[3*]``) is not a species.

    AIMNet2 uses embedding index 0 as its padding slot, so a dummy atom is
    scored as a zero-feature ghost rather than rejected; ANI refuses it as
    out-of-set. The predicate is what lets every record seam skip such a
    record with a warning instead of handing it to a model. Reached through a
    delegate in ``policy`` (defined in ``foundation.utils.molprops``, which
    ``sdf_io`` can reach without the ``foundation -> engines`` import a
    shared definition in this module would need).
    """

    @pytest.mark.parametrize(
        "smi,expected",
        [("*CCO", True), ("[3*]C(=O)N", True), ("[*]c1ccccc1", True), ("CCO", False)],
    )
    def test_dummy_atoms_are_detected(self, smi, expected):
        assert has_dummy_atoms(_mol(smi)) is expected


class TestExplicitMultiplicityPolicy:
    """NNP-5: Explicit SDF multiplicity > 1 is open-shell without mutating mol."""

    def test_triplet_o2_with_explicit_multiplicity_requires_aimnet_and_rejected_on_ani(self):
        mol = _mol("O=O", name="triplet_o2")
        mol.SetProp("multiplicity", "3")

        assert _requires_aimnet(mol) is True
        assert mol.GetProp("multiplicity") == "3"  # read-only, not mutated

        for engine in ("ANI2x", "ANI2xt", "ani2x"):
            with pytest.raises(ConfigurationError) as exc_info:
                check_engine_supports_molecules(mol, engine)
            assert "triplet_o2" in str(exc_info.value)

    def test_triplet_o2_with_explicit_multiplicity_warns_on_aimnet(self, caplog):
        mol = _mol("O=O", name="triplet_o2")
        mol.SetProp("multiplicity", "3")

        with caplog.at_level(logging.WARNING):
            check_engine_supports_molecules(mol, "AIMNET")
        assert "open-shell" in caplog.text.lower()

    def test_invalid_multiplicity_is_ignored_without_mutating_mol(self):
        for bad in ("not_an_int", "-1", "0", "2", "999"):
            mol = _mol("O=O", name="o2_bad_mult")
            mol.SetProp("multiplicity", bad)
            assert _requires_aimnet(mol) is False
            assert mol.HasProp("multiplicity")
            assert mol.GetProp("multiplicity") == bad

    def test_explicit_singlet_multiplicity_on_closed_shell_is_allowed_on_ani(self):
        mol = _mol("CCO", name="ethanol")
        mol.SetProp("multiplicity", "1")
        assert _requires_aimnet(mol) is False
        check_engine_supports_molecules(mol, "ANI2x")


class TestAimnet2FamilyBounds:
    """NNP-5: Known AIMNet2 family element and charge restrictions."""

    @pytest.mark.parametrize("engine", ["aimnet2-rxn", "aimnet2-rxn_0", "aimnet2_rxn_1"])
    def test_aimnet2_rxn_accepts_neutral_chno_and_rejects_other_elements_and_ions(self, engine):
        check_engine_supports_molecules([_mol("CCO", "eth"), _mol("CN", "meam")], engine)

        with pytest.raises(ConfigurationError) as exc_el:
            check_engine_supports_molecules(_mol("CF", "fluoromethane"), engine)
        assert "fluoromethane" in str(exc_el.value)

        with pytest.raises(ConfigurationError) as exc_chg:
            check_engine_supports_molecules(_mol("CC(=O)[O-]", "acetate"), engine)
        assert "acetate" in str(exc_chg.value)
        assert "neutral" in str(exc_chg.value).lower()

    @pytest.mark.parametrize("engine", ["aimnet2-pd", "aimnet2-pd_0", "AIMNET2-PD"])
    def test_aimnet2_pd_accepts_pd_and_rejects_as_and_fe(self, engine):
        check_engine_supports_molecules([_mol("[Pd]", "pd_atom"), _mol("C[Se]C", "sel")], engine)

        with pytest.raises(ConfigurationError) as exc_as:
            check_engine_supports_molecules(_mol("[AsH3]", "arsine"), engine)
        assert "arsine" in str(exc_as.value)

        with pytest.raises(ConfigurationError) as exc_fe:
            check_engine_supports_molecules(_mol("[Fe]", "iron"), engine)
        assert "iron" in str(exc_fe.value)

    @pytest.mark.parametrize(
        "engine",
        ["AIMNET", "aimnet2", "aimnet2-2025", "aimnet2-nse", "aimnet2-b973c", "aimnet2-wb97m-d3_0"],
    )
    def test_standard_aimnet2_accepts_as_and_ions_and_rejects_pd_and_fe(self, engine):
        check_engine_supports_molecules(
            [_mol("[AsH3]", "arsine"), _mol("CC(=O)[O-]", "acetate")], engine
        )

        with pytest.raises(ConfigurationError) as exc_pd:
            check_engine_supports_molecules(_mol("[Pd]", "pd_atom"), engine)
        assert "pd_atom" in str(exc_pd.value)

        with pytest.raises(ConfigurationError) as exc_fe:
            check_engine_supports_molecules(_mol("[Fe]", "iron"), engine)
        assert "iron" in str(exc_fe.value)

    def test_custom_paths_and_unknown_names_degrade_gracefully(self):
        fe = _mol("[Fe]", "iron")
        check_engine_supports_molecules(fe, "/path/to/custom_iron_nnp.pt")
        check_engine_supports_molecules(fe, "./custom_iron_nnp.pt")
        check_engine_supports_molecules(fe, "aimnet2-unknown-future")
