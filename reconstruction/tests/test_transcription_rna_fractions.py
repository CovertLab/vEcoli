"""
Tests for the RNA subgroup mass accounting in
reconstruction.ecoli.dataclasses.process.transcription:
Transcription.get_rna_class_masses() and Transcription.get_rna_fractions().

The synthetic tests always run. The tests marked as using ``sim_data`` load a
fitted sim_data pickle (default ``out/kb/simData.cPickle``, override with the
``VECOLI_TEST_SIM_DATA`` environment variable) and are skipped if it is absent.
"""

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from reconstruction.ecoli.dataclasses.process.transcription import Transcription
import reconstruction.ecoli.fit_sim_data_1 as fit_sim_data_1
from wholecell.utils import units
from wholecell.utils.unit_struct_array import UnitStructArray

MW_UNITS = units.g / units.mol
REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DATA_PATH = Path(
    os.environ.get("VECOLI_TEST_SIM_DATA", REPO_ROOT / "out" / "kb" / "simData.cPickle")
)


# ---------------------------------------------------------------------------
# Synthetic transcription units
# ---------------------------------------------------------------------------
# idx  type                  mw     rRNA_mw  tRNA_mw
#  0   rRNA operon           5000   4500     100    (100 embedded tRNA, 400 spacer)
#  1   tRNA, two cistrons     300      0     250    (50 of leader/spacer)
#  2   mRNA                  1200      0       0
#  3   mRNA-miscRNA hybrid    800      0       0
#  4   miscRNA only           200      0       0
SYNTHETIC_RNAS = [
    ("RRNA-TU", True, False, False, False, True, 5000.0, 4500.0, 100.0),
    ("TRNA-TU", False, True, False, False, True, 300.0, 0.0, 250.0),
    ("MRNA-TU", False, False, True, False, False, 1200.0, 0.0, 0.0),
    ("HYBRID-TU", False, False, True, True, False, 800.0, 0.0, 0.0),
    ("MISC-TU", False, False, False, True, False, 200.0, 0.0, 0.0),
]
SYNTHETIC_COUNTS = np.array([2.0, 10.0, 5.0, 3.0, 7.0])
# Expected subgroup masses (g/mol) for SYNTHETIC_COUNTS
EXPECTED_RRNA = 2 * 4500.0
EXPECTED_TRNA = 10 * 250.0 + 2 * 100.0
EXPECTED_MRNA = 5 * 1200.0 + 3 * 800.0


def make_synthetic_transcription(counts=SYNTHETIC_COUNTS):
    """Transcription instance holding only the attributes used by
    get_rna_class_masses() and get_rna_fractions()."""
    dtype = [
        ("id", "U16"),
        ("is_rRNA", "bool"),
        ("is_tRNA", "bool"),
        ("is_mRNA", "bool"),
        ("is_miscRNA", "bool"),
        ("includes_tRNA", "bool"),
        ("mw", "f8"),
        ("rRNA_mw", "f8"),
        ("tRNA_mw", "f8"),
    ]
    field_units = {name: None for name, _ in dtype}
    field_units.update({"mw": MW_UNITS, "rRNA_mw": MW_UNITS, "tRNA_mw": MW_UNITS})

    transcription = Transcription.__new__(Transcription)
    transcription.rna_data = UnitStructArray(
        np.array(SYNTHETIC_RNAS, dtype=dtype), field_units
    )
    transcription._ppgpp_expression_set = True
    transcription._basal_rna_fractions = {"rRNA": 0.8, "tRNA": 0.15, "mRNA": 0.05}
    transcription.expression_from_ppgpp = lambda ppgpp: counts / counts.sum()
    return transcription


class TestRnaClassMassesSynthetic:
    def test_class_masses(self):
        masses = make_synthetic_transcription().get_rna_class_masses(SYNTHETIC_COUNTS)

        assert set(masses) == {"rRNA", "tRNA", "mRNA"}
        for mass in masses.values():
            assert units.hasUnit(mass)
        assert masses["rRNA"].asNumber(MW_UNITS) == pytest.approx(EXPECTED_RRNA)
        assert masses["tRNA"].asNumber(MW_UNITS) == pytest.approx(EXPECTED_TRNA)
        assert masses["mRNA"].asNumber(MW_UNITS) == pytest.approx(EXPECTED_MRNA)

    def test_embedded_trna_counted_as_trna(self):
        # Only the rRNA operon is expressed: its mature rRNA is rRNA mass, its
        # embedded tRNA is tRNA mass, and its spacer is not counted at all.
        counts = np.array([3.0, 0, 0, 0, 0])
        masses = make_synthetic_transcription().get_rna_class_masses(counts)

        assert masses["rRNA"].asNumber(MW_UNITS) == pytest.approx(3 * 4500.0)
        assert masses["tRNA"].asNumber(MW_UNITS) == pytest.approx(3 * 100.0)
        assert masses["mRNA"].asNumber(MW_UNITS) == 0
        total = sum(m.asNumber(MW_UNITS) for m in masses.values())
        assert total == pytest.approx(3 * (5000.0 - 400.0))

    def test_mature_trna_mass_excludes_tu_processing_regions(self):
        counts = np.array([0, 4.0, 0, 0, 0])
        masses = make_synthetic_transcription().get_rna_class_masses(counts)

        assert masses["tRNA"].asNumber(MW_UNITS) == pytest.approx(4 * 250.0)
        assert masses["rRNA"].asNumber(MW_UNITS) == 0
        assert masses["mRNA"].asNumber(MW_UNITS) == 0

    def test_mixed_and_misc_tus(self):
        # mRNA-miscRNA hybrids count as mRNA with their full TU mass;
        # miscRNA-only TUs are not part of any subgroup.
        masses = make_synthetic_transcription().get_rna_class_masses(
            np.array([0, 0, 0, 2.0, 0])
        )
        assert masses["mRNA"].asNumber(MW_UNITS) == pytest.approx(2 * 800.0)
        assert masses["rRNA"].asNumber(MW_UNITS) == 0
        assert masses["tRNA"].asNumber(MW_UNITS) == 0

        masses = make_synthetic_transcription().get_rna_class_masses(
            np.array([0, 0, 0, 0, 9.0])
        )
        for mass in masses.values():
            assert mass.asNumber(MW_UNITS) == 0

    def test_masses_are_linear_in_counts(self):
        transcription = make_synthetic_transcription()
        a = transcription.get_rna_class_masses(SYNTHETIC_COUNTS)
        b = transcription.get_rna_class_masses(2.5 * SYNTHETIC_COUNTS)
        for rna_class in a:
            assert b[rna_class].asNumber(MW_UNITS) == pytest.approx(
                2.5 * a[rna_class].asNumber(MW_UNITS)
            )


class TestRnaFractionsSynthetic:
    def test_fractions_normalized(self):
        fractions = make_synthetic_transcription().get_rna_fractions(1.0)
        total = EXPECTED_RRNA + EXPECTED_TRNA + EXPECTED_MRNA

        assert set(fractions) == {"rRNA", "tRNA", "mRNA"}
        for value in fractions.values():
            assert not units.hasUnit(value)
            assert isinstance(float(value), float)
        assert sum(fractions.values()) == pytest.approx(1.0, abs=1e-12)
        assert fractions["rRNA"] == pytest.approx(EXPECTED_RRNA / total)
        assert fractions["tRNA"] == pytest.approx(EXPECTED_TRNA / total)
        assert fractions["mRNA"] == pytest.approx(EXPECTED_MRNA / total)

    def test_fractions_independent_of_expression_scale(self):
        a = make_synthetic_transcription(SYNTHETIC_COUNTS).get_rna_fractions(1.0)
        b = make_synthetic_transcription(1e3 * SYNTHETIC_COUNTS).get_rna_fractions(1.0)
        for rna_class in a:
            assert b[rna_class] == pytest.approx(a[rna_class], rel=1e-12)

    def test_fallback_before_ppgpp_initialization(self):
        transcription = make_synthetic_transcription()
        transcription._ppgpp_expression_set = False

        def fail(ppgpp):
            raise AssertionError("ppGpp expression must not be used")

        transcription.expression_from_ppgpp = fail
        fractions = transcription.get_rna_fractions(1.0)
        assert fractions is transcription._basal_rna_fractions


# ---------------------------------------------------------------------------
# Fitted sim_data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim_data():
    """Fitted sim_data with ppGpp expression re-initialized to the state in
    which the parca calls get_rna_fractions() (set_ppgpp_expression() at the
    end of basal_specs; later parca steps rescale exp_free/exp_ppgpp, but
    fit_cistron_expression["basal"] is not changed after basal_specs)."""
    if not SIM_DATA_PATH.exists():
        pytest.skip(f"sim_data not found at {SIM_DATA_PATH}")
    with open(SIM_DATA_PATH, "rb") as f:
        sim_data = pickle.load(f)
    sim_data.process.transcription.set_ppgpp_expression(sim_data)
    return sim_data


def unique_doubling_times(sim_data):
    """Distinct condition doubling times (Unum values are not hashable)."""
    by_minutes = {}
    for doubling_time in sim_data.condition_to_doubling_time.values():
        by_minutes.setdefault(doubling_time.asNumber(units.min), doubling_time)
    return [by_minutes[key] for key in sorted(by_minutes)]


def basal_ppgpp(sim_data):
    return sim_data.growth_rate_parameters.get_ppGpp_conc(
        sim_data.condition_to_doubling_time["basal"]
    )


class TestRnaFractionsSimData:
    def test_class_masks(self, sim_data):
        rna_data = sim_data.process.transcription.rna_data
        is_rRNA = rna_data["is_rRNA"]
        is_tRNA = rna_data["is_tRNA"]
        is_mRNA = rna_data["is_mRNA"]
        is_miscRNA = rna_data["is_miscRNA"]
        rRNA_mw = rna_data["rRNA_mw"].asNumber(MW_UNITS)
        tRNA_mw = rna_data["tRNA_mw"].asNumber(MW_UNITS)

        # Subgroups are disjoint, so no TU is counted twice
        assert not np.any(is_rRNA & is_tRNA)
        assert not np.any(is_rRNA & is_mRNA)
        assert not np.any(is_tRNA & is_mRNA)
        # tRNA mass outside tRNA TUs exists only in rRNA operons
        assert np.all(tRNA_mw[is_mRNA] == 0)
        assert np.any(tRNA_mw[is_rRNA] > 0)
        # rRNA mass exists only in rRNA TUs
        assert np.all(rRNA_mw[~is_rRNA] == 0)
        # Every rRNA and tRNA TU has mature mass
        assert np.all(rRNA_mw[is_rRNA] > 0)
        assert np.all(tRNA_mw[is_tRNA] > 0)
        # miscRNA-only TUs are not expressed, so excluding them loses no mass
        misc_only = is_miscRNA & ~(is_rRNA | is_tRNA | is_mRNA)
        expression = sim_data.process.transcription.expression_from_ppgpp(
            basal_ppgpp(sim_data)
        )
        assert np.all(expression[misc_only] == 0)

    def test_fractions_normalized(self, sim_data):
        transcription = sim_data.process.transcription
        for doubling_time in unique_doubling_times(sim_data):
            ppgpp = sim_data.growth_rate_parameters.get_ppGpp_conc(doubling_time)
            fractions = transcription.get_rna_fractions(ppgpp)
            assert set(fractions) == {"rRNA", "tRNA", "mRNA"}
            assert sum(fractions.values()) == pytest.approx(1.0, abs=1e-12)
            assert all(0 < value < 1 for value in fractions.values())

    def test_round_trip_with_set_initial_rna_expression(self, sim_data):
        # get_rna_class_masses() must book mass exactly as
        # setInitialRnaExpression() allocates it, so the masses of the counts
        # it returns reproduce the fractions it was given in every condition.
        transcription = sim_data.process.transcription
        expression = transcription.rna_expression["basal"]
        for doubling_time in unique_doubling_times(sim_data):
            ppgpp = sim_data.growth_rate_parameters.get_ppGpp_conc(doubling_time)
            fractions = transcription.get_rna_fractions(ppgpp)
            counts = fit_sim_data_1.setInitialRnaExpression(
                sim_data, expression, doubling_time
            )
            masses = transcription.get_rna_class_masses(counts)
            total = masses["rRNA"] + masses["tRNA"] + masses["mRNA"]
            for rna_class, mass in masses.items():
                assert (mass / total).asNumber() == pytest.approx(
                    fractions[rna_class], abs=1e-12
                ), (rna_class, doubling_time)

    def test_basal_fractions_match_measured(self, sim_data):
        # At the basal ppGpp concentration the ppGpp expression model must
        # reproduce the measured fractions it was built from.
        transcription = sim_data.process.transcription
        measured = sim_data.mass.get_basal_rna_fractions()
        model = transcription.get_rna_fractions(basal_ppgpp(sim_data))

        assert model["mRNA"] == pytest.approx(measured["mRNA"], rel=0.01)
        assert model["rRNA"] == pytest.approx(measured["rRNA"], rel=0.02)
        assert model["tRNA"] == pytest.approx(measured["tRNA"], rel=0.02)

    def test_basal_and_equivalent_tf_condition_physiology_agree(self, sim_data):
        # The basal cell is built before ppGpp expression is initialized
        # (measured fractions); TF-condition cells with basal physiology are
        # built after it (model fractions). Both must give the same RNA counts.
        transcription = sim_data.process.transcription
        expression = transcription.rna_expression["basal"]
        doubling_time = sim_data.condition_to_doubling_time["basal"]
        is_mRNA = transcription.rna_data["is_mRNA"]

        tf_condition = fit_sim_data_1.setInitialRnaExpression(
            sim_data, expression, doubling_time
        )
        transcription._ppgpp_expression_set = False
        try:
            basal = fit_sim_data_1.setInitialRnaExpression(
                sim_data, expression, doubling_time
            )
        finally:
            transcription._ppgpp_expression_set = True

        # Both are normalized to total counts; compare scale-free quantities.
        # mRNA distribution is unchanged: one common scale factor
        expressed = is_mRNA & (basal > 0)
        mrna_ratio = tf_condition[expressed] / basal[expressed]
        np.testing.assert_allclose(mrna_ratio, mrna_ratio[0], rtol=1e-10)

        # Subgroup mass fractions agree (the pre-fix cistron mass basis gave a
        # TF-condition mRNA fraction 7.5% below the basal cell's)
        def mass_fractions(counts):
            masses = transcription.get_rna_class_masses(counts)
            total = masses["rRNA"] + masses["tRNA"] + masses["mRNA"]
            return {k: (v / total).asNumber() for k, v in masses.items()}

        tf_fractions = mass_fractions(tf_condition)
        basal_fractions = mass_fractions(basal)
        assert tf_fractions["mRNA"] == pytest.approx(basal_fractions["mRNA"], rel=0.01)
        assert tf_fractions["rRNA"] == pytest.approx(basal_fractions["rRNA"], rel=0.02)
        assert tf_fractions["tRNA"] == pytest.approx(basal_fractions["tRNA"], rel=0.02)
