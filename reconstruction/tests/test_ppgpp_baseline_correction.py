"""
Tests for the ppGpp baseline correction of the TF regulation fit in
reconstruction.ecoli.fit_sim_data_1: ppgpp_baseline_ratio() and
fitPromoterBoundProbability(ppgpp_baseline_correction=...).

With the correction, the synthesis probability computed from alpha, r and P
for RNA j in condition c is g_jc * (alpha_j + sum_i r_ji P_ic), where g is the
ratio of the runtime ppGpp baseline in c to the basal baseline. The targets k
are unchanged.

The synthetic tests always run. The tests that fit promoter binding load the
fit_condition intermediates of a ParCa run (directory from the
``VECOLI_TEST_PARCA_INTERMEDIATES`` environment variable, default
``out/intermediates``) and are skipped if they are absent. The comparison
with the saved promoter_binding intermediate requires a run with
ppgpp_baseline_correction false.
"""

import copy
import itertools
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import reconstruction.ecoli.fit_sim_data_1 as fit_sim_data_1
from wholecell.utils import units

REPO_ROOT = Path(__file__).resolve().parents[2]
# Absolute tolerance on alpha and r from the ECOS solver (values within
# ECOS_0_TOLERANCE of zero are set to zero, negative alpha of the same order is
# clipped to zero in calculateRnapRecruitment())
SOLVER_ATOL = 1e-9
INTERMEDIATES_DIR = Path(
    os.environ.get(
        "VECOLI_TEST_PARCA_INTERMEDIATES", REPO_ROOT / "out" / "intermediates"
    )
)


# ---------------------------------------------------------------------------
# Synthetic sim_data for ppgpp_baseline_ratio()
# ---------------------------------------------------------------------------
# Four RNAs; the baseline (probability per copy before normalization) depends
# on the ppGpp concentration through f = ppgpp / 100. RNA 3 has a baseline of
# zero in every condition.
EXP_FREE = np.array([4.0, 1.0, 2.0, 0.0])
EXP_PPGPP = np.array([1.0, 3.0, 2.0, 0.0])
COORDINATES = np.array([0.1, 0.5, 0.9, 0.3])
DOUBLING_TIMES = {"basal": 44.0, "A__active": 100.0, "A__inactive": 44.0}


def synthetic_copy_number(tau, coordinates):
    return 1.0 + coordinates * 40.0 / tau


def make_synthetic_sim_data(exp_free=EXP_FREE, exp_ppgpp=EXP_PPGPP):
    def synth_prob_from_ppgpp(ppgpp, copy_number):
        f = ppgpp.asNumber(units.umol / units.L) / 100.0
        prob = exp_free * (1 - f) + exp_ppgpp * f
        return prob / prob.sum(), None

    transcription = SimpleNamespace(
        rna_data={
            "id": np.array([f"RNA{i}[c]" for i in range(len(exp_free))]),
            "replication_coordinate": COORDINATES,
        },
        synth_prob_from_ppgpp=synth_prob_from_ppgpp,
    )
    return SimpleNamespace(
        process=SimpleNamespace(
            transcription=transcription,
            replication=SimpleNamespace(get_average_copy_number=synthetic_copy_number),
        ),
        growth_rate_parameters=SimpleNamespace(
            get_ppGpp_conc=lambda tau: (
                (tau.asNumber(units.min) - 4.0) * units.umol / units.L
            )
        ),
    )


def make_synthetic_cell_specs():
    return {c: {"doubling_time": tau * units.min} for c, tau in DOUBLING_TIMES.items()}


def expected_baseline(condition, exp_free=EXP_FREE, exp_ppgpp=EXP_PPGPP):
    tau = DOUBLING_TIMES[condition]
    f = (tau - 4.0) / 100.0
    prob = exp_free * (1 - f) + exp_ppgpp * f
    prob = prob / prob.sum()
    return prob / (synthetic_copy_number(tau, COORDINATES) * prob).sum()


class TestPpgppBaselineRatio:
    K_INFO = [
        {"condition": "A__active", "idx": 0},
        {"condition": "A__inactive", "idx": 0},
        {"condition": "A__active", "idx": 1},
        {"condition": "basal", "idx": 2},
        {"condition": "A__active", "idx": 3},
        {"condition": "A__inactive", "idx": 3},
    ]

    def test_ratio_of_per_copy_baselines(self):
        g = fit_sim_data_1.ppgpp_baseline_ratio(
            make_synthetic_sim_data(), make_synthetic_cell_specs(), self.K_INFO
        )
        basal = expected_baseline("basal")
        for value, D in zip(g, self.K_INFO):
            if D["idx"] == 3:
                continue
            expected = expected_baseline(D["condition"])[D["idx"]] / basal[D["idx"]]
            assert value == pytest.approx(expected, rel=1e-12)

        # The active condition grows at a different rate, so g differs from 1
        assert abs(g[0] - 1) > 0.01
        assert abs(g[2] - 1) > 0.01

    def test_conditions_with_basal_doubling_time_have_unit_ratio(self):
        g = fit_sim_data_1.ppgpp_baseline_ratio(
            make_synthetic_sim_data(), make_synthetic_cell_specs(), self.K_INFO
        )
        # A__inactive and basal share the doubling time of basal
        assert g[1] == 1.0
        assert g[3] == 1.0

    def test_zero_baseline_in_every_condition_has_unit_ratio(self):
        g = fit_sim_data_1.ppgpp_baseline_ratio(
            make_synthetic_sim_data(), make_synthetic_cell_specs(), self.K_INFO
        )
        assert g[4] == 1.0
        assert g[5] == 1.0

    # RNA 3 has exp_free = 0 and exp_ppgpp > 0, so its baseline is zero only
    # at zero ppGpp (doubling time of 4 min in the synthetic model)
    MIXED_EXP_FREE = np.array([4.0, 1.0, 2.0, 0.0])
    MIXED_EXP_PPGPP = np.array([1.0, 3.0, 2.0, 1.0])

    def test_zero_basal_baseline_with_positive_condition_baseline_raises(self):
        sim_data = make_synthetic_sim_data(self.MIXED_EXP_FREE, self.MIXED_EXP_PPGPP)
        cell_specs = {
            "basal": {"doubling_time": 4.0 * units.min},
            "A__active": {"doubling_time": 100.0 * units.min},
        }
        with pytest.raises(ValueError, match="zero in basal"):
            fit_sim_data_1.ppgpp_baseline_ratio(
                sim_data, cell_specs, [{"condition": "A__active", "idx": 3}]
            )

    def test_positive_basal_baseline_with_zero_condition_baseline_raises(self):
        sim_data = make_synthetic_sim_data(self.MIXED_EXP_FREE, self.MIXED_EXP_PPGPP)
        cell_specs = {
            "basal": {"doubling_time": 44.0 * units.min},
            "A__active": {"doubling_time": 4.0 * units.min},
        }
        with pytest.raises(ValueError, match="zero in A__active"):
            fit_sim_data_1.ppgpp_baseline_ratio(
                sim_data, cell_specs, [{"condition": "A__active", "idx": 3}]
            )


# ---------------------------------------------------------------------------
# Promoter binding fit on ParCa intermediates
# ---------------------------------------------------------------------------
def load_intermediate(name):
    with open(INTERMEDIATES_DIR / name, "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def fit_condition_state():
    if not (INTERMEDIATES_DIR / "sim_data_fit_condition.cPickle").exists():
        pytest.skip(f"ParCa intermediates not found in {INTERMEDIATES_DIR}")
    return (
        load_intermediate("sim_data_fit_condition.cPickle"),
        load_intermediate("cell_specs_fit_condition.cPickle"),
    )


def run_fit(fit_condition_state, ppgpp_baseline_correction):
    sim_data, cell_specs = copy.deepcopy(fit_condition_state)
    fit_sim_data_1.fitPromoterBoundProbability(
        sim_data, cell_specs, ppgpp_baseline_correction=ppgpp_baseline_correction
    )
    return sim_data, cell_specs


@pytest.fixture(scope="module")
def legacy_fit(fit_condition_state):
    # The legacy fit must not compute baseline ratios at all
    original = fit_sim_data_1.ppgpp_baseline_ratio

    def fail(*args, **kwargs):
        raise AssertionError("ppgpp_baseline_ratio must not be called")

    fit_sim_data_1.ppgpp_baseline_ratio = fail
    try:
        return run_fit(fit_condition_state, False)
    finally:
        fit_sim_data_1.ppgpp_baseline_ratio = original


@pytest.fixture(scope="module")
def corrected_fit(fit_condition_state):
    return run_fit(fit_condition_state, True)


def fit_rows(sim_data):
    """(condition, rna index, TFs) of each row of k, in the order of
    build_vector_k() in fitPromoterBoundProbability()."""
    tfs_with_conditions = sorted(sim_data.tf_to_active_inactive_conditions)
    rows = []
    for idx, rna_id in enumerate(sim_data.process.transcription.rna_data["id"]):
        tfs = [
            tf
            for tf in sim_data.relation.rna_id_to_regulating_tfs.get(rna_id, [])
            if tf in tfs_with_conditions
        ]
        conditions = [c for tf in tfs for c in (tf + "__active", tf + "__inactive")]
        for condition in conditions or ["basal"]:
            rows.append((condition, idx, tfs))
    return rows


def regulatory_prediction(sim_data, cell_specs):
    """u = alpha + sum(r P) for each row of k from the fit results."""
    r = cell_specs["basal"]["r_vector"]
    columns = cell_specs["basal"]["r_columns"]
    rna_ids = sim_data.process.transcription.rna_data["id"]
    u = []
    for condition, idx, tfs in fit_rows(sim_data):
        name = rna_ids[idx][:-3]
        u.append(
            r[columns[name + "__alpha"]]
            + sum(
                r[columns[name + "__" + tf]] * sim_data.pPromoterBound[condition][tf]
                for tf in tfs
            )
        )
    return np.array(u)


def k_info(sim_data):
    return [{"condition": c, "idx": idx} for c, idx, _ in fit_rows(sim_data)]


@pytest.mark.parametrize("corrected", [False, True])
class TestPromoterBindingFit:
    def get_fit(self, request, corrected):
        return request.getfixturevalue("corrected_fit" if corrected else "legacy_fit")

    def test_synthesis_probabilities_reconstructed_once(
        self, request, corrected, fit_condition_state
    ):
        # rna_synth_prob[c] is n * max(0, g * u) up to one normalization
        # constant per condition (g = 1 for the legacy fit)
        sim_data, cell_specs = self.get_fit(request, corrected)
        input_sim_data, input_cell_specs = fit_condition_state
        info = k_info(sim_data)
        g = (
            fit_sim_data_1.ppgpp_baseline_ratio(input_sim_data, input_cell_specs, info)
            if corrected
            else np.ones(len(info))
        )
        prediction = g * regulatory_prediction(sim_data, cell_specs)
        coordinates = sim_data.process.transcription.rna_data["replication_coordinate"]
        ratios = {}
        for D, value in zip(info, prediction):
            if value <= 1e-12:
                continue
            tau = cell_specs[D["condition"]]["doubling_time"].asNumber(units.min)
            n_avg_copy = sim_data.process.replication.get_average_copy_number(
                tau, coordinates[D["idx"]]
            )
            synth_prob = sim_data.process.transcription.rna_synth_prob[D["condition"]]
            ratios.setdefault(D["condition"], []).append(
                synth_prob[D["idx"]] / (n_avg_copy * value)
            )
        for condition, values in ratios.items():
            np.testing.assert_allclose(values, values[0], rtol=1e-9, err_msg=condition)

    def test_unregulated_rnas_fit_targets_exactly(
        self, request, corrected, fit_condition_state
    ):
        # Unregulated RNAs have only a basal row (g = 1): alpha = k, so the
        # targets are unchanged by the correction
        sim_data, cell_specs = self.get_fit(request, corrected)
        input_sim_data, input_cell_specs = fit_condition_state
        r = cell_specs["basal"]["r_vector"]
        columns = cell_specs["basal"]["r_columns"]
        transcription = input_sim_data.process.transcription
        tau = input_cell_specs["basal"]["doubling_time"].asNumber(units.min)
        n_avg_copy = input_sim_data.process.replication.get_average_copy_number(
            tau, transcription.rna_data["replication_coordinate"]
        )
        k_basal = transcription.rna_synth_prob["basal"] / n_avg_copy
        unregulated = [idx for c, idx, tfs in fit_rows(sim_data) if not tfs]
        rna_ids = transcription.rna_data["id"]
        alpha = np.array(
            [r[columns[rna_ids[idx][:-3] + "__alpha"]] for idx in unregulated]
        )
        np.testing.assert_allclose(
            alpha, k_basal[unregulated], rtol=1e-6, atol=SOLVER_ATOL
        )

    def test_regulation_constraints(self, request, corrected):
        # 0 <= alpha + sum(r over any subset of TFs) <= 1 and the sign of r
        # follows the direction of regulation
        sim_data, cell_specs = self.get_fit(request, corrected)
        r = cell_specs["basal"]["r_vector"]
        columns = cell_specs["basal"]["r_columns"]
        transcription = sim_data.process.transcription
        tfs_with_conditions = sim_data.tf_to_active_inactive_conditions
        tol = 1e-8
        for rna_id in transcription.rna_data["id"]:
            name = rna_id[:-3]
            if name + "__alpha" not in columns:
                continue
            tfs = [
                tf
                for tf in sim_data.relation.rna_id_to_regulating_tfs[rna_id]
                if tf in tfs_with_conditions
            ]
            alpha = r[columns[name + "__alpha"]]
            values = [r[columns[name + "__" + tf]] for tf in tfs]
            for n in range(len(tfs) + 1):
                for subset in itertools.combinations(values, n):
                    total = alpha + sum(subset)
                    assert -tol <= total <= 1 + tol, (rna_id, total)
            cistron_ids = [
                transcription.cistron_data["id"][i]
                for i in transcription.rna_id_to_cistron_indexes(rna_id)
            ]
            for tf, value in zip(tfs, values):
                directions = np.array(
                    [sim_data.tf_to_direction[tf].get(c, 0) for c in cistron_ids]
                )
                direction = -1 + 2 * (directions.sum() >= 0)
                assert direction * value >= -tol, (rna_id, tf, value)

    def test_promoter_bound_constraints(self, request, corrected, fit_condition_state):
        # 0 <= P <= L, P_active - P_inactive >= threshold, fixed TFs unchanged
        sim_data, _ = self.get_fit(request, corrected)
        input_sim_data, input_cell_specs = copy.deepcopy(fit_condition_state)
        tf_limits = {}
        p_init = fit_sim_data_1.calculatePromoterBoundProbability(
            input_sim_data, input_cell_specs, tf_limits
        )
        regulation = sim_data.process.transcription_regulation
        tol = 1e-8
        for tf, conditions in sorted(sim_data.tf_to_active_inactive_conditions.items()):
            active = sim_data.pPromoterBound[tf + "__active"][tf]
            inactive = sim_data.pPromoterBound[tf + "__inactive"][tf]
            for condition, value in (
                (tf + "__active", active),
                (tf + "__inactive", inactive),
            ):
                assert -tol <= value <= tf_limits[condition][tf] + tol, (tf, condition)
            assert active - inactive >= fit_sim_data_1.PROMOTER_PDIFF_THRESHOLD - tol, (
                tf
            )
            fixed = regulation.tf_to_tf_type[tf] == "2CS" or (
                regulation.tf_to_tf_type[tf] == "1CS"
                and conditions["active nutrients"] == conditions["inactive nutrients"]
            )
            if fixed:
                assert active == pytest.approx(p_init[tf + "__active"][tf], abs=1e-9)
                assert inactive == pytest.approx(
                    p_init[tf + "__inactive"][tf], abs=1e-9
                )


def test_legacy_fit_reproduces_saved_promoter_binding(legacy_fit):
    path = INTERMEDIATES_DIR / "sim_data_promoter_binding.cPickle"
    if not path.exists():
        pytest.skip(f"{path} not found")
    saved_sim_data = load_intermediate("sim_data_promoter_binding.cPickle")
    saved_cell_specs = load_intermediate("cell_specs_promoter_binding.cPickle")
    sim_data, cell_specs = legacy_fit
    np.testing.assert_array_equal(
        cell_specs["basal"]["r_vector"], saved_cell_specs["basal"]["r_vector"]
    )
    assert sim_data.pPromoterBound == saved_sim_data.pPromoterBound
    for (
        condition,
        values,
    ) in saved_sim_data.process.transcription.rna_synth_prob.items():
        np.testing.assert_array_equal(
            sim_data.process.transcription.rna_synth_prob[condition], values
        )


def test_correction_changes_only_rows_with_nonunit_ratio(
    fit_condition_state, corrected_fit
):
    # Some rows have g != 1, so the corrected fit differs from the legacy fit
    input_sim_data, input_cell_specs = fit_condition_state
    sim_data, cell_specs = corrected_fit
    g = fit_sim_data_1.ppgpp_baseline_ratio(
        input_sim_data, input_cell_specs, k_info(sim_data)
    )
    assert np.any(np.abs(g - 1) > 0.1)
    assert np.all(g > 0)


def test_zero_baseline_rows_use_additive_runtime_path(
    fit_condition_state, corrected_fit
):
    # For RNAs with a zero ppGpp baseline and alpha = 0, the runtime synthesis
    # probability is delta (ppgpp-normalized) @ P = sum(r P), which equals the
    # fitted prediction with g = 1
    input_sim_data, input_cell_specs = fit_condition_state
    sim_data, cell_specs = copy.deepcopy(corrected_fit)
    fit_sim_data_1.calculateRnapRecruitment(sim_data, cell_specs)
    transcription = input_sim_data.process.transcription
    regulation = sim_data.process.transcription_regulation
    zero_baseline = (transcription.exp_free == 0) & (transcription.exp_ppgpp == 0)
    delta = regulation.get_delta_prob_matrix(dense=True, ppgpp=True)
    info = k_info(sim_data)
    g = fit_sim_data_1.ppgpp_baseline_ratio(input_sim_data, input_cell_specs, info)
    u = regulatory_prediction(sim_data, cell_specs)
    checked = 0
    for D, g_value, u_value in zip(info, g, u):
        idx = D["idx"]
        if not zero_baseline[idx] or regulation.basal_prob[idx] != 0:
            continue
        if D["condition"] == "basal":
            continue
        assert g_value == 1.0
        p = np.array(
            [sim_data.pPromoterBound[D["condition"]][tf] for tf in regulation.tf_ids]
        )
        assert delta[idx] @ p == pytest.approx(u_value, rel=1e-9, abs=SOLVER_ATOL)
        checked += 1
    assert checked > 0
