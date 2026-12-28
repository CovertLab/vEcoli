"""
Tests for filling in the translation efficiencies that Li et al. 2014 does not
measure (``Translation._fill_missing_translation_efficiencies``).
"""

from types import SimpleNamespace

import numpy as np

from reconstruction.ecoli.dataclasses.process.translation import (
    MIN_GENES_FOR_TRL_EFF_FIT,
    Translation,
)
from reconstruction.ecoli.dataclasses.process.transcription import RNA_SEQ_ANALYSIS

CONDITION = "M9 Glucose minus AAs"


def _fake_inputs(tpms, trl_effs):
    """Build the arguments ``_fill_missing_translation_efficiencies`` reads.

    Args:
        tpms: mRNA abundance per monomer; None for a monomer with no RNA-seq row
        trl_effs: measured translation efficiency per monomer; nan where Li et
            al. 2014 reports no measurement

    Returns:
        Tuple of a stand-in for the Translation instance, raw_data, sim_data,
        monomer ids and the monomer id to gene id mapping.
    """
    monomer_ids = [f"MONOMER{i}" for i in range(len(tpms))]
    monomer_id_to_gene_id = {m: f"GENE{i}" for i, m in enumerate(monomer_ids)}
    rna_seq_rows = [
        {"Gene": f"GENE{i}", CONDITION: tpm}
        for i, tpm in enumerate(tpms)
        if tpm is not None
    ]
    raw_data = SimpleNamespace(
        rna_seq_data=SimpleNamespace(
            **{f"rnaseq_{RNA_SEQ_ANALYSIS}_mean": rna_seq_rows}
        )
    )
    sim_data = SimpleNamespace(basal_expression_condition=CONDITION)
    translation = SimpleNamespace(
        translation_efficiencies_by_monomer=np.array(trl_effs, dtype=np.float64)
    )
    return translation, raw_data, sim_data, monomer_ids, monomer_id_to_gene_id


def _fill(tpms, trl_effs):
    """Run the fill on fake inputs and return the resulting efficiencies."""
    translation, raw_data, sim_data, monomer_ids, mapping = _fake_inputs(tpms, trl_effs)
    bound = Translation._fill_missing_translation_efficiencies.__get__(translation)
    bound(raw_data, sim_data, monomer_ids, mapping)
    return translation.translation_efficiencies_by_monomer


def _synthetic_genes(n_measured, n_missing, n_no_tpm=0):
    """Measured efficiencies rising with abundance, plus genes to fill in."""
    rng = np.random.default_rng(0)
    # Measured genes span the abundance range with efficiency ~ 0.5 * TPM^0.2
    measured_tpm = np.logspace(0, 3, n_measured)
    measured_eff = 0.5 * measured_tpm**0.2 * rng.lognormal(0, 0.3, n_measured)
    # Genes to fill in sit at the low-abundance end, as the real ones do
    missing_tpm = np.logspace(-1, 1, n_missing)

    tpms = list(measured_tpm) + list(missing_tpm) + [None] * n_no_tpm
    effs = list(measured_eff) + [np.nan] * (n_missing + n_no_tpm)
    return tpms, effs, n_measured


def test_filled_efficiencies_follow_a_power_law_in_abundance():
    n_measured, n_missing = 500, 50
    tpms, effs, split = _synthetic_genes(n_measured, n_missing)
    filled = _fill(tpms, effs)

    measured_in, filled_in = filled[:split], filled[split:]
    assert np.all(np.isfinite(filled))

    # Measured values are left alone
    np.testing.assert_array_equal(measured_in, np.array(effs[:split]))

    # The fills lie exactly on one line in log efficiency vs log abundance,
    # i.e. they are a power law in abundance, and it rises
    log_tpm = np.log10(np.array(tpms[split:], dtype=np.float64))
    log_eff = np.log(filled_in)
    slope, intercept = np.polyfit(log_tpm, log_eff, 1)
    np.testing.assert_allclose(log_eff, intercept + slope * log_tpm, atol=1e-10)
    assert slope > 0

    # Low-abundance genes get less than the flat mean they used to get
    assert filled_in.max() < np.nanmean(effs[:split])


def test_genes_without_abundance_get_the_unconditional_mean():
    n_measured, n_missing, n_no_tpm = 500, 50, 5
    tpms, effs, split = _synthetic_genes(n_measured, n_missing, n_no_tpm)
    filled = _fill(tpms, effs)

    mean_measured = np.nanmean(effs[:split])
    np.testing.assert_allclose(filled[-n_no_tpm:], mean_measured)
    # Zero abundance counts as no measurement
    tpms[-1] = 0.0
    np.testing.assert_allclose(_fill(tpms, effs)[-1], mean_measured)


def test_too_few_measurements_falls_back_to_the_mean():
    n_measured = MIN_GENES_FOR_TRL_EFF_FIT - 1
    tpms, effs, split = _synthetic_genes(n_measured, 20)
    filled = _fill(tpms, effs)

    np.testing.assert_allclose(filled[split:], np.nanmean(effs[:split]))


def test_nothing_missing_is_left_alone():
    tpms = [1.0, 10.0, 100.0]
    effs = [0.4, 0.8, 1.2]
    np.testing.assert_array_equal(_fill(tpms, effs), np.array(effs))
