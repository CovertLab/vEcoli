"""Tests for the reaction-disabling part of the gene_knockout variant."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from ecoli.variants.gene_knockout import apply_variant, disable_reactions


def make_sim_data():
    """Four catalyzed reactions (one irreversible right-to-left, so only its
    reverse direction exists) and one uncatalyzed reaction."""
    reactions_with_catalyst = ["R1", "R1 (reverse)", "R2", "R3 (reverse)"]
    metabolism = SimpleNamespace(
        reaction_stoich={
            "R1": {"A": -1, "B": 1},
            "R1 (reverse)": {"A": 1, "B": -1},
            "R2": {"B": -1, "C": 1},
            "R3 (reverse)": {"C": -1, "D": 1},
            "U1": {"D": -1, "E": 1},
        },
        reactions_with_catalyst=reactions_with_catalyst,
        catalyst_ids=["E1", "E2", "E3"],
        # R1/R1 (reverse) by E1, R2 by E2, R3 (reverse) by E3 (last row, last column)
        catalysis_matrix_I=np.array([0, 1, 2, 3]),
        catalysis_matrix_J=np.array([0, 0, 1, 2]),
        catalysis_matrix_V=np.array([1, 1, 1, 1]),
    )
    return SimpleNamespace(process=SimpleNamespace(metabolism=metabolism))


def disabled_with_all_catalysts(metabolism):
    """Reactions bounded at zero even when every catalyst is present, using
    the same matrix construction as the Metabolism process."""
    i, j, v = (
        metabolism.catalysis_matrix_I,
        metabolism.catalysis_matrix_J,
        metabolism.catalysis_matrix_V,
    )
    matrix = csr_matrix((v, (i, j)), shape=(i.max() + 1, j.max() + 1))
    assert matrix.shape == (
        len(metabolism.reactions_with_catalyst),
        len(metabolism.catalyst_ids),
    )
    no_rxn = matrix.dot(np.ones(len(metabolism.catalyst_ids))) == 0
    return set(np.array(metabolism.reactions_with_catalyst)[no_rxn])


def test_disable_catalyzed_keeps_matrix_shape():
    sim_data = make_sim_data()
    met = sim_data.process.metabolism
    # R3 occupies the last row and the only entry of the last catalyst column;
    # deleting its entry instead of zeroing it would shrink the inferred shape.
    out = disable_reactions(sim_data, ["R1", "R3"])
    assert set(out) == {"R1", "R1 (reverse)", "R3 (reverse)"}
    assert disabled_with_all_catalysts(met) == {"R1", "R1 (reverse)", "R3 (reverse)"}


def test_disable_uncatalyzed_appends_reaction():
    sim_data = make_sim_data()
    met = sim_data.process.metabolism
    disable_reactions(sim_data, ["U1"])
    assert met.reactions_with_catalyst[-1] == "U1"
    assert disabled_with_all_catalysts(met) == {"U1"}


def test_unknown_reaction_raises():
    with pytest.raises(ValueError, match="not in the metabolic network"):
        disable_reactions(make_sim_data(), ["NOPE"])


def test_apply_variant_without_genes():
    sim_data = make_sim_data()
    out = apply_variant(sim_data, {"genes": [], "disable_reactions": ["R2"]})
    assert disabled_with_all_catalysts(out.process.metabolism) == {"R2"}
