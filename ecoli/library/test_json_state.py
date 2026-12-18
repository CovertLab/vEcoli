"""Tests for validating saved cell states against simulation data."""

from types import SimpleNamespace

import numpy as np
import pytest

from ecoli.library.json_state import validate_saved_state


def _fake_sim_data():
    bulk_ids = np.array(["A[c]", "B[c]", "C[p]"])
    # Unique molecule definitions map attribute names to dtypes
    definitions = {"RNA": {"TU_index": "i8", "is_mRNA": "?"}}
    return SimpleNamespace(
        internal_state=SimpleNamespace(
            bulk_molecules=SimpleNamespace(bulk_data={"id": bulk_ids}),
            unique_molecule=SimpleNamespace(unique_molecule_definitions=definitions),
        ),
        submass_name_to_index={"rRNA": 0, "tRNA": 1},
    )


def _fake_state(sim_data, media_id="minimal"):
    rna_dtype = np.dtype(
        [
            ("TU_index", "i8"),
            ("is_mRNA", "?"),
            ("massDiff_rRNA", "f8"),
            ("massDiff_tRNA", "f8"),
            ("_entryState", "i1"),
            ("unique_index", "i8"),
        ]
    )
    return {
        "bulk": {"id": sim_data.internal_state.bulk_molecules.bulk_data["id"].copy()},
        "unique": {"RNA": np.zeros(2, dtype=rna_dtype)},
        "environment": {"media_id": media_id},
    }


def test_matching_state_is_accepted():
    sim_data = _fake_sim_data()
    validate_saved_state(_fake_state(sim_data), sim_data, expected_media_id="minimal")
    # Media is not checked when no expectation is given
    validate_saved_state(_fake_state(sim_data, "other"), sim_data)


def test_all_problems_are_reported_together():
    sim_data = _fake_sim_data()
    state = _fake_state(sim_data, media_id="minimal_plus_amino_acids")
    state["bulk"]["id"] = np.array(["A[c]", "B[c]"])
    state["unique"]["extra"] = state["unique"]["RNA"]
    with pytest.raises(ValueError) as error:
        validate_saved_state(
            state, sim_data, expected_media_id="minimal", source="state.json"
        )
    message = str(error.value)
    assert "state.json" in message
    assert "bulk molecule IDs differ (2 saved, 3 in sim_data)" in message
    assert "only saved ['extra']" in message
    assert "minimal_plus_amino_acids" in message


def test_unique_attribute_mismatch():
    sim_data = _fake_sim_data()
    state = _fake_state(sim_data)
    sim_data.internal_state.unique_molecule.unique_molecule_definitions["RNA"][
        "new_attr"
    ] = "i8"
    with pytest.raises(
        ValueError, match=r"unique molecule RNA .*missing \['new_attr'\]"
    ):
        validate_saved_state(state, sim_data)


def test_media_mismatch_can_be_allowed():
    sim_data = _fake_sim_data()
    state = _fake_state(sim_data, media_id="minimal_plus_amino_acids")
    with pytest.warns(UserWarning, match="minimal_plus_amino_acids"):
        validate_saved_state(
            state, sim_data, expected_media_id="minimal", allow_media_mismatch=True
        )
