import ast
import json
import warnings
import numpy as np
import concurrent.futures

from fsspec import open as fsspec_open

from ecoli.library.schema import MetadataArray

from vivarium.core.serialize import deserialize_value
from wholecell.utils import units


def load_states(path):
    """Load JSON state from local file or cloud URI (s3://, gs://)."""
    with fsspec_open(path, "r") as states_file:
        states = json.load(states_file)
    return states


def numpy_molecules(states):
    """
    Loads unique and bulk molecule data as Numpy structured arrays
    """
    if "bulk_dtypes" in states:
        bulk_dtypes = ast.literal_eval(states.pop("bulk_dtypes"))
        bulk_tuples = [tuple(mol) for mol in states["bulk"]]
        states["bulk"] = np.array(bulk_tuples, dtype=bulk_dtypes)
        # Numpy arrays are read-only outside of updater
        states["bulk"].flags.writeable = False
    if "unique_dtypes" in states:
        for key, dtypes in states.pop("unique_dtypes").items():
            dtypes = ast.literal_eval(dtypes)
            unique_tuples = [tuple(mol) for mol in states["unique"][key]]
            unique_arr = np.array(unique_tuples, dtype=dtypes)
            if len(unique_arr) == 0:
                next_unique_index = 0
            else:
                next_unique_index = unique_arr["unique_index"].max() + 1
            states["unique"][key] = MetadataArray(
                unique_arr,
                next_unique_index,
            )
            states["unique"][key].flags.writeable = False
    if "environment" in states:
        if "exchange_data" in states["environment"]:
            states["environment"]["exchange_data"]["constrained"] = {
                mol: units.mmol / (units.g * units.h) * rate
                for mol, rate in states["environment"]["exchange_data"][
                    "constrained"
                ].items()
            }
        else:
            # Load aerobic minimal media exchange data by default
            states["environment"]["exchange_data"] = {
                "unconstrained": sorted(
                    [
                        "CL-[p]",
                        "FE+2[p]",
                        "FE+3[p]",
                        "CO+2[p]",
                        "MG+2[p]",
                        "NA+[p]",
                        "CARBON-DIOXIDE[p]",
                        "OXYGEN-MOLECULE[p]",
                        "MN+2[p]",
                        "L-SELENOCYSTEINE[c]",
                        "K+[p]",
                        "SULFATE[p]",
                        "ZN+2[p]",
                        "CA+2[p]",
                        "Pi[p]",
                        "NI+2[p]",
                        "WATER[p]",
                        "AMMONIUM[c]",
                    ]
                ),
                "constrained": {"GLC[p]": 20.0 * units.mmol / (units.g * units.h)},
            }
    return states


def get_state_from_file(
    path="",
):
    serialized_state = load_states(path)
    # Parallelize deserialization of colony states
    if "agents" in serialized_state:
        agents = serialized_state.pop("agents")
        n_agents = len(agents)
        with concurrent.futures.ProcessPoolExecutor(n_agents) as executor:
            deserialized_agents = executor.map(deserialize_value, agents.values())
        numpy_agents = []
        for agent in deserialized_agents:
            numpy_agents.append(numpy_molecules(agent))
        agents = dict(zip(agents.keys(), numpy_agents))
        states = deserialize_value(serialized_state)
        states["agents"] = agents
        return states

    deserialized_states = deserialize_value(serialized_state)
    states = numpy_molecules(deserialized_states)
    # TODO: Add timeline process to set up media ID
    environment_subdict = states.setdefault("environment", {})
    environment_subdict.setdefault("media_id", "minimal")
    return states


def validate_saved_state(
    agent_state,
    sim_data,
    expected_media_id=None,
    allow_media_mismatch=False,
    source="",
):
    """
    Check that a saved cell state can be loaded with ``sim_data``.

    Daughter states written at division by one workflow can start another
    workflow (see ``warm_start`` in :ref:`warm_start`). That is only sound if
    the new simulation data defines the same molecules as the one that wrote
    the state. A mismatch would otherwise go unnoticed: processes index the
    bulk array by positions derived from ``sim_data``, and write unique
    molecule rows with its dtypes.

    Args:
        agent_state: Deserialized state of one cell (``bulk``, ``unique``, ...)
        sim_data: Simulation data object the state will be used with
        expected_media_id: Media the simulation is configured to start in. A
            state saved in different media (e.g. a basal warm-up used for a
            amino acid supplemented screen) is rejected, unless
            ``allow_media_mismatch``.
        allow_media_mismatch: Only warn when the media differ
        source: Path or URI of the state file, for error messages

    Raises:
        ValueError: If bulk molecule IDs, unique molecule definitions or
            media differ. All problems found are reported together.
    """
    problems = []
    expected_ids = sim_data.internal_state.bulk_molecules.bulk_data["id"]
    saved_ids = agent_state["bulk"]["id"]
    if len(saved_ids) != len(expected_ids) or not np.array_equal(
        saved_ids, expected_ids
    ):
        problems.append(
            f"bulk molecule IDs differ ({len(saved_ids)} saved, "
            f"{len(expected_ids)} in sim_data)"
        )
    definitions = sim_data.internal_state.unique_molecule.unique_molecule_definitions
    saved_unique = agent_state.get("unique", {})
    if set(saved_unique) != set(definitions):
        problems.append(
            "unique molecule types differ: "
            f"only saved {sorted(set(saved_unique) - set(definitions))}, "
            f"only in sim_data {sorted(set(definitions) - set(saved_unique))}"
        )
    else:
        submass_columns = {
            f"massDiff_{name}" for name in sim_data.submass_name_to_index
        }
        for name, definition in definitions.items():
            expected = (
                set(definition) | submass_columns | {"_entryState", "unique_index"}
            )
            saved = set(saved_unique[name].dtype.names)
            if saved != expected:
                problems.append(
                    f"unique molecule {name} attributes differ: "
                    f"missing {sorted(expected - saved)}, "
                    f"unexpected {sorted(saved - expected)}"
                )
    saved_media_id = agent_state.get("environment", {}).get("media_id")
    media_mismatch = (
        expected_media_id is not None
        and saved_media_id is not None
        and saved_media_id != expected_media_id
    )
    if media_mismatch:
        message = (
            f"state was saved in media '{saved_media_id}' but the simulation "
            f"starts in '{expected_media_id}'"
        )
        if allow_media_mismatch:
            warnings.warn(f"{source}: {message}")
        else:
            problems.append(message + " (set allow_media_mismatch to override)")
    if problems:
        raise ValueError(
            f"Saved cell state {source} is incompatible with sim_data:\n  - "
            + "\n  - ".join(problems)
        )
