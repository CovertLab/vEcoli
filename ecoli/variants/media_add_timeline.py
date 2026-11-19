from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from reconstruction.ecoli.simulation_data import SimulationDataEcoli


def apply_variant(
    sim_data: "SimulationDataEcoli", params: dict[str, Any]
) -> "SimulationDataEcoli":
    """
    Add information about when to change external media.

    Args:
        sim_data: Simulation data to modify
        params: Parameter dictionary of the following format::

            {
                # Media IDs to switch to (must be keys in
                # sim_data.external_state.saved_media)
                "media": list[str],
                # Times at which to switch to each media (seconds)
                # Must be same length as "media"
                "times": list[int],
            }

    Returns:
        Simulation data with the following::

            sim_data.external_state.saved_timelines (added)
            sim_data.external_state.current_timeline_id (added)
    """
    timeline_id = "media_add_timeline_variant"
    sim_data.external_state.saved_timelines[timeline_id] = [
        (time, media) for time, media in zip(params["times"], params["media"])
    ]
    sim_data.external_state.current_timeline_id = timeline_id
    return sim_data
