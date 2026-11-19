from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from reconstruction.ecoli.simulation_data import SimulationDataEcoli


def apply_variant(
    sim_data: "SimulationDataEcoli", params: dict[str, Any]
) -> "SimulationDataEcoli":
    """
    Switch external media at specified times. Optionally also change the
    concentrations of molecules in the spatial environment fields (e.g. GLC),
    which are otherwise overwritten every timestep by ReactionDiffusionField
    and therefore unaffected by media changes.

    Args:
        sim_data: Simulation data to modify
        params: Parameter dictionary of the following format::

            {
                # Media IDs to switch to (must be keys in
                # sim_data.external_state.saved_media)
                "media": list[str],
                # Times at which to switch to each media (seconds).
                # Must be same length as "media" and start at 0.
                "times": list[int],
                # (Optional) Field concentrations (mM) to set at each time
                # in "times". Keys are field molecule IDs and each value
                # must be same length as "times". Use None to leave a
                # field unchanged at that time.
                "fields": dict[str, list[float | None]],
            }

    Returns:
        Simulation data with the following::

            sim_data.external_state.saved_timelines (added)
            sim_data.external_state.current_timeline_id (added)
            sim_data.external_state.field_timeline (added if "fields" given)
    """
    media = params["media"]
    times = params["times"]
    fields = params.get("fields", {})

    # Validate
    if len(media) != len(times):
        raise ValueError(
            f"'media' and 'times' must be same length! Got {len(media)}"
            f" and {len(times)}."
        )
    if len(times) == 0 or times[0] != 0:
        raise ValueError(f"'times' must start at 0 (initial media). Got: {times}")
    if list(times) != sorted(times):
        raise ValueError(f"'times' must be in increasing order. Got: {times}")
    saved_media = sim_data.external_state.saved_media
    unknown_media = [m for m in media if m not in saved_media]
    if unknown_media:
        raise ValueError(
            f"Unknown media IDs: {unknown_media}. Must be one of:"
            f" {sorted(saved_media.keys())}"
        )
    for molecule, concs in fields.items():
        if len(concs) != len(times):
            raise ValueError(
                f"Field concentrations for {molecule} must be same length"
                f" as 'times'! Got {len(concs)} and {len(times)}."
            )

    timeline_id = "media_switch_variant"
    sim_data.external_state.saved_timelines[timeline_id] = [
        (time, media_id) for time, media_id in zip(times, media)
    ]
    sim_data.external_state.current_timeline_id = timeline_id

    if fields:
        field_timeline = []
        for i, time in enumerate(times):
            changes = {
                molecule: concs[i]
                for molecule, concs in fields.items()
                if concs[i] is not None
            }
            if changes:
                field_timeline.append((time, changes))
        sim_data.external_state.field_timeline = field_timeline

    return sim_data
