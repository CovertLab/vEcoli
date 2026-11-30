"""
Central Carbon Metabolism Flux comparison against Toya 2010 for multivariant simulation.

Scatter plot: X-axis = Toya 2010 experimentally measured flux; Y-axis = simulated flux.
Fluxes are aggregated across all seeds and generations within each variant.
One subplot per variant, faceted in a grid.
"""

from typing import Any, TYPE_CHECKING
import os
import pickle
import numpy as np

from ecoli.analysis.multivariant.utils import compute_variant_grid, create_variant_label
from wholecell.utils import units, toya
from fsspec import open as fsspec_open
from ecoli.library.parquet_emitter import (
    field_metadata,
    ndlist_to_ndarray,
    open_arbitrary_sim_data,
    read_stacked_columns,
)

import altair as alt
import polars as pl

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

COUNTS_UNITS = units.mmol
VOLUME_UNITS = units.L
MASS_UNITS = units.g
TIME_UNITS = units.s
CONC_UNITS = COUNTS_UNITS / VOLUME_UNITS
FLUX_UNITS = COUNTS_UNITS / VOLUME_UNITS / TIME_UNITS
TIMESTEP = 1 * TIME_UNITS


def load_central_metabolism_raw(
    params: dict[str, Any],
    conn: "DuckDBPyConnection",
    history_sql: str,
    config_sql: str,
    sim_data_dict: dict[str, dict[int, str]],
    validation_data_paths: list[str],
) -> dict[str, Any]:
    """Masses and Toya-matched simulated fluxes for every timestep.

    Returns a dict with raw (polars: variant, lineage_seed, generation,
    cell_mass, dry_mass, ...), sim_reaction_fluxes (Unum array, timesteps x
    common_reactions), validation_data, toya_reactions, common_reactions,
    cell_density."""
    REDUXCLASSIC = params.get("is_redux", True)

    with open_arbitrary_sim_data(sim_data_dict) as f:
        sim_data = pickle.load(f)
    with fsspec_open(validation_data_paths[0], "rb") as f:
        validation_data = pickle.load(f)

    cell_density = sim_data.constants.cell_density

    reaction_ids = np.array(
        field_metadata(conn, config_sql, "listeners__fba_results__base_reaction_fluxes")
    )
    reaction_id_to_idx = {r: i for i, r in enumerate(reaction_ids)}
    toya_reactions = validation_data.reactionFlux.toya2010fluxes["reactionID"]
    common_reactions = [r for r in toya_reactions if r in reaction_id_to_idx]
    # 1-based indices for DuckDB's list_select, narrows base_reaction_fluxes to
    # just the Toya-matched reactions so the full ~9,370-reaction-wide column
    # never has to leave DuckDB.
    common_reaction_indices_1based = [
        reaction_id_to_idx[r] + 1 for r in common_reactions
    ]

    query = [
        "listeners__mass__cell_mass AS cell_mass",
        "listeners__mass__dry_mass AS dry_mass",
        f"list_select(listeners__fba_results__base_reaction_fluxes, {common_reaction_indices_1based}) AS base_reaction_fluxes",
        "listeners__enzyme_kinetics__counts_to_molar AS counts_to_molar",
    ]

    raw = pl.DataFrame(
        read_stacked_columns(
            history_sql, query, order_results=True, conn=conn, remove_first=REDUXCLASSIC
        )
    )

    # Already narrowed to common_reactions (in that order) by the list_select above.
    flux_matrix = ndlist_to_ndarray(raw["base_reaction_fluxes"])

    if REDUXCLASSIC:
        counts_to_molar = raw["counts_to_molar"].to_numpy()[:, np.newaxis]
        sim_reaction_fluxes = CONC_UNITS / TIMESTEP * counts_to_molar * flux_matrix
    else:
        sim_reaction_fluxes = CONC_UNITS / TIMESTEP * flux_matrix

    return {
        "raw": raw,
        "sim_reaction_fluxes": sim_reaction_fluxes,
        "validation_data": validation_data,
        "toya_reactions": toya_reactions,
        "common_reactions": common_reactions,
        "cell_density": cell_density,
    }


def toya_fit(data: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """Toya 2010 vs mean simulated flux over the timesteps selected by mask
    (from :py:func:`load_central_metabolism_raw`), with R^2 to y = x and
    Pearson R^2. Toya fluxes are converted with those timesteps' masses."""
    raw = data["raw"]
    validation_data = data["validation_data"]
    toya_reactions = data["toya_reactions"]
    common_reactions = data["common_reactions"]
    cell_density = data["cell_density"]

    cell_masses_ref = units.fg * raw.filter(pl.Series(mask))["cell_mass"]
    dry_masses_ref = units.fg * raw.filter(pl.Series(mask))["dry_mass"]

    toya_fluxes = toya.adjust_toya_data(
        validation_data.reactionFlux.toya2010fluxes["reactionFlux"],
        cell_masses_ref,
        dry_masses_ref,
        cell_density,
    )
    toya_stdevs = toya.adjust_toya_data(
        validation_data.reactionFlux.toya2010fluxes["reactionFluxStdev"],
        cell_masses_ref,
        dry_masses_ref,
        cell_density,
    )

    sim_flux_means, sim_flux_stdevs = toya.process_simulated_fluxes(
        toya_reactions, common_reactions, data["sim_reaction_fluxes"][mask, :]
    )
    toya_flux_means = toya.process_toya_data(
        common_reactions, toya_reactions, toya_fluxes
    )
    toya_flux_stdevs = toya.process_toya_data(
        common_reactions, toya_reactions, toya_stdevs
    )

    sim_means_num = sim_flux_means.asNumber(FLUX_UNITS)
    toya_means_num = toya_flux_means.asNumber(FLUX_UNITS)
    ss_res = np.sum((sim_means_num - toya_means_num) ** 2)
    ss_tot = np.sum((toya_means_num - np.mean(toya_means_num)) ** 2)
    pearson_r = float(np.corrcoef(sim_means_num, toya_means_num)[0, 1])
    return {
        "sim_means": sim_means_num,
        "sim_stdevs": sim_flux_stdevs.asNumber(FLUX_UNITS),
        "toya_means": toya_means_num,
        "toya_stdevs": toya_flux_stdevs.asNumber(FLUX_UNITS),
        "r_squared": float(1 - ss_res / ss_tot),
        "pearson_r2": pearson_r**2,
    }


def compute_central_metabolism(
    params: dict[str, Any],
    conn: "DuckDBPyConnection",
    history_sql: str,
    config_sql: str,
    sim_data_dict: dict[str, dict[int, str]],
    validation_data_paths: list[str],
    per_variant_params: dict[int, Any],
) -> tuple[pl.DataFrame, pl.DataFrame, dict[int, str]]:
    """Per-variant mean simulated vs. Toya 2010 central carbon fluxes.

    Returns (df_all: one row per variant x Toya reaction with toya_mean/stdev,
    sim_mean/stdev and the variant's R^2 values; summary_df: one row per
    variant with pearson_r2 and r_squared; variant id -> variant label)."""
    data = load_central_metabolism_raw(
        params, conn, history_sql, config_sql, sim_data_dict, validation_data_paths
    )
    raw = data["raw"]
    toya_reactions = data["toya_reactions"]

    unique_variants = sorted(raw["variant"].unique().to_list())
    variant_col = raw["variant"].to_numpy()

    all_dfs = []
    summary_rows = []
    variant_label_by_id: dict[int, str] = {}
    for variant_val in unique_variants:
        variant_label_list = create_variant_label(variant_val, per_variant_params)
        variant_label = (
            " ".join(variant_label_list)
            if isinstance(variant_label_list, list)
            else variant_label_list
        )
        variant_label_by_id[variant_val] = variant_label
        fit = toya_fit(data, variant_col == variant_val)
        sim_means_num, sim_stdevs_num = fit["sim_means"], fit["sim_stdevs"]
        toya_means_num, toya_stdevs_num = fit["toya_means"], fit["toya_stdevs"]
        r_squared, pearson_r2 = fit["r_squared"], fit["pearson_r2"]

        summary_rows.append(
            {
                "variant_val": variant_val,
                "variant_label": variant_label,
                "pearson_r2": pearson_r2,
                "r_squared": r_squared,
            }
        )
        all_dfs.append(
            pl.DataFrame(
                {
                    "reaction": list(toya_reactions),
                    "toya_mean": toya_means_num,
                    "toya_stdev": toya_stdevs_num,
                    "sim_mean": sim_means_num,
                    "sim_stdev": sim_stdevs_num,
                    "toya_lo": toya_means_num - toya_stdevs_num,
                    "toya_hi": toya_means_num + toya_stdevs_num,
                    "sim_lo": sim_means_num - sim_stdevs_num,
                    "sim_hi": sim_means_num + sim_stdevs_num,
                    "variant_label": [variant_label] * len(toya_reactions),
                    "pearson_r2": [pearson_r2] * len(toya_reactions),
                    "r_squared": [r_squared] * len(toya_reactions),
                }
            )
        )

    return pl.concat(all_dfs), pl.DataFrame(summary_rows), variant_label_by_id


def plot(
    params: dict[str, Any],
    conn: "DuckDBPyConnection",
    history_sql: str,
    config_sql: str,
    success_sql: str,
    sim_data_dict: dict[str, dict[int, str]],
    validation_data_paths: list[str],
    outdir: str,
    variant_metadata: dict[str, dict[int, Any]],
    variant_names: dict[str, str],
):
    experiment_id = next(iter(variant_metadata.keys()), None)
    per_variant_params: dict[int, Any] = (
        variant_metadata[experiment_id] if experiment_id else {}
    )

    df_all, summary_df, variant_label_by_id = compute_central_metabolism(
        params,
        conn,
        history_sql,
        config_sql,
        sim_data_dict,
        validation_data_paths,
        per_variant_params,
    )
    summary_df.write_csv(os.path.join(outdir, "central_metabolism_stats.csv"))
    flux_unit_str = FLUX_UNITS.strUnit()

    base = alt.Chart().encode(
        x=alt.X("mean(toya_mean):Q", title=f"Toya 2010 Reaction Flux {flux_unit_str}"),
        y=alt.Y("mean(sim_mean):Q", title=f"Mean WCM Reaction Flux {flux_unit_str}"),
        detail=alt.Detail("reaction:N"),
        tooltip=["reaction:N", "mean(toya_mean):Q", "mean(sim_mean):Q"],
    )

    points = base.mark_point(color="steelblue", size=50, filled=True)

    x_errorbars = (
        alt.Chart()
        .mark_rule(color="black", strokeWidth=1)
        .encode(
            x=alt.X("mean(toya_lo):Q"),
            x2="mean(toya_hi):Q",
            y=alt.Y("mean(sim_mean):Q"),
            detail=alt.Detail("reaction:N"),
        )
    )

    y_errorbars = (
        alt.Chart()
        .mark_rule(color="black", strokeWidth=1)
        .encode(
            y=alt.Y("mean(sim_lo):Q"),
            y2="mean(sim_hi):Q",
            x=alt.X("mean(toya_mean):Q"),
            detail=alt.Detail("reaction:N"),
        )
    )

    annotation = (
        alt.Chart()
        .mark_text(
            lineBreak="\n", align="left", baseline="top", dx=5, dy=5, fontSize=11
        )
        .encode(
            x=alt.value(0),
            y=alt.value(0),
        )
        .transform_aggregate(
            pearson_r2="mean(pearson_r2)",
            r_squared="mean(r_squared)",
            groupby=["variant_label"],
        )
        .transform_calculate(
            multiline_label="'Pearson R² = ' + format(datum.pearson_r2, '.2f') + '\\n' + "
            "'R² to y=x is ' + format(datum.r_squared, '.2f')"
        )
        .encode(text="multiline_label:N")
    )

    _, grid_columns, ordered_variant_ids = compute_variant_grid(per_variant_params)
    variant_label_sort = [
        variant_label_by_id[vid]
        for vid in ordered_variant_ids
        if vid in variant_label_by_id
    ]

    final_chart = (
        alt.layer(points, x_errorbars, y_errorbars, annotation, data=df_all)
        .properties(width=300, height=300)
        .facet(
            facet=alt.Facet(
                "variant_label:N", title="Variant", sort=variant_label_sort
            ),
            columns=grid_columns,
        )
        .resolve_scale(y="independent")
        .configure_view(strokeWidth=0, fill=None)
        .properties(title="Central Carbon Metabolism Flux by Variant")
    )

    final_chart.save(os.path.join(outdir, "centralCarbonMetabolismScatter.html"))
