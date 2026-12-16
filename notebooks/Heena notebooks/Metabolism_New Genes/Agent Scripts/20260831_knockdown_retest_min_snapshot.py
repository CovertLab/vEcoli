"""
Phase B variant: test whether the np.max (homeostatic) vs np.mean (kinetic)
snapshot-aggregation split in pareto_exploration.load_problem_data() actually
matters, by re-running the same v7 knockdown_low_toya shortlist against a
snapshot where BOTH the homeostatic and kinetic targets are pulled from
np.min over time instead of the current max/mean mix -- and, separately,
whether pulling the *lowest* overall target (rather than the peak/mean)
changes anything about which candidates look responsive.

This duplicates pareto_exploration.load_problem_data() rather than
parameterizing it in place, specifically to avoid interacting with the 1.1x
homeostatic-target inflation already applied in this worktree's copy of that
function for the unrelated CA+2 target-inflation experiment -- that inflation
is orthogonal to the question being tested here and is deliberately NOT
applied below.

Usage:
    uvenv notebooks/Heena\ notebooks/Metabolism_New\ Genes/Agent\ Scripts/20260831_knockdown_retest_min_snapshot.py
"""

import glob
import os

import duckdb
import numpy as np
import plotly.express.colors as pc
import plotly.graph_objects as go
import polars as pl

from ecoli.library.parquet_emitter import (
    dataset_sql,
    field_metadata,
    ndlist_to_ndarray,
    read_stacked_columns,
)
from ecoli.library.sim_data import LoadSimData
from ecoli.processes.metabolism_redux_classic import MetabolismReduxClassic

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Heena Scripts"))
from pareto_exploration import correlations_toya_fluxes, solve_one  # noqa: E402

OUT_DIR = "notebooks/Heena notebooks/Metabolism_New Genes/pareto_flat_diversity/pareto_results_relationship_v7_10000samples"
SHORTLIST_PATH = f"{OUT_DIR}/best_of_best_low_toya.csv"
KNOCKDOWN_DIR = f"{OUT_DIR}/knockdown_low_toya_min_snapshot"
FRACTIONS = [1.0, 0.8, 0.5, 0.3, 0.1]


def load_problem_data_min_snapshot(sim_out_dir: str) -> dict:
    """
    Same as pareto_exploration.load_problem_data(), except both the
    homeostatic and kinetic target snapshots use np.min over time instead of
    the default np.max (homeostatic) / np.mean (kinetic) split.
    """
    sim_dirs = sorted(glob.glob(os.path.join(sim_out_dir, "homeostatic_only_*")))
    if not sim_dirs:
        raise FileNotFoundError(
            f"No homeostatic_only_* experiment directories found under "
            f"{sim_out_dir}. Run `uvenv runscripts/workflow.py --config "
            f"configs/metabolism_redux_classic.json` first."
        )
    experiment_dir = sim_dirs[-1]
    experiment_id = os.path.basename(experiment_dir)
    print(f"Loading fixed problem data from: {experiment_dir}")

    sim_data_path = os.path.join(experiment_dir, "parca", "kb", "simData.cPickle")
    load_sim_data = LoadSimData(
        sim_data_path=sim_data_path,
        seed=0,
        fixed_media="minimal",
        condition="basal",
    )
    metabolism_config = load_sim_data.get_metabolism_redux_config()
    metabolism = MetabolismReduxClassic(metabolism_config)

    exchange_data = load_sim_data.sim_data.external_state.exchange_data_from_media(
        metabolism.media_id
    )
    unconstrained_uptake = exchange_data["importUnconstrainedExchangeMolecules"]
    constrained_uptake = exchange_data["importConstrainedExchangeMolecules"]
    metabolism.allowed_exchange_uptake = set(unconstrained_uptake).union(
        constrained_uptake.keys()
    )
    metabolism.exchange_molecules = set(metabolism.exchange_molecules).union(
        metabolism.allowed_exchange_uptake
    )

    fba_new_reaction_ids = metabolism.parameters["fba_new_reaction_ids"]
    metabolism.new_reaction_idx = np.where(
        np.isin(metabolism.reaction_names, fba_new_reaction_ids)
    )

    history_sql, config_sql, success_sql = dataset_sql(sim_out_dir, [experiment_id])
    conn = duckdb.connect()

    homeostatic_metabolites_meta = field_metadata(
        conn, config_sql, "listeners__fba_results__target_homeostatic_dmdt"
    )
    kinetic_constraint_reactions_meta = field_metadata(
        conn, config_sql, "listeners__fba_results__target_kinetic_fluxes"
    )
    if list(homeostatic_metabolites_meta) != list(metabolism.homeostatic_metabolites):
        raise ValueError(
            "Homeostatic metabolite order mismatch between parquet metadata "
            "and the reconstructed process — check fixed_media/condition "
            "passed to LoadSimData."
        )
    if list(kinetic_constraint_reactions_meta) != list(
        metabolism.kinetic_constraint_reactions
    ):
        raise ValueError(
            "Kinetic reaction order mismatch between parquet metadata and "
            "the reconstructed process — check fixed_media/condition passed "
            "to LoadSimData."
        )

    raw = read_stacked_columns(
        history_sql,
        [
            "listeners__fba_results__target_homeostatic_dmdt AS target_homeostatic_dmdt",
            "listeners__fba_results__homeostatic_metabolite_counts AS homeostatic_metabolite_counts",
            "listeners__fba_results__maintenance_target AS maintenance_target",
            "listeners__fba_results__target_kinetic_fluxes AS target_kinetic_fluxes",
            "listeners__enzyme_kinetics__counts_to_molar AS counts_to_molar",
        ],
        remove_first=True,  # first emitted timestep has empty placeholder targets
        conn=conn,
    )

    target_homeostatic_dmdt = ndlist_to_ndarray(raw["target_homeostatic_dmdt"])
    homeostatic_metabolite_counts_ts = ndlist_to_ndarray(
        raw["homeostatic_metabolite_counts"]
    )
    target_kinetic_fluxes = ndlist_to_ndarray(raw["target_kinetic_fluxes"])
    maintenance_target_ts = raw["maintenance_target"].to_numpy()
    counts_to_molar = raw["counts_to_molar"].to_numpy()

    # Both homeostatic and kinetic targets use np.min over time here -- the
    # thing being tested, in place of load_problem_data()'s default np.max
    # (homeostatic) / np.mean (kinetic) split.
    homeostatic_dm_targets_vals = np.min(
        target_homeostatic_dmdt * counts_to_molar[:, None], axis=0
    )
    homeostatic_metabolite_counts_vals = np.mean(
        homeostatic_metabolite_counts_ts * counts_to_molar[:, None], axis=0
    )
    kinetic_vals = np.min(target_kinetic_fluxes * counts_to_molar[:, None], axis=0)
    maintenance = float(np.mean(maintenance_target_ts * counts_to_molar))

    homeostatic_dm_targets = dict(
        zip(metabolism.homeostatic_metabolites, homeostatic_dm_targets_vals)
    )
    kinetic = dict(zip(metabolism.kinetic_constraint_reactions, kinetic_vals))

    return dict(
        stoichiometry=metabolism.stoichiometry,
        metabolites=metabolism.metabolite_names,
        reaction_names=metabolism.reaction_names,
        metabolism=metabolism,
        homeostatic_metabolite_counts=homeostatic_metabolite_counts_vals,
        homeostatic_dm_targets=homeostatic_dm_targets,
        kinetic=kinetic,
        maintenance=maintenance,
        counts_to_molar=counts_to_molar,
    )


def solve_and_score(
    candidate: dict, fraction: float, problem_data: dict
) -> dict | None:
    result = solve_one(
        candidate["lambda_hom"],
        candidate["lambda_sec"],
        candidate["lambda_eff"],
        candidate["lambda_kin"],
        candidate["lambda_div"],
        fraction_kinetic_target=fraction,
        **problem_data,
    )
    if result is None:
        return None

    metabolism = problem_data["metabolism"]
    base_reaction_flux = metabolism.reaction_mapping_matrix.dot(
        result.pop("solution_flux")
    )
    pearson_r2, r2, _ = correlations_toya_fluxes(
        metabolism.base_reaction_ids, base_reaction_flux
    )
    result["Index"] = candidate["Index"]
    result["toya_pearson_r_squared"] = pearson_r2
    result["toya_r_squared"] = r2
    return result


def retest() -> pl.DataFrame:
    os.makedirs(KNOCKDOWN_DIR, exist_ok=True)

    problem_data = load_problem_data_min_snapshot("out/objective_weights_jul")
    shortlist = pl.read_csv(SHORTLIST_PATH)

    rows = []
    for candidate in shortlist.iter_rows(named=True):
        for fraction in FRACTIONS:
            row = solve_and_score(candidate, fraction, problem_data)
            if row is not None:
                rows.append(row)
            else:
                print(f"  solve failed: Index={candidate['Index']} fraction={fraction}")

    results = pl.DataFrame(rows)
    results_path = f"{KNOCKDOWN_DIR}/knockdown_retest_results.csv"
    results.write_csv(results_path)
    print(f"Saved: {results_path}")

    pivot = results.pivot(
        on="fraction_kinetic_target",
        index=["Index", "lambda_hom", "lambda_kin", "lambda_eff", "lambda_sec"],
        values=["obj_homeo", "obj_kin", "toya_r_squared"],
    )
    pivot = pivot.with_columns(
        (pl.col("obj_homeo_0.1") - pl.col("obj_homeo_1.0")).alias("delta_homeo"),
        (pl.col("obj_kin_0.1") - pl.col("obj_kin_1.0")).alias("delta_kin"),
        (pl.col("toya_r_squared_0.1") - pl.col("toya_r_squared_1.0")).alias(
            "delta_toya_r2"
        ),
    ).sort("delta_homeo", descending=True)

    summary_path = f"{KNOCKDOWN_DIR}/knockdown_delta_summary.csv"
    pivot.write_csv(summary_path)
    print(f"Saved: {summary_path}")
    print(
        pivot.select(
            [
                "Index",
                "lambda_hom",
                "lambda_kin",
                "obj_homeo_1.0",
                "obj_homeo_0.1",
                "delta_homeo",
                "delta_kin",
                "toya_r_squared_1.0",
                "toya_r_squared_0.1",
                "delta_toya_r2",
            ]
        )
    )

    plot_knockdown_response(results)
    return pivot


def plot_knockdown_response(results: pl.DataFrame) -> None:
    """
    One line per candidate: obj_homeo (unweighted) vs fraction_kinetic_target,
    same style as 20260723_knockdown_retest.py's plot, for the min/min
    snapshot variant.
    """
    fig = go.Figure()
    palette = pc.qualitative.Pastel
    indices = sorted(results["Index"].unique().to_list())

    for i, idx in enumerate(indices):
        sub = results.filter(pl.col("Index") == idx).sort("fraction_kinetic_target")
        fig.add_trace(
            go.Scatter(
                x=sub["fraction_kinetic_target"],
                y=sub["obj_homeo"],
                mode="lines+markers",
                name=f"Index {idx}",
                line=dict(color=palette[i % len(palette)]),
                showlegend=len(indices) <= 30,
            )
        )

    fig.update_xaxes(
        title="fraction_kinetic_target (1.0 = no knockdown, 0.1 = strong knockdown)",
        autorange="reversed",
    )
    fig.update_yaxes(type="log", title="Homeostatic Objective (obj_homeo, unweighted)")
    fig.update_layout(
        title="Phase B (min/min snapshot): homeostatic-objective response to "
        "kinetic-target knockdown",
        legend_title="Weight-combo candidate",
        template="plotly_white",
        width=950,
        height=650,
    )

    out_path = f"{KNOCKDOWN_DIR}/knockdown_response.svg"
    fig.write_image(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    retest()
