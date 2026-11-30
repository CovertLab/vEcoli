"""
Reaction-pair flux distributions for large multivariant runs (seed stability).

For each (variant, lineage seed), the time-mean estimated flux of every FBA
reaction over all of that seed's timesteps (all generations) is computed in
DuckDB, so the per-timestep flux matrix never leaves the database. Forward
and reverse directions are then summed into reaction pairs. Two charts, both
using :py:func:`mean_flux_distribution.flux_overlay_chart` (zero-flux panel,
shared log bins, semi-transparent overlays, 1-molecule line):

    flux_distribution_sherlock_per_seed.html   one chart per variant, one
                                               histogram per seed
    flux_distribution_sherlock_per_variant.html  one histogram per variant,
                                               pooling all its timesteps

Also flux_distribution_sherlock_seeds.csv: per (variant, seed) the number of
zero-flux pairs, pairs >= 1 molecule per step, and the median nonzero flux.

Params:
    in_molar (bool, default True): mmol/L per step (counts x counts_to_molar)
        instead of molecules per step.
    n_bins (int, default 40), zero_threshold (float, default 0),
    y_scale ("log" or "linear", default "log"),
    subplot_width (default 600), subplot_height (default 300).
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING, cast

import altair as alt
import numpy as np
import pandas as pd

from ecoli.analysis.multivariant.mean_flux_distribution import (
    _pair_index,
    flux_overlay_chart,
    shared_log_bin_edges,
)
from ecoli.analysis.multivariant.sherlock_utils import sort_labels, variant_context
from ecoli.library.parquet_emitter import field_metadata, read_stacked_columns

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection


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
) -> None:
    _, ordered_ids, label = variant_context(variant_metadata)
    in_molar = params.get("in_molar", True)
    n_bins = int(params.get("n_bins", 40))
    zero_threshold = float(params.get("zero_threshold", 0.0))
    y_scale = params.get("y_scale", "log")
    width = int(params.get("subplot_width", 600))
    height = int(params.get("subplot_height", 300))
    unit_label = "mmol/L per step" if in_molar else "molecules per step"

    columns = ["listeners__fba_results__estimated_fluxes AS f"]
    if in_molar:
        columns.append("listeners__enzyme_kinetics__counts_to_molar AS c2m")
    raw_sql = cast(
        str,
        read_stacked_columns(
            history_sql, columns, order_results=False, remove_first=True
        ),
    )
    value = "unnest(f) * c2m" if in_molar else "unnest(f)"
    sums = conn.sql(
        f"""
        SELECT variant, lineage_seed, idx, sum(value) AS total, count(*) AS n_steps
        FROM (
            SELECT variant, lineage_seed, generate_subscripts(f, 1) AS idx, {value} AS value
            FROM ({raw_sql})
        )
        GROUP BY variant, lineage_seed, idx
        """
    ).df()
    if sums.empty:
        print("flux_distribution_sherlock: no rows returned; skipping.")
        return

    reaction_names = list(
        field_metadata(conn, config_sql, "listeners__fba_results__solution_fluxes")
    )
    n_rxns = int(sums["idx"].max())
    if len(reaction_names) != n_rxns:
        raise ValueError(
            f"{len(reaction_names)} reaction names but {n_rxns} flux columns"
        )
    pair_of_rxn, n_pairs = _pair_index(reaction_names)

    def to_pairs(total: np.ndarray, count: np.ndarray) -> np.ndarray:
        rxn_mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        return np.bincount(pair_of_rxn, weights=rxn_mean, minlength=n_pairs)

    per_seed: dict[int, dict[int, np.ndarray]] = {}
    pooled: dict[int, np.ndarray] = {}
    for variant, by_variant in sums.groupby("variant"):
        v_total = np.zeros(n_rxns)
        v_count = np.zeros(n_rxns)
        per_seed[int(variant)] = {}
        for seed, rows in by_variant.groupby("lineage_seed"):
            total = np.zeros(n_rxns)
            count = np.zeros(n_rxns)
            idx = rows["idx"].to_numpy() - 1
            total[idx] = rows["total"].to_numpy()
            count[idx] = rows["n_steps"].to_numpy()
            per_seed[int(variant)][int(seed)] = to_pairs(total, count)
            v_total += total
            v_count += count
        pooled[int(variant)] = to_pairs(v_total, v_count)

    one_molecule_value = 1.0
    if in_molar:
        row = conn.sql(f"SELECT avg(c2m) FROM ({raw_sql})").fetchone()
        one_molecule_value = float(cast(tuple, row)[0])

    variants = sorted(per_seed)
    variant_order = [v for v in ordered_ids if v in variants] + [
        v for v in variants if v not in ordered_ids
    ]
    all_series = [f for seeds in per_seed.values() for f in seeds.values()] + list(
        pooled.values()
    )
    bin_edges = shared_log_bin_edges(all_series, zero_threshold, None, n_bins)

    # (a) per seed, one chart per variant
    seed_charts = []
    for variant in variant_order:
        series = {f"seed {s}": f for s, f in sorted(per_seed[variant].items())}
        chart = flux_overlay_chart(
            series,
            list(series),
            unit_label,
            bin_edges,
            zero_threshold,
            y_scale,
            width,
            height,
            lambda: one_molecule_value,
            field="Seed",
            legend_title=f"{label(variant)}",
            log_name="flux_distribution_sherlock",
        ).properties(title=label(variant))
        seed_charts.append(chart)
    per_seed_chart = (
        alt.vconcat(*seed_charts)
        .resolve_scale(color="independent")
        .properties(
            title=f"Time-mean flux per reaction pair, one histogram per lineage seed ({n_pairs} pairs)"
        )
    )
    per_seed_chart.save(
        os.path.join(outdir, "flux_distribution_sherlock_per_seed.html")
    )

    # (b) per variant, pooling all seeds, generations and timesteps
    labels = {v: label(v) for v in variant_order}
    variant_chart = flux_overlay_chart(
        {labels[v]: pooled[v] for v in variant_order},
        sort_labels(variants, ordered_ids, label),
        unit_label,
        bin_edges,
        zero_threshold,
        y_scale,
        width,
        height,
        lambda: one_molecule_value,
        log_name="flux_distribution_sherlock",
    ).properties(
        title=f"Time-mean flux per reaction pair, all seeds pooled per variant ({n_pairs} pairs)"
    )
    variant_chart.save(
        os.path.join(outdir, "flux_distribution_sherlock_per_variant.html")
    )

    # Per-seed summary numbers
    rows = []
    for variant in variant_order:
        for seed, flux in sorted(per_seed[variant].items()):
            nonzero = flux[flux > zero_threshold]
            rows.append(
                {
                    "variant": variant,
                    "variant_label": labels[variant],
                    "lineage_seed": seed,
                    "zero_pairs": int((flux <= zero_threshold).sum()),
                    "pairs_ge_1_molecule": int(
                        (flux >= one_molecule_value * (1 - 1e-6)).sum()
                    ),
                    "median_nonzero_flux": float(np.median(nonzero))
                    if nonzero.size
                    else np.nan,
                }
            )
    seeds_df = pd.DataFrame(rows)
    seeds_df.to_csv(
        os.path.join(outdir, "flux_distribution_sherlock_seeds.csv"), index=False
    )
    print(
        seeds_df.groupby("variant_label")[["zero_pairs", "pairs_ge_1_molecule"]]
        .agg(["mean", "std", "min", "max"])
        .to_string()
    )
    print(f"Saved flux_distribution_sherlock to {outdir}")
