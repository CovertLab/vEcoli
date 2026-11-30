"""
Per-generation drift of doubling time and cell size (large multivariant runs).

For every completed cell (from the success table), DuckDB computes the
doubling time (max - min time) and the dry mass at birth and at division.
Each metric is then plotted against generation: mean across lineage seeds
with a 10th-90th percentile band, variants colored, and each seed's value as
a faint dot. Stable lineages give flat lines with narrow bands; drift shows
as a trend across generations.

Outputs: generation_drift_sherlock.html, generation_drift_sherlock_cells.csv
(one row per cell), generation_drift_sherlock_summary.csv.
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING, cast

import altair as alt

from ecoli.analysis.multivariant.sherlock_utils import (
    BAND_HIGH,
    BAND_LOW,
    band_line_chart,
    sort_labels,
    variant_context,
)
from ecoli.library.parquet_emitter import read_stacked_columns

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

METRICS = {
    "doubling_time_min": "Doubling time (min)",
    "division_dry_mass": "Dry mass at division (fg)",
    "birth_dry_mass": "Dry mass at birth (fg)",
}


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
    raw_sql = cast(
        str,
        read_stacked_columns(
            history_sql,
            ["listeners__mass__dry_mass AS dry_mass"],
            order_results=False,
            success_sql=success_sql,
        ),
    )
    cells = conn.sql(
        f"""
        SELECT variant, lineage_seed, generation, agent_id,
            (max(time) - min(time)) / 60 AS doubling_time_min,
            arg_max(dry_mass, time) AS division_dry_mass,
            arg_min(dry_mass, time) AS birth_dry_mass
        FROM ({raw_sql})
        GROUP BY variant, lineage_seed, generation, agent_id
        ORDER BY variant, lineage_seed, generation
        """
    ).df()
    if cells.empty:
        print("generation_drift_sherlock: no completed cells; skipping.")
        return
    cells["variant_label"] = cells["variant"].map(label)

    long = cells.melt(
        id_vars=["variant", "variant_label", "lineage_seed", "generation"],
        value_vars=list(METRICS),
        var_name="metric",
    )
    summary = (
        long.groupby(["variant", "variant_label", "metric", "generation"])["value"]
        .agg(
            mean="mean",
            p10=lambda s: s.quantile(BAND_LOW),
            p90=lambda s: s.quantile(BAND_HIGH),
            n_seeds="count",
        )
        .reset_index()
    )
    color_sort = sort_labels(sorted(cells["variant"].unique()), ordered_ids, label)

    panels = []
    for metric, title in METRICS.items():
        df = summary[summary["metric"] == metric]
        band = band_line_chart(
            df,
            x="generation",
            x_title="Generation",
            y_title=title,
            color="variant_label",
            color_sort=color_sort,
            width=380,
            height=260,
        )
        dots = (
            alt.Chart(long[long["metric"] == metric])
            .mark_circle(size=18, opacity=0.35)
            .encode(
                x="generation:Q",
                y=alt.Y("value:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("variant_label:N", sort=color_sort, title=None),
                tooltip=[
                    "variant_label:N",
                    "lineage_seed:Q",
                    "generation:Q",
                    alt.Tooltip("value:Q", format=".3g"),
                ],
            )
        )
        panels.append(alt.layer(band, dots).properties(title=title))
    final = alt.hconcat(*panels).properties(
        title="Per-generation drift across seeds (mean, 10th-90th percentile band, dots = seeds)"
    )
    final.save(os.path.join(outdir, "generation_drift_sherlock.html"))
    cells.to_csv(
        os.path.join(outdir, "generation_drift_sherlock_cells.csv"), index=False
    )
    summary.to_csv(
        os.path.join(outdir, "generation_drift_sherlock_summary.csv"), index=False
    )

    # Stability numbers: spread across seeds (CV) and trend over generations
    for variant_label, sub in cells.groupby("variant_label"):
        for metric, title in METRICS.items():
            values = sub[metric]
            slope = (
                float(
                    sub[["generation", metric]].cov().iloc[0, 1]
                    / sub["generation"].var()
                )
                if sub["generation"].nunique() > 1
                else float("nan")
            )
            print(
                f"{variant_label} | {title}: mean {values.mean():.3g}, "
                f"CV {values.std() / values.mean():.1%}, trend {slope:+.3g} per generation"
            )
    print(f"Saved generation_drift_sherlock to {outdir}")
