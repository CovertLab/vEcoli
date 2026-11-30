"""
Cell mass over time for large multivariant runs (many seeds x generations).

Size-optimized counterpart of ``cell_mass.py``: time binning and the spread
across seeds are computed in DuckDB, so only one row per (variant, metric,
time bin) reaches the chart. For each variant: mean dry mass (and dry mass
fold change) across lineage seeds over continuous lineage time, with a
10th-90th percentile band across seeds. Each panel title reports how many
cells completed (reached division) out of those started, and how many
lineages reached the final generation.

Outputs: cell_mass_sherlock.html, cell_mass_sherlock_summary.csv (binned
values), cell_mass_sherlock_completion.csv.

Params:
    time_bin_min (float, default 1): time bin width in minutes.
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING, cast

import altair as alt

from ecoli.analysis.multivariant.sherlock_utils import (
    band_line_chart,
    binned_band_sql,
    completion_counts,
    sort_labels,
    variant_context,
)
from ecoli.library.parquet_emitter import read_stacked_columns

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

METRICS = {
    "Dry mass (fg)": "listeners__mass__dry_mass",
    "Dry mass fold change": "listeners__mass__dry_mass_fold_change",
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
    time_bin_min = float(params.get("time_bin_min", 1.0))

    raw_sql = cast(
        str,
        read_stacked_columns(history_sql, list(METRICS.values()), order_results=False),
    )
    summary = conn.sql(
        binned_band_sql(
            raw_sql, {name: col for name, col in METRICS.items()}, time_bin_min
        )
    ).df()
    summary["variant_label"] = summary["variant"].map(label)

    completion = completion_counts(conn, history_sql, success_sql)
    completion["variant_label"] = completion["variant"].map(label)
    completion_text = {
        row.variant: (
            f"cells completed {row.cells_completed}/{row.cells_started}; "
            f"lineages reaching gen {int(row.final_generation)}: "
            f"{row.lineages_reaching_final}/{row.lineages}"
        )
        for row in completion.itertuples()
        if row.final_generation == row.final_generation  # skip NaN (no success rows)
    }

    variants = sorted(summary["variant"].unique())
    rows = []
    for metric in METRICS:
        panels = []
        for variant in [v for v in ordered_ids if v in variants] + [
            v for v in variants if v not in ordered_ids
        ]:
            df = summary[
                (summary["metric"] == metric) & (summary["variant"] == variant)
            ]
            chart = band_line_chart(
                df,
                x="t_bin",
                x_title="Lineage time (min)",
                y_title=metric,
                color="variant_label",
                color_sort=sort_labels(variants, ordered_ids, label),
            ).properties(
                title=alt.TitleParams(
                    label(variant), subtitle=completion_text.get(variant, "")
                )
            )
            panels.append(chart)
        rows.append(alt.hconcat(*panels).resolve_scale(y="shared"))
    final = alt.vconcat(*rows).properties(
        title=f"Cell mass across seeds (mean, 10th-90th percentile band, {time_bin_min:g}-min bins)"
    )

    final.save(os.path.join(outdir, "cell_mass_sherlock.html"))
    summary.to_csv(os.path.join(outdir, "cell_mass_sherlock_summary.csv"), index=False)
    completion.to_csv(
        os.path.join(outdir, "cell_mass_sherlock_completion.csv"), index=False
    )
    for variant, text in completion_text.items():
        print(f"{label(variant)}: {text}")
    print(f"Saved cell_mass_sherlock to {outdir}")
