"""
Weighted objective terms over time for large multivariant runs.

Counterpart of ``weighted_objective_terms.py``: per variant, the mean of each
weighted objective term across lineage seeds over continuous lineage time,
with a 10th-90th percentile band across seeds. Time binning and the spread are
computed in DuckDB.

Outputs: weighted_objective_terms_sherlock.html,
weighted_objective_terms_sherlock_summary.csv.

Params:
    time_bin_min (float, default 1): time bin width in minutes.
    y_scale ("log" or "linear", default "log"): terms span many orders of
        magnitude; on a log axis values <= 0 are clipped to log_floor.
    log_floor (float, default 1e-16).
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING, cast

import altair as alt

from ecoli.analysis.multivariant.sherlock_utils import (
    band_line_chart,
    binned_band_sql,
    variant_context,
)
from ecoli.analysis.multivariant.weighted_objective_terms import OBJECTIVE_QUERY
from ecoli.library.parquet_emitter import read_stacked_columns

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
    time_bin_min = float(params.get("time_bin_min", 1.0))
    y_scale = params.get("y_scale", "log")
    log_floor = float(params.get("log_floor", 1e-16))

    raw_sql = cast(
        str,
        read_stacked_columns(
            history_sql,
            list(OBJECTIVE_QUERY.values()),
            order_results=False,
            remove_first=True,
        ),
    )
    summary = conn.sql(
        binned_band_sql(raw_sql, dict(OBJECTIVE_QUERY), time_bin_min)
    ).df()
    summary["variant_label"] = summary["variant"].map(label)
    if y_scale == "log":
        for col in ["mean", "p10", "p90"]:
            summary[col] = summary[col].clip(lower=log_floor)

    variants = sorted(summary["variant"].unique())
    term_order = list(OBJECTIVE_QUERY)
    panels = []
    for variant in [v for v in ordered_ids if v in variants] + [
        v for v in variants if v not in ordered_ids
    ]:
        df = summary[summary["variant"] == variant].rename(columns={"metric": "term"})
        panels.append(
            band_line_chart(
                df,
                x="t_bin",
                x_title="Lineage time (min)",
                y_title="Weighted objective term",
                color="term",
                color_sort=term_order,
                y_scale=y_scale,
                height=300,
            ).properties(title=label(variant))
        )
    final = (
        alt.hconcat(*panels)
        .resolve_scale(y="shared")
        .properties(
            title=f"Weighted objective terms across seeds (mean, 10th-90th percentile band, {time_bin_min:g}-min bins)"
        )
    )
    final.save(os.path.join(outdir, "weighted_objective_terms_sherlock.html"))
    summary.to_csv(
        os.path.join(outdir, "weighted_objective_terms_sherlock_summary.csv"),
        index=False,
    )
    overall = summary.groupby(["variant_label", "metric"])["mean"].median().unstack()
    print(
        "median (over time) of the across-seed mean, per term:\n" + overall.to_string()
    )
    print(f"Saved weighted_objective_terms_sherlock to {outdir}")
