"""
Shared helpers for the ``*_sherlock.py`` multivariant analyses.

These analyses target large runs (many seeds x generations, tens of GB of
parquet): every per-timestep aggregation happens inside DuckDB and only small
summaries reach Python / Vega.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, Callable

import altair as alt
import pandas as pd

from ecoli.analysis.multivariant.utils import compute_variant_grid, create_variant_label

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

BAND_LOW, BAND_HIGH = 0.1, 0.9
BAND_OPACITY = 0.25


def variant_context(
    variant_metadata: dict[str, dict[int, Any]],
) -> tuple[dict[int, Any], list[int], Callable[[int], str]]:
    """(per_variant_params, ordered variant ids, variant id -> label)."""
    experiment_id = next(iter(variant_metadata.keys()), None)
    per_variant_params: dict[int, Any] = (
        variant_metadata[experiment_id] if experiment_id else {}
    )
    _, _, ordered_variant_ids = compute_variant_grid(per_variant_params)

    def label(variant: int) -> str:
        text = create_variant_label(variant, per_variant_params)
        return " ".join(text) if isinstance(text, list) else text

    return per_variant_params, list(ordered_variant_ids), label


def sort_labels(variants, ordered_variant_ids, label) -> list[str]:
    """Variant labels in grid order, then any variant not in the grid."""
    present = list(variants)
    ordered = [v for v in ordered_variant_ids if v in present]
    ordered += [v for v in present if v not in ordered]
    return [label(v) for v in ordered]


def binned_band_sql(
    raw_sql: str, value_exprs: dict[str, str], time_bin_min: float
) -> str:
    """SQL for a time-binned mean and 10th-90th percentile band across seeds.

    Time is continuous lineage time: minutes since the first timestep of each
    (variant, lineage_seed) lineage, so generations follow one another. Each
    seed first contributes its own mean per time bin; the band is taken
    across those per-seed means. Output columns: variant, metric, t_bin,
    mean, p10, p90, n_seeds."""
    unions = "\nUNION ALL\n".join(
        f"SELECT variant, lineage_seed, time, '{name}' AS metric, ({expr})::DOUBLE AS value "
        f"FROM raw"
        for name, expr in value_exprs.items()
    )
    return f"""
        WITH raw AS ({raw_sql}),
        t0 AS (
            SELECT variant, lineage_seed, min(time) AS t0
            FROM raw GROUP BY variant, lineage_seed
        ),
        long AS ({unions}),
        per_seed AS (
            SELECT l.variant, l.metric, l.lineage_seed,
                floor((l.time - t0.t0) / 60.0 / {time_bin_min}) * {time_bin_min} AS t_bin,
                avg(l.value) AS value
            FROM long l JOIN t0 USING (variant, lineage_seed)
            GROUP BY l.variant, l.metric, l.lineage_seed, t_bin
        )
        SELECT variant, metric, t_bin,
            avg(value) AS mean,
            quantile_cont(value, {BAND_LOW}) AS p10,
            quantile_cont(value, {BAND_HIGH}) AS p90,
            count(*) AS n_seeds
        FROM per_seed
        GROUP BY variant, metric, t_bin
        ORDER BY variant, metric, t_bin
    """


def completion_counts(
    conn: "DuckDBPyConnection", history_sql: str, success_sql: str
) -> pd.DataFrame:
    """Per variant: cells started (in history), cells completed (success
    rows), lineages, and lineages that reached the last generation."""
    started = conn.sql(
        f"""
        SELECT variant, count(*) AS cells_started,
            count(DISTINCT lineage_seed) AS lineages, max(generation) AS max_generation
        FROM (SELECT DISTINCT variant, lineage_seed, generation, agent_id FROM ({history_sql}))
        GROUP BY variant
        """
    ).df()
    completed = conn.sql(
        f"SELECT variant, count(*) AS cells_completed FROM ({success_sql}) GROUP BY variant"
    ).df()
    last_gen = conn.sql(
        f"""
        WITH lineage AS (
            SELECT variant, lineage_seed, max(generation) AS last_gen
            FROM ({success_sql}) GROUP BY variant, lineage_seed
        )
        SELECT variant, max(last_gen) AS final_generation,
            count(*) FILTER (WHERE last_gen = (SELECT max(generation) FROM ({success_sql})))
                AS lineages_reaching_final
        FROM lineage GROUP BY variant
        """
    ).df()
    out = started.merge(completed, on="variant", how="left").merge(
        last_gen, on="variant", how="left"
    )
    out["cells_completed"] = out["cells_completed"].fillna(0).astype(int)
    out["lineages_reaching_final"] = (
        out["lineages_reaching_final"].fillna(0).astype(int)
    )
    return out


def band_line_chart(
    df: pd.DataFrame,
    x: str,
    x_title: str,
    y_title: str,
    color: str,
    color_sort: list[str] | None = None,
    y_scale: Any = "linear",
    width: int = 520,
    height: int = 220,
) -> alt.LayerChart:
    """Mean line plus p10-p90 band; df needs columns x, mean, p10, p90, color."""
    y_axis = alt.Scale(type=y_scale)
    color_enc = alt.Color(f"{color}:N", sort=color_sort, title=None)
    band = (
        alt.Chart(df)
        .mark_area(opacity=BAND_OPACITY)
        .encode(
            x=alt.X(f"{x}:Q", title=x_title),
            y=alt.Y("p10:Q", scale=y_axis, title=y_title),
            y2="p90:Q",
            color=color_enc,
        )
    )
    line = (
        alt.Chart(df)
        .mark_line(strokeWidth=1.5)
        .encode(
            x=alt.X(f"{x}:Q"),
            y=alt.Y("mean:Q", scale=y_axis),
            color=color_enc,
            tooltip=[
                alt.Tooltip(f"{color}:N"),
                alt.Tooltip(f"{x}:Q", format=".1f"),
                alt.Tooltip("mean:Q", format=".3g"),
                alt.Tooltip("p10:Q", title="10th pct", format=".3g"),
                alt.Tooltip("p90:Q", title="90th pct", format=".3g"),
                alt.Tooltip("n_seeds:Q", title="seeds"),
            ],
        )
    )
    return alt.layer(band, line).properties(width=width, height=height)
