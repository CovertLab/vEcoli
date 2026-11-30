"""
Doubling time distributions per variant, overlaid (large multivariant runs).

Counterpart of ``doubling_time_hist.py``: one doubling time per completed
cell (max - min time, computed in DuckDB), drawn as one semi-transparent
histogram per variant on shared bins, with each variant's mean as a dashed
line. Legend entries give mean +/- SD and the number of cells.

Outputs: doubling_time_hist_sherlock.html, doubling_time_hist_sherlock.csv
(one row per cell).

Params:
    skip_n_gens (int, default 0): drop the first N generations of each lineage.
    maxbins (int, default 40): histogram bins.
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING, cast

import altair as alt

from ecoli.analysis.multivariant.sherlock_utils import sort_labels, variant_context
from ecoli.library.parquet_emitter import read_stacked_columns, skip_n_gens

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

OPACITY = 0.45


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
    maxbins = int(params.get("maxbins", 40))

    time_sql = cast(
        str,
        read_stacked_columns(
            history_sql, ["time"], order_results=False, success_sql=success_sql
        ),
    )
    n_skip = int(params.get("skip_n_gens", 0))
    if n_skip:
        time_sql = skip_n_gens(time_sql, n_skip)
    cells = conn.sql(
        f"""
        SELECT variant, lineage_seed, generation, agent_id,
            (max(time) - min(time)) / 60 AS doubling_time_min
        FROM ({time_sql})
        GROUP BY variant, lineage_seed, generation, agent_id
        """
    ).df()
    if cells.empty:
        print("doubling_time_hist_sherlock: no completed cells; skipping.")
        return

    stats = cells.groupby("variant")["doubling_time_min"].agg(["mean", "std", "count"])
    legend = {
        v: f"{label(v)}: {s['mean']:.1f} ± {s['std']:.1f} min (n = {int(s['count'])})"
        for v, s in stats.iterrows()
    }
    cells["series"] = cells["variant"].map(legend)
    means = stats.reset_index().assign(series=lambda d: d["variant"].map(legend))
    order = [legend[v] for v in sort_labels(stats.index, ordered_ids, lambda x: x)]
    color = alt.Color(
        "series:N",
        sort=order,
        title=None,
        legend=alt.Legend(orient="top", direction="vertical", labelLimit=600),
    )

    bins = alt.Bin(maxbins=maxbins)
    hist = (
        alt.Chart(cells)
        .mark_bar(opacity=OPACITY, binSpacing=0)
        .encode(
            x=alt.X("doubling_time_min:Q", bin=bins, title="Doubling time (min)"),
            y=alt.Y("count():Q", stack=None, title="Cells"),
            color=color,
            tooltip=[
                alt.Tooltip("series:N"),
                alt.Tooltip("doubling_time_min:Q", bin=bins),
                "count():Q",
            ],
        )
    )
    mean_rules = (
        alt.Chart(means)
        .mark_rule(strokeDash=[5, 4], strokeWidth=2)
        .encode(
            x="mean:Q",
            color=color,
            tooltip=[alt.Tooltip("series:N"), alt.Tooltip("mean:Q", format=".2f")],
        )
    )
    chart = (hist + mean_rules).properties(
        width=560,
        height=320,
        title="Doubling time distribution by variant"
        + (f" (first {n_skip} generations skipped)" if n_skip else ""),
    )
    chart.save(os.path.join(outdir, "doubling_time_hist_sherlock.html"))
    cells.drop(columns="series").to_csv(
        os.path.join(outdir, "doubling_time_hist_sherlock.csv"), index=False
    )
    for v in stats.index:
        print(legend[v])
    print(f"Saved doubling_time_hist_sherlock to {outdir}")
