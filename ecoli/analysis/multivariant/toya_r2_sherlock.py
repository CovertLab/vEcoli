"""
Stability of the central-carbon fit to Toya 2010 across seeds and generations.

Uses the same flux processing as ``centralCarbonMetabolismScatter.py``
(:py:func:`load_central_metabolism_raw` / :py:func:`toya_fit`), only narrowed
to the ~25 Toya-matched base reactions, so the data stays small. R^2 to y = x
and Pearson R^2 are computed:
    - per (variant, lineage seed), pooling that seed's generations,
    - per (variant, lineage seed, generation),
    - per variant (all seeds pooled), drawn as a reference line.

Outputs: toya_r2_sherlock.html, toya_r2_sherlock_per_seed.csv,
toya_r2_sherlock_per_generation.csv.

Params:
    is_redux (bool, default True): as in centralCarbonMetabolismScatter.
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING

import altair as alt
import numpy as np
import pandas as pd

from ecoli.analysis.multivariant.centralCarbonMetabolismScatter import (
    load_central_metabolism_raw,
    toya_fit,
)
from ecoli.analysis.multivariant.sherlock_utils import sort_labels, variant_context

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

METRICS = {"r_squared": "R² to y = x", "pearson_r2": "Pearson R²"}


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
    data = load_central_metabolism_raw(
        params, conn, history_sql, config_sql, sim_data_dict, validation_data_paths
    )
    raw = data["raw"]
    variant = raw["variant"].to_numpy()
    seed = raw["lineage_seed"].to_numpy()
    generation = raw["generation"].to_numpy()

    def fit_rows(keys: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
        groups = pd.DataFrame({name: col for name, col in keys}).drop_duplicates()
        rows = []
        for group in groups.itertuples(index=False):
            mask = np.ones(len(raw), dtype=bool)
            for (name, col), value in zip(keys, group):
                mask &= col == value
            fit = toya_fit(data, mask)
            rows.append(
                {
                    **{name: value for (name, _), value in zip(keys, group)},
                    "n_steps": int(mask.sum()),
                    "r_squared": fit["r_squared"],
                    "pearson_r2": fit["pearson_r2"],
                }
            )
        df = pd.DataFrame(rows).sort_values([name for name, _ in keys])
        df["variant_label"] = df["variant"].map(label)
        return df

    per_variant = fit_rows([("variant", variant)])
    per_seed = fit_rows([("variant", variant), ("lineage_seed", seed)])
    per_gen = fit_rows(
        [("variant", variant), ("lineage_seed", seed), ("generation", generation)]
    )
    color_sort = sort_labels(sorted(per_variant["variant"]), ordered_ids, label)
    color = alt.Color("variant_label:N", sort=color_sort, title=None)

    seed_panels, gen_panels = [], []
    for metric, title in METRICS.items():
        dots = (
            alt.Chart(per_seed)
            .mark_circle(size=60, opacity=0.8)
            .encode(
                x=alt.X("variant_label:N", sort=color_sort, title=None),
                xOffset=alt.XOffset("jitter:Q"),
                y=alt.Y(f"{metric}:Q", title=title, scale=alt.Scale(zero=False)),
                color=color,
                tooltip=[
                    "variant_label:N",
                    "lineage_seed:Q",
                    alt.Tooltip(f"{metric}:Q", format=".3f"),
                    "n_steps:Q",
                ],
            )
            .transform_calculate(jitter="random()")
        )
        pooled = (
            alt.Chart(per_variant)
            .mark_tick(thickness=2, size=40, color="black")
            .encode(
                x=alt.X("variant_label:N", sort=color_sort),
                y=f"{metric}:Q",
                tooltip=[
                    "variant_label:N",
                    alt.Tooltip(f"{metric}:Q", title="all seeds pooled", format=".3f"),
                ],
            )
        )
        seed_panels.append(
            (dots + pooled).properties(
                width=260,
                height=260,
                title=f"{title} per seed (tick = all seeds pooled)",
            )
        )

        lines = (
            alt.Chart(per_gen)
            .mark_line(opacity=0.3, strokeWidth=1)
            .encode(
                x=alt.X("generation:Q", title="Generation"),
                y=alt.Y(f"{metric}:Q", title=title, scale=alt.Scale(zero=False)),
                color=color,
                detail="lineage_seed:N",
                tooltip=[
                    "variant_label:N",
                    "lineage_seed:Q",
                    "generation:Q",
                    alt.Tooltip(f"{metric}:Q", format=".3f"),
                ],
            )
        )
        mean_line = (
            alt.Chart(per_gen)
            .mark_line(strokeWidth=2.5)
            .encode(x="generation:Q", y=f"mean({metric}):Q", color=color)
        )
        gen_panels.append(
            (lines + mean_line).properties(
                width=360,
                height=260,
                title=f"{title} per generation (thin = seeds, thick = mean)",
            )
        )
    final = alt.vconcat(alt.hconcat(*seed_panels), alt.hconcat(*gen_panels)).properties(
        title="Central-carbon fit to Toya 2010 across seeds and generations"
    )
    final.save(os.path.join(outdir, "toya_r2_sherlock.html"))
    per_seed.to_csv(os.path.join(outdir, "toya_r2_sherlock_per_seed.csv"), index=False)
    per_gen.to_csv(
        os.path.join(outdir, "toya_r2_sherlock_per_generation.csv"), index=False
    )

    for row in per_variant.itertuples():
        seeds = per_seed[per_seed["variant"] == row.variant]
        print(
            f"{row.variant_label}: pooled R² to y=x {row.r_squared:.3f} "
            f"(per seed {seeds['r_squared'].mean():.3f} ± {seeds['r_squared'].std():.3f}, "
            f"range {seeds['r_squared'].min():.3f}–{seeds['r_squared'].max():.3f}); "
            f"pooled Pearson R² {row.pearson_r2:.3f}"
        )
    print(f"Saved toya_r2_sherlock to {outdir}")
