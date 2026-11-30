"""
Central carbon metabolism vs. Toya 2010: each variant against the reference variant.

One plot per variant v != reference: x = Toya 2010 flux, y = mean simulated flux
(both from :py:func:`centralCarbonMetabolismScatter.compute_central_metabolism`,
so values and R^2 match centralCarbonMetabolismScatter and its stats CSV).
Reference dots are gray, variant dots blue, and a light gray arrow runs from
each reaction's reference dot to its variant dot. The legend gives each
series' R^2 to y = x and Pearson R^2; a dashed y = x line is drawn for
reference.

Outputs (in outdir), per variant v != reference:
    centralCarbonMetabolismVersus_variant{v}_vs_variant{ref}.html
    centralCarbonMetabolismVersus_variant{v}_vs_variant{ref}.csv

Params:
    reference_variant (int, default 0): the baseline every variant is compared to.
    is_redux (bool, default True): as in centralCarbonMetabolismScatter.
    width / height (int, default 480): plot size in pixels.
"""

import math
import os
from typing import Any, TYPE_CHECKING

import altair as alt
import numpy as np
import pandas as pd

from ecoli.analysis.multivariant.centralCarbonMetabolismScatter import (
    FLUX_UNITS,
    compute_central_metabolism,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

REFERENCE_COLOR = "#9e9e9e"
VARIANT_COLOR = "steelblue"
ARROW_COLOR = "#d0d0d0"
DOT_SIZE = 70  # circle area in px^2
DOT_RADIUS_PX = math.sqrt(DOT_SIZE / math.pi)
HEAD_HALF_PX = 4  # arrowhead centre sits this far before its tip
# Arrows start at the edge of the reference dot and end with the tip at the
# edge of the variant dot; moves where the dots overlap get no arrow.
MIN_ARROW_PX = 2 * DOT_RADIUS_PX + 2 * HEAD_HALF_PX


def _arrows(pairs: pd.DataFrame, lo: float, hi: float, width: int, height: int):
    """Arrow shafts (x0, y0 -> x1, y1) and heads (x1, y1, angle) in data units.

    Axes are linear with the fixed domain [lo, hi], so pixel offsets (and the
    head's rotation) can be computed here instead of in Vega."""
    span = hi - lo
    rows = []
    for row in pairs.itertuples():
        dx_px = (row.toya_var - row.toya_ref) / span * width
        dy_px = (row.sim_var - row.sim_ref) / span * height  # pixels, up positive
        length = math.hypot(dx_px, dy_px)
        if length < MIN_ARROW_PX:
            continue
        start = DOT_RADIUS_PX / length
        head = (length - DOT_RADIUS_PX - HEAD_HALF_PX) / length
        ddx = row.toya_var - row.toya_ref
        ddy = row.sim_var - row.sim_ref
        rows.append(
            {
                "reaction": row.reaction,
                "x0": row.toya_ref + ddx * start,
                "y0": row.sim_ref + ddy * start,
                "x1": row.toya_ref + ddx * head,
                "y1": row.sim_ref + ddy * head,
                # triangle-up points up at 0 degrees; Vega rotates clockwise
                "angle": math.degrees(math.atan2(dx_px, dy_px)),
            }
        )
    return pd.DataFrame(rows, columns=["reaction", "x0", "y0", "x1", "y1", "angle"])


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
    reference = int(params.get("reference_variant", 0))
    width = int(params.get("width", 480))
    height = int(params.get("height", 480))

    df_all, summary_df, variant_label_by_id = compute_central_metabolism(
        params,
        conn,
        history_sql,
        config_sql,
        sim_data_dict,
        validation_data_paths,
        per_variant_params,
    )
    if reference not in variant_label_by_id:
        print(
            f"centralCarbonMetabolismVersus: reference variant {reference} not in "
            f"{sorted(variant_label_by_id)}; skipping."
        )
        return

    df = df_all.to_pandas()
    stats = summary_df.to_pandas().set_index("variant_val")
    flux_unit_str = FLUX_UNITS.strUnit()

    def series_label(variant: int) -> str:
        s = stats.loc[variant]
        return (
            f"{variant_label_by_id[variant]} "
            f"(R² to y=x = {s.r_squared:.2f}, Pearson R² = {s.pearson_r2:.2f})"
        )

    ref_df = df[df["variant_label"] == variant_label_by_id[reference]].set_index(
        "reaction"
    )
    for variant in sorted(variant_label_by_id):
        if variant == reference:
            continue
        var_df = df[df["variant_label"] == variant_label_by_id[variant]].set_index(
            "reaction"
        )
        pairs = pd.DataFrame(
            {
                "toya_ref": ref_df["toya_mean"],
                "sim_ref": ref_df["sim_mean"],
                "toya_var": var_df["toya_mean"].reindex(ref_df.index),
                "sim_var": var_df["sim_mean"].reindex(ref_df.index),
            }
        ).dropna()
        pairs.index.name = "reaction"
        pairs = pairs.reset_index()
        pairs["delta_sim"] = pairs["sim_var"] - pairs["sim_ref"]

        values = pairs[["toya_ref", "sim_ref", "toya_var", "sim_var"]].to_numpy()
        lo = min(0.0, float(np.min(values)))
        hi = float(np.max(values))
        pad = 0.05 * (hi - lo)
        lo, hi = lo - (pad if lo < 0 else 0.0), hi + pad
        scale = alt.Scale(domain=[lo, hi], nice=False, zero=False)

        ref_label, var_label = series_label(reference), series_label(variant)
        points_df = pd.concat(
            [
                pairs.assign(
                    toya=pairs["toya_ref"], sim=pairs["sim_ref"], series=ref_label
                ),
                pairs.assign(
                    toya=pairs["toya_var"], sim=pairs["sim_var"], series=var_label
                ),
            ],
            ignore_index=True,
        )
        arrows = _arrows(pairs, lo, hi, width, height)

        identity = (
            alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]}))
            .mark_line(color="#bbbbbb", strokeDash=[4, 4], strokeWidth=1)
            .encode(x=alt.X("x:Q", scale=scale), y=alt.Y("y:Q", scale=scale))
        )
        shafts = (
            alt.Chart(arrows)
            .mark_rule(color=ARROW_COLOR, strokeWidth=1.5)
            .encode(
                x=alt.X("x0:Q", scale=scale),
                y=alt.Y("y0:Q", scale=scale),
                x2="x1:Q",
                y2="y1:Q",
            )
        )
        heads = (
            alt.Chart(arrows)
            .mark_point(
                shape="triangle-up", filled=True, size=45, color=ARROW_COLOR, opacity=1
            )
            .encode(
                x=alt.X("x1:Q", scale=scale),
                y=alt.Y("y1:Q", scale=scale),
                angle=alt.Angle("angle:Q", scale=None),
            )
        )
        dots = (
            alt.Chart(points_df)
            .mark_circle(size=DOT_SIZE, opacity=0.9)
            .encode(
                x=alt.X(
                    "toya:Q",
                    scale=scale,
                    title=f"Toya 2010 Reaction Flux {flux_unit_str}",
                ),
                y=alt.Y(
                    "sim:Q",
                    scale=scale,
                    title=f"Mean WCM Reaction Flux {flux_unit_str}",
                ),
                color=alt.Color(
                    "series:N",
                    scale=alt.Scale(
                        domain=[ref_label, var_label],
                        range=[REFERENCE_COLOR, VARIANT_COLOR],
                    ),
                    title=None,
                    legend=alt.Legend(
                        orient="top", direction="vertical", labelLimit=600
                    ),
                ),
                tooltip=[
                    alt.Tooltip("reaction:N"),
                    alt.Tooltip("series:N"),
                    alt.Tooltip("toya:Q", title="Toya", format=".3g"),
                    alt.Tooltip("sim:Q", title="Simulated", format=".3g"),
                    alt.Tooltip(
                        "delta_sim:Q", title="Change in simulated", format=".3g"
                    ),
                ],
            )
        )
        chart = (
            alt.layer(identity, dots, shafts, heads)
            .properties(
                width=width,
                height=height,
                title=(
                    "Central Carbon Metabolism vs Toya 2010: "
                    f"{variant_label_by_id[variant]} vs {variant_label_by_id[reference]}"
                ),
            )
            .configure_view(strokeWidth=0)
        )
        stem = f"centralCarbonMetabolismVersus_variant{variant}_vs_variant{reference}"
        chart.save(os.path.join(outdir, f"{stem}.html"))
        pairs.to_csv(os.path.join(outdir, f"{stem}.csv"), index=False)
        print(
            f"wrote {stem}: {len(pairs)} reactions, {len(arrows)} arrows; "
            f"R² to y=x {stats.loc[reference].r_squared:.2f} -> "
            f"{stats.loc[variant].r_squared:.2f}"
        )
