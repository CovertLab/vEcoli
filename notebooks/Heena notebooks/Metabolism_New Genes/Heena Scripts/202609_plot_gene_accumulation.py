"""Plot the gene-addition accumulation curve produced by
202609_run_gene_accumulation.py: as the ~307 new (2022) metabolic genes are
added back to the OLD model in a random order, how many Biolog PM-plate true
positives (wells the OLD model gets wrong but the NEW model gets right)
become enabled, as a function of cumulative genes added?

A linear-looking curve means roughly every gene contributes a condition; a
curve that stays flat and then rises means conditions stay locked until
enough genes are present together. The dashed reference line is what a
perfectly linear relationship would look like, for visual comparison.

If 202609_run_gene_accumulation.py was run with --subset-config, the Phase A
spot-check points (real LP-resolved "actual" TP count vs. the flux-proxy's
"predicted" TP count, for a handful of hand-chosen gene subsets) are
overlaid -- this is the evidence for how much to trust the curve, reported
as a spot check rather than an exhaustive proof.

Usage:
    uv run --env-file .env --project . python3 \
        "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/202609_plot_gene_accumulation.py"
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    SCRIPT_DIR.parent
)  # data (compound_mapping*, out/, pareto_*/) is one level up
DEFAULT_OUT_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "gene_accumulation"

# dataviz skill palette: series-1 blue for the main (only) data series, muted
# ink for the non-data linear reference, series-2 orange for the Phase A
# spot-check overlay (a distinct entity: real LP ground truth, not the
# randomized-trial average).
MAIN_COLOR = "#2a78d6"
BAND_COLOR = "rgba(42, 120, 214, 0.18)"
REFERENCE_COLOR = "#898781"
SPOTCHECK_COLOR = "#eb6834"


def build_figure(summary, validation_df, n_delta_wells, n_trials):
    n_genes = int(summary["k"].max())
    max_mean = float(summary["tp_wells_mean"].max())

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=pd.concat([summary["k"], summary["k"][::-1]]),
            y=pd.concat([summary["tp_wells_p95"], summary["tp_wells_p5"][::-1]]),
            fill="toself",
            fillcolor=BAND_COLOR,
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="p5-p95 across trials",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=summary["k"],
            y=summary["tp_wells_mean"],
            mode="lines",
            line=dict(color=MAIN_COLOR, width=2.5),
            name="Mean TP wells enabled (random orderings)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, n_genes],
            y=[0, max_mean],
            mode="lines",
            line=dict(color=REFERENCE_COLOR, width=1.5, dash="dash"),
            name="Linear reference",
        )
    )

    if validation_df is not None and len(validation_df):
        validation_df = validation_df.copy()
        validation_df["n_genes"] = validation_df["genes"].apply(
            lambda s: len(json.loads(s))
        )
        fig.add_trace(
            go.Scatter(
                x=validation_df["n_genes"],
                y=validation_df["n_actual_activated"],
                mode="markers",
                marker=dict(color=SPOTCHECK_COLOR, size=11, symbol="diamond"),
                text=validation_df["subset_name"],
                hovertemplate="%{text}<br>genes=%{x}<br>actual TP=%{y}<extra></extra>",
                name="Phase A: actual (LP-resolved)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=validation_df["n_genes"],
                y=validation_df["n_proxy_predicted"],
                mode="markers",
                marker=dict(
                    color=SPOTCHECK_COLOR,
                    size=11,
                    symbol="diamond-open",
                    line=dict(width=2),
                ),
                text=validation_df["subset_name"],
                hovertemplate="%{text}<br>genes=%{x}<br>proxy TP=%{y}<extra></extra>",
                name="Phase A: proxy-predicted",
            )
        )

    fig.update_layout(
        title=(
            "Gene-Addition Accumulation Curve: New Genes vs. True-Positive "
            f"Wells Enabled<br><sup>n={n_delta_wells} delta wells, "
            f"{n_trials} randomized-order trials</sup>"
        ),
        xaxis_title="Cumulative new genes added (random order)",
        yaxis_title="Cumulative TP wells enabled",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fcfcfb",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-name", default="gene_accumulation")
    parser.add_argument(
        "--show", action="store_true", help="Also open the figure in a browser"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    summary = pd.read_csv(args.out_dir / f"{args.out_name}_summary.csv")
    n_delta_wells = int(summary["n_delta_wells"].iloc[0])
    n_trials = int(summary["n_trials"].iloc[0])

    validation_path = args.out_dir / f"{args.out_name}_phaseA_validation.csv"
    validation_df = pd.read_csv(validation_path) if validation_path.exists() else None

    fig = build_figure(summary, validation_df, n_delta_wells, n_trials)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.out_dir / f"{args.out_name}_curve.html"
    fig.write_html(html_path)
    print(f"wrote {html_path}")
    svg_path = args.out_dir / f"{args.out_name}_curve.svg"
    fig.write_image(svg_path)
    print(f"wrote {svg_path}")

    if args.show:
        fig.show()


if __name__ == "__main__":
    main()
