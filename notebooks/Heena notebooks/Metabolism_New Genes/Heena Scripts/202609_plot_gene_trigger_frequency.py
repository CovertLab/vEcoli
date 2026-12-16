"""For the exact-LP gene-addition accumulation run
(202609_run_gene_accumulation_lp.py), how often does each individual gene
turn out to be the one whose addition tips a well over the growth
threshold ("triggers" that well), across all --n-trials random orderings?

This needs no new LP solving: every trial's gene ordering is exactly
reproducible from the completed run's --seed via the identical
`np.random.default_rng(seed + trial).permutation(...)` call
202609_run_gene_accumulation_lp.py's run_trial() already makes, applied to
the same (sorted) gene universe recorded in {out-name}_gene_crosscheck.csv.
Combined with {out-name}_trial_activation_steps.csv (per trial, per well,
which step it activated at), the triggering gene for a given (trial, well)
is just ordered_genes[activation_step - 1] -- pure numpy/pandas, no
checkpoint loading.

A high trigger_count can mean either "broadly essential across many wells"
or "one of few genes needed by a single well with a very small requirement
set" (that gene gets picked as "last arriving" disproportionately often
purely because there are fewer competing set-mates in that one well's
requirement). n_wells_triggered disambiguates these at a glance -- report
both, not trigger_count alone.

Usage:
    uv run --env-file .env --project . python3 \
        "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/202609_plot_gene_trigger_frequency.py"
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    SCRIPT_DIR.parent
)  # data (compound_mapping*, out/, pareto_*/) is one level up
DEFAULT_OUT_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "gene_accumulation"
DEFAULT_GENE_ANNOTATION_CSV = DATA_DIR / "new_metabolic_gene_annotation.csv"

# Same single blue hue as 202609_plot_gene_accumulation.py's main series, for
# visual consistency with the accumulation-curve figure this is a companion
# analysis to; muted ink for the lollipop stems (non-data chrome).
MAIN_COLOR = "#2a78d6"
STEM_COLOR = "#c3c2b7"


def reconstruct_ordered_genes(genes_list, seed):
    """Byte-for-byte identical to run_trial()'s own RNG call in
    202609_run_gene_accumulation_lp.py."""
    rng = np.random.default_rng(seed)
    return [genes_list[i] for i in rng.permutation(len(genes_list))]


def compute_trigger_counts(steps_df, genes_list, base_seed):
    """Per (trial, well) row with a non-null activation_step, the
    triggering gene is ordered_genes[activation_step - 1] for that trial's
    reconstructed order. Returns a DataFrame indexed by gene_id with
    trigger_count/n_wells_triggered/n_trials_active, zero-filled for genes
    that never triggered anything."""
    counts = dict.fromkeys(genes_list, 0)
    wells_by_gene = {g: set() for g in genes_list}
    trials_by_gene = {g: set() for g in genes_list}

    ordered_by_trial = {}
    resolved = steps_df.dropna(subset=["activation_step"])
    for trial in resolved["trial"].unique():
        ordered_by_trial[trial] = reconstruct_ordered_genes(
            genes_list, base_seed + int(trial)
        )

    for row in resolved.itertuples(index=False):
        ordered_genes = ordered_by_trial[row.trial]
        gene = ordered_genes[int(row.activation_step) - 1]
        counts[gene] += 1
        wells_by_gene[gene].add((row.plate, row.well))
        trials_by_gene[gene].add(row.trial)

    result = pd.DataFrame(
        {
            "gene_id": genes_list,
            "trigger_count": [counts[g] for g in genes_list],
            "n_wells_triggered": [len(wells_by_gene[g]) for g in genes_list],
            "n_trials_active": [len(trials_by_gene[g]) for g in genes_list],
        }
    )
    total_events = len(resolved)
    assert result["trigger_count"].sum() == total_events, (
        "trigger_count must sum to the total number of resolved activation "
        "events -- every event has exactly one triggering gene"
    )
    return result.sort_values("trigger_count", ascending=False).reset_index(drop=True)


def build_lollipop_figure(result_df, n_trials, total_events, run_name):
    plot_df = result_df.sort_values("trigger_count", ascending=True)
    labels = plot_df["gene_label"].tolist()

    stem_x, stem_y = [], []
    for _, row in plot_df.iterrows():
        stem_x += [0, row["trigger_count"], None]
        stem_y += [row["gene_label"], row["gene_label"], None]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stem_x,
            y=stem_y,
            mode="lines",
            line=dict(color=STEM_COLOR, width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["trigger_count"],
            y=plot_df["gene_label"],
            mode="markers",
            marker=dict(color=MAIN_COLOR, size=9),
            customdata=plot_df["n_wells_triggered"],
            hovertemplate=(
                "%{y}<br>trigger_count=%{x}<br>n_wells_triggered=%{customdata}"
                "<extra></extra>"
            ),
            name="Trigger count",
            showlegend=False,
        )
    )
    n_genes = max(600, 20 * len(labels))
    fig.update_layout(
        title=(
            "Per-Gene Trigger Frequency: How Often Does Each Gene Complete "
            f"a Well's Growth-Enabling Set?<br><sup>{run_name}, {n_trials} "
            f"randomized-order trials, {total_events} total activation "
            "events</sup>"
        ),
        xaxis_title="Trigger count (activation events across all trials)",
        yaxis_title="Gene",
        yaxis=dict(categoryorder="array", categoryarray=labels),
        height=n_genes,
        width=700,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fcfcfb",
    )
    return fig


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-name", default="gene_accumulation_lp")
    parser.add_argument(
        "--gene-annotation-csv", type=Path, default=DEFAULT_GENE_ANNOTATION_CSV
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Must match the --seed the target run was launched with -- not "
        "recoverable from its output files, since the base seed wasn't "
        "saved there.",
    )
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument(
        "--show", action="store_true", help="Also open the figure in a browser"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    crosscheck = pd.read_csv(args.out_dir / f"{args.out_name}_gene_crosscheck.csv")
    genes_list = sorted(
        crosscheck.loc[crosscheck["recomputed_n_wells_with_flux"] > 0, "gene_id"]
    )
    print(f"{len(genes_list)} genes in the reconstructed gene universe")

    steps_df = pd.read_csv(args.out_dir / f"{args.out_name}_trial_activation_steps.csv")
    result_df = compute_trigger_counts(steps_df, genes_list, args.seed)

    gene_names = (
        pd.read_csv(args.gene_annotation_csv)
        .set_index("Gene ID (EcoCyc)")["Gene name"]
        .to_dict()
    )
    result_df["gene_name"] = result_df["gene_id"].map(gene_names)
    result_df["gene_label"] = result_df["gene_name"].fillna(result_df["gene_id"])

    total_events = int(result_df["trigger_count"].sum())
    n_trials = int(steps_df["trial"].nunique())
    print(
        f"{total_events} total activation events across {n_trials} trials; "
        f"top gene: {result_df.iloc[0]['gene_label']} "
        f"({result_df.iloc[0]['trigger_count']} events, "
        f"{result_df.iloc[0]['n_wells_triggered']} distinct wells)"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts_path = args.out_dir / f"{args.out_name}_gene_trigger_counts.csv"
    result_df.to_csv(counts_path, index=False)
    print(f"wrote {counts_path}")

    plot_df = result_df if args.top_n is None else result_df.head(args.top_n)
    fig = build_lollipop_figure(plot_df, n_trials, total_events, args.out_name)
    html_path = args.out_dir / f"{args.out_name}_gene_trigger_lollipop.html"
    fig.write_html(html_path)
    print(f"wrote {html_path}")
    svg_path = args.out_dir / f"{args.out_name}_gene_trigger_lollipop.svg"
    fig.write_image(svg_path)
    print(f"wrote {svg_path}")

    if args.show:
        fig.show()


if __name__ == "__main__":
    main()
