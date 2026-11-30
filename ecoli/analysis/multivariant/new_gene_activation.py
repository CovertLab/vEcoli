"""
New metabolic gene activation per variant (whole-cell counterpart of the
phenotype-array workflow's 202607_plot_gene_flux_dumbbell.py).

For each variant, every timestep of every cell is one "condition": a new gene
is active at a timestep if any base reaction its enzyme(s) catalyze carries
|flux| > epsilon (listeners__fba_results__base_reaction_fluxes, whole molecules
per step). Gene -> base reaction mapping and the plots reuse
:py:mod:`ecoli.analysis.new_gene_flux_usage`.

Outputs (in outdir):
    new_gene_activation_summary.csv        gene x variant fraction of active timesteps
    new_gene_activation_lollipop_variant{v}.html / svg/...svg
    new_gene_activation_dumbbell_variant{v}_vs_variant0.html / svg/...svg  (v != 0)
    new_gene_activation_coverage.html / svg/...svg  (coverage categories per variant)

Params:
    epsilon (float, default 0): |flux| threshold for "active". Fluxes are whole
        molecules per step, so 0 means any nonzero flux.
    reference_variant (int, default 0): the no-diversity side of each dumbbell.
    top_n (int, optional): only plot the top N genes (CSV and coverage chart
        always cover all genes).
    orientation ("horizontal" or "vertical", default "horizontal"): lollipop layout.
    gene_annotation_csv (str, optional): path to new_metabolic_gene_annotation.csv.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, TYPE_CHECKING, cast

import altair as alt
import numpy as np
import pandas as pd

from ecoli.analysis.multivariant.utils import create_variant_label
from ecoli.analysis.new_gene_flux_usage import (
    GENE_ANNOTATION_CSV,
    build_coverage_grouped_figure,
    build_dumbbell_figure,
    build_lollipop_figure,
    compute_condition_coverage_counts,
    compute_has_flux_fraction,
    load_gene_to_base_reactions,
    strip_catalyst_tags,
    write_altair_figure,
)
from ecoli.library.parquet_emitter import (
    field_metadata,
    ndlist_to_ndarray,
    open_arbitrary_sim_data,
    read_stacked_columns,
)

if TYPE_CHECKING:
    from duckdb import DuckDBPyConnection

alt.data_transformers.enable("vegafusion")

NOUN = "timestep"


def _variant_label(variant: int, per_variant_params: dict[int, Any]) -> str:
    label = create_variant_label(variant, per_variant_params)
    return " ".join(label) if isinstance(label, list) else label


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
    """Fraction of timesteps each new gene is active, per variant, with
    dumbbells against the reference variant."""
    epsilon = float(params.get("epsilon", 0.0))
    reference = int(params.get("reference_variant", 0))
    top_n = params.get("top_n")
    orientation = params.get("orientation", "horizontal")
    annotation_csv = params.get("gene_annotation_csv", GENE_ANNOTATION_CSV)
    out_dir = Path(outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    experiment_id = next(iter(variant_metadata.keys()), None)
    per_variant_params: dict[int, Any] = (
        variant_metadata[experiment_id] if experiment_id else {}
    )

    # Gene -> base reactions, from the same sim_data fields the process uses
    with open_arbitrary_sim_data(sim_data_dict) as f:
        sim_data = pickle.load(f)
    metabolism = sim_data.process.metabolism
    genes_df, gene_to_base = load_gene_to_base_reactions(
        annotation_csv,
        strip_catalyst_tags(metabolism.reaction_catalysts),
        dict(metabolism.reaction_id_to_base_reaction_id),
    )
    gene_names = genes_df.set_index("Gene ID (EcoCyc)")["Gene name"].to_dict()
    gene_ids = list(gene_to_base.keys())

    base_ids = list(
        field_metadata(conn, config_sql, "listeners__fba_results__base_reaction_fluxes")
    )
    flux_sql = cast(
        str,
        read_stacked_columns(
            history_sql,
            ["listeners__fba_results__base_reaction_fluxes AS base_reaction_fluxes"],
            remove_first=True,  # first emitted step is an empty placeholder
            success_sql=success_sql,
        ),
    )
    variants = sorted(
        int(v)
        for (v,) in conn.sql(f"SELECT DISTINCT variant FROM ({flux_sql})").fetchall()
    )
    if reference not in variants:
        print(
            f"new_gene_activation: reference variant {reference} not in {variants}; "
            "dumbbells skipped."
        )

    # One read per variant keeps memory to a single variant's timesteps
    results: dict[int, pd.DataFrame] = {}
    for variant in variants:
        rows = conn.sql(
            f"SELECT base_reaction_fluxes FROM ({flux_sql}) WHERE variant = {variant}"
        ).pl()
        fluxes = ndlist_to_ndarray(rows["base_reaction_fluxes"]).astype(np.float32)
        if fluxes.shape[1] == len(base_ids) + 1:
            columns = base_ids + ["maintenance_reaction"]
        elif fluxes.shape[1] == len(base_ids):
            columns = base_ids
        else:
            raise ValueError(
                f"base_reaction_fluxes has {fluxes.shape[1]} columns but its "
                f"metadata lists {len(base_ids)} base reaction ids"
            )
        flux_df = pd.DataFrame(fluxes, columns=columns)
        fraction, coverage, step_counts = compute_has_flux_fraction(
            flux_df, gene_to_base, epsilon
        )
        n_steps = len(flux_df)
        result = pd.DataFrame(
            {
                "variant": variant,
                "variant_label": _variant_label(variant, per_variant_params),
                "gene_id": gene_ids,
                "gene_name": [gene_names.get(g) for g in gene_ids],
                "fraction": [fraction[g] for g in gene_ids],
                "n_reactions": [coverage[g] for g in gene_ids],
                "n_wells_with_flux": [step_counts[g] for g in gene_ids],
                "n_steps": n_steps,
            }
        )
        result["gene_label"] = result["gene_name"].fillna(result["gene_id"])
        result["fraction_label"] = (
            result["n_wells_with_flux"].astype(str) + "/" + str(n_steps)
        )
        results[variant] = result.sort_values("fraction", ascending=False).reset_index(
            drop=True
        )
        print(
            f"variant {variant}: {n_steps} timesteps, "
            f"{(result['n_wells_with_flux'] > 0).sum()}/{len(result)} new genes active at least once"
        )

    summary = pd.concat(results.values(), ignore_index=True).rename(
        columns={"n_wells_with_flux": "n_steps_active"}
    )
    csv_path = out_dir / "new_gene_activation_summary.csv"
    summary.drop(columns=["gene_label", "fraction_label"]).to_csv(csv_path, index=False)
    print(f"wrote {csv_path}")

    # Per-variant lollipops
    for variant, result in results.items():
        plot_df = result if top_n is None else result.head(int(top_n))
        label = result["variant_label"].iloc[0]
        chart = build_lollipop_figure(
            plot_df,
            orientation,
            label,
            title=f"New Metabolic Gene Activation: Fraction of Timesteps With Flux ({label})",
            value_title="Fraction of timesteps with flux",
        )
        write_altair_figure(
            chart, out_dir, f"new_gene_activation_lollipop_variant{variant}"
        )

    # Dumbbells: each variant against the reference
    if reference in results:
        ref = results[reference].set_index("gene_id")
        ref_label = ref["variant_label"].iloc[0]
        for variant, result in results.items():
            if variant == reference:
                continue
            var = result.set_index("gene_id")
            dumbbell_df = pd.DataFrame(
                {
                    "gene_label": var["gene_label"],
                    "fraction_ref": ref["fraction"].reindex(var.index),
                    "fraction_var": var["fraction"],
                    "label_ref": ref["fraction_label"].reindex(var.index),
                    "label_var": var["fraction_label"],
                }
            ).reset_index(drop=True)
            # Rows ordered by the reference (no-diversity) fraction, then the
            # variant's; top_n keeps the genes most active in either
            order = ["fraction_ref", "fraction_var"]
            if top_n is not None:
                top = dumbbell_df[order].max(axis=1)
                dumbbell_df = dumbbell_df.loc[
                    top.sort_values(ascending=False).index[: int(top_n)]
                ]
            dumbbell_df = dumbbell_df.sort_values(order, ascending=False).reset_index(
                drop=True
            )
            var_label = var["variant_label"].iloc[0]
            chart = build_dumbbell_figure(
                dumbbell_df,
                ref_label,
                var_label,
                title=f"New Metabolic Gene Activation: {var_label} vs {ref_label}",
            )
            write_altair_figure(
                chart,
                out_dir,
                f"new_gene_activation_dumbbell_variant{variant}_vs_variant{reference}",
            )

    # Coverage categories: all variants side by side in one chart (all genes)
    coverage_tables = []
    for variant, result in results.items():
        counts = compute_condition_coverage_counts(
            result, int(result["n_steps"].iloc[0]), noun=NOUN
        )
        coverage_tables.append(
            counts.assign(variant_label=result["variant_label"].iloc[0])
        )
        print(
            f"variant {variant} coverage categories:\n{counts.to_string(index=False)}"
        )
    variant_order = [results[v]["variant_label"].iloc[0] for v in results]
    coverage_chart = build_coverage_grouped_figure(
        pd.concat(coverage_tables, ignore_index=True),
        variant_order,
        title="New Metabolic Gene Timestep-Coverage Categories (all genes)",
        noun=NOUN,
    )
    write_altair_figure(coverage_chart, out_dir, "new_gene_activation_coverage")
    print(f"wrote new_gene_activation plots to {out_dir}")
