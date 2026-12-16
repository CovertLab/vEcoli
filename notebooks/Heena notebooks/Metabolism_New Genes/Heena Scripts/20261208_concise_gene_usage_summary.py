"""Concise version of out/new_gene_usage_summary.csv with basal catalyst counts.

Columns: gene_id, gene_name, enzymes, model_catalysts, average_catalyst_counts,
fraction_timesteps_zero_count, used_basal, used_diversity, used_phenotypic,
used_supp_diversity, used_any, used_any_or_triaged.

average_catalyst_counts / fraction_timesteps_zero_count come from the FBA
listener (listeners__fba_results__catalyst_counts) of the whole-cell basal run
the summary itself uses (variant 0 of --diversity-run), pooled over every cell
and timestep with the same filters as the summary (first step dropped, successful
sims only). A gene with several model catalysts gets one value per catalyst,
"; "-joined in the order of model_catalysts. The fraction is written as a fixed
decimal string so spreadsheet apps keep it as text.

Usage (from the repo root):
    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/20261208_concise_gene_usage_summary.py"
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from ecoli.library.parquet_emitter import (
    dataset_sql,
    field_metadata,
    ndlist_to_ndarray,
    read_stacked_columns,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN = Path(
    "out/objective_weight_parquet/enzymatic_div/"
    "v3_feasible_best_hom_toya_kin_baseline_20261015-212148"
)
NB_OUT = Path("notebooks/Heena notebooks/Metabolism_New Genes/out")


def basal_catalyst_counts(run_dir, variant):
    """(catalyst id -> mean count, catalyst id -> fraction of steps at zero, n steps)."""
    history_sql, config_sql, success_sql = dataset_sql(
        str(run_dir.parent), [run_dir.name]
    )
    conn = duckdb.connect()
    ids = list(
        field_metadata(conn, config_sql, "listeners__fba_results__catalyst_counts")
    )
    sql = read_stacked_columns(
        history_sql,
        ["listeners__fba_results__catalyst_counts AS c"],
        remove_first=True,
        success_sql=success_sql,
    )
    rows = conn.sql(f"SELECT c FROM ({sql}) WHERE variant = {variant}").pl()
    counts = ndlist_to_ndarray(rows["c"]).astype(np.float64)
    assert counts.shape[1] == len(ids), (counts.shape, len(ids))
    mean = dict(zip(ids, counts.mean(axis=0)))
    zero = dict(zip(ids, (counts == 0).mean(axis=0)))
    return mean, zero, counts.shape[0]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--diversity-run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--basal-variant", type=int, default=0)
    p.add_argument(
        "--summary-csv", type=Path, default=NB_OUT / "new_gene_usage_summary.csv"
    )
    p.add_argument(
        "--out", type=Path, default=NB_OUT / "new_gene_usage_summary_concise.csv"
    )
    args = p.parse_args()

    mean, zero, n = basal_catalyst_counts(args.diversity_run, args.basal_variant)
    print(
        f"basal variant {args.basal_variant}: {n} cell-timesteps, {len(mean)} catalysts"
    )

    s = pd.read_csv(args.summary_csv)
    cats = s.model_catalysts.fillna("").map(
        lambda v: [c.strip() for c in v.split(";") if c.strip()]
    )
    missing = sorted({c for cs in cats for c in cs if c not in mean})
    assert not missing, f"catalysts not in the FBA listener: {missing}"

    out = pd.DataFrame(
        {
            "gene_id": s.gene_id,
            "gene_name": s.gene_name,
            "enzymes": s.enzymes,
            "model_catalysts": s.model_catalysts,
            "average_catalyst_counts": cats.map(
                lambda cs: "; ".join(f"{mean[c]:.4g}" for c in cs)
            ),
            "fraction_timesteps_zero_count": cats.map(
                lambda cs: "; ".join(f"{zero[c]:.4f}" for c in cs)
            ),
            "used_basal": s.used_basal,
            "used_diversity": s.used_diversity,
            "used_phenotypic": s.used_phenotypic_array,
            "used_supp_diversity": s.used_supp_diversity,
            "used_any": s.used_any,
            "used_any_or_triaged": s.used_any_or_triage_fixed,
        }
    )
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(out)} genes)")


if __name__ == "__main__":
    main()
