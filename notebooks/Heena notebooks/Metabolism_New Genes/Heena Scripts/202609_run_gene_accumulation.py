"""Gene-addition accumulation curve: if the ~307 new (2022) metabolic genes
are added back to the OLD model in a random order, how many Biolog PM-plate
wells that the OLD model gets wrong (FN) flip to a correct true positive as a
function of cumulative genes added?

This is a species-accumulation-curve-style question (ecology), applied to
genes vs. phenotype-microarray wells. It is answered in two phases:

Phase B (the main curve) is a Monte Carlo simulation over random gene
orderings, using each well's "candidate required gene set" -- the genes
whose enzymes catalyze reactions carrying nonzero flux in that well's
already-captured full-NEW-model optimal FBA solution (see
202607_run_phenotypic_arrays.py --capture-fluxes). This requires no further
LP solving: because removing a reaction only removes a degree of freedom
from the Network Flow Model's LP, the homeostatic objective is monotonically
non-increasing as more new reactions become available, so (holding the
growth threshold fixed) a well's predicted-growth status can only flip
False->True as genes are added, never back -- which makes "first k where all
of a well's required genes are present" well-defined and computable by pure
in-memory permutation bookkeeping.

Phase A is a deliberate, cheap spot-check of that proxy: for a handful of
gene subsets chosen by hand (see --subset-config), it compares what the
proxy predicts against real end-to-end LP behavior from an actual
202607_run_phenotypic_arrays.py --remove-reaction-genes sweep. This is
reported as a spot check, not an exhaustive proof.

Usage:
    uv run --env-file .env --project . python3 \
        "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/202609_run_gene_accumulation.py"
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    SCRIPT_DIR.parent
)  # data (compound_mapping*, out/, pareto_*/) is one level up
DEFAULT_FLUX_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "data"
DEFAULT_OLD_RESULTS_CSV = DEFAULT_FLUX_DIR / "no_new_reaction_original_weights.csv"
DEFAULT_NEW_RESULTS_CSV = DEFAULT_FLUX_DIR / "new_reaction_original_weights.csv"
DEFAULT_WELLS_JSON = DATA_DIR / "phenotypic_array_wells.json"
DEFAULT_GENE_ANNOTATION_CSV = DATA_DIR / "new_metabolic_gene_annotation.csv"
DEFAULT_OUT_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "gene_accumulation"


def load_plot_phenotypic_results():
    """Import 202607_plot_phenotypic_results.py as a module despite the space
    in its directory path, to reuse load_ground_truth/compute_growth_threshold/
    build_dual_comparison_frame/NEG_CONTROL_WELLS unmodified."""
    path = SCRIPT_DIR / "202607_plot_phenotypic_results.py"
    spec = importlib.util.spec_from_file_location("plot_phenotypic_results", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_plot_gene_flux_dumbbell():
    """Import 202607_plot_gene_flux_dumbbell.py as a module despite the space
    in its directory path, to reuse load_gene_to_base_reactions unmodified."""
    path = SCRIPT_DIR / "202607_plot_gene_flux_dumbbell.py"
    spec = importlib.util.spec_from_file_location("plot_gene_flux_dumbbell", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def invert_gene_to_reactions(gene_to_base_reactions):
    """gene_id -> {base_reaction_id, ...} -> base_reaction_id -> {gene_id, ...}."""
    reaction_to_genes = {}
    for gene_id, reactions in gene_to_base_reactions.items():
        for reaction in reactions:
            reaction_to_genes.setdefault(reaction, set()).add(gene_id)
    return reaction_to_genes


def compute_well_candidate_genes(flux_df, reaction_to_genes, epsilon=1e-7):
    """Per well (flux_df's (plate, well) index), the union of genes whose
    enzyme catalyzes a base reaction with |flux| > epsilon in that well's
    already-solved full-NEW-model optimum. This is an UPPER-BOUND candidate
    set C_w, not necessarily minimal -- see module docstring."""
    columns = [c for c in flux_df.columns if c in reaction_to_genes]
    has_flux = flux_df[columns].abs() > epsilon
    candidate_genes = {}
    for well_key, row in has_flux.iterrows():
        genes = set()
        for reaction in row.index[row.to_numpy()]:
            genes.update(reaction_to_genes[reaction])
        candidate_genes[well_key] = genes
    return candidate_genes


def identify_delta_wells(results_old, results_new, wells_json, ppr):
    """Delta wells = wells where the NEW model alone correctly predicts
    growth against experimental ground truth (alignment_category "C") *and*
    the correct call is specifically "grows" (excludes the case where "C"
    instead reflects NEW correctly predicting *no* growth)."""
    ground_truth = ppr.load_ground_truth(wells_json)
    threshold_old = ppr.compute_growth_threshold(results_old, ppr.NEG_CONTROL_WELLS)
    threshold_new = ppr.compute_growth_threshold(results_new, ppr.NEG_CONTROL_WELLS)
    merged = ppr.build_dual_comparison_frame(
        results_old, results_new, ground_truth, threshold_old, threshold_new
    )
    is_delta = (merged["alignment_category"] == "C") & merged[
        "experimental_grows_new"
    ].fillna(False).astype(bool)
    merged["is_delta_well"] = is_delta
    return merged, threshold_old, threshold_new


def monte_carlo_accumulation(n_genes, well_required_gene_indices, n_trials, seed):
    """For n_trials random permutations of n_genes genes, and for each well a
    list of required gene indices (AND semantics -- a well activates once
    ALL of its required genes are present), compute the cumulative
    TP-wells-enabled curve over k=0..n_genes. Pure in-memory bookkeeping, no
    LP solving. Returns a summary DataFrame with one row per k."""
    rng = np.random.default_rng(seed)
    n_wells = len(well_required_gene_indices)
    counts = np.zeros((n_trials, n_genes + 1), dtype=np.int64)
    for trial in range(n_trials):
        perm = rng.permutation(n_genes)
        rank = np.empty(n_genes, dtype=np.int64)
        rank[perm] = np.arange(n_genes)
        activation_ks = np.empty(n_wells, dtype=np.int64)
        for i, indices in enumerate(well_required_gene_indices):
            activation_ks[i] = rank[indices].max() + 1
        counts[trial] = np.bincount(activation_ks, minlength=n_genes + 1)
    cumulative = np.cumsum(counts, axis=1)
    return pd.DataFrame(
        {
            "k": np.arange(n_genes + 1),
            "tp_wells_mean": cumulative.mean(axis=0),
            "tp_wells_median": np.median(cumulative, axis=0),
            "tp_wells_p5": np.percentile(cumulative, 5, axis=0),
            "tp_wells_p95": np.percentile(cumulative, 95, axis=0),
            "n_trials": n_trials,
            "n_delta_wells": n_wells,
        }
    )


def well_label(plate, well):
    return f"{plate}_{well}"


def evaluate_subset_config(subset_config_path, delta_df, ppr, threshold):
    """Phase A: for each hand-chosen gene subset (name -> {genes, results_csv}
    in subset_config_path), compare which delta wells actually flip to TP in
    a real 202607_run_phenotypic_arrays.py --remove-reaction-genes sweep
    against which the flux-proxy's candidate set C_w predicts (C_w subset of
    the tested genes). Returns a DataFrame, one row per subset.

    `threshold` is the single FIXED growth threshold from the full-NEW-model
    run (not recomputed per subset): a partial-gene subset's own negative
    control wells are themselves solved with the same restricted reaction
    set, so their objective can drift by the same tiny amount as a
    near-threshold well and flip its classification by a floating-point
    margin -- observed directly during development (a well's raw
    homeostatic_objective improved between two subsets, as monotonicity
    requires, but a per-subset-recomputed threshold drifted by ~1e-11 more
    and flipped its Growth/No-Growth call). Anchoring every subset to one
    fixed yardstick avoids that artifact and keeps subsets comparable."""
    with open(subset_config_path) as handle:
        config = json.load(handle)

    delta_indexed = delta_df.set_index(["plate", "well"])
    rows = []
    for name, spec in config.items():
        genes = set(spec["genes"])
        subset_results = pd.read_csv(spec["results_csv"])
        subset_by_well = subset_results.set_index(["plate", "well"])[
            "homeostatic_objective"
        ]

        actual_wells, proxy_wells = set(), set()
        for key, row in delta_indexed.iterrows():
            if key in subset_by_well.index:
                value = subset_by_well.loc[key]
                if pd.notna(value) and value < threshold:
                    actual_wells.add(key)
            candidate_genes = row["candidate_genes"]
            if candidate_genes and set(candidate_genes) <= genes:
                proxy_wells.add(key)

        agree = actual_wells & proxy_wells
        proxy_only = proxy_wells - actual_wells
        actual_only = actual_wells - proxy_wells
        rows.append(
            {
                "subset_name": name,
                "genes": json.dumps(sorted(genes)),
                "n_actual_activated": len(actual_wells),
                "n_proxy_predicted": len(proxy_wells),
                "n_agree": len(agree),
                "actual_wells": json.dumps(
                    sorted(well_label(*k) for k in actual_wells)
                ),
                "proxy_wells": json.dumps(sorted(well_label(*k) for k in proxy_wells)),
                "proxy_only_wells": json.dumps(
                    sorted(well_label(*k) for k in proxy_only)
                ),
                "actual_only_wells": json.dumps(
                    sorted(well_label(*k) for k in actual_only)
                ),
            }
        )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flux-dir", type=Path, default=DEFAULT_FLUX_DIR)
    parser.add_argument("--new-run-name", default="new_reaction_original_weights")
    parser.add_argument("--old-results-csv", type=Path, default=DEFAULT_OLD_RESULTS_CSV)
    parser.add_argument("--new-results-csv", type=Path, default=DEFAULT_NEW_RESULTS_CSV)
    parser.add_argument("--wells-json", type=Path, default=DEFAULT_WELLS_JSON)
    parser.add_argument(
        "--gene-annotation-csv", type=Path, default=DEFAULT_GENE_ANNOTATION_CSV
    )
    parser.add_argument("--epsilon", type=float, default=1e-7)
    parser.add_argument("--n-trials", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--subset-config",
        type=Path,
        default=None,
        help="Path to a JSON file mapping each Phase-A hand-chosen test "
        'subset name -> {"genes": [...], "results_csv": "..."}, where '
        "results_csv comes from running 202607_run_phenotypic_arrays.py "
        "--remove-reaction-genes <genes> for that subset. Optional -- "
        "omitting it skips Phase A reporting and only produces the Phase B "
        "curve.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-name", default="gene_accumulation")
    return parser.parse_args()


def main():
    args = parse_args()

    ppr = load_plot_phenotypic_results()
    gfd = load_plot_gene_flux_dumbbell()

    flux_df = pd.read_parquet(args.flux_dir / f"{args.new_run_name}_fluxes.parquet")
    with open(args.flux_dir / f"{args.new_run_name}_reaction_catalysts.json") as handle:
        reaction_catalysts = json.load(handle)
    with open(
        args.flux_dir / f"{args.new_run_name}_fba_to_base_reactions.json"
    ) as handle:
        fba_to_base = json.load(handle)

    genes_df, gene_to_base_reactions = gfd.load_gene_to_base_reactions(
        args.gene_annotation_csv, reaction_catalysts, fba_to_base
    )
    reaction_to_genes = invert_gene_to_reactions(gene_to_base_reactions)
    candidate_genes_by_well = compute_well_candidate_genes(
        flux_df, reaction_to_genes, args.epsilon
    )

    results_old = pd.read_csv(args.old_results_csv)
    results_new = pd.read_csv(args.new_results_csv)
    merged, threshold_old, threshold_new = identify_delta_wells(
        results_old, results_new, args.wells_json, ppr
    )
    print(
        f"OLD growth threshold = {threshold_old}, NEW growth threshold = {threshold_new}"
    )

    merged["candidate_genes"] = merged.apply(
        lambda row: sorted(
            candidate_genes_by_well.get((row["plate"], row["well"]), set())
        ),
        axis=1,
    )
    merged["n_candidate_genes"] = merged["candidate_genes"].map(len)
    merged["candidate_genes_json"] = merged["candidate_genes"].map(json.dumps)

    delta = merged[merged["is_delta_well"]].copy()
    n_delta_total = len(delta)
    delta = delta[delta["n_candidate_genes"] > 0].copy()
    n_dropped = n_delta_total - len(delta)
    print(
        f"{len(delta)}/{n_delta_total} delta (FN->TP) wells have >=1 candidate "
        f"gene (dropped {n_dropped} with none -- can never activate in the "
        "Monte Carlo simulation)"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    delta_wells_path = args.out_dir / f"{args.out_name}_delta_wells.csv"
    merged.drop(columns=["candidate_genes"]).to_csv(delta_wells_path, index=False)
    print(f"wrote {delta_wells_path}")

    if args.subset_config is not None:
        validation_df = evaluate_subset_config(
            args.subset_config, delta, ppr, threshold_new
        )
        validation_path = args.out_dir / f"{args.out_name}_phaseA_validation.csv"
        validation_df.to_csv(validation_path, index=False)
        print(f"wrote {validation_path}")
        print(
            validation_df[
                ["subset_name", "n_actual_activated", "n_proxy_predicted", "n_agree"]
            ]
        )

    gene_ids = genes_df["Gene ID (EcoCyc)"].tolist()
    gene_id_to_index = {g: i for i, g in enumerate(gene_ids)}
    n_genes = len(gene_ids)

    well_required_gene_indices = []
    for candidate_genes in delta["candidate_genes"]:
        indices = [
            gene_id_to_index[g] for g in candidate_genes if g in gene_id_to_index
        ]
        if indices:
            well_required_gene_indices.append(np.array(indices, dtype=np.int64))
    print(
        f"Monte Carlo: {n_genes} genes, {len(well_required_gene_indices)} delta "
        f"wells, {args.n_trials} trials"
    )

    summary = monte_carlo_accumulation(
        n_genes, well_required_gene_indices, args.n_trials, args.seed
    )
    summary_path = args.out_dir / f"{args.out_name}_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
