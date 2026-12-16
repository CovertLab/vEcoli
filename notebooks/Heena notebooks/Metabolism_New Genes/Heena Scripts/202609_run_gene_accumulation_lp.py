"""Exact (brute-force LP) gene-addition accumulation curve for the
secretion-weight model variant: OLD=`no_new_reaction_original_weights.csv`
vs NEW=`new_secretion_original.csv`. Unlike `202609_run_gene_accumulation.py`
(which uses a flux-based proxy for speed, then needs a separate real-LP
"Phase A" validation pass), this script resolves the actual Network Flow
Model LP at every step of every random gene-addition order -- feasible here
because the relevant universe is much smaller: only ~72 genes ever carry
nonzero flux anywhere in this model variant, and only ~73 wells are ones
where the OLD model is wrong but the NEW model correctly predicts growth.

For each of --n-trials random orderings of the ~72 genes, and for each of
the 72 steps, this: (1) determines which new (2022) reactions are "enabled"
so far (a reaction is enabled once ANY ONE of its catalysts has every gene
of that catalyst's own subunit set present -- OR across alternative/isozyme
catalysts, AND within one catalyst's subunit genes; NOT one flat AND over
every gene ever associated with the reaction across all its catalysts,
which would wrongly require unrelated isozymes' genes simultaneously),
(2) removes every other new reaction via
`test_NetworkFlowModel`'s `remove_reaction`, and (3) resolves the LP for
every target well not yet activated (skipped once activated, since the
homeostatic objective is monotonic in reactions-available so a well can
never de-activate). This is exact per-step ground truth, not an estimate --
no separate validation pass is needed the way the proxy-based script needed
one.

Writes the same `{out-name}_summary.csv` schema as
`202609_run_gene_accumulation.py`, so `202609_plot_gene_accumulation.py
--out-name gene_accumulation_lp` plots it unmodified.

`--gene-order {random,ranked}` (default `random`) selects between the
random-order trials described above, or a single deterministic trial that
adds genes in descending order of PM-plate usage (the same ranking
`202607_plot_gene_flux_dumbbell.py`'s lollipop chart uses, recomputed
internally here rather than read from that script's CSV, so it stays
self-consistent with whichever checkpoint/run this invocation analyzes).
`ranked` runs exactly one trial regardless of `--n-trials`; use a distinct
`--out-name` (e.g. `gene_accumulation_lp_ranked`) so it doesn't overwrite a
`random` run's output in the same `--out-dir`.

`--top-n-subset-test N` (default off) independently runs N+1 additional
real LP sweeps -- each of the top-N usage-ranked genes alone (a singleton
subset, not a cumulative prefix), plus all N of them together -- and writes
`{out-name}_top{N}_subset_test.csv` with each subset's activated target-well
count. This is orthogonal to `--gene-order`: it always ranks by usage,
regardless of which order drives the main curve.

Usage:
    uv run --env-file .env --project . python3 \
        "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/202609_run_gene_accumulation_lp.py"
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    SCRIPT_DIR.parent
)  # data (compound_mapping*, out/, pareto_*/) is one level up
DEFAULT_FLUX_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "data"
DEFAULT_OLD_RESULTS_CSV = DEFAULT_FLUX_DIR / "no_new_reaction_original_weights.csv"
DEFAULT_NEW_RESULTS_CSV = DEFAULT_FLUX_DIR / "new_secretion_original.csv"
DEFAULT_WELLS_JSON = DATA_DIR / "phenotypic_array_wells.json"
DEFAULT_MAPPING_CSV = DATA_DIR / "compound_mapping.csv"
DEFAULT_GENE_ANNOTATION_CSV = DATA_DIR / "new_metabolic_gene_annotation.csv"
DEFAULT_GENE_FLUX_USAGE_CSV = (
    DEFAULT_FLUX_DIR / "plots_new_secretion_original" / "gene_flux_usage.csv"
)
DEFAULT_SIM_FOLDER = "out/phenotypic/basal_new_hom_only_stoich_adj_2500_2026-10-01/"
DEFAULT_OUT_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "gene_accumulation"

# fba_new_reaction_ids entries that are NOT genuinely new-gene-enabled
# reactions, per manual curation review (2026-09-04) of every entry in the
# original "ungated" list (18 reactions where build_reaction_requirements
# found zero catalysts mapped to any of the 307 new genes). All 18 turned
# out to have a documented, reviewed explanation -- none are an accidental
# gap in the catalyst data. Manually excluded here rather than editing the
# underlying model/sim_data for such a short list; this has NO effect on
# simulation behavior for the last group below (they were already excluded
# from remove_reaction via the "ungated" path -- moving them here is a
# documentation/audit improvement, not a functional fix).
MANUALLY_EXCLUDED_NEW_REACTIONS = {
    # Dead-end-metabolite curation additions, not gene-enabled reactions.
    "5-NUCLEOTID-RXN[CCO-CYTOSOL]-CMP//CYTIDINE",
    "5-NUCLEOTID-RXN[CCO-CYTOSOL]-CMP//CYTIDINE__EG11817-MONOMER",
    # Enzyme-split (isozyme bookkeeping) variants whose OWN catalyst is an
    # old gene: the base reaction is catalyzed by multiple isozymes and the
    # whole-cell model represents each isozyme's contribution as a separate
    # fba-reaction-id split off the combined one -- these split entries
    # aren't themselves new reactions, just a per-isozyme accounting split,
    # and (unlike the group below) there is no companion new-gene-specific
    # split variant for this particular base reaction at all.
    "ACETALD-DEHYDROG-RXN__MHPF-MONOMER",
    "RXN-14090[CCO-PERI-BAC]-CPD-3711/WATER//CYTIDINE/Pi.42.__APHA-CPLX",
    "RXN-14126[CCO-PERI-BAC]-CPD-3706/WATER//ADENOSINE/Pi.43.__APHA-CPLX",
    "RXN0-5390__G6244-MONOMER",
    "RXN0-5462[CCO-CYTOSOL]-GTP/WATER//GDP/Pi/PROTON.38.__CPLX0-3561",
    "RXN0-5462[CCO-CYTOSOL]-GTP/WATER//GDP/Pi/PROTON.38.__EG10021-MONOMER",
    "RXN0-5462[CCO-CYTOSOL]-GTP/WATER//GDP/Pi/PROTON.38.__EG12104-MONOMER",
    "RXN0-6732__CPLX0-7958",
    "THIOSULFATE-SULFURTRANSFERASE-RXN[CCO-CYTOSOL]-S2O3/HCN//HSCN/SO3/PROTON.39.__CPLX0-242",
    # "Combined"/generic isozyme-split entries whose own catalyst list is
    # old-gene-only -- confirmed (2026-09-04 investigation) that the
    # new-gene-dependent isozyme for each of these base reactions is
    # already represented as its OWN separate, correctly-gated
    # "<reaction>__<new-gene-monomer>" fba-reaction-id (e.g.
    # "GPH-RXN[...]__GPH-MONOMER" is a distinct, already-gated id from
    # "GPH-RXN[...]" itself) -- so excluding these specific (non-suffixed)
    # ids does not remove any new-gene dependency from the simulation.
    "GPH-RXN[CCO-PERI-BAC]-CPD-67/WATER//GLYCOLLATE/Pi.42.",
    "GLUCOSE-1-PHOSPHAT-RXN[CCO-PERI-BAC]-GLC-1-P/WATER//ALPHA-GLUCOSE/Pi.46.",
    "GLUCOSE-1-PHOSPHAT-RXN[CCO-PERI-BAC]-GLC-1-P/WATER//GLC/Pi.36.",
    "GLUCOSE-1-PHOSPHAT-RXN[CCO-PERI-BAC]-GLC-1-P/WATER//Glucopyranose/Pi.46.",
    "RXN0-5186",
    "RXN0-5462[CCO-CYTOSOL]-GTP/WATER//GDP/Pi/PROTON.38.",
    "3.1.3.68-RXN[CCO-CYTOSOL]-2-DEOXY-D-GLUCOSE-6-PHOSPHATE/WATER//2-DEOXY-D-GLUCOSE/Pi.71.",
}


def load_run_phenotypic_arrays():
    """Import 202607_run_phenotypic_arrays.py as a module despite the space
    in its directory path, to reuse load_sim/test_NetworkFlowModel/
    build_conditions/load_growth_calls/run_condition/load_gene_to_fba_reactions/
    DEFAULT_OBJECTIVE_WEIGHTS unmodified."""
    path = SCRIPT_DIR / "202607_run_phenotypic_arrays.py"
    spec = importlib.util.spec_from_file_location("run_phenotypic_arrays", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    in its directory path, to reuse load_gene_to_base_reactions/
    compute_has_flux_fraction unmodified (used only for the gene-usage
    cross-check, not for any activation-prediction logic)."""
    path = SCRIPT_DIR / "202607_plot_gene_flux_dumbbell.py"
    spec = importlib.util.spec_from_file_location("plot_gene_flux_dumbbell", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cross_check_gene_usage(
    gene_flux_usage_csv, flux_df, gene_to_base_reactions, gfd, epsilon
):
    """Independently recompute each gene's n_reactions/n_wells_with_flux
    (via gfd.compute_has_flux_fraction) and compare against the pre-existing
    gene_flux_usage_csv row by row. Returns (genes_universe, crosscheck_df)
    -- genes_universe is the set of genes with recomputed n_wells_with_flux
    > 0 (our own authoritative recompute, not blindly trusting the CSV)."""
    existing = pd.read_csv(gene_flux_usage_csv).set_index("gene_id")
    fraction, coverage, well_counts = gfd.compute_has_flux_fraction(
        flux_df, gene_to_base_reactions, epsilon
    )

    rows = []
    for gene_id in gene_to_base_reactions:
        recomputed_n_reactions = coverage.get(gene_id, 0)
        recomputed_n_wells = well_counts.get(gene_id, 0)
        existing_n_reactions = (
            int(existing.loc[gene_id, "n_reactions"])
            if gene_id in existing.index
            else None
        )
        existing_n_wells = (
            int(existing.loc[gene_id, "n_wells_with_flux"])
            if gene_id in existing.index
            else None
        )
        agrees = (
            existing_n_reactions == recomputed_n_reactions
            and existing_n_wells == recomputed_n_wells
        )
        rows.append(
            {
                "gene_id": gene_id,
                "recomputed_n_reactions": recomputed_n_reactions,
                "existing_n_reactions": existing_n_reactions,
                "recomputed_n_wells_with_flux": recomputed_n_wells,
                "existing_n_wells_with_flux": existing_n_wells,
                "agrees": agrees,
            }
        )
    crosscheck_df = pd.DataFrame(rows)
    genes_universe = {
        gene_id for gene_id, n_wells in well_counts.items() if n_wells > 0
    }
    return genes_universe, crosscheck_df


def identify_target_wells(results_old, results_new, wells_json, ppr):
    """Target wells = alignment_category "C" (only NEW correct) AND
    experimental_grows_new == True -- excludes the case where "C" instead
    reflects NEW correctly predicting no growth, a different phenomenon not
    about gene-enabled growth."""
    ground_truth = ppr.load_ground_truth(wells_json)
    threshold_old = ppr.compute_growth_threshold(results_old, ppr.NEG_CONTROL_WELLS)
    threshold_new = ppr.compute_growth_threshold(results_new, ppr.NEG_CONTROL_WELLS)
    merged = ppr.build_dual_comparison_frame(
        results_old, results_new, ground_truth, threshold_old, threshold_new
    )
    is_target = (merged["alignment_category"] == "C") & merged[
        "experimental_grows_new"
    ].fillna(False).astype(bool)
    merged["is_target_well"] = is_target
    return merged, threshold_old, threshold_new


def build_catalyst_to_genes(gene_annotation_csv, rpa):
    """catalyst_id -> set of genes whose "Enzyme encoded" lists that
    catalyst -- for a hetero-complex, multiple subunit genes share the same
    catalyst id here, correctly grouping them as an AND-set."""
    genes_df = pd.read_csv(gene_annotation_csv)
    catalyst_to_genes = {}
    for _, row in genes_df.iterrows():
        gene_id = row["Gene ID (EcoCyc)"]
        for enzyme in rpa._parse_enzyme_list(row["Enzyme encoded"]):
            catalyst_to_genes.setdefault(enzyme, set()).add(gene_id)
    return catalyst_to_genes


def build_reaction_requirements(reaction_catalysts, catalyst_to_genes):
    """fba_reaction_id -> list of gene-sets, one per catalyst that can
    independently catalyze it. A reaction is enabled once ANY ONE of these
    sets is fully covered by added_genes (OR across catalysts/isozymes, AND
    within one catalyst's subunit genes) -- NOT one flat AND over every
    gene ever associated with the reaction across all its catalysts, which
    would wrongly require unrelated isozymes' genes simultaneously (found
    via a stuck-well investigation: e.g. TRANS-RXN0-204 can be catalyzed by
    EITHER B2789-MONOMER (gene G7447) OR YHAU-MONOMER (gene EG12760) alone,
    not both)."""
    reaction_requirements = {}
    for rxn, catalysts in reaction_catalysts.items():
        options = [
            frozenset(catalyst_to_genes[catalyst])
            for catalyst in catalysts
            if catalyst in catalyst_to_genes
        ]
        if options:
            reaction_requirements[rxn] = options
    return reaction_requirements


def reaction_is_enabled(reaction_requirements, reaction, added_genes):
    return any(
        option <= added_genes for option in reaction_requirements.get(reaction, ())
    )


def rank_genes_by_usage(genes_list, crosscheck_df):
    """genes_list (restricted to genes_universe) sorted descending by
    recomputed_n_wells_with_flux, ties broken by gene_id for determinism --
    the same ranking 202607_plot_gene_flux_dumbbell.py's lollipop uses
    (same flux data, same epsilon), recomputed internally rather than read
    from an external CSV so this stays self-consistent with whichever
    checkpoint/run this particular script invocation is analyzing."""
    ranked = crosscheck_df[crosscheck_df["gene_id"].isin(genes_list)].sort_values(
        ["recomputed_n_wells_with_flux", "gene_id"], ascending=[False, True]
    )
    return ranked["gene_id"].tolist()


def run_trial(
    seed,
    genes_list,
    gene_to_fba_reactions,
    reaction_requirements,
    gated_new_reaction_ids,
    target_conditions,
    metabolism,
    fba,
    objective_weights,
    growth_calls,
    threshold,
    n_jobs,
    rpa,
    ordered_genes=None,
):
    """One gene-addition ordering: real LP resolve at every step for every
    not-yet-activated target well. Returns (activation_step dict keyed by
    (plate,well) -> step or None, list of unresolved keys).

    `gated_new_reaction_ids` is the subset of new reactions actually gated
    by >=1 new-gene catalyst (see build_reaction_requirements) -- new
    reactions with only old-gene catalysts (isozyme-split bookkeeping
    variants) are excluded here entirely so they're never included in
    remove_reaction, i.e. always available regardless of added_genes.

    `ordered_genes`, if given, is used directly instead of a random
    permutation of `genes_list` (for the deterministic `--gene-order
    ranked` mode) -- `seed` is then unused."""
    if ordered_genes is None:
        rng = np.random.default_rng(seed)
        ordered_genes = [genes_list[i] for i in rng.permutation(len(genes_list))]
    else:
        assert set(ordered_genes) == set(genes_list), (
            "ordered_genes must be a permutation of genes_list"
        )

    added_genes = set()
    enabled_reactions = set()
    pending = dict(target_conditions)
    activation_step = dict.fromkeys(target_conditions)

    for k, gene in enumerate(ordered_genes, start=1):
        added_genes.add(gene)
        for reaction in gene_to_fba_reactions.get(gene, ()):
            if reaction not in enabled_reactions and reaction_is_enabled(
                reaction_requirements, reaction, added_genes
            ):
                enabled_reactions.add(reaction)
        remove_reaction = sorted(gated_new_reaction_ids - enabled_reactions)

        if not pending:
            break

        keys = list(pending.keys())
        results = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(rpa.run_condition)(
                pending[key],
                metabolism,
                fba,
                objective_weights,
                growth_calls,
                remove_reaction=remove_reaction,
            )
            for key in keys
        )
        newly_activated = []
        for key, (result_row, _) in zip(keys, results):
            obj = result_row["homeostatic_objective"]
            if obj is not None and obj < threshold:
                activation_step[key] = k
                newly_activated.append(key)
        for key in newly_activated:
            del pending[key]

    return activation_step, list(pending.keys())


def resolve_wells_for_gene_set(
    gene_set,
    gene_to_fba_reactions,
    reaction_requirements,
    gated_new_reaction_ids,
    target_conditions,
    metabolism,
    fba,
    objective_weights,
    growth_calls,
    threshold,
    n_jobs,
    rpa,
):
    """One fixed gene set (not a growing sequence): compute which new
    reactions it enables (same reaction_is_enabled check run_trial uses
    per-step, applied once to the whole set), then resolve every target
    well once. Returns the set of activated (plate, well) keys."""
    enabled_reactions = set()
    for gene in gene_set:
        for reaction in gene_to_fba_reactions.get(gene, ()):
            if reaction not in enabled_reactions and reaction_is_enabled(
                reaction_requirements, reaction, gene_set
            ):
                enabled_reactions.add(reaction)
    remove_reaction = sorted(gated_new_reaction_ids - enabled_reactions)

    keys = list(target_conditions.keys())
    results = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(rpa.run_condition)(
            target_conditions[key],
            metabolism,
            fba,
            objective_weights,
            growth_calls,
            remove_reaction=remove_reaction,
        )
        for key in keys
    )
    activated = set()
    for key, (result_row, _) in zip(keys, results):
        obj = result_row["homeostatic_objective"]
        if obj is not None and obj < threshold:
            activated.add(key)
    return activated


def run_top_n_subset_test(top_n, ranked_genes, n_jobs, rpa, **resolve_kwargs):
    """For the top_n usage-ranked genes: test each one ALONE (a singleton
    subset, not a cumulative prefix) plus all top_n of them COMBINED.
    Returns a DataFrame with one row per subset."""
    top_genes = ranked_genes[:top_n]
    subsets = {f"top{i + 1}": {gene} for i, gene in enumerate(top_genes)}
    subsets[f"top{top_n}_combined"] = set(top_genes)

    rows = []
    for subset_name, gene_set in subsets.items():
        activated = resolve_wells_for_gene_set(
            gene_set, n_jobs=n_jobs, rpa=rpa, **resolve_kwargs
        )
        rows.append(
            {
                "subset_name": subset_name,
                "genes": json.dumps(sorted(gene_set)),
                "n_target_wells_activated": len(activated),
                "activated_wells": json.dumps(
                    sorted(f"{plate}_{well}" for plate, well in activated)
                ),
            }
        )
    return pd.DataFrame(rows)


def aggregate_trials(all_activation_steps, n_genes):
    n_trials = len(all_activation_steps)
    n_wells = len(all_activation_steps[0])
    cumulative = np.zeros((n_trials, n_genes + 1), dtype=np.int64)
    for t, activation_step in enumerate(all_activation_steps):
        steps = np.array(
            [v if v is not None else n_genes + 1 for v in activation_step.values()]
        )
        for k in range(n_genes + 1):
            cumulative[t, k] = int((steps <= k).sum())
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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-folder", default=DEFAULT_SIM_FOLDER)
    parser.add_argument("--mapping-csv", type=Path, default=DEFAULT_MAPPING_CSV)
    parser.add_argument("--wells-json", type=Path, default=DEFAULT_WELLS_JSON)
    parser.add_argument(
        "--gene-annotation-csv", type=Path, default=DEFAULT_GENE_ANNOTATION_CSV
    )
    parser.add_argument("--old-results-csv", type=Path, default=DEFAULT_OLD_RESULTS_CSV)
    parser.add_argument("--new-results-csv", type=Path, default=DEFAULT_NEW_RESULTS_CSV)
    parser.add_argument(
        "--gene-flux-usage-csv", type=Path, default=DEFAULT_GENE_FLUX_USAGE_CSV
    )
    parser.add_argument("--flux-dir", type=Path, default=DEFAULT_FLUX_DIR)
    parser.add_argument("--new-run-name", default="new_secretion_original")
    parser.add_argument("--epsilon", type=float, default=1e-7)
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument(
        "--gene-order",
        choices=["random", "ranked"],
        default="random",
        help="'random' (default): --n-trials random gene orderings. "
        "'ranked': a single deterministic trial adding genes in descending "
        "order of PM-plate usage (ignores --n-trials) -- use a distinct "
        "--out-name so it doesn't overwrite a 'random' run's output.",
    )
    parser.add_argument(
        "--top-n-subset-test",
        type=int,
        default=None,
        help="If set to N, also run N+1 extra LP sweeps -- each of the top-N "
        "usage-ranked genes alone, plus all N combined -- and write "
        "{out-name}_top{N}_subset_test.csv. Independent of --gene-order.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-name", default="gene_accumulation_lp")
    return parser.parse_args()


def main():
    args = parse_args()

    rpa = load_run_phenotypic_arrays()
    ppr = load_plot_phenotypic_results()
    gfd = load_plot_gene_flux_dumbbell()

    sim_folder = (
        args.sim_folder if args.sim_folder.endswith("/") else args.sim_folder + "/"
    )
    fba, _bulk, metabolism, _output = rpa.load_sim(sim_folder)

    flux_df = pd.read_parquet(args.flux_dir / f"{args.new_run_name}_fluxes.parquet")
    with open(args.flux_dir / f"{args.new_run_name}_reaction_catalysts.json") as handle:
        reaction_catalysts = json.load(handle)
    with open(
        args.flux_dir / f"{args.new_run_name}_fba_to_base_reactions.json"
    ) as handle:
        fba_to_base = json.load(handle)

    _genes_df, gene_to_base_reactions = gfd.load_gene_to_base_reactions(
        args.gene_annotation_csv, reaction_catalysts, fba_to_base
    )
    genes_universe, crosscheck_df = cross_check_gene_usage(
        args.gene_flux_usage_csv, flux_df, gene_to_base_reactions, gfd, args.epsilon
    )
    n_disagreements = (~crosscheck_df["agrees"]).sum()
    print(
        f"gene usage cross-check: {len(genes_universe)} genes with nonzero flux "
        f"somewhere; {n_disagreements}/{len(crosscheck_df)} disagree with "
        f"{args.gene_flux_usage_csv}"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    crosscheck_path = args.out_dir / f"{args.out_name}_gene_crosscheck.csv"
    crosscheck_df.to_csv(crosscheck_path, index=False)
    print(f"wrote {crosscheck_path}")

    results_old = pd.read_csv(args.old_results_csv)
    results_new = pd.read_csv(args.new_results_csv)
    merged, threshold_old, threshold_new = identify_target_wells(
        results_old, results_new, args.wells_json, ppr
    )
    print(
        f"OLD growth threshold = {threshold_old}, NEW growth threshold = {threshold_new}"
    )

    target_rows = merged[merged["is_target_well"]]
    target_keys = set(zip(target_rows["plate"], target_rows["well"]))
    print(
        f"{len(target_keys)} target wells (alignment_category=='C' and NEW predicts growth)"
    )

    target_path = args.out_dir / f"{args.out_name}_target_wells.csv"
    merged.to_csv(target_path, index=False)
    print(f"wrote {target_path}")

    conditions = rpa.build_conditions(args.mapping_csv)
    growth_calls = rpa.load_growth_calls(args.wells_json)
    target_conditions = {
        (cond["plate"], cond["well"]): cond
        for cond in conditions.values()
        if (cond["plate"], cond["well"]) in target_keys
    }
    missing = target_keys - set(target_conditions.keys())
    if missing:
        print(
            f"WARNING: {len(missing)} target wells not found in compound_mapping.csv: {missing}"
        )

    gene_to_fba_reactions = rpa.load_gene_to_fba_reactions(
        args.gene_annotation_csv, metabolism.parameters["reaction_catalysts"]
    )
    stripped_reaction_catalysts = {
        rxn: [catalyst.split("[")[0] for catalyst in catalysts]
        for rxn, catalysts in metabolism.parameters["reaction_catalysts"].items()
    }
    catalyst_to_genes = build_catalyst_to_genes(args.gene_annotation_csv, rpa)
    reaction_requirements = build_reaction_requirements(
        stripped_reaction_catalysts, catalyst_to_genes
    )
    fba_new_reaction_ids = set(metabolism.parameters["fba_new_reaction_ids"])
    found_excluded = fba_new_reaction_ids & MANUALLY_EXCLUDED_NEW_REACTIONS
    missing_excluded = MANUALLY_EXCLUDED_NEW_REACTIONS - fba_new_reaction_ids
    print(
        f"manually excluding {len(found_excluded)}/{len(MANUALLY_EXCLUDED_NEW_REACTIONS)} "
        "curated non-gene-enabled reactions from the new-reaction universe"
    )
    if missing_excluded:
        print(
            f"WARNING: {len(missing_excluded)} MANUALLY_EXCLUDED_NEW_REACTIONS entries "
            f"were not found in fba_new_reaction_ids at all (stale/typo'd id?): "
            f"{missing_excluded}"
        )
    fba_new_reaction_ids -= MANUALLY_EXCLUDED_NEW_REACTIONS
    gated_new_reaction_ids = fba_new_reaction_ids & set(reaction_requirements.keys())
    ungated = fba_new_reaction_ids - gated_new_reaction_ids
    print(
        f"{len(gated_new_reaction_ids)}/{len(fba_new_reaction_ids)} new reactions are "
        f"gated by >=1 new-gene catalyst; {len(ungated)} have only old-gene catalysts "
        "(e.g. an isozyme-split bookkeeping variant) and are treated as always "
        "available, never removed"
    )

    genes_list = sorted(genes_universe)
    n_genes = len(genes_list)

    if args.gene_order == "ranked":
        if args.n_trials != 1:
            print(
                f"--gene-order ranked ignores --n-trials ({args.n_trials}) -- "
                "running the single deterministic ranked order instead"
            )
        ranked_genes = rank_genes_by_usage(genes_list, crosscheck_df)
        trial_plan = [("ranked", ranked_genes)]
    else:
        trial_plan = [(trial, None) for trial in range(args.n_trials)]
    print(
        f"Running {len(trial_plan)} trial(s) ({args.gene_order}) over {n_genes} "
        f"genes x {len(target_conditions)} wells"
    )

    all_activation_steps = []
    trial_labels = []
    for trial_label, ordered_genes in trial_plan:
        seed = args.seed + trial_label if isinstance(trial_label, int) else args.seed
        activation_step, unresolved = run_trial(
            seed,
            genes_list,
            gene_to_fba_reactions,
            reaction_requirements,
            gated_new_reaction_ids,
            target_conditions,
            metabolism,
            fba,
            rpa.DEFAULT_OBJECTIVE_WEIGHTS,
            growth_calls,
            threshold_new,
            args.n_jobs,
            rpa,
            ordered_genes=ordered_genes,
        )
        if unresolved:
            print(
                f"trial {trial_label}: WARNING {len(unresolved)} wells never "
                f"activated even with all {n_genes} genes present: {unresolved}"
            )
        else:
            print(f"trial {trial_label}: all {len(target_conditions)} wells activated")
        all_activation_steps.append(activation_step)
        trial_labels.append(trial_label)

    steps_records = []
    for trial_label, activation_step in zip(trial_labels, all_activation_steps):
        for (plate, well), step in activation_step.items():
            steps_records.append(
                {
                    "trial": trial_label,
                    "plate": plate,
                    "well": well,
                    "activation_step": step,
                }
            )
    steps_path = args.out_dir / f"{args.out_name}_trial_activation_steps.csv"
    pd.DataFrame(steps_records).to_csv(steps_path, index=False)
    print(f"wrote {steps_path}")

    summary = aggregate_trials(all_activation_steps, n_genes)
    summary_path = args.out_dir / f"{args.out_name}_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {summary_path}")

    if args.top_n_subset_test:
        ranked_genes = rank_genes_by_usage(genes_list, crosscheck_df)
        subset_df = run_top_n_subset_test(
            args.top_n_subset_test,
            ranked_genes,
            args.n_jobs,
            rpa,
            gene_to_fba_reactions=gene_to_fba_reactions,
            reaction_requirements=reaction_requirements,
            gated_new_reaction_ids=gated_new_reaction_ids,
            target_conditions=target_conditions,
            metabolism=metabolism,
            fba=fba,
            objective_weights=rpa.DEFAULT_OBJECTIVE_WEIGHTS,
            growth_calls=growth_calls,
            threshold=threshold_new,
        )
        print(subset_df[["subset_name", "genes", "n_target_wells_activated"]])
        subset_path = (
            args.out_dir
            / f"{args.out_name}_top{args.top_n_subset_test}_subset_test.csv"
        )
        subset_df.to_csv(subset_path, index=False)
        print(f"wrote {subset_path}")


if __name__ == "__main__":
    main()
