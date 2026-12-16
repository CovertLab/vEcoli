"""Supplementary phenotype-array wells: conditions that are not on the Biolog PM
plates but that the gene triage says some new genes need.

Wells come from compound_mapping_supplementary.csv (plate SUPP). Columns beyond
the plate mapping's own:
    condition_type          carbon (default): sole carbon source like PM1/PM2,
                            GLC[p] and CA+2[p] removed;
                            nitrogen: sole nitrogen source like PM3, GLC[p],
                            AMMONIUM[c] and CA+2[p] removed, PYRUVATE[e] added;
                            supplement: added to the unchanged basal medium
    extra_remove            uptakes removed on top of that (e.g. OXYGEN-MOLECULE[p])
    new_exchange_molecules  extra secretable metabolites (e.g. a product's exit)
    add_homeostatic_json    {"MET[c]": molecules}: extra homeostatic metabolites at that
                            count, with the growth-dilution target every other
                            homeostatic metabolite has (dm/dt = count * dilution rate)
    remove_reaction / add_reaction_json
                            per-well reaction swaps or additions. An added reaction
                            whose id starts with a removed one is credited to it when
                            mapping to base reactions, so it counts for the same gene.
    target_genes / target_reactions
                            reported per well (flux through the reactions, and which
                            target genes carry any flux)

Solved on the checkpoint used for the plate runs, with the same unit handling as
202607_run_phenotypic_arrays.py. --weights picks the objective:
    plate        DEFAULT_OBJECTIVE_WEIGHTS without diversity (reproduces the
                 new_hom_only_S_adj plate run exactly)
    hom_only     homeostatic 1, all other terms 0
    pareto       one row of a Pareto results CSV (--pareto-csv, --pareto-index),
                 with the enzyme-scaled diversity floor fed by the checkpoint's
                 time-averaged catalyst concentrations
Weights are rescaled so the largest is 1 (same optimum; GLOP is more robust).

Writes, in out/phenotypic_arrays/data/ (kept separate from the plate files):
    {out}.csv                one row per well: status, objective, uptake, target fluxes
    {out}_fluxes.parquet     base-reaction fluxes per well
    {out}_gene_usage.csv     gene_id -> supplementary_condition (+ whether active on
                             the plates of --plate-run-name, when that run exists)
and, unless --summary-out none, folds the gene usage into new_gene_usage_summary.csv
(apply_supplementary_usage in 20261020_new_gene_usage_summary.py).

Usage (from the repo root):
    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/20261027_run_supplementary_conditions.py" \\
        --weights hom_only --out-name supp_hom_only --summary-out none
"""

import argparse
import importlib.util
import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

from ecoli.analysis.new_gene_flux_usage import load_gene_to_base_reactions
from ecoli.processes.metabolism_redux_classic import NetworkFlowModel

SCRIPT_DIR = Path(__file__).resolve().parent
NB_DIR = "notebooks/Heena notebooks/Metabolism_New Genes"
DEFAULT_SIM_FOLDER = "out/phenotypic/basal_new_hom_only_stoich_adj_2500_2026-10-01/"
DEFAULT_PARETO_CSV = f"{NB_DIR}/pareto_enzymatic_diversity/pareto_results_enzymatic_v5_10000samples_try_kin/best_of_best_shrinked.csv"


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pm = _load("run_phenotypic_arrays", "202607_run_phenotypic_arrays.py")
usage = _load("new_gene_usage_summary", "20261020_new_gene_usage_summary.py")

# DEFAULT_OBJECTIVE_WEIGHTS without diversity reproduces new_hom_only_S_adj
OBJECTIVE_WEIGHTS = {
    k: v for k, v in pm.DEFAULT_OBJECTIVE_WEIGHTS.items() if k != "diversity"
}
CONDITION_MEDIA = {
    "carbon": (set(), pm.CARBON_REMOVE),
    "nitrogen": (pm.NITROGEN_ADD, pm.NITROGEN_REMOVE),
    "supplement": (set(), set()),
}


def _split(value):
    return [x.strip() for x in str(value).split(";") if x.strip() and x != "nan"]


def _json(value):
    return json.loads(value) if isinstance(value, str) and value.strip() else {}


class Inputs:
    """Time-averaged solver inputs from the checkpoint, in concentration units
    (as test_NetworkFlowModel in 202607_run_phenotypic_arrays.py)."""

    def __init__(self, metabolism, fba):
        self.m = metabolism

        def mean(key, cols):
            return pd.DataFrame(fba[key], columns=cols).mean(axis=0)

        self.kinetic = mean(
            "target_kinetic_fluxes", metabolism.kinetic_constraint_reactions
        )
        self.hom_dmdt = mean(
            "target_homeostatic_dmdt", metabolism.homeostatic_metabolites
        )
        self.hom_counts = mean(
            "homeostatic_metabolite_counts", metabolism.homeostatic_metabolites
        )
        self.maintenance = pd.DataFrame(
            fba["maintenance_target"][1:], columns=["maintenance_reaction"]
        ).mean(axis=0)
        self.c2m = metabolism.counts_to_molar.asNumber()
        # Mean over full-length steps (the first emitted step is an empty placeholder)
        rows = [np.asarray(c, dtype=float) for c in fba["catalyst_counts"]]
        n = len(metabolism.catalyst_ids)
        self.catalyst_concs = (
            np.mean([c for c in rows if c.size == n], axis=0) * self.c2m
        )
        # Growth dilution rate shared by every homeostatic target (dm/dt / count)
        self.dilution = float(
            self.hom_dmdt["ACETYL-COA[c]"] / self.hom_counts["ACETYL-COA[c]"]
        )


def solve_condition(
    inp,
    weights,
    add,
    remove,
    exchanges=(),
    add_reaction=None,
    remove_reaction=(),
    add_homeostatic=None,
    enzymatic=False,
    solver=cp.GLOP,
):
    """One standalone solve; returns (FlowResult, reaction names, model)."""
    m = inp.m
    reactions = list(m.reaction_names)
    metabolites = list(m.metabolite_names)
    S = m.stoichiometry.copy()
    enz_idx = [list(e) for e in m.catalyzed_rxn_enzymes_idx]
    kinetic_ids = list(m.kinetic_constraint_reactions)
    kinetic = inp.kinetic.copy()

    novel = sorted(
        {x for x in set(add) | set(exchanges) if x not in metabolites}
        | {x for s in (add_reaction or {}).values() for x in s if x not in metabolites}
    )
    if novel:
        metabolites += novel
        S = np.vstack([S, np.zeros((len(novel), S.shape[1]))])
    for r, st in (add_reaction or {}).items():
        col = np.zeros((S.shape[0], 1))
        for x, v in st.items():
            col[metabolites.index(x), 0] = v
        S = np.hstack([S, col])
        reactions.append(r)
        enz_idx.append([])
    if remove_reaction:
        drop = [i for i, r in enumerate(reactions) if r in set(remove_reaction)]
        S = np.delete(S, drop, axis=1)
        reactions = [r for i, r in enumerate(reactions) if i not in drop]
        enz_idx = [e for i, e in enumerate(enz_idx) if i not in drop]
        gone = [r for r in kinetic_ids if r in set(remove_reaction)]
        kinetic_ids = [r for r in kinetic_ids if r not in set(remove_reaction)]
        kinetic = kinetic.drop(gone)

    hom_ids = list(m.homeostatic_metabolites)
    hom_counts = inp.hom_counts.copy()
    hom_dmdt = inp.hom_dmdt.copy()
    for met, count in (add_homeostatic or {}).items():
        hom_ids.append(met)
        hom_counts[met] = float(count)
        hom_dmdt[met] = float(count) * inp.dilution

    model = NetworkFlowModel(
        stoich_arr=S,
        metabolites=metabolites,
        reactions=reactions,
        homeostatic_metabolites=hom_ids,
        kinetic_reactions=kinetic_ids,
        catalyzed_rxn_enzymes_idx=enz_idx if enzymatic else None,
    )
    uptake = (set(m.allowed_exchange_uptake) | set(add)) - set(remove)
    model.set_up_exchanges(
        exchanges=set(m.exchange_molecules) | set(add) | set(exchanges), uptakes=uptake
    )
    scale = 1.0 / max(weights.values())
    solution = model.solve(
        homeostatic_concs=hom_counts[hom_ids].values * inp.c2m,
        homeostatic_dm_targets=hom_dmdt[hom_ids].values * inp.c2m,
        maintenance_target=inp.maintenance * inp.c2m,
        kinetic_targets=kinetic[kinetic_ids].values * inp.c2m,
        binary_kinetic_idx=None,
        objective_weights={k: v * scale for k, v in weights.items()},
        upper_flux_bound=100,
        target_minimal_flux=inp.c2m,
        include_new=m.include_new,
        new_reaction_idx=m.new_reaction_idx
        if not (add_reaction or remove_reaction)
        else None,
        solver=solver,
        catalyst_concs=inp.catalyst_concs if enzymatic else None,
        k_cat_min=m.parameters.get("diversity_k_cat_min") or 5.0,
        max_floor=m.parameters.get("diversity_max_floor") or 1.0,
        timestep=m.parameters.get("time_step") or 1.0,
    )
    return solution, reactions, model


def run_well(row, inp, weights, enzymatic=False, gene_to_base=None, gene_names=None):
    """Solve one well; returns (result row, base-reaction flux record)."""
    m = inp.m
    ctype = (row.get("condition_type") or "carbon").strip() or "carbon"
    base_add, base_remove = CONDITION_MEDIA[ctype]
    add = set(_split(row["matched_species_id"])) | set(base_add)
    remove = set(base_remove) | set(_split(row.get("extra_remove", "")))
    exchanges = set(_split(row.get("new_exchange_molecules", "")))
    remove_reaction = _split(row.get("remove_reaction", ""))
    add_reaction = _json(row.get("add_reaction_json", "")) or None
    add_homeostatic = _json(row.get("add_homeostatic_json", "")) or None
    base_row = {
        "plate": row["plate"],
        "well": row["well"],
        "compound_name": row["compound_name"],
        "species_id": row["matched_species_id"],
        "condition_type": ctype,
        "target_genes": row.get("target_genes", ""),
    }
    solver_used = "GLOP"
    args = (
        inp,
        weights,
        add,
        remove,
        exchanges,
        add_reaction,
        remove_reaction,
        add_homeostatic,
        enzymatic,
    )
    try:
        try:
            solution, names, model = solve_condition(*args)
        except cp.error.SolverError:
            # GLOP can fail on badly scaled, degenerate objectives (e.g. homeostatic only)
            solver_used = "HIGHS (GLOP failed)"
            solution, names, model = solve_condition(*args, solver=cp.HIGHS)
    except (ValueError, cp.error.SolverError) as err:
        return {
            **base_row,
            "status": f"infeasible ({str(err).split('.')[-1].strip()})",
        }, None

    flux = dict(zip(names, np.asarray(solution.velocities)))
    # Re-align to the checkpoint's reaction order; an added reaction counts as
    # the removed reaction it specializes
    for added in add_reaction or {}:
        parent = [r for r in remove_reaction if added.startswith(r)]
        if parent:
            flux[parent[0]] = flux.get(parent[0], 0.0) + flux[added]
    aligned = np.array([flux.get(r, 0.0) for r in m.reaction_names])
    base = np.asarray(m.reaction_mapping_matrix.dot(aligned)).ravel()
    base_flux = dict(zip(m.base_reaction_ids, base))

    exch = np.asarray(solution.exchanges)
    uptake = {
        x: float(exch[model.met_map[x]])
        for x in sorted(add | exchanges)
        if x in model.met_map
    }
    targets = _split(row.get("target_genes", ""))
    active_targets = [
        g
        for g in targets
        if gene_to_base
        and any(
            abs(base_flux.get(r, 0.0)) > 1e-12
            for r in gene_to_base.get(gene_names.get(g, ""), ())
        )
    ]
    result = {
        **base_row,
        "status": "feasible",
        "solver": solver_used,
        "objective": float(solution.objective),
        "homeostatic_objective": float(solution.homeostatic_term),
        "net_exchange": "; ".join(f"{x}: {v:.3g}" for x, v in uptake.items()),
        "target_genes_active": "; ".join(active_targets),
        "target_genes_inactive": "; ".join(
            g for g in targets if g not in active_targets
        ),
        "target_reaction_fluxes": "; ".join(
            f"{r}: {flux.get(r, float('nan')):.3g}"
            for r in _split(row.get("target_reactions", ""))
        ),
        "added_reaction_fluxes": "; ".join(
            f"{r}: {flux[r]:.3g}" for r in add_reaction or {}
        ),
    }
    return result, {"plate": row["plate"], "well": row["well"], **base_flux}


def pick_weights(args):
    if args.weights == "plate":
        return (
            dict(OBJECTIVE_WEIGHTS),
            False,
            "DEFAULT_OBJECTIVE_WEIGHTS without diversity",
        )
    if args.weights == "hom_only":
        return {"homeostatic": 1.0}, False, "homeostatic 1, all others 0"
    p = pd.read_csv(args.pareto_csv)
    row = (
        p[p["Index"] == args.pareto_index].iloc[0]
        if args.pareto_index is not None
        else p.iloc[0]
    )
    w = {
        "homeostatic": row.lambda_hom,
        "secretion": row.lambda_sec,
        "efficiency": row.lambda_eff,
        "kinetics": row.lambda_kin,
        "diversity": row.lambda_div,
    }
    return (
        {k: float(v) for k, v in w.items()},
        True,
        f"Pareto row Index {int(row['Index'])} (enzymatic diversity)",
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--sim-folder", default=DEFAULT_SIM_FOLDER)
    parser.add_argument(
        "--mapping-csv", default=f"{NB_DIR}/compound_mapping_supplementary.csv"
    )
    parser.add_argument("--pm-dir", default=f"{NB_DIR}/out/phenotypic_arrays/data")
    parser.add_argument(
        "--weights", choices=["plate", "hom_only", "pareto"], default="plate"
    )
    parser.add_argument("--pareto-csv", default=DEFAULT_PARETO_CSV)
    parser.add_argument(
        "--pareto-index",
        type=int,
        default=None,
        help="Index column value; default first row",
    )
    parser.add_argument(
        "--out-name",
        default=None,
        help="Output stem (default {plate-run-name}_supplementary)",
    )
    parser.add_argument(
        "--plate-run-name",
        default="new_hom_only_S_adj",
        help="Plate run whose side-car JSONs map genes, and whose fluxes decide 'on_plates'",
    )
    parser.add_argument(
        "--gene-annotation-csv", default=f"{NB_DIR}/new_metabolic_gene_annotation.csv"
    )
    parser.add_argument(
        "--summary-csv", default=f"{NB_DIR}/out/new_gene_usage_summary.csv"
    )
    parser.add_argument(
        "--summary-out",
        default=None,
        help="Where to write the updated summary (default: --summary-csv in place); 'none' leaves it untouched",
    )
    parser.add_argument("--epsilon", type=float, default=1e-12)
    args = parser.parse_args()
    weights, enzymatic, label = pick_weights(args)
    out_name = args.out_name or f"{args.plate_run_name}_supplementary"
    print(f"objective weights ({label}):", weights)
    pm_dir = Path(args.pm_dir)

    fba, _, metabolism, _ = pm.load_sim(
        args.sim_folder if args.sim_folder.endswith("/") else args.sim_folder + "/"
    )
    inp = Inputs(metabolism, fba)
    print(f"growth dilution rate for added homeostatic targets: {inp.dilution:.3g} /s")

    with open(pm_dir / f"{args.plate_run_name}_reaction_catalysts.json") as f:
        catalysts = json.load(f)
    with open(pm_dir / f"{args.plate_run_name}_fba_to_base_reactions.json") as f:
        fba_to_base = json.load(f)
    genes_df, gene_to_base = load_gene_to_base_reactions(
        args.gene_annotation_csv, catalysts, fba_to_base
    )
    gene_names = dict(zip(genes_df["Gene name"], genes_df["Gene ID (EcoCyc)"]))

    # Control: the plate weights through this code path must reproduce the plate run
    plate_path = pm_dir / f"{args.plate_run_name}_fluxes.parquet"
    plate_flux = pd.read_parquet(plate_path) if plate_path.exists() else None
    if args.weights == "plate" and plate_flux is not None:
        a4 = {
            "plate": "PM1",
            "well": "A4",
            "compound_name": "D-Saccharic acid",
            "matched_species_id": "D-GLUCARATE[e]",
            "condition_type": "carbon",
        }
        _, rec = run_well(a4, inp, weights)
        diff = (
            (
                pd.Series(rec).drop(["plate", "well"]).astype(float)
                - plate_flux.loc[("PM1", "A4")]
            )
            .abs()
            .max()
        )
        print(
            f"control PM1 A4 vs {args.plate_run_name}: max |base flux diff| = {diff:.3g}"
        )

    wells = pd.read_csv(args.mapping_csv, dtype=str).fillna("")
    results, records = [], []
    for row in wells.to_dict("records"):
        result, record = run_well(
            row, inp, weights, enzymatic, gene_to_base, gene_names
        )
        results.append(result)
        if record is not None:
            records.append(record)
        print(
            f"{row['well']:4s} {row['compound_name'][:45]:45s} {result['status']:10s} "
            f"active: {result.get('target_genes_active', '')} | inactive: {result.get('target_genes_inactive', '')}"
        )
    pd.DataFrame(results).to_csv(pm_dir / f"{out_name}.csv", index=False)
    flux = pd.DataFrame(records).set_index(["plate", "well"])
    flux.to_parquet(pm_dir / f"{out_name}_fluxes.parquet")

    compound = {(r["plate"], r["well"]): r["species_id"] for r in results}

    def active_wells(table, gene_id):
        present = [r for r in gene_to_base[gene_id] if r in table.columns]
        if not present:
            return []
        return list(table.index[(table[present].abs() > args.epsilon).any(axis=1)])

    gene_rows = []
    for gene_id in gene_to_base:
        supp = active_wells(flux, gene_id)
        if supp:
            gene_rows.append(
                {
                    "gene_id": gene_id,
                    "supplementary_condition": "; ".join(
                        f"{p} {w}: {compound[(p, w)]}" for p, w in supp
                    ),
                    "on_plates": bool(active_wells(plate_flux, gene_id))
                    if plate_flux is not None
                    else None,
                    "n_supplementary_wells": len(supp),
                }
            )
    genes = pd.DataFrame(
        gene_rows,
        columns=[
            "gene_id",
            "supplementary_condition",
            "on_plates",
            "n_supplementary_wells",
        ],
    )
    genes.to_csv(pm_dir / f"{out_name}_gene_usage.csv", index=False)
    print(f"\nwrote {out_name}.csv, _fluxes.parquet, _gene_usage.csv in {pm_dir}")
    print(
        f"genes active in any supplementary well: {len(genes)}"
        + (
            f"; not active on the {args.plate_run_name} plates: {int((genes.on_plates == False).sum())}"  # noqa: E712
            if plate_flux is not None and args.weights == "plate"
            else ""
        )
    )

    summary_out = args.summary_out or args.summary_csv
    if summary_out.lower() != "none":
        summary = usage.apply_supplementary_usage(pd.read_csv(args.summary_csv), genes)
        summary.to_csv(summary_out, index=False)
        print(f"summary -> {summary_out}")


if __name__ == "__main__":
    main()
