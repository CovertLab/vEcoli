"""Dead-end check for new genes that carry no flux anywhere and are not marked
fixed in the triage (used_any_or_triage_fixed == False in
new_gene_usage_summary.csv).

Standalone FBA on the basal medium of a whole-cell checkpoint (same unit
handling as test_NetworkFlowModel in 202607_run_phenotypic_arrays.py). For
every FBA reaction of every such gene, one solve with that reaction in
force_flow_idx (v >= 100). The model is built once and reused, since only the
forced index changes between solves.

force_flow_idx pins the reaction at the default upper_flux_bound (100), so a
reaction can fail there only because an upstream step would need > 100 (e.g. a
coefficient of 2). Each reaction is therefore solved twice:
    bound 100            the standard standalone setup
    relaxed bound        upper_flux_bound raised (default 1e4) so the force
                         is not binding; a reaction that still breaks here
                         cannot carry flux at steady state at all

    has_DEM = True   some base reaction of the gene breaks in every FBA
                     direction (forward and, if present, " (reverse)") even
                     at the relaxed bound
            = False  every base reaction can be forced in at least one direction
            = NaN    the gene has no FBA reaction in this checkpoint

For each blocked reaction, metabolites that (one step away) have no other
producer or consumer and no exchange are listed as dead-end candidates; the
actual dead end can sit further along the pathway.

Usage (from the repo root):
    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Agent Scripts/20261027_dead_end_force_flow.py" --n-jobs 6
"""

import argparse
import importlib.util
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ecoli.processes.metabolism_redux_classic import NetworkFlowModel
from reconstruction.ecoli.dataclasses.process.metabolism import REVERSE_TAG

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path.cwd()
NB_DIR = "notebooks/Heena notebooks/Metabolism_New Genes"
DEFAULT_SIM_FOLDER = "out/phenotypic/basal_new_hom_only_stoich_adj_2500_2026-10-01/"

_spec = importlib.util.spec_from_file_location(
    "run_phenotypic_arrays",
    SCRIPT_DIR.parent / "Heena Scripts" / "202607_run_phenotypic_arrays.py",
)
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)


def build_model(metabolism, fba):
    """NetworkFlowModel on the checkpoint's basal medium plus the solve()
    inputs, in concentration units exactly as test_NetworkFlowModel builds
    them (no uptake/reaction changes)."""
    kinetic = pd.DataFrame(
        fba["target_kinetic_fluxes"], columns=metabolism.kinetic_constraint_reactions
    ).mean(axis=0)
    homeostatic = pd.DataFrame(
        fba["target_homeostatic_dmdt"], columns=metabolism.homeostatic_metabolites
    ).mean(axis=0)
    homeostatic_counts = pd.DataFrame(
        fba["homeostatic_metabolite_counts"],
        columns=metabolism.homeostatic_metabolites,
    ).mean(axis=0)
    maintenance = pd.DataFrame(
        fba["maintenance_target"][1:], columns=["maintenance_reaction"]
    ).mean(axis=0)
    counts_to_molar = metabolism.counts_to_molar.asNumber()

    model = NetworkFlowModel(
        stoich_arr=metabolism.stoichiometry.copy(),
        metabolites=metabolism.metabolite_names.copy(),
        reactions=metabolism.reaction_names.copy(),
        homeostatic_metabolites=metabolism.homeostatic_metabolites,
        kinetic_reactions=metabolism.kinetic_constraint_reactions.copy(),
    )
    model.set_up_exchanges(
        exchanges=metabolism.exchange_molecules.copy(),
        uptakes=set(metabolism.allowed_exchange_uptake),
    )
    solve_kwargs = dict(
        homeostatic_concs=homeostatic_counts.values * counts_to_molar,
        homeostatic_dm_targets=homeostatic.values * counts_to_molar,
        maintenance_target=maintenance * counts_to_molar,
        kinetic_targets=kinetic.values * counts_to_molar,
        binary_kinetic_idx=None,
        objective_weights=pm.DEFAULT_OBJECTIVE_WEIGHTS,
        target_minimal_flux=counts_to_molar,
        include_new=metabolism.include_new,
        new_reaction_idx=metabolism.new_reaction_idx,
        solver=cp.GLOP,
    )
    return model, solve_kwargs


def force_status(model, solve_kwargs, rxn_idx, upper_flux_bound):
    """'optimal', or the solver status / error it broke with."""
    try:
        model.solve(
            **solve_kwargs,
            force_flow_idx=np.array([rxn_idx]),
            upper_flux_bound=upper_flux_bound,
        )
        return "optimal"
    except ValueError as err:
        return str(err).rsplit(" ", 1)[-1]
    except cp.error.SolverError as err:
        return f"solver error: {str(err)[:80]}"


def dead_end_candidates(model, S, rxn, exchangeable):
    """Intermediates of rxn with no producer (if consumed) or no consumer (if
    produced) among all other reactions (rxn and its own reverse excluded)
    and no exchange."""
    base = rxn[: -len(REVERSE_TAG)] if rxn.endswith(REVERSE_TAG) else rxn
    own = [model.rxn_map[r] for r in (base, base + REVERSE_TAG) if r in model.rxn_map]
    col = S[:, model.rxn_map[rxn]].toarray().ravel()
    intermediates = set(model.intermediates)
    others = np.setdiff1d(np.arange(S.shape[1]), own)
    found = []
    for met_idx in np.flatnonzero(col):
        met = model.mets[met_idx]
        if met not in intermediates or met in exchangeable:
            continue
        row = S[met_idx, others].toarray().ravel()
        if col[met_idx] > 0 and not (row < 0).any():
            found.append(f"{met} (no consumer)")
        elif col[met_idx] < 0 and not (row > 0).any():
            found.append(f"{met} (no producer)")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-folder", default=DEFAULT_SIM_FOLDER)
    parser.add_argument(
        "--summary-csv", default=f"{NB_DIR}/out/new_gene_usage_summary.csv"
    )
    parser.add_argument(
        "--gene-annotation-csv", default=f"{NB_DIR}/new_metabolic_gene_annotation.csv"
    )
    parser.add_argument("--relaxed-bound", type=float, default=1e4)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument(
        "--n-controls",
        type=int,
        default=20,
        help="Reactions already carrying flux in the unforced basal solve, "
        "forced the same way as a positive control",
    )
    parser.add_argument(
        "--detail-csv", default=f"{NB_DIR}/out/dead_end_force_flow_reactions.csv"
    )
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    candidates = summary.loc[~summary.used_any_or_triage_fixed, "gene_id"].tolist()

    print(f"loading {args.sim_folder} ...")
    fba, _, metabolism, _ = pm.load_sim(
        args.sim_folder if args.sim_folder.endswith("/") else args.sim_folder + "/"
    )
    model, solve_kwargs = build_model(metabolism, fba)
    gene_to_fba = pm.load_gene_to_fba_reactions(
        args.gene_annotation_csv, metabolism.parameters["reaction_catalysts"]
    )
    fba_to_base = dict(metabolism.parameters["fba_reaction_ids_to_base_reaction_ids"])

    start = time.time()
    basal = model.solve(**solve_kwargs, upper_flux_bound=100)
    print(f"unforced basal solve: optimal in {time.time() - start:.1f} s")

    rxns = sorted({r for g in candidates for r in gene_to_fba.get(g, ())})
    rxns = [r for r in rxns if r in model.rxn_map]
    rng = np.random.default_rng(0)
    active = [r for r, v in zip(model.rxns, basal.velocities) if v > 1e-9]
    controls = list(rng.choice(active, size=args.n_controls, replace=False))
    print(
        f"{len(candidates)} genes, {len(rxns)} FBA reactions, {len(controls)} controls"
    )

    def run(rxn):
        idx = model.rxn_map[rxn]
        status = force_status(model, solve_kwargs, idx, 100)
        relaxed = (
            status
            if status == "optimal"
            else force_status(model, solve_kwargs, idx, args.relaxed_bound)
        )
        return rxn, status, relaxed

    start = time.time()
    results = Parallel(n_jobs=args.n_jobs, prefer="threads")(
        delayed(run)(r) for r in controls + rxns
    )
    print(f"{len(results)} forced solves in {(time.time() - start) / 60:.1f} min")
    status = {r: (s, s2) for r, s, s2 in results}

    ctrl = pd.Series([status[r][0] for r in controls]).value_counts().to_dict()
    ctrl2 = pd.Series([status[r][1] for r in controls]).value_counts().to_dict()
    print(f"positive controls: bound 100 {ctrl}; relaxed {ctrl2}")

    S = model.S_orig.tocsc()
    exchangeable = set(metabolism.exchange_molecules) | set(
        metabolism.allowed_exchange_uptake
    )
    detail = pd.DataFrame(
        [
            {
                "fba_reaction": r,
                "base_reaction": fba_to_base.get(r, r),
                "status_bound_100": status[r][0],
                "status_relaxed_bound": status[r][1],
                "dead_end_candidates": "; ".join(
                    dead_end_candidates(model, S, r, exchangeable)
                )
                if status[r][1] != "optimal"
                else "",
            }
            for r in rxns
        ]
    )
    detail.to_csv(args.detail_csv, index=False)

    # A base reaction is blocked if every FBA direction of it breaks
    blocked_base = (
        detail.groupby("base_reaction")["status_relaxed_bound"]
        .apply(lambda s: (s != "optimal").all())
        .to_dict()
    )
    cap_base = (
        detail.groupby("base_reaction")
        .apply(
            lambda d: (
                (d.status_bound_100 != "optimal").all()
                and (d.status_relaxed_bound == "optimal").any()
            ),
            include_groups=False,
        )
        .to_dict()
    )
    by_rxn = detail.set_index("fba_reaction")

    def gene_columns(gene_id):
        fba = sorted(r for r in gene_to_fba.get(gene_id, ()) if r in model.rxn_map)
        if gene_id not in candidates:
            return pd.Series({"has_DEM": None})
        if not fba:
            return pd.Series(
                {"has_DEM": None, "dem_note": "no FBA reaction in checkpoint"}
            )
        base = sorted({fba_to_base.get(r, r) for r in fba})
        blocked = [b for b in base if blocked_base[b]]
        capped = [b for b in base if cap_base[b]]
        dems = sorted(
            {
                c
                for r in fba
                if blocked_base[fba_to_base.get(r, r)]
                for c in str(by_rxn.loc[r, "dead_end_candidates"]).split("; ")
                if c and c != "nan"
            }
        )
        return pd.Series(
            {
                "has_DEM": bool(blocked),
                "dem_blocked_reactions": "; ".join(blocked),
                "dem_blocked_fraction": f"{len(blocked)} of {len(base)}",
                "dem_candidates": "; ".join(dems),
                "dem_note": "breaks only at bound 100 (capacity, not a dead end): "
                + "; ".join(capped)
                if capped
                else "",
            }
        )

    new_cols = summary.gene_id.apply(gene_columns)
    for col in new_cols.columns:
        summary[col] = new_cols[col]
    summary.to_csv(args.summary_csv, index=False)

    tested = summary[summary.gene_id.isin(candidates)]
    print(f"\nwrote {args.summary_csv} and {args.detail_csv}")
    print(
        "has_DEM over tested genes:",
        tested.has_DEM.value_counts(dropna=False).to_dict(),
    )
    print(
        "FBA reactions: bound 100",
        detail.status_bound_100.value_counts().to_dict(),
        "| relaxed",
        detail.status_relaxed_bound.value_counts().to_dict(),
    )


if __name__ == "__main__":
    main()
