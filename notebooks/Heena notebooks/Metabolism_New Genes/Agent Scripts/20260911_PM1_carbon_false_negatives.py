"""Why PM1 A7 (L-aspartate) and PM1 C3 (DL-malate) are called No Growth.

Two independent causes, and neither is a hole in the metabolic network.

1. PM1 C3 is a data bug. compound_mapping.csv holds the *literal string*
   "CPD-660 + MAL" for DL-malate. build_conditions() in
   202607_run_phenotypic_arrays.py only splits multi-species ids on "|", so it
   emits one phantom species, "CPD-660 + MAL[e]", which is not in the
   S-matrix. run_condition() then hands it to add_metabolite, which appends an
   all-zero stoichiometry row for it. The well therefore offers the model an
   inert metabolite and is byte-identical to the carbon negative control:
   malate is never in the medium. Fixing the id to {MAL[e], CPD-660[e]} drops
   the well from 138.10 to 6.38 unmet-metabolite units -- exactly where
   aspartate, succinate, fumarate and alpha-ketoglutarate already sit.

2. That shared 6.38 is the real phenomenon. Every carbon source that enters at
   the TCA level lands on the identical residual: five envelope precursors
   (two phospholipids, LPS lipid A-core, Lipid II, glycogen) plus a calcium
   artifact. Forcing any or all of the five to be met is FEASIBLE -- the
   network can build them from aspartate or malate. The LP declines because
   running gluconeogenesis from a C4 acid means excreting the surplus nitrogen
   and carbon as ammonium, formate and CO2, and at lambda_sec = 5e-5 that
   secretion charge (plus the kinetics penalty for deviating from
   glucose-derived flux targets) costs ~6x more than the homeostatic penalty
   it would save. Contrast glycerol, which enters at DHAP, needs no such
   excretion, and meets everything.

Run:
    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Agent Scripts/20260911_PM1_carbon_false_negatives.py"

Self-contained: reads the checkpoint directly rather than importing
202607_run_phenotypic_arrays.py, and hardcodes the handful of wells it needs
(taken from compound_mapping.csv) instead of rebuilding all 383.
"""

import os
from pathlib import Path

import cvxpy as cp
import dill
import numpy as np
import pandas as pd

from ecoli.processes.metabolism_redux_classic import NetworkFlowModel


def _find_repo_root():
    """Walk up from this file to the vEcoli checkout, else fall back to cwd."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "ecoli").is_dir() and (candidate / "reconstruction").is_dir():
            return candidate
    return Path.cwd()


REPO_ROOT = _find_repo_root()
SIM_FOLDER = "out/phenotypic/basal_new_reactions_bobindex397_sec_500_2026-07-30/"

# The weights new_secretion_bobindex397.csv was actually solved with. NOT
# 202607_run_phenotypic_arrays.py's DEFAULT_OBJECTIVE_WEIGHTS -- those give
# PM1 A7 = 0.0310 rather than the recorded 0.001770. Source: row Index==397 of
# pareto_results_jul_10000samples/best_of_best_v2.csv, verified by reproducing
# BASAL / PM1 A1 / PM1 A2 / PM1 A7 / PM4 F1 from the recorded CSV to ~6
# significant figures. (workflow.md step 8's note that every run uses the
# default weights is true of new_secretion_original, but not of this one.)
WEIGHTS = {
    "homeostatic": 0.023749,
    "secretion": 0.00005,
    "efficiency": 2.33e-07,
    "kinetics": 0.000031,
    "diversity": 0.008771,
}

# 202607_run_phenotypic_arrays.py's CARBON_REMOVE / SULFUR_REMOVE. Both strip
# CA+2[p] alongside the actual nutrient; calcium is not a carbon or sulfur
# source, so CA+2[c] is left permanently unmet in every PM well. Worth a fixed
# ~1.04 units on both a well and its negative control, so it cancels in the
# Growth call, but it is noise in every reported number -- and BASAL, which
# has no removals, does not carry it and so is not comparable to the wells.
CARBON_REMOVE = {"GLC[p]", "CA+2[p]"}
SULFUR_REMOVE = {"SULFATE[p]", "CA+2[p]"}

WELLS = {
    "PM1 A7 L-aspartate": (({"L-ASPARTATE[e]"}), CARBON_REMOVE),
    "PM1 C3 malate (as run)": (({"CPD-660 + MAL[e]"}), CARBON_REMOVE),
    "PM1 C3 malate (id fixed)": (({"MAL[e]", "CPD-660[e]"}), CARBON_REMOVE),
    "PM1 A5 succinate": (({"SUC[e]"}), CARBON_REMOVE),
    "PM1 B3 glycerol": (({"GLYCEROL[p]"}), CARBON_REMOVE),
    "PM1 A1 carbon neg control": ((set()), CARBON_REMOVE),
    "PM4 F1 sulfur neg control": ((set()), SULFUR_REMOVE),
}

# The homeostatic metabolites that carry the residual, named from
# reconstruction/ecoli/flat/metabolites.tsv. C6[p] is the model's *entire*
# cell-wall demand: murein_fractions.tsv is one row, "C6[p]" at massFraction 1.
ENVELOPE = {
    "CPD-8260[c]": "phosphatidylglycerol 16:0/16:0 (inner membrane)",
    "CPD-12819[c]": "phosphatidylethanolamine 16:0/16:0 (inner membrane)",
    "CPD0-939[c]": "lipid A-core oligosaccharide (LPS, outer membrane)",
    "C6[p]": "Lipid II, Und-PP-GlcNAc-MurNAc-pentapeptide (peptidoglycan)",
    "glycogen-monomer[c]": "glycogen (storage polysaccharide)",
}
ANNOTATIONS = dict(
    ENVELOPE,
    **{
        "CA+2[c]": "calcium -- ARTIFACT of CARBON_REMOVE/SULFUR_REMOVE",
        "APS[c]": "adenosine 5'-phosphosulfate (expected with no sulfate)",
        "GLT[c]": "L-glutamate",
        "UDP-N-ACETYL-D-GLUCOSAMINE[c]": "UDP-GlcNAc",
    },
)


def load_checkpoint(folder):
    """Load the timeseries-emitter checkpoint written by save_sim_output()."""
    output = np.load(folder + "0_output.npy", allow_pickle="TRUE").item()
    output = output["agents"]["0"]
    with open(folder + "agent_steps.pkl", "rb") as handle:
        agent = dill.load(handle)
    return output["listeners"]["fba_results"], agent["ecoli-metabolism-redux-classic"]


def build_well(metabolism, fba, add=frozenset(), remove=frozenset()):
    """Rebuild one PM well's LP.

    Mirrors test_NetworkFlowModel's setup, including the all-zero S row for an
    Add species with no row of its own (which is exactly what silently
    neutralises the PM1 C3 phantom species) and the counts -> concentration
    conversion, but keeps model and targets separate so extra constraints can
    be layered on in solve_well().
    """
    uptake = (set(metabolism.allowed_exchange_uptake) | set(add)) - set(remove)
    exchanges = set(metabolism.exchange_molecules) | set(add)

    metabolites = list(metabolism.metabolite_names)
    stoich = metabolism.stoichiometry.copy()
    novel = [m for m in add if m not in metabolites]
    if novel:
        metabolites = metabolites + novel
        stoich = np.concatenate(
            (stoich, np.zeros((len(novel), stoich.shape[1]))), axis=0
        )

    homeostatic_metabolites = list(metabolism.homeostatic_metabolites)
    kinetic_reactions = list(metabolism.kinetic_constraint_reactions)
    to_molar = metabolism.counts_to_molar.asNumber()

    def mean_of(key, columns):
        return pd.DataFrame(fba[key], columns=columns).mean(axis=0).values * to_molar

    targets = mean_of("target_homeostatic_dmdt", homeostatic_metabolites)
    concs = mean_of("homeostatic_metabolite_counts", homeostatic_metabolites)
    kinetic_targets = mean_of("target_kinetic_fluxes", kinetic_reactions)
    maintenance = (
        float(pd.DataFrame(fba["maintenance_target"][1:]).mean(axis=0).iloc[0])
        * to_molar
    )

    model = NetworkFlowModel(
        stoich_arr=stoich,
        metabolites=metabolites,
        reactions=list(metabolism.reaction_names),
        homeostatic_metabolites=homeostatic_metabolites,
        kinetic_reactions=kinetic_reactions,
    )
    model.set_up_exchanges(exchanges=exchanges, uptakes=uptake)
    return model, targets, concs, kinetic_targets, maintenance


def solve_well(
    model,
    targets,
    concs,
    kinetic_targets,
    maintenance,
    weights,
    upper_flux_bound=100.0,
    require_met=None,
    extra_constraints=None,
):
    """NetworkFlowModel.solve re-implemented with two extra hooks.

    require_met: homeostatic-metabolite indices whose dm/dt must reach target,
        a hard constraint. Turns "does the LP choose to?" into "could it?".
    extra_constraints: fn(v, e, dm, model) -> list of cvxpy constraints.
    """
    v = cp.Variable(model.n_orig_rxns)
    e = cp.Variable(model.n_exch_rxns)
    dm = model.S_orig @ v + model.S_exch @ e

    constraints = [
        dm[model.intermediates_idx] == 0,
        v >= 0,
        v <= upper_flux_bound,
        e >= 0,
        e <= upper_flux_bound,
    ]
    if model.maintenance_idx is not None:
        constraints.append(v[model.maintenance_idx] == maintenance)
    for idx in require_met or ():
        constraints.append(dm[model.homeostatic_idx[idx]] >= targets[idx])
    if extra_constraints is not None:
        constraints.extend(extra_constraints(v, e, dm, model))

    terms = {
        "homeostatic": cp.norm1((dm[model.homeostatic_idx] - targets) / concs),
        "secretion": cp.sum(e[model.secretion_idx]),
        "efficiency": cp.sum(v),
        "kinetics": cp.norm1(v[model.kinetic_rxn_idx] - kinetic_targets),
        "diversity": cp.sum(cp.pos(0 - v)),
    }
    problem = cp.Problem(
        cp.Minimize(sum(weights[k] * t for k, t in terms.items())), constraints
    )
    problem.solve(solver=cp.GLOP, verbose=False)
    if problem.status != "optimal":
        return {"status": problem.status}
    result = {k: float(t.value) for k, t in terms.items()}
    result.update(
        status="optimal",
        objective=problem.value,
        v=np.array(v.value),
        e=np.array(e.value),
        dm=np.array(dm.value),
    )
    return result


def main():
    os.chdir(REPO_ROOT)
    fba, metabolism = load_checkpoint(SIM_FOLDER)
    homeostatic_metabolites = list(metabolism.homeostatic_metabolites)
    hom_index = {m: i for i, m in enumerate(homeostatic_metabolites)}

    solved, residuals, unit = {}, {}, None
    for label, (add, remove) in WELLS.items():
        pieces = build_well(metabolism, fba, add=add, remove=remove)
        model, targets, concs = pieces[0], pieces[1], pieces[2]
        if unit is None:
            # Every homeostatic target is the same growth-rate multiple of its
            # own pool, so target/conc is one shared constant and a metabolite
            # that gets nothing contributes exactly that much to the L1
            # objective. The natural unit for reading homeostatic_objective:
            # "how many demands did the LP drop".
            unit = float(np.median(targets / concs))
            print(f"one fully-unmet homeostatic metabolite = {unit:.6g}\n")
        result = solve_well(*pieces, WEIGHTS)
        solved[label] = (pieces, result)
        residuals[label] = (
            np.abs(result["dm"][model.homeostatic_idx] - targets) / concs / unit
        )
        print(
            f"  {label:28s} homeostatic_objective={result['homeostatic']:.6g}"
            f" = {result['homeostatic'] / unit:7.2f}u   secretion={result['secretion']:.3f}"
        )

    table = pd.DataFrame(residuals, index=homeostatic_metabolites)
    table = table[table.max(axis=1) > 1e-5]
    table["what it is"] = [ANNOTATIONS.get(i, "") for i in table.index]
    print("\n=== unmet demands, in units of one fully-dropped metabolite ===")
    print(table.to_string(float_format=lambda x: f"{x:.2f}"))
    print(
        "\nPM1 C3 as run == PM1 A1 carbon neg control exactly: the phantom"
        "\nspecies means malate is never offered. With the id fixed it joins"
        "\naspartate and succinate at 6.38u. Glycerol, which enters at DHAP,"
        "\nmeets everything except the calcium artifact."
    )

    # "Can't" or "won't"? Force the demands and see whether the LP stays
    # feasible. It does -- for both aspartate and (fixed) malate.
    threshold = solved["PM4 F1 sulfur neg control"][1]["homeostatic"]
    for label in ("PM1 A7 L-aspartate", "PM1 C3 malate (id fixed)"):
        pieces, base = solved[label]
        print(f"\n=== {label}: can it build the envelope if forced? ===")
        for name in ENVELOPE:
            one = solve_well(*pieces, WEIGHTS, require_met=[hom_index[name]])
            print(f"  force {name:24s} {one['status']}")
        forced = solve_well(
            *pieces, WEIGHTS, require_met=[hom_index[n] for n in ENVELOPE]
        )
        call = "Growth" if forced["homeostatic"] < threshold else "No Growth"
        print(
            f"  all five at once: {forced['status']}, "
            f"{forced['homeostatic'] / unit:.2f}u vs the {threshold / unit:.2f}u "
            f"sulfur threshold -> {call}"
        )

        cost = sum(
            WEIGHTS[k] * (forced[k] - base[k])
            for k in ("secretion", "efficiency", "kinetics", "diversity")
        )
        gain = WEIGHTS["homeostatic"] * (base["homeostatic"] - forced["homeostatic"])
        print(
            f"  cost of doing so {cost:.6g} vs homeostatic gain {gain:.6g}"
            f" -- {cost / gain:.1f}x too expensive"
        )
        print(
            f"  break-even at lambda_hom > "
            f"{WEIGHTS['homeostatic'] * cost / gain:.6g}"
            f" (currently {WEIGHTS['homeostatic']:.6g})"
        )

        exchange = pd.DataFrame(
            {"base": base["e"], "forced": forced["e"]}, index=list(pieces[0].exchanges)
        )
        exchange["delta"] = exchange["forced"] - exchange["base"]
        top = exchange.reindex(
            exchange["delta"].abs().sort_values(ascending=False).index
        )
        print("  what has to be excreted to pay for it:")
        print(top.head(5).to_string(float_format=lambda x: f"{x:.4f}"))

    # Why forcing uptake does not help: set_up_exchanges gives every uptake
    # metabolite a paired "<met> exchange rev" secretion column, and
    # test_NetworkFlowModel's force_reaction pins a single column. Pin the
    # forward one and the LP just cycles the pair, leaving net uptake alone.
    pieces, base = solved["PM1 A7 L-aspartate"]
    model = pieces[0]
    fwd = list(model.exchanges).index("L-ASPARTATE[e] exchange")
    rev = list(model.exchanges).index("L-ASPARTATE[e] exchange rev")
    print("\n=== forcing aspartate uptake: forward column vs net ===")
    print(f"  {'constraint':>26s} {'in':>8s} {'out':>8s} {'net':>8s} {'hom(u)':>8s}")
    print(
        f"  {'(free optimum)':>26s} {base['e'][fwd]:8.3f} {base['e'][rev]:8.3f}"
        f" {base['e'][fwd] - base['e'][rev]:8.3f} {base['homeostatic'] / unit:8.2f}"
    )
    for level in (10, 50):
        for label, fn in (
            (f"e[fwd] >= {level}", lambda v, e, dm, m, lv=level: [e[fwd] >= lv]),
            (
                f"e[fwd]-e[rev] >= {level}",
                lambda v, e, dm, m, lv=level: [e[fwd] - e[rev] >= lv],
            ),
        ):
            r = solve_well(*pieces, WEIGHTS, extra_constraints=fn)
            print(
                f"  {label:>26s} {r['e'][fwd]:8.3f} {r['e'][rev]:8.3f}"
                f" {r['e'][fwd] - r['e'][rev]:8.3f} {r['homeostatic'] / unit:8.2f}"
            )
    print(
        "\n  Net uptake is pinned however hard the forward column is pushed."
        "\n  Even a real 60x rise in net uptake barely moves the objective:"
        "\n  carbon supply was never the binding constraint."
    )


if __name__ == "__main__":
    main()
