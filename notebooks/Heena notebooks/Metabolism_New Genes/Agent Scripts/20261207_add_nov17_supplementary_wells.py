"""Append supplementary wells S17-S28 to compound_mapping_supplementary.csv, from
Heena's comments in out/genes_I_still_need_to_work_on_nov17.xls (Nov 17 triage).

    S17/S18  adenine (sole N, = PM3 F2), with/without the other adenine importers  adeP
    S19      L-arginine (sole C, = PM2 G4), AGMATHINE[e] secretable                  adiC
    S20/S21  ferric dicitrate on glucose (+/- iron limitation), with a
             ferric-citrate-specific instance of RXN0-6555                          fecABCDE
    S22-S25  ferrichrome / ferric coprogen on glucose (+/- iron limitation), each
             with its own RXN0-6555 instance releasing the desferri-siderophore     fhuABCDE
    S26      enterobactin under iron limitation: RXN-20002 also in [e], Fe3+[e] as
             the only iron, the free-Fe3+ porin removed, DHBS[e] secretable         fep*
    S27/S28  alpha-/beta-D-galactofuranose (sole C) with a spontaneous
             furanose -> pyranose ring isomerisation                                ytfQRT, yjfF

Every added reaction is checked for element and charge balance against
reconstruction/ecoli/flat/metabolites.tsv (new desferri-siderophores get their
formula here); the PROTON coefficient is solved from the H balance. Wells that are
already in the mapping (by well id) are replaced, so the script can be re-run.

Usage (from the repo root):
    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Agent Scripts/20261207_add_nov17_supplementary_wells.py" \\
        --mapping-csv <path to compound_mapping_supplementary.csv>
"""

import argparse
import csv
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    SCRIPT_DIR.parent
)  # data (compound_mapping*, out/, pareto_*/) is one level up
DEFAULT_SIM_FOLDER = "out/phenotypic/basal_new_hom_only_stoich_adj_2500_2026-10-01/"

# New metabolites (not in the model): iron-free siderophores left after Fe2+ release
NEW_METABOLITES = {
    # ferrichrome C27H42N9O12Fe (0) minus Fe3+, three hydroxamates re-protonated
    "DESFERRI-FERRICHROME": ("C27H45N9O12", 0),
    # iron(III)-coprogen C35H53N6O13Fe (0) minus Fe3+, re-protonated
    "DESFERRI-COPROGEN": ("C35H56N6O13", 0),
}
IRON_UPTAKES = "FE+2[p]; FE+3[p]"
FE3_PORIN = "TRANS-RXN0-601-FE+3//FE+3.11.; TRANS-RXN0-601-FE+3//FE+3.11. (reverse)"


def siderophore_reductase(ferric, desferri):
    """2 Fe(III)-siderophore + NADPH -> 2 Fe2+ + 2 desferri + NADP+ (H+ solved)."""
    return {
        f"{ferric}[c]": -2,
        "NADPH[c]": -1,
        "FE+2[c]": 2,
        f"{desferri}[c]": 2,
        "NADP[c]": 1,
    }


ADDED = {
    "RXN0-6555-FERRIC-CITRATE-COMPLEX": {
        "FERRIC-CITRATE-COMPLEX[c]": -2,
        "NADPH[c]": -1,
        "FE+2[c]": 2,
        "CIT[c]": 4,  # each Fe(Cit)2 carries two citrates
        "NADP[c]": 1,
    },
    "RXN0-6555-CPD0-2241": siderophore_reductase("CPD0-2241", "DESFERRI-FERRICHROME"),
    "RXN0-6555-CPD0-621": siderophore_reductase("CPD0-621", "DESFERRI-COPROGEN"),
    # Heena's stoichiometry; spontaneous, no catalyst
    "RXN-20002/[e]": {
        "ENTEROBACTIN[e]": -1,
        "FE+3[e]": -1,
        "FERRIC-ENTEROBACTIN-COMPLEX[e]": 1,
        "PROTON[e]": 6,
    },
    # spontaneous ring opening / re-closure; alpha and beta anomers kept
    "GALF-PYRANOSE-ISOMERIZATION-CPD0-2486": {
        "CPD0-2486[c]": -1,
        "ALPHA-D-GALACTOSE[c]": 1,
    },
    "GALF-PYRANOSE-ISOMERIZATION-CPD0-2485": {
        "CPD0-2485[c]": -1,
        "GALACTOSE[c]": 1,
    },
}


def well(
    w,
    name,
    species,
    ctype,
    genes,
    target_rxns,
    notes,
    add=(),
    remove="",
    extra_remove="",
    exchanges="",
):
    return {
        "plate": "SUPP",
        "well": w,
        "compound_name": name,
        "mix0_id": "",
        "matched_species_id": species,
        "compartment": species.split("[")[1][0] if "[" in species else "",
        "match_status": "matched",
        "alternative_molecules": "",
        "notes": notes,
        "target_genes": genes,
        "target_reactions": target_rxns,
        "remove_reaction": remove,
        "add_reaction_json": json.dumps({r: ADDED[r] for r in add}) if add else "",
        "condition_type": ctype,
        "extra_remove": extra_remove,
        "new_exchange_molecules": exchanges,
        "add_homeostatic_json": "",
    }


def parse_formula(formula):
    return Counter(
        {el: int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}
    )


def load_formulas(path):
    out = {}
    with open(path) as f:
        rows = csv.reader(
            (line for line in f if not line.startswith("#")), delimiter="\t"
        )
        header = next(rows)
        i_id, i_f, i_c = (
            header.index(c) for c in ("id", "chemical_formula", "molecular_charge")
        )
        for r in rows:
            try:
                out[r[i_id].strip('"')] = (
                    parse_formula(r[i_f].strip('"')),
                    int(float(r[i_c])),
                )
            except (IndexError, ValueError):
                continue
    for k, (f, c) in NEW_METABOLITES.items():
        out[k] = (parse_formula(f), c)
    return out


def balance(rxn_id, stoich, formulas, compartment):
    """Solve the PROTON coefficient from H, then check every element and charge."""

    def tally(st):
        el, ch = Counter(), 0
        for met, v in st.items():
            f, c = formulas[met.split("[")[0]]
            for e, n in f.items():
                el[e] += v * n
            ch += v * c
        return el, ch

    proton = f"PROTON[{compartment}]"
    st = dict(stoich)
    if proton not in st:
        el, _ = tally(st)
        if el["H"]:
            st[proton] = -el["H"]
    el, ch = tally(st)
    bad = {e: n for e, n in el.items() if n}
    status = "balanced" if not bad and ch == 0 else f"UNBALANCED {bad} charge {ch}"
    print(f"  {rxn_id}: {status}  {st}")
    if bad or ch:
        raise SystemExit(f"{rxn_id} is not balanced")
    return st


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--mapping-csv",
        type=Path,
        default=DATA_DIR / "compound_mapping_supplementary.csv",
    )
    p.add_argument("--sim-folder", default=DEFAULT_SIM_FOLDER)
    p.add_argument(
        "--metabolites-tsv",
        type=Path,
        default=Path("reconstruction/ecoli/flat/metabolites.tsv"),
    )
    args = p.parse_args()

    print("balance of added reactions:")
    formulas = load_formulas(args.metabolites_tsv)
    for rid in ADDED:
        comp = "e" if rid.endswith("[e]") else "c"
        ADDED[rid] = balance(rid, ADDED[rid], formulas, comp)

    # Checkpoint network: every referenced metabolite / reaction must exist
    spec = importlib.util.spec_from_file_location(
        "pm", SCRIPT_DIR.parent / "Heena Scripts" / "202607_run_phenotypic_arrays.py"
    )
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    _, _, m, _ = pm.load_sim(args.sim_folder)
    mets, rxns = set(m.metabolite_names), list(m.reaction_names)
    S = np.asarray(m.stoichiometry)
    met_idx = {x: i for i, x in enumerate(m.metabolite_names)}

    # Adenine importers other than adeP (TRANS-RXN0-447): the triage says adeP is
    # used once the other adenine uptake (EG11691) is knocked out
    a_p, a_c = S[met_idx["ADENINE[p]"]], S[met_idx["ADENINE[c]"]]
    importers = [
        rxns[j]
        for j in np.nonzero((a_p < 0) & (a_c > 0))[0]
        if rxns[j] != "TRANS-RXN0-447"
    ]
    print("other ADENINE[p] -> [c] reactions removed in S18:", importers)

    rows = [
        well(
            "S17",
            "adenine (sole nitrogen, = PM3 F2)",
            "ADENINE[p]",
            "nitrogen",
            "adeP",
            "TRANS-RXN0-447",
            "Nov17 comment: adeP should be used in PM3 F2 with the diversity term",
        ),
        well(
            "S18",
            "adenine (sole nitrogen), other adenine importers removed",
            "ADENINE[p]",
            "nitrogen",
            "adeP",
            "TRANS-RXN0-447",
            "S17 with the other ADENINE[p]->[c] importers removed (triage: used if EG11691 "
            "is knocked out): " + "; ".join(importers),
            remove="; ".join(importers),
        ),
        well(
            "S19",
            "L-arginine (sole carbon, = PM2 G4), agmatine secretable",
            "ARG[e]",
            "carbon",
            "adiC",
            "RXN0-2162",
            "Nov17 comment: adiC should be used in PM2 G4 with diversity and AGMATHINE[e] "
            "secretion (acid stress not represented)",
            exchanges="AGMATHINE[e]",
        ),
        well(
            "S20",
            "ferric dicitrate (supplement, glucose)",
            "FERRIC-CITRATE-COMPLEX[e]",
            "supplement",
            "fecA; fecB; fecC; fecD; fecE",
            "RXN0-1684; ABC-9-RXN",
            "Nov17 comment (fecC): ferric dicitrate on glucose plus a ferric-citrate RXN0-6555 "
            "instance (balanced: 4 CIT, H+ produced)",
            add=["RXN0-6555-FERRIC-CITRATE-COMPLEX"],
        ),
        well(
            "S21",
            "ferric dicitrate (supplement, glucose, iron-limited)",
            "FERRIC-CITRATE-COMPLEX[e]",
            "supplement",
            "fecA; fecB; fecC; fecD; fecE",
            "RXN0-1684; ABC-9-RXN",
            "S20 with free Fe2+/Fe3+ uptake removed",
            add=["RXN0-6555-FERRIC-CITRATE-COMPLEX"],
            extra_remove=IRON_UPTAKES,
        ),
        well(
            "S22",
            "ferrichrome (supplement, glucose)",
            "CPD0-2241[e]",
            "supplement",
            "fhuA; fhuB; fhuC; fhuD",
            "RXN0-1701; TRANS-RXN-298",
            "Nov17 comment (fhuA): ferrichrome plus a specific RXN0-6555 instance; "
            "desferri-ferrichrome is a new metabolite, made secretable",
            add=["RXN0-6555-CPD0-2241"],
            exchanges="DESFERRI-FERRICHROME[c]",
        ),
        well(
            "S23",
            "ferrichrome (supplement, glucose, iron-limited)",
            "CPD0-2241[e]",
            "supplement",
            "fhuA; fhuB; fhuC; fhuD",
            "RXN0-1701; TRANS-RXN-298",
            "S22 with free Fe2+/Fe3+ uptake removed",
            add=["RXN0-6555-CPD0-2241"],
            exchanges="DESFERRI-FERRICHROME[c]",
            extra_remove=IRON_UPTAKES,
        ),
        well(
            "S24",
            "ferric coprogen (supplement, glucose)",
            "CPD0-621[e]",
            "supplement",
            "fhuE; fhuB; fhuC; fhuD",
            "RXN0-1702; TRANS-RXN-297",
            "Nov17 comment (fhuA) names CPD0-612[e], which is not in the model; fhuE's "
            "substrate CPD0-621 (iron(III)-coprogen) used instead",
            add=["RXN0-6555-CPD0-621"],
            exchanges="DESFERRI-COPROGEN[c]",
        ),
        well(
            "S25",
            "ferric coprogen (supplement, glucose, iron-limited)",
            "CPD0-621[e]",
            "supplement",
            "fhuE; fhuB; fhuC; fhuD",
            "RXN0-1702; TRANS-RXN-297",
            "S24 with free Fe2+/Fe3+ uptake removed",
            add=["RXN0-6555-CPD0-621"],
            exchanges="DESFERRI-COPROGEN[c]",
            extra_remove=IRON_UPTAKES,
        ),
        well(
            "S26",
            "Fe3+ via secreted enterobactin (glucose, iron-limited)",
            "FE+3[e]",
            "supplement",
            "fepA; fepB; fepC; fepD; fepG; fes; entS",
            "RXN0-1682; ABC-10-RXN; RXN-20025",
            "Nov17 comment (fepB): RXN-20002 in [e], iron uptake at [e] instead of [p], DHBS[e] "
            "secretable; free Fe2+/Fe3+[p] uptake and the Fe3+ porin removed so iron has to "
            "come in as ferric enterobactin",
            add=["RXN-20002/[e]"],
            remove=FE3_PORIN,
            extra_remove=IRON_UPTAKES,
            exchanges="N-23-DIHYDROXYBENZOYL-L-SERINE[e]",
        ),
        well(
            "S27",
            "alpha-D-galactofuranose (sole carbon)",
            "CPD0-2486[e]",
            "carbon",
            "ytfQ; ytfR; ytfT; yjfF",
            "TRANS-RXN0-491",
            "Nov17 comment (ytfQ): galactofuranose plus a spontaneous furanose->pyranose "
            "isomerisation (alpha-Galf -> alpha-D-galactopyranose)",
            add=["GALF-PYRANOSE-ISOMERIZATION-CPD0-2486"],
        ),
        well(
            "S28",
            "beta-D-galactofuranose (sole carbon)",
            "CPD0-2485[e]",
            "carbon",
            "ytfQ; ytfR; ytfT; yjfF",
            "TRANS-RXN0-492",
            "as S27 for beta-Galf -> beta-D-galactopyranose",
            add=["GALF-PYRANOSE-ISOMERIZATION-CPD0-2485"],
        ),
    ]

    # Existence checks against the checkpoint network
    def split(v):
        return [x.strip() for x in v.split(";") if x.strip()]

    new_mets = {f"{k}[c]" for k in NEW_METABOLITES}
    for r in rows:
        for x in (
            split(r["matched_species_id"])
            + split(r["extra_remove"])
            + split(r["new_exchange_molecules"])
        ):
            assert x in mets or x in new_mets, (r["well"], x)
        for x in split(r["remove_reaction"]):
            assert x in rxns, (r["well"], x)
        for x in split(r["target_reactions"]):
            assert any(n == x or n.startswith(x) for n in rxns), (r["well"], x)
        for st in json.loads(r["add_reaction_json"] or "{}").values():
            for x in st:
                assert x in mets or x in new_mets, (r["well"], x)

    old = pd.read_csv(args.mapping_csv, dtype=str).fillna("")
    new = pd.DataFrame(rows)[old.columns]
    kept = old[~old.well.isin(new.well)]
    out = pd.concat([kept, new], ignore_index=True)
    out.to_csv(args.mapping_csv, index=False)
    print(f"{args.mapping_csv}: {len(kept)} existing + {len(new)} new wells")


if __name__ == "__main__":
    main()
