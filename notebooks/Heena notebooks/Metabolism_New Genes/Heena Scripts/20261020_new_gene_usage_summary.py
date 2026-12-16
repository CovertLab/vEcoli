"""Per-new-gene usage summary: basal, diversity and phenotype arrays, checked
against the gene triage spreadsheet.

For each of the ~307 new metabolic genes:
    - catalysts it encodes and the FBA / base reactions they catalyze (model),
    - whether it carries flux in the whole-cell baseline (diversity run,
      variant 0), with the diversity term (variant 1), and in any phenotype
      array well (homeostatic-only, stoichiometry-adjusted run),
    - how often: "used in all / only one / no <timesteps|wells>" or "other",
    - which phenotype wells activate it, and which supplementary wells (the
      conditions added beyond the Biolog plates, compound_mapping_supplementary.csv,
      run by 20261027_run_supplementary_conditions.py with the plate weights),
and compares that with the triage spreadsheet (difficulty colour, Fixed flag,
reason, solution, condition, enzyme and reaction lists). Triage rows that name
a condition (e.g. "-GLC, + D-GLUCARATE") are checked against the plates:
    confirmed                       the named compound's well(s) activate the gene
    on plates, gene not active      the compound is on a plate but the gene has no flux there
    compound not on plates          needs a carbon source outside the PM plates

"Used" means any nonzero flux (whole-cell fluxes are whole molecules per step).

used_phenotypic_array:
    PM        flux in at least one of the 384 plate wells
    PM+supp   no plate flux, but flux once the supplementary wells are added
    False     neither
supp_usage / supp_wells_active / supp_conditions describe the supplementary wells
for every gene (also for PM genes that a supplementary well activates too).
With --supplementary-div-run-name, the same wells solved with the diversity term
(--weights pareto in 20261027_run_supplementary_conditions.py) add
used_supp_diversity / supp_div_usage / supp_div_wells_active / supp_div_conditions,
and used_supp_diversity counts towards used_any (like the whole-cell diversity run).
--carry-columns-from copies columns that other scripts add (e.g. the has_DEM /
dem_* columns) from an existing summary, matched on gene_id.

Hand notes live in a small CSV (--notes-csv, columns gene_id, gene_name, notes)
and are merged into a final "notes" column, so they survive regeneration.

Usage:
    uvenv "notebooks/Heena notebooks/Metabolism_New Genes/Heena Scripts/20261020_new_gene_usage_summary.py"
"""

import argparse
import ast
import pickle
import re
from pathlib import Path

import duckdb
import numpy as np
import openpyxl
import pandas as pd

from ecoli.analysis.new_gene_flux_usage import (
    categorize_condition_coverage,
    compute_has_flux_fraction,
    load_gene_to_base_reactions,
    strip_catalyst_tags,
)
from ecoli.library.parquet_emitter import (
    dataset_sql,
    field_metadata,
    ndlist_to_ndarray,
    read_stacked_columns,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    SCRIPT_DIR.parent
)  # data (compound_mapping*, out/, pareto_*/) is one level up
REPO_ROOT = SCRIPT_DIR.parents[3]
DEFAULT_TRIAGE = Path.home() / "Downloads" / "gene_usage_fix_all_Aug28.xlsx"
DEFAULT_DIVERSITY_RUN = (
    REPO_ROOT
    / "out/objective_weight_parquet/enzymatic_div/v3_feasible_best_hom_toya_kin_baseline_20261015-212148"
)
DEFAULT_PM_DIR = DATA_DIR / "out" / "phenotypic_arrays" / "data"
DEFAULT_PM_RUN = "new_hom_only_S_adj"
DEFAULT_SUPP_RUN = "supp_dec15_plate_weights"
DEFAULT_NOTES = DATA_DIR / "out" / "new_gene_notes.csv"
DEFAULT_ANNOTATION = DATA_DIR / "new_metabolic_gene_annotation.csv"
DEFAULT_OUT_DIR = DATA_DIR / "out"

# Colour Code sheet legend: fill of column A -> meaning; Gene Triage rows carry
# the same fill on the gene-name column (B).
TRIAGE_COLUMN_WITH_FILL = 2


def _fill_key(cell):
    fill = cell.fill
    if fill is None or fill.fill_type is None:
        return None
    c = fill.fgColor
    value = c.rgb if c.type == "rgb" else c.theme if c.type == "theme" else c.indexed
    return (c.type, value, round(c.tint or 0, 3))


def _fill_label(key):
    if key is None:
        return "no colour"
    kind, value, tint = key
    return f"{kind} {value}" + (f" tint {tint:g}" if tint else "")


def load_triage(path):
    """Gene Triage rows (one per gene id) with the difficulty colour decoded and
    the Sheet1 'Fixed' flag joined by gene name."""
    triage = pd.read_excel(path, "Gene Triage")
    wb = openpyxl.load_workbook(path)
    legend = {}
    for row in wb["Color Code"].iter_rows(min_row=1, max_row=20):
        key = _fill_key(row[0])
        text = row[1].value if len(row) > 1 else None
        if key is not None and text:
            legend[key] = str(text).strip()
    ws = wb["Gene Triage"]
    difficulty = []
    for r in range(2, ws.max_row + 1):
        key = _fill_key(ws.cell(r, TRIAGE_COLUMN_WITH_FILL))
        difficulty.append(legend.get(key, f"not in legend ({_fill_label(key)})"))
    triage["triage_difficulty"] = difficulty[: len(triage)]
    fixed = pd.read_excel(path, "Sheet1").drop_duplicates("Gene name")
    triage = triage.merge(
        fixed.rename(columns={"Fixed": "triage_fixed"}), on="Gene name", how="left"
    )
    triage = triage.dropna(subset=["Gene ID (EcoCyc)"])
    duplicated = triage["Gene ID (EcoCyc)"].duplicated(keep=False)
    if duplicated.any():
        print(
            f"triage: {duplicated.sum()} rows share a gene id; keeping the first of each: "
            f"{sorted(triage.loc[duplicated, 'Gene ID (EcoCyc)'].unique())}"
        )
    return triage.drop_duplicates("Gene ID (EcoCyc)").set_index("Gene ID (EcoCyc)")


def _parse_list(value):
    if pd.isna(value):
        return []
    text = str(value).strip()
    if text.startswith("["):
        try:
            return [str(x) for x in ast.literal_eval(text)]
        except (ValueError, SyntaxError):
            pass
    return [x.strip(" '\"") for x in re.split(r"[;,]", text) if x.strip(" '\"")]


def whole_cell_usage(run_dir, variant, gene_to_base):
    """Per gene: timesteps with nonzero flux through any of its base reactions,
    pooled over every cell of one variant of a whole-cell parquet run."""
    run_dir = Path(run_dir)
    history_sql, config_sql, success_sql = dataset_sql(
        str(run_dir.parent), [run_dir.name]
    )
    conn = duckdb.connect()
    base_ids = list(
        field_metadata(conn, config_sql, "listeners__fba_results__base_reaction_fluxes")
    )
    flux_sql = read_stacked_columns(
        history_sql,
        ["listeners__fba_results__base_reaction_fluxes AS f"],
        remove_first=True,
        success_sql=success_sql,
    )
    rows = conn.sql(f"SELECT f FROM ({flux_sql}) WHERE variant = {variant}").pl()
    fluxes = ndlist_to_ndarray(rows["f"]).astype(np.float32)
    if fluxes.shape[1] == len(base_ids) + 1:
        base_ids = base_ids + ["maintenance_reaction"]
    flux_df = pd.DataFrame(fluxes, columns=base_ids)
    _, _, steps = compute_has_flux_fraction(flux_df, gene_to_base, 0.0)
    return steps, len(flux_df)


def pm_usage(pm_dir, run_name, gene_to_base, epsilon):
    """Per gene: list of phenotype wells (plate, well, compound) with |flux| >
    epsilon. Phenotype-array fluxes are continuous LP values, so solver
    round-off (|v| < 1e-15) has to be cut; real fluxes start around 1e-8."""
    flux = pd.read_parquet(Path(pm_dir) / f"{run_name}_fluxes.parquet")
    results = pd.read_csv(Path(pm_dir) / f"{run_name}.csv").set_index(["plate", "well"])
    wells = {}
    for gene_id, base in gene_to_base.items():
        present = [r for r in base if r in flux.columns]
        if not present:
            wells[gene_id] = []
            continue
        active = flux.index[(flux[present].abs() > epsilon).any(axis=1)]
        wells[gene_id] = [
            (
                plate,
                well,
                str(results.loc[(plate, well), "compound_name"]),
                str(results.loc[(plate, well), "species_id"]),
            )
            for plate, well in active
        ]
    return wells, flux.index.tolist(), results


def _norm(text):
    """Comparable compound name: lower case, no compartment tag, CPD id in
    parentheses, stereo prefix, 'phosphate' -> 'p', or punctuation."""
    text = str(text).lower()
    text = re.sub(r"\[[a-z]\]|\(.*?\)", "", text).strip()
    text = re.sub(r"^(dl|d|l|s|r|alpha|beta|α|β)-", "", text)
    text = text.replace("phosphate", "p")
    return re.sub(r"[^a-z0-9α-ω]", "", text)


def condition_compounds(condition, solution):
    """Compounds a triage row asks to add: '+ X' terms of the condition and
    'use X as (sole) carbon source' in the solution."""
    found = []
    if isinstance(condition, str):
        for match in re.finditer(
            r"\+\s*'?\s*([A-Za-z0-9][A-Za-z0-9\-_,\[\] ]*?)(?=[;:'\"]|$|,\s*[-+]|\s+and\s)",
            condition,
        ):
            found += [x.strip(" '") for x in match.group(1).split(",") if x.strip(" '")]
    if isinstance(solution, str):
        for match in re.finditer(
            r"[Uu]se\s+(.+?)\s+as\s+(?:the\s+)?(?:sole\s+)?carbon source", solution
        ):
            found.append(match.group(1).strip())
    return [c for c in dict.fromkeys(found) if len(_norm(c)) >= 3]


def check_condition(compounds, active_wells, results):
    """Exact (normalized) name/species match of a triage compound to a plate
    well decides "confirmed" / "on plates, gene not active". Without one, a
    plate compound whose name is contained in the triage compound (e.g.
    "keto-D-fructose" -> D-Fructose, but also "...gluconate" -> D-Gluconic
    acid) is only reported as related, to check by hand."""
    if not compounds:
        return "no condition in triage", ""
    plate_names = [
        (f"{plate} {well}", {_norm(row["species_id"]), _norm(row["compound_name"])})
        for (plate, well), row in results.iterrows()
    ]
    exact, partial = {}, {}
    for comp in compounds:
        n = _norm(comp)
        hit = [w for w, names in plate_names if n in names]
        if hit:
            exact[comp] = hit
            continue
        hit = [
            w for w, names in plate_names if any(len(x) >= 6 and x in n for x in names)
        ]
        if hit:
            partial[comp] = hit
    active = {f"{p} {w}" for p, w, _, _ in active_wells}

    def describe(matches):
        return "; ".join(f"{c}: {', '.join(w)}" for c, w in matches.items())

    if exact:
        hits = {w for ws in exact.values() for w in ws} & active
        status = "confirmed" if hits else "on plates, gene not active"
        return status, describe(exact)
    if partial:
        hits = {w for ws in partial.values() for w in ws} & active
        status = "related compound on plates (check)" + (
            ", gene active there" if hits else ", gene not active"
        )
        return status, describe(partial)
    return "compound not on plates", ""


PM, PM_SUPP = "PM", "PM+supp"
# Older summaries wrote True / "Supplementary True"
USED_LABELS = ["True", PM, PM_SUPP, "Supplementary True"]


def _as_used(column):
    """True/False or PM/PM+supp column (bools, or strings after a CSV round
    trip) -> bool, counting supplementary use as used."""
    return column.astype(str).isin(USED_LABELS)


def pm_label(n_plate_wells, n_supp_wells):
    if n_plate_wells:
        return PM
    return PM_SUPP if n_supp_wells else False


def apply_supplementary_usage(summary, gene_wells):
    """Fold a supplementary run's gene table (gene_id, supplementary_condition,
    from 20261027_run_supplementary_conditions.py) into an existing summary:
    plate use becomes "PM", genes active only in a supplementary well become
    "PM+supp", supp_conditions lists the activating wells, and used_any /
    used_any_or_triage_fixed are recomputed. main() computes the same columns
    directly from the supplementary run; this is for folding a run into a
    summary that already exists."""
    summary = summary.copy()
    conditions = gene_wells.set_index("gene_id")["supplementary_condition"]
    summary["supp_conditions"] = summary.gene_id.map(conditions).fillna("")
    on_plates = summary.used_phenotypic_array.astype(str).isin(["True", PM])
    summary["used_phenotypic_array"] = [
        pm_label(int(p), int(c != ""))
        for p, c in zip(on_plates, summary.supp_conditions)
    ]
    used_any = (
        _as_used(summary.used_basal)
        | _as_used(summary.used_diversity)
        | _as_used(summary.used_phenotypic_array)
    )
    summary["used_any"] = used_any
    summary["used_any_or_triage_fixed"] = used_any | _as_used(summary.triage_fixed)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triage-xlsx", type=Path, default=DEFAULT_TRIAGE)
    parser.add_argument("--diversity-run", type=Path, default=DEFAULT_DIVERSITY_RUN)
    parser.add_argument("--basal-variant", type=int, default=0)
    parser.add_argument("--diversity-variant", type=int, default=1)
    parser.add_argument("--pm-dir", type=Path, default=DEFAULT_PM_DIR)
    parser.add_argument("--pm-run-name", default=DEFAULT_PM_RUN)
    parser.add_argument(
        "--pm-epsilon",
        type=float,
        default=1e-12,
        help="|flux| above which a phenotype-array reaction counts as used "
        "(whole-cell fluxes are integer counts, so any nonzero counts there)",
    )
    parser.add_argument("--gene-annotation-csv", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--out-name", default="new_gene_usage_summary.csv")
    parser.add_argument(
        "--supplementary-run-name",
        default=DEFAULT_SUPP_RUN,
        help="Supplementary run in --pm-dir ({name}.csv + {name}_fluxes.parquet from "
        "20261027_run_supplementary_conditions.py); solve it with the same weights as "
        "--pm-run-name. 'none' skips the supplementary wells",
    )
    parser.add_argument(
        "--supplementary-div-run-name",
        default="none",
        help="Supplementary run solved with the diversity term; adds used_supp_diversity "
        "and supp_div_* columns. 'none' (default) skips it",
    )
    parser.add_argument(
        "--carry-columns-from",
        type=Path,
        default=None,
        help="Existing summary CSV whose columns that this script does not compute "
        "(e.g. has_DEM, dem_*) are copied over by gene_id",
    )
    parser.add_argument(
        "--notes-csv",
        type=Path,
        default=DEFAULT_NOTES,
        help="Hand notes (gene_id, gene_name, notes) merged into a 'notes' column; "
        "skipped if the file does not exist",
    )
    args = parser.parse_args()

    # Whole-cell gene -> reaction mapping from the run's own sim_data
    with open(
        args.diversity_run / "variant_sim_data" / f"{args.basal_variant}.cPickle", "rb"
    ) as f:
        metabolism = pickle.load(f).process.metabolism
    catalysts_tagged = metabolism.reaction_catalysts
    fba_to_base = dict(metabolism.reaction_id_to_base_reaction_id)
    genes_df, gene_to_base = load_gene_to_base_reactions(
        args.gene_annotation_csv, strip_catalyst_tags(catalysts_tagged), fba_to_base
    )
    enzyme_to_tagged, enzyme_to_fba = {}, {}
    for rxn, cats in catalysts_tagged.items():
        for cat in cats:
            enzyme_to_tagged.setdefault(cat.split("[")[0], set()).add(cat)
            enzyme_to_fba.setdefault(cat.split("[")[0], set()).add(rxn)
    model_reactions = set(fba_to_base) | set(fba_to_base.values())
    base_to_enzymes = {}
    for rxn in model_reactions:
        cats = catalysts_tagged.get(rxn, ())
        base_to_enzymes.setdefault(fba_to_base.get(rxn, rxn), set()).update(
            c.split("[")[0] for c in cats
        )

    def triage_reaction_status(rxn):
        if rxn not in model_reactions:
            return f"{rxn}: not in model"
        others = sorted(base_to_enzymes.get(rxn, ()))
        if others:
            return f"{rxn}: in model, catalyzed by {', '.join(others)}"
        return f"{rxn}: in model, no catalyst"

    # Phenotype-array mapping from that run's own side-car JSONs
    import json

    with open(args.pm_dir / f"{args.pm_run_name}_reaction_catalysts.json") as f:
        pm_catalysts = json.load(f)
    with open(args.pm_dir / f"{args.pm_run_name}_fba_to_base_reactions.json") as f:
        pm_fba_to_base = json.load(f)
    _, pm_gene_to_base = load_gene_to_base_reactions(
        args.gene_annotation_csv, pm_catalysts, pm_fba_to_base
    )

    print("whole-cell basal (variant %d) ..." % args.basal_variant)
    basal_steps, n_basal = whole_cell_usage(
        args.diversity_run, args.basal_variant, gene_to_base
    )
    print("whole-cell diversity (variant %d) ..." % args.diversity_variant)
    div_steps, n_div = whole_cell_usage(
        args.diversity_run, args.diversity_variant, gene_to_base
    )
    print("phenotype arrays ...")
    pm_wells, all_wells, pm_results = pm_usage(
        args.pm_dir, args.pm_run_name, pm_gene_to_base, args.pm_epsilon
    )
    n_wells = len(all_wells)
    supp_wells, n_supp = {}, 0
    if args.supplementary_run_name.lower() != "none":
        print(f"supplementary wells ({args.supplementary_run_name}) ...")
        supp_wells, supp_all, _ = pm_usage(
            args.pm_dir, args.supplementary_run_name, pm_gene_to_base, args.pm_epsilon
        )
        n_supp = len(supp_all)
    supp_div_wells, n_supp_div = {}, 0
    if args.supplementary_div_run_name.lower() != "none":
        print(f"supplementary wells, diversity ({args.supplementary_div_run_name}) ...")
        supp_div_wells, supp_div_all, _ = pm_usage(
            args.pm_dir,
            args.supplementary_div_run_name,
            pm_gene_to_base,
            args.pm_epsilon,
        )
        n_supp_div = len(supp_div_all)

    triage = load_triage(args.triage_xlsx)
    names = genes_df.set_index("Gene ID (EcoCyc)")["Gene name"].to_dict()
    enzymes_by_gene = genes_df.set_index("Gene ID (EcoCyc)")["Enzyme encoded"].to_dict()

    rows = []
    for gene_id in gene_to_base:
        enzymes = _parse_list(enzymes_by_gene.get(gene_id))
        tagged = sorted({t for e in enzymes for t in enzyme_to_tagged.get(e, ())})
        fba = sorted({r for e in enzymes for r in enzyme_to_fba.get(e, ())})
        base = sorted(gene_to_base[gene_id])
        wells = pm_wells.get(gene_id, [])
        supp = supp_wells.get(gene_id, [])
        supp_div = supp_div_wells.get(gene_id, [])
        tri = triage.loc[gene_id] if gene_id in triage.index else None
        triage_rxns = set(_parse_list(tri["Reactions"])) if tri is not None else set()
        triage_enzymes = (
            set(_parse_list(tri["Enzyme encoded"])) if tri is not None else set()
        )
        compounds = condition_compounds(
            tri["Condition (on top of basal condition)"] if tri is not None else None,
            tri["Solution"] if tri is not None else None,
        )
        cond_status, cond_wells = check_condition(compounds, wells, pm_results)
        used_any = (
            basal_steps[gene_id] > 0
            or div_steps[gene_id] > 0
            or len(wells) + len(supp) > 0
        )
        well_compounds = sorted({c for _, _, c, _ in wells})

        flags = []
        if tri is None:
            flags.append("gene not in triage sheet")
        else:
            if triage_enzymes and triage_enzymes != set(enzymes):
                flags.append("enzyme differs from model annotation")
            if triage_rxns and not triage_rxns <= set(base) | set(fba):
                flags.append(
                    "triage lists reactions the model does not assign to this gene"
                )
            if tri["triage_fixed"] == True and not used_any:  # noqa: E712
                flags.append("triage says fixed but no flux anywhere")
            if tri["triage_fixed"] == False and basal_steps[gene_id] > 0:  # noqa: E712
                flags.append("triage says not fixed but used in basal")
        rows.append(
            {
                "gene_id": gene_id,
                "gene_name": names.get(gene_id),
                "enzymes": "; ".join(enzymes),
                "model_catalysts": "; ".join(tagged),
                "fba_reactions": "; ".join(fba),
                "base_reactions": "; ".join(base),
                "n_base_reactions": len(base),
                "used_basal": basal_steps[gene_id] > 0,
                "basal_usage": categorize_condition_coverage(
                    basal_steps[gene_id], n_basal, noun="timestep"
                ),
                "basal_steps_active": f"{basal_steps[gene_id]}/{n_basal}",
                "used_diversity": div_steps[gene_id] > 0,
                "diversity_usage": categorize_condition_coverage(
                    div_steps[gene_id], n_div, noun="timestep"
                ),
                "diversity_steps_active": f"{div_steps[gene_id]}/{n_div}",
                "used_phenotypic_array": pm_label(len(wells), len(supp)),
                "pm_usage": categorize_condition_coverage(
                    len(wells), n_wells, noun="well"
                ),
                "pm_wells_active": f"{len(wells)}/{n_wells}",
                "pm_compounds_active": "all wells"
                if len(wells) == n_wells
                else "; ".join(well_compounds),
                "supp_usage": categorize_condition_coverage(
                    len(supp), n_supp, noun="supplementary well"
                )
                if n_supp
                else "",
                "supp_wells_active": f"{len(supp)}/{n_supp}" if n_supp else "",
                "supp_conditions": "; ".join(f"{w}: {c}" for _, w, c, _ in supp),
                **(
                    {
                        "used_supp_diversity": len(supp_div) > 0,
                        "supp_div_usage": categorize_condition_coverage(
                            len(supp_div), n_supp_div, noun="supplementary well"
                        ),
                        "supp_div_wells_active": f"{len(supp_div)}/{n_supp_div}",
                        "supp_div_conditions": "; ".join(
                            f"{w}: {c}" for _, w, c, _ in supp_div
                        ),
                    }
                    if n_supp_div
                    else {}
                ),
                "triage_difficulty": tri["triage_difficulty"]
                if tri is not None
                else None,
                "triage_fixed": tri["triage_fixed"] if tri is not None else None,
                "triage_reason": tri["Reason for No Flow"] if tri is not None else None,
                "triage_solution": tri["Solution"] if tri is not None else None,
                "triage_condition": tri["Condition (on top of basal condition)"]
                if tri is not None
                else None,
                "triage_condition_compounds": "; ".join(compounds),
                "pm_condition_check": cond_status,
                "pm_condition_wells": cond_wells,
                "triage_reactions_not_mapped_to_gene": "; ".join(
                    triage_reaction_status(r)
                    for r in sorted(triage_rxns - set(base) - set(fba))
                ),
                "check_flags": "; ".join(flags),
            }
        )
    out = pd.DataFrame(rows)
    pm_rank = out.used_phenotypic_array.astype(str).map({PM: 2, PM_SUPP: 1}).fillna(0)
    out = (
        out.assign(_pm_rank=pm_rank)
        .sort_values(
            ["used_basal", "used_diversity", "_pm_rank", "gene_name"],
            ascending=[False, False, False, True],
        )
        .drop(columns="_pm_rank")
    )
    # Placed right after the phenotype-array and supplementary usage columns
    used_any = out.used_basal | out.used_diversity | _as_used(out.used_phenotypic_array)
    last = "supp_conditions"
    if "used_supp_diversity" in out.columns:
        used_any = used_any | out.used_supp_diversity
        last = "supp_div_conditions"
    at = out.columns.get_loc(last) + 1
    out.insert(at, "used_any", used_any)
    out.insert(
        at + 1,
        "used_any_or_triage_fixed",
        used_any | out.triage_fixed.fillna(False).astype(bool),
    )
    if args.notes_csv is not None and Path(args.notes_csv).exists():
        notes = pd.read_csv(args.notes_csv).dropna(subset=["notes"])
        by_gene = notes.groupby("gene_id")["notes"].agg(" | ".join)
        out["notes"] = out.gene_id.map(by_gene).fillna("")
        print(f"notes: {int((out.notes != '').sum())} genes from {args.notes_csv}")
    if args.carry_columns_from is not None:
        prev = pd.read_csv(args.carry_columns_from).set_index("gene_id")
        extra = [c for c in prev.columns if c not in out.columns]
        for c in extra:
            out[c] = out.gene_id.map(prev[c])
        print(f"carried from {args.carry_columns_from}: {extra}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / args.out_name
    out.to_csv(out_path, index=False)

    print(f"\nwrote {out_path} ({len(out)} genes)")
    print(
        f"basal: {n_basal} timesteps, diversity: {n_div} timesteps, phenotype arrays: "
        f"{n_wells} plate wells + {n_supp} supplementary wells"
    )
    print(
        "  used_phenotypic_array:",
        out.used_phenotypic_array.astype(str).value_counts().to_dict(),
    )
    for col in ["used_basal", "used_diversity", "used_phenotypic_array"] + (
        ["used_supp_diversity"] if "used_supp_diversity" in out.columns else []
    ):
        print(f"  {col}: {int(_as_used(out[col]).sum())}/{len(out)}")
    print("\nusage categories:")
    for col in ["basal_usage", "diversity_usage", "pm_usage"]:
        print(f"  {col}: {out[col].value_counts().to_dict()}")
    only = out[
        _as_used(out.used_phenotypic_array) & ~out.used_basal & ~out.used_diversity
    ]
    print(f"\nused only in phenotype arrays: {len(only)} genes")
    print(
        f"gained with diversity (not basal): {int((out.used_diversity & ~out.used_basal).sum())}; "
        f"lost with diversity: {int((out.used_basal & ~out.used_diversity).sum())}"
    )
    print(
        "\ntriage condition check:", out["pm_condition_check"].value_counts().to_dict()
    )
    flagged = out[out.check_flags != ""]
    print(f"\ngenes with triage disagreements: {len(flagged)}")
    for flag in [
        "enzyme differs",
        "does not assign",
        "fixed but no flux",
        "not fixed but used",
        "not in triage",
    ]:
        print(f"  {flag}: {int(flagged.check_flags.str.contains(flag).sum())}")


if __name__ == "__main__":
    main()
