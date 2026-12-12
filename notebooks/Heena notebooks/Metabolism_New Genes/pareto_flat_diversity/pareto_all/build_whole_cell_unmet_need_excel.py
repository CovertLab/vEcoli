"""
Build the whole_cell_unmet_need_v5_v7.xlsx workbook from the raw per-experiment
CSVs pulled from Sherlock (each row = one variant, with lambda_* weights,
fraction_kinetic_target, and top1/top2/top3 metabolite + mean_abs_unmet).
One sheet per experiment; one row per distinct weight combo, with
top{1,2,3}_metabolite_<frac> / top{1,2,3}_unmet_<frac> column pairs per fraction
level -- top2/top3 are included (not just top1) so a specific metabolite's value
can be reconstructed even on rows where it isn't the single worst one, avoiding
survivorship bias when analyzing e.g. "what predicts C6[p]'s unmet need" across
the full weight space rather than just the subset where it happens to be top1.
"""

import glob
import os

import pandas as pd

RAW_DIR = "/Users/heenasaqib/dev/vEcoli/notebooks/Heena notebooks/Metabolism_New Genes/pareto_all/whole_cell_unmet_need_raw"
OUT_XLSX = "/Users/heenasaqib/dev/vEcoli/notebooks/Heena notebooks/Metabolism_New Genes/pareto_all/whole_cell_unmet_need_v5_v7.xlsx"

WEIGHT_COLS = ["lambda_hom", "lambda_kin", "lambda_eff", "lambda_sec", "lambda_div"]

SHEET_NAMES = {
    "relationship_v5_1_20260807-165321": "v5_1",
    "relationship_v5_2_20260807-165441": "v5_2",
    "relationship_v5_3_20260807-165457": "v5_3",
    "relationship_v5_4_20260807-165509": "v5_4",
    "relationship_v7_20260812-211700": "v7",
    "relationship_v7_high_toya_20260810-233044": "v7_high_toya",
    "sherlock_relationship_kd_20260731-152237": "relationship_kd",
}


def build_sheet(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["label"] != "baseline"].copy()
    df["weight_combo"] = df[WEIGHT_COLS].apply(
        lambda r: tuple(round(v, 10) for v in r), axis=1
    )
    fractions = sorted(df["fraction_kinetic_target"].dropna().unique(), reverse=True)

    rows = []
    for combo, g in df.groupby("weight_combo"):
        row = dict(zip(WEIGHT_COLS, combo))
        for frac in fractions:
            sub = g[g["fraction_kinetic_target"] == frac]
            if sub.empty:
                for i in (1, 2, 3):
                    row[f"top{i}_metabolite_{frac}"] = None
                    row[f"top{i}_unmet_{frac}"] = None
                continue
            r = sub.iloc[0]
            for i in (1, 2, 3):
                row[f"top{i}_metabolite_{frac}"] = r.get(f"top{i}_metabolite")
                row[f"top{i}_unmet_{frac}"] = r.get(f"top{i}_mean_abs_unmet")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("lambda_hom").reset_index(drop=True)


def main():
    csv_paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.csv")))
    if not csv_paths:
        print(f"No CSVs found in {RAW_DIR}")
        return

    written = []
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        for path in csv_paths:
            exp_id = os.path.splitext(os.path.basename(path))[0]
            sheet_name = SHEET_NAMES.get(exp_id, exp_id[:31])
            df = pd.read_csv(path)
            sheet = build_sheet(df)
            sheet.to_excel(writer, sheet_name=sheet_name, index=False)
            written.append((exp_id, sheet_name, len(sheet)))
            print(f"{exp_id}: {len(sheet)} weight combos -> sheet '{sheet_name}'")

    print(f"\nWrote workbook: {OUT_XLSX}")
    return written


if __name__ == "__main__":
    main()
