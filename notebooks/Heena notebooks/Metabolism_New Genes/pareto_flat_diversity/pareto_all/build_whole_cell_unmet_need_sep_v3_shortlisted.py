"""
Build a summary sheet for the sep_v3_relationship_shortlisted Sherlock experiment
(sep_v3_relationship_shortlisted_20260903-160405: a further-shortlisted set of
weight combos from sep_v3, run across the full fraction_kinetic_target range
{1.0, 0.8, 0.6, 0.4, 0.1}).

Reuses build_whole_cell_unmet_need_excel.py's build_sheet(). 8/121 raw rows have
no top1/2/3 data (likely failed sim variants) -- flagged explicitly below rather
than silently dropped.
"""

import pandas as pd

from build_whole_cell_unmet_need_excel import build_sheet

RAW_CSV = (
    "whole_cell_unmet_need_raw/sep_v3_relationship_shortlisted_20260903-160405.csv"
)
OUT_XLSX = "whole_cell_unmet_need_sep_v3_shortlisted.xlsx"


def main():
    df = pd.read_csv(RAW_CSV)
    n_missing = df["top1_metabolite"].isna().sum()
    print(
        f"{n_missing}/{len(df)} raw rows have no top1/2/3 data (likely failed sim variants):"
    )
    print(
        df.loc[
            df["top1_metabolite"].isna(), ["variant", "fraction_kinetic_target"]
        ].to_string(index=False)
    )

    sheet = build_sheet(df)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        sheet.to_excel(writer, sheet_name="sep_v3_shortlisted", index=False)
    print(f"\n{len(sheet)} weight combos -> {OUT_XLSX}")

    frac_cols = [c for c in sheet.columns if c.startswith("top1_unmet_")]
    print("\ntop1_unmet by fraction level (describe):")
    print(sheet[frac_cols].describe())

    print("\ntop1_metabolite value counts by fraction level:")
    for c in [c for c in sheet.columns if c.startswith("top1_metabolite_")]:
        print(f"-- {c} --")
        print(sheet[c].value_counts(dropna=False))

    sheet["delta_top1_unmet_0.1_vs_1.0"] = (
        sheet["top1_unmet_0.1"] - sheet["top1_unmet_1.0"]
    )
    print("\nAll candidates sorted by delta_top1_unmet (0.1 vs 1.0):")
    print(
        sheet[
            [
                "lambda_hom",
                "lambda_kin",
                "lambda_eff",
                "lambda_sec",
                "lambda_div",
                "top1_metabolite_1.0",
                "top1_unmet_1.0",
                "top1_metabolite_0.8",
                "top1_unmet_0.8",
                "top1_metabolite_0.6",
                "top1_unmet_0.6",
                "top1_metabolite_0.4",
                "top1_unmet_0.4",
                "top1_metabolite_0.1",
                "top1_unmet_0.1",
                "delta_top1_unmet_0.1_vs_1.0",
            ]
        ]
        .sort_values("delta_top1_unmet_0.1_vs_1.0", ascending=False)
        .to_string()
    )


if __name__ == "__main__":
    main()
