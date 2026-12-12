"""
Build a summary sheet for the sep_v3 Sherlock experiment
(sep_v3_relationship_20260902-163135: 1000 best_of_best weight combos from the
sep_v3 dataset, run at fraction_kinetic_target in {1.0, 0.8} only so far).

Reuses build_whole_cell_unmet_need_excel.py's build_sheet() (one row per weight
combo, top{1,2,3}_metabolite_<frac> / top{1,2,3}_unmet_<frac> column pairs per
fraction level) against just this one raw CSV, kept separate from
whole_cell_unmet_need_v5_v7.xlsx since this is a different sweep round.
"""

import pandas as pd

from build_whole_cell_unmet_need_excel import build_sheet

RAW_CSV = "whole_cell_unmet_need_raw/sep_v3_relationship_20260902-163135.csv"
OUT_XLSX = "whole_cell_unmet_need_sep_v3.xlsx"


def main():
    df = pd.read_csv(RAW_CSV)
    sheet = build_sheet(df)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        sheet.to_excel(writer, sheet_name="sep_v3", index=False)
    print(f"{len(sheet)} weight combos -> {OUT_XLSX}")

    # Quick console check: homeostatic unmet need at 1.0 vs 0.8.
    print("\ntop1_unmet_1.0 summary:")
    print(sheet["top1_unmet_1.0"].describe())
    print("\ntop1_metabolite_1.0 value counts:")
    print(sheet["top1_metabolite_1.0"].value_counts())

    print("\ntop1_unmet_0.8 summary:")
    print(sheet["top1_unmet_0.8"].describe())
    print("\ntop1_metabolite_0.8 value counts:")
    print(sheet["top1_metabolite_0.8"].value_counts())

    sheet["delta_top1_unmet"] = sheet["top1_unmet_0.8"] - sheet["top1_unmet_1.0"]
    n_floor_at_1_0 = (sheet["top1_unmet_1.0"] < 20).sum()
    n_responsive = (
        (sheet["top1_unmet_1.0"] < 20) & (sheet["delta_top1_unmet"] > 20)
    ).sum()
    print(
        f"\n{n_floor_at_1_0}/{len(sheet)} candidates have a low (<20) top1_unmet at fraction=1.0"
    )
    print(
        f"{n_responsive}/{len(sheet)} candidates are low at 1.0 AND show a real jump (>20) at 0.8"
    )

    top_responsive = sheet[(sheet["top1_unmet_1.0"] < 20)].sort_values(
        "delta_top1_unmet", ascending=False
    )
    print(
        "\nTop 15 by delta_top1_unmet (restricted to low-baseline-at-1.0 candidates):"
    )
    print(
        top_responsive[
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
                "delta_top1_unmet",
            ]
        ]
        .head(15)
        .to_string()
    )


if __name__ == "__main__":
    main()
