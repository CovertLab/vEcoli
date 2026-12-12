"""
Build a summary sheet for the objective_weights_index4656_stability Sherlock
experiment (objective_weights_index4656_stability_20260903-164605): a
deep multi-generation stability test of a single weight combo (candidate 4654)
across the full fraction_kinetic_target range {1.0, 0.8, 0.6, 0.4, 0.1}. Unlike
the other sep_v3 runs, this used many more lineage seeds/generations per
variant (1TB of history data for only 6 variants), to check whether 4654's
short-run behavior (floor baseline, clean ramp under knockdown) holds up over
a much longer run.
"""

import pandas as pd

from build_whole_cell_unmet_need_excel import build_sheet

RAW_CSV = "whole_cell_unmet_need_raw/objective_weights_index4656_stability_20260903-164605.csv"
OUT_XLSX = "whole_cell_unmet_need_idx4656_stability.xlsx"


def main():
    df = pd.read_csv(RAW_CSV)
    sheet = build_sheet(df)
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        sheet.to_excel(writer, sheet_name="idx4656_stability", index=False)
    print(f"{len(sheet)} weight combo(s) -> {OUT_XLSX}")
    print(sheet.to_string())


if __name__ == "__main__":
    main()
