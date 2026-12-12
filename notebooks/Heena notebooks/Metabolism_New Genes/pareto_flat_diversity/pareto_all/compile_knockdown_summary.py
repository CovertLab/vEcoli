"""Compile knockdown_delta_summary.csv from all pareto weight sweep rounds
into a single combined CSV, with a `source` column identifying the round.
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

# label -> (results dir, knockdown-retest subdir name)
# v7 has two rescreen shortlists (low/high toya threshold), each with its own
# knockdown retest subdir, so both are logged as distinct sources.
SOURCES = {
    "jul": ("pareto_results_jul_10000samples", "knockdown_v2"),
    "v1": ("pareto_results_relationship_v1_10000samples", "knockdown_v2"),
    "v2": ("pareto_results_relationship_v2_10000samples", "knockdown_v2"),
    "v3": ("pareto_results_relationship_v3_10000samples", "knockdown_v2"),
    "v4": ("pareto_results_relationship_v4_10000samples", "knockdown_v2"),
    "v5": ("pareto_results_relationship_v5_10000samples", "knockdown_v2"),
    "v6": ("pareto_results_relationship_v6_10000samples", "knockdown_v2"),
    "v7_low_toya": (
        "pareto_results_relationship_v7_10000samples",
        "knockdown_low_toya",
    ),
    "v7_high_toya": (
        "pareto_results_relationship_v7_10000samples",
        "knockdown_high_toya",
    ),
}

OUTPUT_DIR = BASE_DIR / "pareto_all"
OUTPUT_FILE = OUTPUT_DIR / "knockdown_delta_summary_compiled.csv"


def main():
    dfs = []
    row_counts = {}
    for label, (dirname, kd_dirname) in SOURCES.items():
        csv_path = BASE_DIR / dirname / kd_dirname / "knockdown_delta_summary.csv"
        df = pd.read_csv(csv_path)
        df["source"] = label
        row_counts[label] = len(df)
        dfs.append(df)

    combined = pd.concat(dfs, axis=0, join="outer", ignore_index=True, sort=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    expected_total = sum(row_counts.values())
    actual_total = len(combined)

    print("Row counts per source:")
    for label, count in row_counts.items():
        print(f"  {label}: {count}")
    print(f"Sum of source row counts: {expected_total}")
    print(f"Combined file row count: {actual_total}")
    print(f"Sanity check passed: {expected_total == actual_total}")
    print("\nvalue_counts() on combined source column:")
    print(combined["source"].value_counts())
    print(f"\nOutput written to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
