"""
This Python script is here to estimate cell growth rate from metabolism
LP solution. This is to have a more concrete estimation of growth from wc-FBA
instead of relying on just homeostatic objective value comparison across different phenotypic arrays
"""

from __future__ import annotations

from pathlib import Path
import dill
import pandas as pd
import numpy as np


timeseries_sim_path = Path(
    "/Users/heenasaqib/dev/vEcoli/out/objective_weight/basal/homeostatic_only_2000_2026-01-09"
)


def load_sim(
    folder_path: str,
):
    """This function is meant to load an output of a simulation in timeseries form.
    Note: This is not designed for parquet output format.

    """
    # --- Load Sim ---
    folder_path = Path(folder_path)
    output = np.load(folder_path / "0_output.npy", allow_pickle=True).item()
    output = output["agents"]["0"]

    fba = output["listeners"]["fba_results"]
    bulk = pd.DataFrame(output["bulk"])
    with open(folder_path / "agent_steps.pkl", "rb") as f:
        agent = dill.load(f)

    metabolism = agent["ecoli-metabolism-redux-classic"]
    return fba, bulk, metabolism, output


def main() -> None:
    # Load a timeseries simulation output
    fba, bulk, metabolism, output = load_sim(timeseries_sim_path)

    doubling_time = metabolism.nutrient_to_doubling_time["minimal"]
    metabolism.getBiomassAsConcentrations(doubling_time)


if __name__ == "__main__":
    main()
