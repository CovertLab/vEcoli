#! /usr/bin/env python

"""
Finds hard-coded bulk molecule IDs (e.g. ``"CPLX0-7717[i]"``) in code,
configs, and the column headers of CSV/TSV data files that do not exist in a
given sim_data. Run this after updating the
EcoCyc flat files and re-running the ParCa to catch molecules that were
renamed, removed, or moved to a different compartment.

If a second (reference) sim_data is given, only IDs that existed in the
reference are reported, which filters out stale IDs that were already broken.

See doc/ecocyc.rst for the full update procedure.
"""

import argparse
import pickle
import re
import subprocess

from wholecell.utils.filepath import ROOT_PATH

SEARCH_PATHS = [
    "data",
    "ecoli",
    "configs",
    "reconstruction/ecoli/dataclasses",
    "runscripts",
    "wholecell",
]
ID_PATTERN = re.compile(r"[\"']([A-Za-z0-9][A-Za-z0-9_\-+.]*\[[a-z]\])[\"']")
# Unquoted IDs, used for CSV/TSV column headers
HEADER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-+.]*\[[a-z]\]$")


def find_ids(path: str, line_number: int, line: str) -> list[str]:
    """Returns the molecule IDs referenced on one line of a file."""
    if path.endswith((".csv", ".tsv")):
        # Only column headers name molecules in tabular data files
        if line_number != 1:
            return []
        fields = re.split(r"[,\t]", line.lstrip("\ufeff").strip())
        return [
            f.strip("\"'") for f in fields if HEADER_ID_PATTERN.match(f.strip("\"'"))
        ]
    return ID_PATTERN.findall(line)


def load_bulk_ids(sim_data_path: str) -> set[str]:
    with open(sim_data_path, "rb") as f:
        sim_data = pickle.load(f)
    return set(sim_data.internal_state.bulk_molecules.bulk_data["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_data", help="Path to the new simData.cPickle.")
    parser.add_argument(
        "reference_sim_data",
        nargs="?",
        help="Optional path to a simData.cPickle built before the update.",
    )
    args = parser.parse_args()

    bulk_ids = load_bulk_ids(args.sim_data)
    reference_ids = (
        load_bulk_ids(args.reference_sim_data) if args.reference_sim_data else None
    )
    base_ids = {mol_id.rsplit("[", 1)[0]: mol_id for mol_id in bulk_ids}

    files = subprocess.run(
        ["git", "ls-files", *SEARCH_PATHS],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT_PATH,
    ).stdout.split()

    n_missing = 0
    for path in files:
        if not path.endswith((".py", ".json", ".csv", ".tsv")):
            continue
        # Code is only checked outside data/, tabular files only inside it
        if path.startswith("data/") != path.endswith((".csv", ".tsv")):
            continue
        with open(f"{ROOT_PATH}/{path}", errors="ignore") as f:
            for line_number, line in enumerate(f, 1):
                if path.endswith((".csv", ".tsv")) and line_number > 1:
                    break
                for mol_id in sorted(set(find_ids(path, line_number, line))):
                    if mol_id in bulk_ids:
                        continue
                    if reference_ids is not None and mol_id not in reference_ids:
                        continue
                    n_missing += 1
                    # Suggest the new compartment if only the tag changed
                    hint = ""
                    new_id = base_ids.get(mol_id.rsplit("[", 1)[0])
                    if new_id:
                        hint = f" (now {new_id}?)"
                    print(f"{path}:{line_number}: {mol_id}{hint}")

    print(f"{n_missing} missing molecule ID reference(s) found.")


if __name__ == "__main__":
    main()
