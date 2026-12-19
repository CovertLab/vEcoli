#! /usr/bin/env python

"""
Pulls the latest versions of the raw data files that are sourced from
BioCyc/EcoCyc from their webservices server and updates the local versions of
the files under reconstruction/ecoli/flat.

BioCyc web services require an authenticated session with a BioCyc account.
Credentials are read from environment variables so that they never need to be
written into this file:

    BIOCYC_EMAIL / BIOCYC_PASSWORD
        BioCyc account used to log in to websvc.biocyc.org (default server).
    BIOCYC_PREVIEW_USER / BIOCYC_PREVIEW_PASSWORD
        HTTP basic auth credentials for the SRI preview server (--preview).

See doc/ecocyc.rst for the full update procedure.
"""

import argparse
import os
import re
import sys
import time

import requests  # type: ignore[import-untyped]

from wholecell.utils.filepath import ROOT_PATH

BASE_URL = "https://websvc.biocyc.org"
BASE_URL_PREVIEW = "https://brg-preview.ai.sri.com"
LOGIN_PATH = "/credentials/login/"
FILE_PATH = "/wc-get?type="
# The preview server hosts several organisms and needs the org ID
FILE_PATH_PREVIEW = "/wc-get?orgid=ECOLI&type="
BIOCYC_FILE_IDS = [
    "complexation_reactions",
    "dna_sites",
    "equilibrium_reactions",
    "genes",
    "metabolic_reactions",
    "metabolites",
    "proteins",
    "rnas",
    "transcription_units",
    "trna_charging_reactions",
    "gene_fragments",
]
FLAT_DIR = os.path.join(ROOT_PATH, "reconstruction", "ecoli", "flat")
REQUEST_TIMEOUT = 300  # seconds; metabolic_reactions can take a while
VERSION_PATTERN = re.compile(r"^# Version: (.+)$", re.MULTILINE)


def get_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"Environment variable {name} must be set (see doc/ecocyc.rst).")
    return value


def make_session(preview: bool) -> requests.Session:
    """Creates a requests session authenticated for the chosen server."""
    session = requests.Session()
    if preview:
        session.auth = (
            get_env("BIOCYC_PREVIEW_USER"),
            get_env("BIOCYC_PREVIEW_PASSWORD"),
        )
    else:
        response = session.post(
            BASE_URL + LOGIN_PATH,
            data={
                "email": get_env("BIOCYC_EMAIL"),
                "password": get_env("BIOCYC_PASSWORD"),
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    return session


def validate(file_id: str, text: str) -> str:
    """
    Checks that a download is an EcoCyc flat file rather than, e.g., an HTML
    login or bot-check page, and returns its EcoCyc version.
    """
    if "# Database: EcoCyc" not in text[:1000]:
        snippet = text[:300].replace("\n", " ")
        raise ValueError(
            f"Response for {file_id} is not an EcoCyc flat file. This usually"
            f" means the request was not authenticated. Start of response: {snippet}"
        )
    match = VERSION_PATTERN.search(text[:1000])
    return match.group(1).strip() if match else "unknown"


def update_biocyc_files(preview: bool = False) -> None:
    base_url = BASE_URL_PREVIEW if preview else BASE_URL
    file_path = FILE_PATH_PREVIEW if preview else FILE_PATH
    session = make_session(preview)

    # Download and validate every file before writing any of them so that a
    # failure part way through never leaves the flat files in a mixed state.
    file_id_to_text = {}
    versions = set()
    for file_id in BIOCYC_FILE_IDS:
        print(f"Downloading {file_id}...")
        response = session.get(base_url + file_path + file_id, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        versions.add(validate(file_id, response.text))
        file_id_to_text[file_id] = response.text
        time.sleep(1)

    if len(versions) > 1:
        raise ValueError(f"Downloaded files span multiple EcoCyc versions: {versions}")

    for file_id, text in file_id_to_text.items():
        with open(os.path.join(FLAT_DIR, file_id + ".tsv"), "w") as f:
            f.write(text)
    print(f"Updated {len(file_id_to_text)} files to EcoCyc {versions.pop()}.")


def parse_args():
    """
    Parses command line arguments.

    Returns:
        argparse.Namespace object: parsed arguments and values
    """
    parser = argparse.ArgumentParser(
        description="Script to import latest versions of EcoCyc-sourced flat"
        " files from EcoCyc servers"
    )

    parser.add_argument(
        "--preview", action="store_true", help="Import files from the preview server."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    update_biocyc_files(preview=args.preview)
