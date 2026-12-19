#! /usr/bin/env python

"""
Updates the version of uv used everywhere in the repository:

- ``version`` of every ``astral-sh/setup-uv`` step in ``.github/workflows``
- the base image digest in ``runscripts/container/Dockerfile`` and
  ``runscripts/container/Singularity`` (``ghcr.io/astral-sh/uv:<version>-debian-slim``)

Optionally also pins a new Python version in ``pyproject.toml`` and
regenerates ``uv.lock`` with the new uv. When regenerating the lock, package
versions uploaded in the last ``--package-min-age-days`` days (default 7) are
excluded through uv's ``--exclude-newer``, mirroring the age gate used to pick
the uv version. The gate only limits which new versions are adopted: a package
already locked at a newer version (for example, a security fix applied by the
pip-audit workflow, which has no age gate) is held at that version rather than
downgraded.

Only the Python standard library is required (``certifi`` is used for HTTPS
certificates when installed, as it is in the project environment). The image
digest is looked up through the GitHub Container Registry API, so Docker is
not required.

Examples::

    # Newest uv release that is at least 7 days old (the default)
    uv run runscripts/update_uv.py

    # A specific uv version, newest Python 3.14 patch, and re-lock
    uv run runscripts/update_uv.py --uv 0.13.15 --python latest --lock

    # Upgrade all packages, but only to versions at least 14 days old
    uv run runscripts/update_uv.py --upgrade --package-min-age-days 14

    # Upgrade all packages to their newest versions (no age gate)
    uv run runscripts/update_uv.py --upgrade --package-min-age-days 0

    # Show what would change without writing anything
    uv run runscripts/update_uv.py --dry-run

See doc/ci.rst for details.
"""

import argparse
import datetime
import json
import os
import re
import ssl
import subprocess
import sys
import tomllib
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOWS_DIR = os.path.join(ROOT, ".github", "workflows")
CONTAINER_FILES = [
    os.path.join(ROOT, "runscripts", "container", "Dockerfile"),
    os.path.join(ROOT, "runscripts", "container", "Singularity"),
]
PYPROJECT = os.path.join(ROOT, "pyproject.toml")
LOCKFILE = os.path.join(ROOT, "uv.lock")

RELEASES_URL = "https://api.github.com/repos/astral-sh/uv/releases?per_page=30"
GHCR_TOKEN_URL = "https://ghcr.io/token?scope=repository:astral-sh/uv:pull"
GHCR_MANIFEST_URL = "https://ghcr.io/v2/astral-sh/uv/manifests/{tag}"
IMAGE_TAG = "{version}-debian-slim"
# Multi-architecture image index, so the digest works on amd64 and arm64
MANIFEST_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json"
)

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
# Matched line by line (see set_setup_uv_version) to keep the patterns
# linear-time: a single multiline regex here is prone to catastrophic
# backtracking
SETUP_UV_USES_RE = re.compile(r"^([ \t]*)(?:- )?uses:[ \t]*astral-sh/setup-uv@")
SETUP_UV_VERSION_RE = re.compile(r'^([ \t]+version:[ \t]*)"\d+\.\d+\.\d+"')
IMAGE_RE = re.compile(r"(ghcr\.io/astral-sh/uv)(?:@sha256:[0-9a-f]{64}|:\S+)")
REQUIRES_PYTHON_RE = re.compile(r'^requires-python = "==([\d.]+)"$', re.MULTILINE)


def ssl_context() -> ssl.SSLContext:
    # Some Python installs (e.g. python.org builds on macOS) ship without CA
    # certificates, so prefer certifi's bundle when it is available
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL_CONTEXT = ssl_context()


def fetch(url: str, headers: dict[str, str] | None = None, method: str = "GET"):
    request = urllib.request.Request(url, headers=headers or {}, method=method)
    return urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT)


def age_cutoff(min_age_days: int) -> datetime.datetime:
    """The moment min_age_days ago (timezone-aware, UTC)."""
    return datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        days=min_age_days
    )


def format_timestamp(moment: datetime.datetime) -> str:
    """UTC timestamp (RFC 3339, whole seconds) as accepted by uv."""
    return moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def latest_uv_version(min_age_days: int) -> str:
    """Newest non-prerelease uv version published at least min_age_days ago."""
    with fetch(RELEASES_URL, {"Accept": "application/vnd.github+json"}) as response:
        releases = json.load(response)
    cutoff = age_cutoff(min_age_days)
    for release in releases:
        published = datetime.datetime.fromisoformat(
            release["published_at"].replace("Z", "+00:00")
        )
        if release["prerelease"] or release["draft"] or published > cutoff:
            continue
        if VERSION_RE.match(release["tag_name"]):
            return release["tag_name"]
    sys.exit(f"No uv release found that is at least {min_age_days} days old.")


def image_digest(version: str) -> str:
    """Digest of the multi-arch ghcr.io/astral-sh/uv:<version>-debian-slim image."""
    with fetch(GHCR_TOKEN_URL) as response:
        token = json.load(response)["token"]
    tag = IMAGE_TAG.format(version=version)
    try:
        with fetch(
            GHCR_MANIFEST_URL.format(tag=tag),
            {"Authorization": f"Bearer {token}", "Accept": MANIFEST_ACCEPT},
            method="HEAD",
        ) as response:
            digest = response.headers["Docker-Content-Digest"]
    except urllib.error.HTTPError as e:
        sys.exit(f"Could not find image ghcr.io/astral-sh/uv:{tag} ({e}).")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest or ""):
        sys.exit(f"Unexpected digest for ghcr.io/astral-sh/uv:{tag}: {digest}")
    return digest


def latest_python_patch(uv_version: str, minor: str) -> str:
    """Newest CPython patch release for a minor version known to this uv."""
    result = subprocess.run(
        [
            "uvx",
            "--from",
            f"uv=={uv_version}",
            "uv",
            "python",
            "list",
            minor,
            "--all-versions",
            "--only-downloads",
            "--output-format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    versions = [
        entry["version"]
        for entry in json.loads(result.stdout)
        if entry["implementation"] == "cpython"
        and entry.get("variant", "default") == "default"
        and VERSION_RE.match(entry["version"])
    ]
    if not versions:
        sys.exit(f"uv {uv_version} knows no CPython {minor} releases.")
    return max(versions, key=lambda v: tuple(int(p) for p in v.split(".")))


def held_package_cutoffs(
    lock: dict, cutoff: datetime.datetime
) -> dict[str, datetime.datetime]:
    """Packages in a parsed uv.lock whose locked version is newer than cutoff.

    Maps each such package to a moment just after the last upload of its locked
    files. Passing that to uv's ``--exclude-newer-package`` exempts the package
    from the global cutoff, so re-locking neither downgrades it nor moves it
    past the version already adopted. The global cutoff would otherwise silently
    roll back anything locked after it, such as a security fix applied by the
    pip-audit workflow (which has no age gate) less than a week ago.

    A package locked at several versions (separate resolution forks) is held
    up to its newest upload.
    """
    held: dict[str, datetime.datetime] = {}
    for package in lock.get("package", []):
        artifacts = list(package.get("wheels", []))
        if "sdist" in package:
            artifacts.append(package["sdist"])
        uploads = [
            datetime.datetime.fromisoformat(artifact["upload-time"])
            for artifact in artifacts
            if "upload-time" in artifact
        ]
        if not uploads or max(uploads) <= cutoff:
            continue
        # Round up to a whole second, the precision of our timestamps
        newest = max(uploads).replace(microsecond=0) + datetime.timedelta(seconds=1)
        held[package["name"]] = max(newest, held.get(package["name"], newest))
    return held


def set_setup_uv_version(text: str, version: str) -> str:
    """Set the ``version`` input of every astral-sh/setup-uv step."""
    lines = text.splitlines(keepends=True)
    step_indent = None  # Indent of the current setup-uv `uses:` key
    for i, line in enumerate(lines):
        if m := SETUP_UV_USES_RE.match(line):
            step_indent = len(m.group(1))
            continue
        if step_indent is None or not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent < step_indent or line.lstrip().startswith("- "):
            # Left the setup-uv step without finding a version input
            step_indent = None
        elif m := SETUP_UV_VERSION_RE.match(line):
            lines[i] = f'{m.group(1)}"{version}"{line[m.end() :]}'
            step_indent = None
    return "".join(lines)


def update_file(path: str, new_text: str, dry_run: bool) -> bool:
    with open(path) as f:
        old_text = f.read()
    if old_text == new_text:
        return False
    if not dry_run:
        with open(path, "w") as f:
            f.write(new_text)
    return True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--uv", help="uv version to use (default: newest release old enough)."
    )
    parser.add_argument(
        "--min-age-days",
        type=int,
        default=7,
        help="When picking the newest uv release, skip ones published in the"
        " last N days (default: 7).",
    )
    parser.add_argument(
        "--python",
        help="Also pin requires-python to this version. 'latest' picks the"
        " newest patch of the currently pinned minor version.",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        help="Regenerate uv.lock with the new uv (keeps package versions).",
    )
    parser.add_argument(
        "--upgrade",
        action="store_true",
        help="Regenerate uv.lock and upgrade all packages (implies --lock).",
    )
    parser.add_argument(
        "--package-min-age-days",
        type=int,
        default=7,
        help="When regenerating uv.lock, exclude package versions uploaded in"
        " the last N days via uv's --exclude-newer (default: 7). Packages"
        " already locked at a newer version are kept as they are, never"
        " downgraded. Use 0 to allow the newest versions.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print changes without writing."
    )
    args = parser.parse_args()

    version = args.uv or latest_uv_version(args.min_age_days)
    if not VERSION_RE.match(version):
        sys.exit(f"Invalid uv version: {version}")
    digest = image_digest(version)
    print(f"uv {version}: ghcr.io/astral-sh/uv@{digest}")

    changed = []
    for name in sorted(os.listdir(WORKFLOWS_DIR)):
        if not name.endswith((".yml", ".yaml")):
            continue
        path = os.path.join(WORKFLOWS_DIR, name)
        with open(path) as f:
            text = f.read()
        new_text = set_setup_uv_version(text, version)
        if update_file(path, new_text, args.dry_run):
            changed.append(path)

    for path in CONTAINER_FILES:
        with open(path) as f:
            text = f.read()
        if not IMAGE_RE.search(text):
            sys.exit(f"No ghcr.io/astral-sh/uv image reference found in {path}")
        new_text = IMAGE_RE.sub(lambda m: f"{m.group(1)}@{digest}", text)
        if update_file(path, new_text, args.dry_run):
            changed.append(path)

    if args.python:
        with open(PYPROJECT) as f:
            text = f.read()
        match = REQUIRES_PYTHON_RE.search(text)
        if not match:
            sys.exit('Expected requires-python = "==X.Y.Z" in pyproject.toml')
        python = args.python
        if python == "latest":
            minor = ".".join(match.group(1).split(".")[:2])
            python = latest_python_patch(version, minor)
        if not VERSION_RE.match(python):
            sys.exit(f"Invalid Python version: {python}")
        print(f"Python {match.group(1)} -> {python}")
        new_text = REQUIRES_PYTHON_RE.sub(f'requires-python = "=={python}"', text)
        if update_file(PYPROJECT, new_text, args.dry_run):
            changed.append(PYPROJECT)

    for path in changed:
        print(
            ("Would update " if args.dry_run else "Updated ")
            + os.path.relpath(path, ROOT)
        )
    if not changed:
        print("Everything already uses these versions.")

    if args.package_min_age_days < 0:
        sys.exit("--package-min-age-days must be >= 0")
    if args.lock or args.upgrade:
        uv_lock = ["uvx", "--from", f"uv=={version}", "uv", "lock"]
        command = list(uv_lock)
        if args.upgrade:
            command.append("--upgrade")
        gated = args.package_min_age_days > 0
        if gated:
            cutoff = age_cutoff(args.package_min_age_days)
            command += ["--exclude-newer", format_timestamp(cutoff)]
            held = {}
            if os.path.exists(LOCKFILE):
                with open(LOCKFILE, "rb") as f:
                    held = held_package_cutoffs(tomllib.load(f), cutoff)
            for name, moment in sorted(held.items()):
                command += [
                    "--exclude-newer-package",
                    f"{name}={format_timestamp(moment)}",
                ]
            if held:
                print(
                    f"Keeping {len(held)} package(s) at their locked versions,"
                    f" which are newer than the cutoff: {', '.join(sorted(held))}"
                )
        if args.dry_run:
            if PYPROJECT in changed:
                print(
                    "Skipping lock preview: it would not reflect the pending"
                    " requires-python change."
                )
            else:
                command.append("--dry-run")
                print("Previewing " + " ".join(command), flush=True)
                subprocess.run(command, cwd=ROOT, check=True)
        else:
            print("Running " + " ".join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            if gated:
                # uv records the cutoffs in uv.lock under [options], which
                # makes `uv lock --check` fail because the project does not
                # configure them. A plain re-lock drops them and keeps the
                # locked versions.
                print("Running " + " ".join(uv_lock), flush=True)
                subprocess.run(uv_lock, cwd=ROOT, check=True)

    print(f"\nRemember to update your local uv to match CI: uv self update {version}")


if __name__ == "__main__":
    main()
