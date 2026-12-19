"""Tests for the package age gate logic in update_uv.py."""

import datetime
import tomllib

from runscripts.update_uv import format_timestamp, held_package_cutoffs

CUTOFF = datetime.datetime(2026, 12, 11, 12, 0, 0, tzinfo=datetime.timezone.utc)

# Trimmed uv.lock excerpt (uv records an upload time for every file)
LOCK = tomllib.loads(
    """
version = 1

[[package]]
name = "old"
version = "1.0.0"
sdist = { url = "https://example.com/old.tar.gz", upload-time = "2026-11-01T00:00:00.000Z" }
wheels = [
    { url = "https://example.com/old.whl", upload-time = "2026-11-01T00:00:01.000Z" },
]

[[package]]
name = "fresh"
version = "2.0.1"
sdist = { url = "https://example.com/fresh.tar.gz", upload-time = "2026-12-10T00:00:00.000Z" }
wheels = [
    { url = "https://example.com/a.whl", upload-time = "2026-12-12T08:30:15.250Z" },
    { url = "https://example.com/b.whl", upload-time = "2026-12-12T08:31:45.750Z" },
]

[[package]]
name = "boundary"
version = "3.0.0"
wheels = [
    { url = "https://example.com/boundary.whl", upload-time = "2026-12-11T12:00:00.000Z" },
]

[[package]]
name = "forked"
version = "1.0.0"
resolution-markers = ["sys_platform == 'win32'"]
wheels = [
    { url = "https://example.com/forked-1.whl", upload-time = "2026-10-01T00:00:00.000Z" },
]

[[package]]
name = "forked"
version = "1.1.0"
resolution-markers = ["sys_platform != 'win32'"]
wheels = [
    { url = "https://example.com/forked-2.whl", upload-time = "2026-12-15T00:00:00.500Z" },
]

[[package]]
name = "vecoli"
version = "0.0.1"
source = { editable = "." }
"""
)


def test_held_packages_are_newer_than_cutoff():
    held = held_package_cutoffs(LOCK, CUTOFF)
    # Packages uploaded before (or exactly at) the cutoff are not held, and
    # neither are packages without upload times (the project itself)
    assert set(held) == {"fresh", "forked"}


def test_held_cutoff_covers_newest_upload():
    held = held_package_cutoffs(LOCK, CUTOFF)
    # Rounded up to the next whole second so the locked files stay eligible
    assert format_timestamp(held["fresh"]) == "2026-12-12T08:31:46Z"
    # Newest of the forks wins
    assert format_timestamp(held["forked"]) == "2026-12-15T00:00:01Z"


def test_held_cutoff_never_excludes_locked_files():
    for package in LOCK["package"]:
        uploads = [
            datetime.datetime.fromisoformat(artifact["upload-time"])
            for artifact in package.get("wheels", [])
        ]
        held = held_package_cutoffs({"package": [package]}, CUTOFF)
        if package["name"] in held:
            assert all(upload < held[package["name"]] for upload in uploads)


def test_no_packages_held_with_empty_lock():
    assert held_package_cutoffs({}, CUTOFF) == {}
