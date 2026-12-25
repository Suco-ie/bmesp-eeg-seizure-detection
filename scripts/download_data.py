#!/usr/bin/env python3
"""Download and verify the public Kaggle mirror of the EEG dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ARCHIVE = RAW / "epileptic-seizure-recognition.zip"
CSV_NAME = "Epileptic Seizure Recognition.csv"
URL = "https://www.kaggle.com/api/v1/datasets/download/harunshimanto/epileptic-seizure-recognition"
EXPECTED_ARCHIVE_SHA256 = "be694ceeae69166ae07aadd38ca0af593d6c513adbcf7633ff3241f958f661ab"
EXPECTED_CSV_SHA256 = "5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ARCHIVE)
    actual = sha256(ARCHIVE)
    if actual != EXPECTED_ARCHIVE_SHA256:
        raise RuntimeError(f"Archive checksum mismatch: {actual}")
    destination = RAW / CSV_NAME
    if not destination.exists() or sha256(destination) != EXPECTED_CSV_SHA256:
        with zipfile.ZipFile(ARCHIVE) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise RuntimeError(f"Corrupt archive member: {bad}")
            if archive.namelist() != [CSV_NAME]:
                raise RuntimeError(f"Unexpected archive members: {archive.namelist()}")
            destination.write_bytes(archive.read(CSV_NAME))
    csv_hash = sha256(destination)
    if csv_hash != EXPECTED_CSV_SHA256:
        raise RuntimeError(f"CSV checksum mismatch: {csv_hash}")
    print(f"Verified archive SHA-256: {actual}")
    print(f"Verified CSV SHA-256:     {csv_hash}")
    print(f"Ready: {destination}")


if __name__ == "__main__":
    main()

