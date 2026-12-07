"""Download the UCI Air Quality dataset into data/AirQualityUCI.csv.

Uses only the Python standard library. The download is checked against a
SHA-256 checksum, so every run of the lab starts from the same file.
"""
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
CSV_NAME = "AirQualityUCI.csv"
CSV_SHA256 = "13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996"
TARGET = Path(__file__).resolve().parent / "data" / CSV_NAME


def main():
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == CSV_SHA256:
        print(f"{TARGET} already present (sha256 OK)")
        return
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    content = archive.read(CSV_NAME)
    digest = hashlib.sha256(content).hexdigest()
    if digest != CSV_SHA256:
        sys.exit(f"Checksum mismatch: got {digest}, expected {CSV_SHA256}")
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_bytes(content)
    print(f"Saved {TARGET} ({len(content):,} bytes, sha256 OK)")


if __name__ == "__main__":
    main()
