"""Restore the frozen pre-inference panel offline after verifying its two checksums."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def restore(output):
    """Fail before writing a damaged or substituted selection."""
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    compressed = (ROOT / "frozen.jsonl.gz").read_bytes()
    if hashlib.sha256(compressed).hexdigest() != manifest["gzip_sha256"]:
        raise ValueError("Frozen archive SHA-256 mismatch")
    raw = gzip.decompress(compressed)
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("Confirmation panel SHA-256 mismatch")
    if len(raw.splitlines()) != manifest["rows"]:
        raise ValueError("Missing or repeated rows")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_bytes(raw)
    return manifest["sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "annotated/confirmation.jsonl"
    )
    print(restore(parser.parse_args().output))
