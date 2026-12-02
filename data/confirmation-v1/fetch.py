"""Restore immutable API-Bank level-3 task records and static tool declarations."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def install(target, url, expected, git_blob=False):
    """Verify local bytes or fetch the declared upstream blob and verify it before saving."""

    def checksum(raw):
        if git_blob:
            return hashlib.sha1(
                f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False
            ).hexdigest()
        return hashlib.sha256(raw).hexdigest()

    if target.is_file() and checksum(target.read_bytes()) == expected:
        return
    with urlopen(url, timeout=40) as response:
        raw = response.read()
    if checksum(raw) != expected:
        raise ValueError(f"Unexpected digest for {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)


def fetch():
    """Download official files as inert data. No upstream module is imported."""
    spec = json.loads((ROOT / "upstream.json").read_bytes())
    target = ROOT / "original"
    hf = "https://huggingface.co/datasets/liminghao1630/API-Bank/resolve/"
    install(
        target / "api-bank-level-3.json",
        hf + spec["api_bank_hf_commit"] + "/test-data/level-3.json",
        spec["api_bank_hf_level3_sha256"],
    )
    gh = "https://raw.githubusercontent.com/AlibabaResearch/DAMO-ConvAI/"
    prefix = gh + spec["api_bank_github_commit"] + "/api-bank/"
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(install, target / name, prefix + name, sha, True)
            for name, sha in spec["api_bank_github_blobs"].items()
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    fetch()
