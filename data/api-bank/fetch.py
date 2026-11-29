"""Download immutable API-Bank transcripts and static API-definition sources."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
COMMIT = "f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf"
REPO = "AlibabaResearch/DAMO-ConvAI"
TREE = "https://api.github.com/repos/" + REPO + "/git/trees/"
RAW = "https://raw.githubusercontent.com/" + REPO + "/" + COMMIT + "/api-bank/"
TRANSCRIPTS = "lv1-lv2-samples/level-1-given-desc"


def read(url):
    """Read a public source with bounded exponential backoff."""
    for attempt in range(4):
        try:
            with urlopen(
                Request(
                    url, headers={"User-Agent": "TCIN academic corpus preparation"}
                ),
                timeout=45,
            ) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def git_digest(data):
    """Check the published Git blob identifier of each raw download."""
    return hashlib.sha1(
        f"blob {len(data)}\0".encode() + data, usedforsecurity=False
    ).hexdigest()


def file_list():
    """Use immutable directory trees for the catalog and original level-1 transcripts."""
    fixed = {
        "data/all_apis.csv": "93984976695d087e3127b0f0b66b04db77b06a8f",
        "evaluator.py": "9e7dddb808802d33c853a3d3ae7015ef0865b610",
        "LICENSE": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
        "README.md": "b254ae8efc27d149d5b1288eac3de24b7674607f",
    }
    for folder, tree in (
        ("apis", "b0910d9c73380c6a1a3650f0974961d7338f7632"),
        ("lv1-lv2-samples", "73f8d6456dbe41f84142772bda0ea0f95f641ea2"),
    ):
        files = json.loads(read(TREE + tree + "?recursive=1"))["tree"]
        for row in files:
            name = folder + "/" + row["path"]
            if row["type"] == "blob" and (
                folder == "apis"
                and row["path"].endswith(".py")
                or name.startswith(TRANSCRIPTS + "/")
                and name.endswith(".jsonl")
            ):
                fixed[name] = row["sha"]
    return fixed


def fetch(item):
    """Keep upstream bytes and verify them; never import or execute downloaded modules."""
    name, digest = item
    target = ROOT / "original" / name
    data = target.read_bytes() if target.exists() else b""
    if git_digest(data) != digest:
        data = read(RAW + quote(name, safe="/"))
    if git_digest(data) != digest:
        raise ValueError(f"Unexpected Git digest for {name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or target.read_bytes() != data:
        target.write_bytes(data)
    return name, hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        hashes = dict(pool.map(fetch, sorted(file_list().items())))
    (ROOT / "original/file-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    (ROOT / "SOURCE-LICENSE").write_bytes((ROOT / "original/LICENSE").read_bytes())
    print(f"{len(hashes)} verified API-Bank files at {COMMIT}")
