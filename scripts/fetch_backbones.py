"""Cache the four immutable public base model snapshots for offline adapter loading."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
os.environ.setdefault("HF_HOME", str(OUT / "hf-cache"))

from huggingface_hub import HfApi, snapshot_download


def fetch(spec):
    """Download only Transformer inference files and verify LFS checksums."""
    name, rev = spec["model_id"], spec["revision"]
    dest = OUT / "backbones" / name / rev
    metadata = HfApi(token=False).model_info(name, revision=rev, files_metadata=True)
    if metadata.sha != rev:
        raise ValueError("Unexpected base model revision")
    files = [
        s
        for s in metadata.siblings
        if "/" not in s.rfilename
        and (
            s.rfilename.endswith(
                (".json", ".safetensors", ".model", ".txt", ".tiktoken")
            )
            or s.rfilename in {"LICENSE", "LICENSE.md", "README.md"}
        )
    ]
    snapshot_download(
        name,
        revision=rev,
        local_dir=str(dest),
        token=False,
        allow_patterns=[s.rfilename for s in files],
        max_workers=3,
    )
    manifest = {}
    for item in files:
        path = dest / item.rfilename
        if item.size is not None and path.stat().st_size != item.size:
            raise ValueError(f"Incorrect file size: {path.name}")
        if item.lfs:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != item.lfs.sha256:
                raise ValueError(f"Model hash mismatch: {item.rfilename}")
            manifest[item.rfilename] = digest
    (dest / "tcin-snapshot.json").write_text(
        json.dumps({"model_id": name, "revision": rev, "sha256": manifest}, indent=2)
    )
    print(
        f"Verified {name} at {rev} ({sum(p.size or 0 for p in files) / 1e9:.2f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    registry = json.loads((ROOT / "configs/encoders.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiers", nargs="*", help="Tier keys; defaults to all four")
    args = parser.parse_args()
    for tier in args.tiers or registry:
        fetch(registry[tier])
