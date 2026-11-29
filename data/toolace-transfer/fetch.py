"""Download the original ToolACE release from a fixed public dataset revision."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def fetch():
    """Verify every original blob before replacing its local copy."""
    manifest = json.loads((ROOT / "source.json").read_text())
    dest = ROOT / "original"
    dest.mkdir(exist_ok=True)
    for name, checksum in manifest["sha256"].items():
        target = dest / name
        if (
            target.is_file()
            and hashlib.sha256(target.read_bytes()).hexdigest() == checksum
        ):
            continue
        url = f"https://huggingface.co/datasets/{manifest['repository']}/resolve/{manifest['revision']}/{name}"
        with (
            urlopen(url, timeout=120) as response,
            tempfile.NamedTemporaryFile(dir=dest, delete=False) as temp,
        ):
            hasher = hashlib.sha256()
            try:
                while chunk := response.read(512 * 1024):
                    temp.write(chunk)
                    hasher.update(chunk)
            except BaseException:
                Path(temp.name).unlink(missing_ok=True)
                raise
        path = Path(temp.name)
        if hasher.hexdigest() != checksum:
            path.unlink()
            raise ValueError(f"Unexpected original blob: {name}")
        os.replace(path, target)
    print(
        f"Verified {len(manifest['sha256'])} original files at {manifest['revision']}"
    )


if __name__ == "__main__":
    fetch()
