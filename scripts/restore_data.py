"""Restore the training and evaluation corpora and verify the released payload."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "denismuradyan/tcin-harness-optimization"


def unpack(file, target):
    """Extract regular archive entries relative to one staging root."""
    with ZipFile(file) as archive:
        for entry in archive.infolist():
            path = (target / entry.filename).resolve()
            if not path.is_relative_to(target.resolve()):
                raise ValueError("Archive path outside dataset")
        archive.extractall(target)


def restore(version):
    """Use the authenticated Kaggle CLI; preserve divergent local records."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    cli = Path(sys.executable).with_name("kaggle")
    expected = json.loads((ROOT / f"data/release-v{version}.json").read_text())
    datasets = sorted({Path(name).parts[0] for name in expected["payload_sha256"]})
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        command = [
            str(cli),
            "datasets",
            "download",
            f"{RELEASE}/{version}",
            "-p",
            str(work),
        ]
        for attempt in range(4):
            result = subprocess.run(
                command, check=False, capture_output=True, text=True
            )
            if result.returncode == 0:
                break
            message = (result.stderr + result.stdout).strip()
            retryable = any(
                s in message.lower()
                for s in (
                    "timeout",
                    "timed out",
                    "connection",
                    "429",
                    "502",
                    "503",
                    "504",
                )
            )
            if not retryable or attempt == 3:
                raise RuntimeError(message[-1200:])
            print(
                f"Retrying read-only Kaggle download, attempt {attempt + 2}/4",
                flush=True,
            )
            time.sleep(2**attempt)
        (release,) = work.glob("*.zip")
        unpack(release, work)
        manifests = [json.loads(p.read_text()) for p in work.rglob("manifest.json")]
        if sum(m == expected for m in manifests) != 1:
            raise ValueError("Downloaded data differs from the pinned project release")
        for name in datasets:
            archives = list(work.rglob(name + ".zip"))
            if archives:
                with ZipFile(archives[0]) as archive:
                    nested = any(p.startswith(name + "/") for p in archive.namelist())
                unpack(archives[0], work if nested else work / name)
        for relative, checksum in expected.get(
            "confirmation_notices_sha256", {}
        ).items():
            if (
                Path(relative).parts[:2] != ("confirmation-v1", "notices")
                or len(Path(relative).parts) != 3
            ):
                raise ValueError(f"Unexpected notice path: {relative}")
            matches = list(work.glob("**/" + relative))
            if (
                len(matches) != 1
                or hashlib.sha256(matches[0].read_bytes()).hexdigest() != checksum
            ):
                raise ValueError(f"Confirmation license notice differs: {relative}")
        additions = []
        for relative, checksum in expected["payload_sha256"].items():
            if Path(relative).parts[1] not in {"annotated", "original"}:
                raise ValueError(f"Unexpected release path: {relative}")
            matches = list(work.glob("**/" + relative))
            if (
                len(matches) != 1
                or hashlib.sha256(matches[0].read_bytes()).hexdigest() != checksum
            ):
                raise ValueError(f"Integrity check failed for {relative}")
            dest = ROOT / "data" / relative
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != checksum:
                    raise FileExistsError(f"Local data differs: {dest}")
            else:
                additions.append((matches[0], dest))
        for source, dest in additions:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent) as tmpfile:
                with source.open("rb") as handle:
                    shutil.copyfileobj(handle, tmpfile)
                tmpfile.flush()
                # Publishing a link is atomic and preserves a concurrent writer's output.
                try:
                    dest.hardlink_to(tmpfile.name)
                except FileExistsError:
                    if dest.read_bytes() != source.read_bytes():
                        raise
    print(
        f"Verified release {version}, {len(datasets)} sources and {len(expected['payload_sha256'])} payload files."
    )


if __name__ == "__main__":
    releases = sorted(
        int(p.stem.removeprefix("release-v"))
        for p in (ROOT / "data").glob("release-v*.json")
        if "payload_sha256" in json.loads(p.read_text())
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=releases, type=int, default=max(releases))
    restore(parser.parse_args().version)
