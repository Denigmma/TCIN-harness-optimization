"""Restore the training and evaluation corpora and verify the released payload."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("service-world", "tau-retail", "document-packets")
RELEASE = "denismuradyan/tcin-harness-optimization"


def unpack(file, target):
    """Extract regular archive entries relative to one staging root."""
    with ZipFile(file) as archive:
        for entry in archive.infolist():
            path = (target / entry.filename).resolve()
            if not path.is_relative_to(target.resolve()):
                raise ValueError("Archive path outside dataset")
        archive.extractall(target)


def restore():
    """Use the authenticated Kaggle CLI; preserve divergent local records."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    cli = Path(sys.executable).with_name("kaggle")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run(
            [str(cli), "datasets", "download", "-d", RELEASE, "-p", str(work)],
            check=True,
        )
        (release,) = work.glob("*.zip")
        unpack(release, work)
        manifest = json.loads(next(work.rglob("manifest.json")).read_text())
        expected = json.loads((ROOT / "data/release-v2.json").read_text())
        if expected != manifest:
            raise ValueError("Downloaded data differs from the pinned project release")
        for name in DATASETS:
            archives = list(work.rglob(name + ".zip"))
            if archives:
                with ZipFile(archives[0]) as archive:
                    nested = any(p.startswith(name + "/") for p in archive.namelist())
                unpack(archives[0], work if nested else work / name)
        for relative, checksum in expected["payload_sha256"].items():
            matches = list(work.glob("**/" + relative))
            if (
                len(matches) != 1
                or hashlib.sha256(matches[0].read_bytes()).hexdigest() != checksum
            ):
                raise ValueError(f"Integrity check failed for {relative}")
        for name in DATASETS:
            (source,) = (
                p.parent for p in work.glob(f"**/{name}/original") if p.is_dir()
            )
            for kind in ("original", "annotated"):
                for p in (source / kind).rglob("*"):
                    if not p.is_file():
                        continue
                    dest = ROOT / "data" / name / p.relative_to(source)
                    if dest.exists() and dest.read_bytes() != p.read_bytes():
                        raise FileExistsError(f"Local data differs: {dest}")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if not dest.exists():
                        shutil.copyfile(p, dest)
    print("Verified and restored all three TCIN data sources.")


if __name__ == "__main__":
    restore()
