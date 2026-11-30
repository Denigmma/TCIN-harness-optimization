"""Download a completed, versioned Kaggle run and expose its validated checkpoint."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def collect(tier, version, variant):
    """Collect real notebook outputs and preserve an independent provenance record."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    base = "tcin-" + tier.replace(".", "-")
    if variant != "full":
        base += "-" + variant.replace("_", "-")
    ref = f"denismuradyan/{base}/{version}"
    cli = Path(sys.executable).with_name("kaggle")
    dest = ROOT / "outputs" / tier / variant / f"v{version}"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(cli), "kernels", "output", ref, "-p", str(dest), "--page-size", "200"],
        check=True,
    )
    checks = (
        "checkpoint/model.json",
        "checkpoint/heads.safetensors",
        "checkpoint/adapter/adapter_model.safetensors",
        "history.json",
        "test.json",
        "run.json",
        "learning-curves.png",
    )
    (report,) = dest.rglob("test.json")
    artifacts = [report.parent / name for name in checks]
    (book,) = dest.rglob("training-executed.ipynb")
    cells = json.loads(book.read_text())["cells"]
    if not all(
        c.get("execution_count") is not None
        and all(o.get("output_type") != "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    ):
        raise ValueError("Training notebook was not fully executed")
    if not all(p.is_file() and p.stat().st_size for p in artifacts):
        raise FileNotFoundError("Incomplete checkpoint or metrics")
    book_copy = ROOT / "notebooks" / "executed" / f"{base}-v{version}.ipynb"
    book_copy.parent.mkdir(exist_ok=True)
    shutil.copyfile(book, book_copy)
    hashes = {
        str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in artifacts
    }
    (dest / "provenance.json").write_text(
        json.dumps({"kernel": ref, "sha256": hashes}, indent=2)
    )
    print(f"Validated {ref}: {report.parent}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tier", choices=json.loads((ROOT / "configs/encoders.json").read_text())
    )
    parser.add_argument("version", type=int)
    parser.add_argument(
        "--variant",
        choices=[
            "full",
            "without_cf",
            "parallel",
            "without_strategy",
            "without_diagnosis",
            "matched_reference",
        ],
        default="full",
    )
    args = parser.parse_args()
    collect(args.tier, args.version, args.variant)
