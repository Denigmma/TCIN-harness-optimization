"""Bundle the frozen panel, executable policy and pinned 8B parent for one private GPU run."""

import json

from prepare_kaggle import ROOT
from prepare_trained_harness_smoke import build

NAME = "support-confirmation-v1.ipynb"


def package():
    """Use the verified general notebook bootstrap and enable only the required GPU."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(ROOT))
    from testing.bench.support_confirmation import (
        DISTRACTORS,
        FREEZE,
        PANEL,
        SLUG,
        UPSTREAM,
        create_plan,
    )

    if json.loads((ROOT / FREEZE).read_bytes()) != create_plan(ROOT):
        raise ValueError("Frozen experiment inputs differ")
    paths = [
        PANEL,
        UPSTREAM,
        DISTRACTORS,
        FREEZE,
        "testing/bench/results/trained-summary.json",
        "testing/bench/support_confirmation.py",
        "data/api-bank/SOURCE-LICENSE",
    ]
    optional_licenses = list((ROOT / "data/confirmation-v1").rglob("*LICENSE*"))
    paths.extend(str(p.relative_to(ROOT)) for p in optional_licenses if p.is_file())
    stage = build(
        job=SLUG,
        notebook="notebooks/" + NAME,
        title="TCIN 8B Support Confirmation",
        kernel="tcin-qwen3-8b",
        extra=paths,
    )
    meta = Path(stage) / "kernel-metadata.json"
    values = json.loads(meta.read_bytes())
    values["enable_gpu"] = True
    meta.write_text(json.dumps(values, indent=2) + "\n")
    return stage


if __name__ == "__main__":
    print(package())
