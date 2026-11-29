"""Record train-only tool fingerprints and the fixed internal validation cosine threshold."""

import hashlib
import json
from pathlib import Path

from tcin_model.data import describe_tools, load_records

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    """Create a portable calibration registry without raw dialogue or test labels."""
    groups, hashes = load_records(ROOT / "data")
    fingerprints = {
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        for row in groups["train"]
        for text in describe_tools(row)[1]
    }
    path = ROOT / "testing/bench/results/dense-baseline/threshold.json"
    threshold = json.loads(path.read_text())
    checkpoint = json.loads((ROOT / "configs/encoders.json").read_text())[
        "harrier-270m"
    ]
    result = {
        "model_id": checkpoint["model_id"],
        "revision": checkpoint["revision"],
        "context_tokens": 384,
        "tool_tokens": 128,
        "no_tool_threshold": threshold["threshold"],
        "validation_diagnostics": threshold["diagnostics"],
        "threshold_source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train_states": len(groups["train"]),
        "validation_states": len(groups["validation"]),
        "training_schema_sha256": sorted(fingerprints),
        "corpus_sha256": {"/".join(Path(k).parts[-3:]): v for k, v in hashes.items()},
    }
    if sum(
        threshold["diagnostics"][k] for k in ("no_tool_states", "call_states")
    ) != len(groups["validation"]):
        raise ValueError("Calibration and validation corpus have different support")
    (ROOT / "configs/catalogue-retrieval.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    prepare()
