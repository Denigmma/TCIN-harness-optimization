"""Evaluate a completed Kaggle checkpoint on full unmodified data splits."""

import argparse
import json
from pathlib import Path

from . import load_advisor
from .data import load_records
from .report import observation, write_reports


def main():
    """Save per-state decisions, support, class confusion and source-level metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Full checkpoint evaluation requires a Kaggle GPU session")
    records, hashes = load_records(args.data)
    predict = load_advisor(args.checkpoint)
    rows = [observation(r, predict(r)) for r in records[args.split]]
    meta = {
        "checkpoint": json.loads((args.checkpoint / "model.json").read_text()),
        "split": args.split,
        "data_sha256": hashes,
    }
    report = write_reports(args.output / args.split, rows, meta)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
