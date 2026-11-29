"""Freeze deterministic evidence packets and independent answer keys for evaluation."""

import argparse
import json
from pathlib import Path

from tcin_harness.evidence import PACKETS, REQUESTS, make_packet


def export(root, seeds):
    """Write public documents separately from the grader's labels."""
    raw = root / "original" / "cases.jsonl"
    labels = root / "annotated" / "outcomes.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    labels.parent.mkdir(parents=True, exist_ok=True)
    with (
        raw.with_suffix(".tmp").open("w", encoding="utf-8") as cases,
        labels.with_suffix(".tmp").open("w", encoding="utf-8") as keys,
    ):
        for family in PACKETS:
            for seed in range(10000, 10000 + seeds):
                for mode in REQUESTS:
                    packet = make_packet(family, seed, mode)
                    target = packet.pop("target")
                    packet["seed"] = seed
                    cases.write(json.dumps(packet) + "\n")
                    keys.write(
                        json.dumps(
                            {
                                "id": packet["id"],
                                "expected_credits": target,
                                "required_citations": ["D1", "D2"],
                            }
                        )
                        + "\n"
                    )
    raw.with_suffix(".tmp").replace(raw)
    labels.with_suffix(".tmp").replace(labels)


def main():
    """Create the published 18-packet cohort or a larger seeded cohort."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/document-packets"))
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("At least one seed is required")
    export(args.output, args.seeds)


if __name__ == "__main__":
    main()
