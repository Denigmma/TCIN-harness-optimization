"""Exercise the actual harness matrix with no credentials, training or paid inference."""

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from tcin_harness import catalog
from tcin_harness.world import CATALOGUES


def main():
    """Run the offline matrix and collect its individual summaries and provenance."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--packet-root", type=Path)
    args = parser.parse_args()
    executor = Path(__file__).with_name("run_pairs.py")
    results = []
    combinations = [("service", c) for c in CATALOGUES] + [("documents", "standard")]
    for harness in catalog()["harnesses"]:
        for suite, catalogue in combinations:
            out = args.output / f"{harness['id']}-{suite}-{catalogue}"
            command = [
                sys.executable,
                str(executor),
                "--harness",
                harness["id"],
                "--suite",
                suite,
                "--catalogue",
                catalogue,
                "--seeds",
                str(args.seeds),
                "--output",
                str(out),
            ]
            if suite == "documents" and args.packet_root:
                command.extend(["--packet-root", str(args.packet_root)])
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            row = json.loads((out / "summary.json").read_text())
            if any(row[arm]["success_rate"] != 1 for arm in ("control", "advised")):
                raise RuntimeError(
                    f"Offline fixture failed a ground-truth check in {out}"
                )
            results.append(row)
            print(f"{out.name}: {row['completed_pairs']} matched pairs", flush=True)
    n_pair = sum(row["completed_pairs"] for row in results)
    aggregate = {
        "measurement": "Offline transport and deterministic grader validation. No learned checkpoint, language model or participant.",
        "framework_versions": {
            m: version(m) for m in ("openai", "openai-agents", "langgraph")
        },
        "settings": {
            "actor": "offline-scripted",
            "intervention": "fixture",
            "split": "test",
            "seeds": args.seeds,
        },
        "pairs": n_pair,
        "episodes": n_pair * 2,
        "runs": results,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(f"{n_pair} checked pairs. Summary: {args.summary}")


if __name__ == "__main__":
    main()
