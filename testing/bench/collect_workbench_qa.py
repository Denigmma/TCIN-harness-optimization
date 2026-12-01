"""Verify offline SDK episodes against frozen v2 gold and retain compact audit receipts."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from testing.bench import journal
from testing.bench.run_v2 import DATA, corpus, summarize
from testing.bench.v2_grader import grade


def collect(folder, destination):
    """Retain actual local call counts and verify every observed grade before summarizing."""
    manifest, cases, keys = corpus(DATA)
    package = {
        "benchmark": manifest["benchmark"],
        "data_sha256": manifest["sha256"],
        "arms": {},
    }
    receipts = []
    groups = defaultdict(dict)
    for header in sorted(folder.glob("*/arm.json")):
        arm = journal.read_json(header)["identity"]
        if (
            arm["actor"] != "offline-scripted"
            or arm["condition"] not in ("silence", "fixture")
            or arm["corpus_sha256"] != manifest["sha256"]
        ):
            raise ValueError(
                "This collector requires the frozen offline control/fixture protocol"
            )
        expected = (
            manifest["ids"]
            if arm["harness"] != "claude-agent-sdk"
            else [x for x in manifest["ids"] if x.endswith("-01")]
        )
        results = []
        for ident in expected:
            file = header.parent / "receipts" / (ident + ".json")
            r = journal.read_json(file)
            if r["status"] != "completed" or len(r["turns"]) != 2:
                raise ValueError(f"{ident} is incomplete")
            for idx, t in enumerate(r["turns"]):
                gold = grade(
                    cases[ident],
                    keys[ident]["turns"],
                    idx,
                    t["state"],
                    t["answer"],
                    t["trace"],
                )
                if not gold["success"] or t["grade"] != gold:
                    raise ValueError(f"Original turn receipt differs: {ident}")
            results.append(r)
            receipts.append(
                {
                    "actor": arm["actor"],
                    "harness": arm["harness"],
                    "condition": arm["condition"],
                    "id": ident,
                    "family": r["family"],
                    "case_receipt_sha256": hashlib.sha256(
                        file.read_bytes()
                    ).hexdigest(),
                    "passed": [t["grade"]["success"] for t in r["turns"]],
                    "actor_calls": [t["metrics"]["model_calls"] for t in r["turns"]],
                    "tool_calls": [t["metrics"]["tool_calls"] for t in r["turns"]],
                    "input_bytes": [
                        t["metrics"]["serialized_actor_input_bytes"] for t in r["turns"]
                    ],
                }
            )
        totals = summarize(expected, results)
        totals.pop("missing")
        groups[arm["harness"]][arm["condition"]] = totals
    if len(groups) != 4 or any(
        set(g) != {"silence", "fixture"} for g in groups.values()
    ):
        raise ValueError("Missing offline arms")
    package["arms"] = dict(groups)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "offline-summaries.json").write_text(
        json.dumps(package, indent=2) + "\n"
    )
    (destination / "offline-receipts.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in receipts)
    )
    print(
        f"Verified {len(receipts)} paired-condition case executions and {len(receipts) * 2} turns"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.input, args.output)
