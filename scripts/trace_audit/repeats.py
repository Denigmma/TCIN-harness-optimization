"""Recheck selected retries separately from the fixed primary panel."""

import argparse
import copy
import csv
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import pandas as pd

from .analysis import save
from .extract import BASE, OUT, execute, grade, receipt_reader, require, x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    folder = parser.parse_args().dataset
    root = folder / "runs" if folder else BASE.parent
    _, cases, gold = x.corpus(folder / "workbench-v2" if folder else x.DATA)
    episodes = []
    with ExitStack() as stack:
        read = receipt_reader(root, stack, folder is not None)
        index = stack.enter_context(
            (root / "variant-a-v1-retry-once/paired-files.csv").open()
        )
        for row in csv.DictReader(index):
            path = row["retry_receipt"]
            if not path:
                continue
            raw = read(path)
            require(hashlib.sha256(raw).hexdigest() == row["retry_sha256"], path)
            r = json.loads(raw)
            require(r["id"] == "retry1-" + row["case_id"], path)
            r["id"] = row["case_id"]
            case = cases[r["id"]]
            state = copy.deepcopy(case["world"])
            count = 0
            for i, t in enumerate(r["turns"]):
                for event in t["trace"]:
                    if event["event"] == "tool":
                        count += 1
                        require(
                            execute(state, event["tool"], event["arguments"])
                            == event["observation"],
                            path,
                        )
                require(
                    state == t["state"]
                    and grade(
                        case,
                        gold[r["id"]]["turns"],
                        i,
                        state,
                        t["answer"] or "",
                        t["trace"],
                    )
                    == t["grade"],
                    path,
                )
            success = int(
                r["status"] == "completed"
                and len(r["turns"]) == 2
                and all(t["grade"]["success"] for t in r["turns"])
            )
            require(success == r["success"] and row["status"] == "actor_failure", path)
            episodes.append(
                {
                    "condition": row["condition"],
                    "actor": row["actor"],
                    "harness": row["harness"],
                    "case_id": r["id"],
                    "completed": int(r["status"] == "completed"),
                    "passed": success,
                    "turns": len(r["turns"]),
                    "tools": count,
                }
            )
    d = pd.DataFrame(episodes)
    require(len(d) == 653 and d.turns.sum() == 1071, "retry coverage")
    save(d, "retry_scores", OUT)
    print(
        save(
            d.groupby("condition")
            .agg(
                n=("actor", "size"),
                completed=("completed", "sum"),
                passed=("passed", "sum"),
                turns=("turns", "sum"),
                tools=("tools", "sum"),
            )
            .reset_index(),
            "repeats",
        )
    )


if __name__ == "__main__":
    main()
