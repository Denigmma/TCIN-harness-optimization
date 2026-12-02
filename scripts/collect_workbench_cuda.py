"""Regrade the downloaded CUDA preflight and retain its measured checkpoint receipts."""

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from testing.bench import journal
from testing.bench.plan_v2 import build
from testing.bench.run_v2 import corpus
from testing.bench.v2_grader import grade

JOB = "denismuradyan/tcin-workbench-cuda-preflight"
CASE = "source-search-01"


def collect(version):
    """Match complete checkpoint digests, frozen heads and both observed user turns."""
    base = ROOT / f"outputs/workbench-host/v{version}/output"
    panel = base / "preflight"
    run = journal.read_json(panel / "preflight.json")
    book = base / "workbench-cuda-preflight-executed.ipynb"
    durations = []
    for cell in journal.read_json(book)["cells"]:
        if cell["cell_type"] == "code" and (
            cell["execution_count"] is None
            or any(o["output_type"] == "error" for o in cell["outputs"])
        ):
            raise ValueError("Incomplete executed notebook")
        if cell["cell_type"] == "code":
            timing = cell["metadata"]["execution"]
            start = datetime.fromisoformat(timing["iopub.status.busy"])
            end = datetime.fromisoformat(timing["iopub.status.idle"])
            durations.append((end - start).total_seconds())
    checkpoints = build("recommended")["checkpoints"]
    manifest, cases, gold = corpus(ROOT / "data/workbench-v2")
    if manifest["sha256"] != run["corpus_sha256"] or not run["cuda"]:
        raise ValueError("Missing or different CUDA/corpus provenance")
    rows = {}
    for header in sorted(panel.glob("arms/*/arm.json")):
        arm = journal.read_json(header)["identity"]
        if (
            arm["actor"] != "offline-scripted"
            or arm["corpus_sha256"] != manifest["sha256"]
        ):
            raise ValueError("Unexpected arm identity")
        files = arm["checkpoint_sha256"]
        if files:
            (label,) = [
                alias
                for alias, rec in checkpoints.items()
                if {k: v["sha256"] for k, v in rec["files"].items()} == files
            ]
        else:
            label = arm["harness"] + "/fixture"
        receipt = header.parent / f"receipts/{CASE}.json"
        data = journal.read_json(receipt)
        if label in rows or data["status"] != "completed" or len(data["turns"]) != 2:
            raise ValueError(f"Wrong receipt for {label}")
        for i, t in enumerate(data["turns"]):
            result = grade(
                cases[CASE], gold[CASE]["turns"], i, t["state"], t["answer"], t["trace"]
            )
            if result != t["grade"] or not result["success"]:
                raise ValueError(f"Incorrect grade for {label}")
        result = {
            k: sum(t["metrics"][k] for t in data["turns"])
            for k in (
                "model_calls",
                "tool_calls",
                "advisor_calls",
                "feedback_messages",
                "advisor_seconds",
                "elapsed_seconds",
                "cost_usd",
            )
        }
        if result["advisor_calls"] <= 0 or result["cost_usd"] != 0:
            raise ValueError("Missing advisor calls or nonzero actor cost")
        rows[label] = {
            "harness": arm["harness"],
            "actor": arm["actor"],
            "condition": arm["condition"],
            "passed_turns": 2,
            "checkpoint_sha256": files,
            "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            **result,
        }
    fixtures = {
        h + "/fixture"
        for h in ("native", "langgraph", "openai-agents", "claude-agent-sdk")
    }
    if rows.keys() != (checkpoints.keys() | fixtures):
        raise ValueError("Preflight did not exercise the complete recommendation")
    target = ROOT / f"notebooks/executed/tcin-workbench-cuda-preflight-v{version}.ipynb"
    shutil.copyfile(book, target)
    report = {
        "kernel": f"{JOB}/{version}",
        "cuda": run["cuda"],
        "case": CASE,
        "corpus_sha256": manifest["sha256"],
        "cell_seconds": dict(
            zip(
                ("install", "verify_mounts_and_fetch_bases", "run_all_arms"),
                durations,
                strict=True,
            )
        ),
        "executed_notebook_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "constraints": (panel / "constraints.txt").read_text().splitlines(),
        "arms": rows,
    }
    out = ROOT / "testing/bench/results/workbench-v2/cuda-preflight.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Verified {len(rows)} arms, {2 * len(rows)} successful turns on {run['cuda']}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int)
    collect(parser.parse_args().version)
