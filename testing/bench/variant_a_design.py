"""Freeze the approved actor matrix, case order, primary endpoint and resource limits."""

import argparse
import hashlib
import itertools

from testing.bench import journal
from testing.bench.plan_v2 import blocks, checkpoint_index
from testing.bench.run_v2 import DATA, ROOT, corpus

CONFIG = ROOT / "configs/variant-a.json"
FROZEN = ROOT / "testing/bench/manifests/variant-a-v1.json"
STUDY = ROOT / "runs/variant-a-v1"


def create():
    """Verify every checkpoint and holdout case before registering the design."""
    cfg = journal.read_json(CONFIG)
    manifest, cases, _ = corpus(DATA)
    order = blocks(cases.values(), cfg["block_salt"])
    selected = [order[n - 1] for n in cfg["block_order"]]
    if sorted(itertools.chain.from_iterable(selected)) != sorted(cases):
        raise ValueError("Block partition differs from the frozen benchmark")
    if any(len({cases[k]["family"] for k in group}) != 10 for group in selected):
        raise ValueError("Missing task family in a block")
    checkpoints = {}
    for tier in cfg["conditions"][1:]:
        ck = checkpoint_index()[tier]
        expected = {p: v["sha256"] for p, v in ck["files"].items()}
        if journal.checkpoint_hashes(ROOT / ck["directory"]) != expected:
            raise ValueError(f"Checkpoint verification failed: {tier}")
        checkpoints[tier] = {"directory": ck["directory"], "sha256": expected}
    return {
        "config": cfg,
        "actors_config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        "cases_sha256": manifest["sha256"],
        "checkpoints": checkpoints,
        "blocks": selected,
        "jobs_per_block": len(cfg["actors"])
        * len(cfg["harnesses"])
        * len(cfg["conditions"])
        * 10,
        "primary_ci": "Paired 95% bootstrap over task families, 2000 draws, seed 1701.",
        "cost_stop": "After at least one full block, compare 1.25 times the sum over actor/harness/condition cells of the larger of their observed mean block cost and latest block cost with the ordinary budget remaining. Preserve the shared case prefix.",
        "qualification": "Independent synthetic two-turn stock inspection. Document actual tool results in both turns, TCIN-style feedback delivery and continued conversation across wire protocols. Qualification never enters outcome counts.",
    }


def plan():
    """Read the pre-registered plan and refuse changed weights, prices or inputs."""
    saved = journal.read_json(FROZEN)
    if saved != create():
        raise ValueError("The study differs from its pre-registered inputs")
    return saved


def ordered_jobs(design, block):
    """Rotate the first condition and interleave every arm within the same case panel."""
    cfg = design["config"]
    cells = list(
        itertools.product(
            [a["id"] for a in cfg["actors"]], [h["id"] for h in cfg["harnesses"]]
        )
    )
    cases = design["blocks"][block - 1]
    result = []
    for i, case in enumerate(cases):
        cells_order = sorted(
            cells, key=lambda x: journal.digest([cfg["seed"], block, case, x])
        )
        for offset in range(3):
            for j, (model, harness) in enumerate(cells_order):
                condition = cfg["conditions"][(i + j + block + offset) % 3]
                result.append((model, harness, condition, case))
    if len(set(result)) != design["jobs_per_block"]:
        raise ValueError("Unexpected arm duplication or omitted case")
    return result


def short_report(design):
    """Return prospective counts without running an actor or a model."""
    cfg = design["config"]
    workflow = cfg["central"]
    total_per_block = 0.0
    for actor in cfg["actors"]:
        for h in ("native", "langgraph", "codex"):
            for condition in cfg["conditions"]:
                tokens = workflow[h + "_input"]
                if condition != "silence":
                    tokens += workflow["advised_input_increment"]
                total_per_block += (
                    10
                    * workflow["decisions_per_episode"]
                    * (
                        tokens * actor["input_usd_per_million"]
                        + workflow["output"] * actor["output_usd_per_million"]
                    )
                    / 1e6
                )
    return {
        "cases": sum(map(len, design["blocks"])),
        "arms": 45,
        "episodes": len(design["blocks"]) * design["jobs_per_block"],
        "central_cost_usd": round(total_per_block * len(design["blocks"]), 5),
        "central_block_usd": round(total_per_block, 5),
        "manifest_sha256": journal.digest(design),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    if args.freeze and not FROZEN.exists():
        journal.save(FROZEN, create())
    print(short_report(plan()))
