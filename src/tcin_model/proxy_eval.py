"""Compare feedback and silence by executing the same stochastic simulator from held-out states."""

import argparse
import copy
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from tcin_harness.world import grade, tool_schemas
from testing.bench.collect_branches import policy, step

from .baselines import fixed, lexical, silence
from .data import NO_TOOL, STRATEGIES


class CachedAdvice:
    """Cache deterministic predictions for identical visible states with one fixed catalogue."""

    def __init__(self, advisor):
        self.schemas = tool_schemas()
        self.names = {schema["name"] for schema in self.schemas} | {NO_TOOL}
        self.timings = []

        @lru_cache(maxsize=8192)
        def get(context):
            started = time.perf_counter()
            decision = advisor({"context": context, "tools": self.schemas})
            self.timings.append(time.perf_counter() - started)
            if not decision["intervene"]:
                return None
            if (
                decision["strategy"] not in STRATEGIES
                or decision["tool"] not in self.names
            ):
                raise ValueError(
                    "Advisor chose an action outside the visible catalogue"
                )
            return decision["strategy"], decision["tool"]

        self.get = get

    def __call__(self, request, events):
        """Serialize the prefix exactly as in the training records."""
        return self.get(request + "\n" + json.dumps(events, ensure_ascii=False))


def continuation(trace, seed, advisor=None, mode="once"):
    """Restore the exact environment and run the frozen actor under one feedback policy."""
    case = trace["case"]
    state = copy.deepcopy(trace["checkpoint"])
    events = copy.deepcopy(trace["prefix"])
    action_rng = random.Random(seed)
    compliance_rng = random.Random(f"{seed}/compliance")
    steps, decisions = [], []
    answer = ""
    for turn in range(11):
        draw = action_rng.random()
        accepts = compliance_rng.random() < 0.76
        hint = None
        if advisor is not None and (turn == 0 or mode == "repeat"):
            hint = advisor(case["message"], events)
        action = policy(case["message"], events, draw, hint if accepts else None)
        if hint is not None:
            no_hint_action = policy(case["message"], events, draw, None)
            decisions.append(
                {
                    "turn": turn,
                    "strategy": hint[0],
                    "tool": hint[1],
                    "accepts_draw": accepts,
                    "changed_next_action": action != no_hint_action,
                }
            )
        tool, args = action
        if tool is None:
            answer = args
            break
        step(state, events, tool, args)
        steps.append(events[-1])
    return {
        "events": steps,
        "answer": answer,
        "effects": state["events"],
        "success": grade(case, state, answer)["success"],
        "feedback": decisions,
    }


def quantify(pairs, bootstrap_seed=9702, samples=2000):
    """Summarize paired outcomes and bootstrap entire requests including all associated states and seeds."""
    if not pairs:
        raise ValueError("No held-out proxy states found")
    requests = defaultdict(list)
    wins, losses, active, changed = 0, 0, 0, 0
    success_control, success_advised, control_actions, advised_actions = 0, 0, 0, 0
    for row in pairs:
        a, b = row["control"], row["advised"]
        delta = int(b["success"]) - int(a["success"])
        requests[row["request_id"]].append(delta)
        wins += delta == 1
        losses += delta == -1
        success_control += a["success"]
        success_advised += b["success"]
        control_actions += len(a["events"])
        advised_actions += len(b["events"])
        active += len(b["feedback"])
        changed += sum(d["changed_next_action"] for d in b["feedback"])
    n = len(pairs)
    groups = [(sum(deltas), len(deltas)) for deltas in requests.values()]
    boot = []
    rng = random.Random(bootstrap_seed)
    for _ in range(samples):
        draw = rng.choices(groups, k=len(groups))
        boot.append(sum(d for d, _ in draw) / sum(k for _, k in draw))
    boot.sort()
    return {
        "pairs": n,
        "states": len({p["state_id"] for p in pairs}),
        "request_clusters": len(groups),
        "families": len({p["family"] for p in pairs}),
        "success_control": success_control / n,
        "success_advised": success_advised / n,
        "paired_delta": (wins - losses) / n,
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
        "paired_cluster_ci95": [
            boot[math.floor((samples - 1) * 0.025)],
            boot[math.ceil((samples - 1) * 0.975)],
        ],
        "mean_control_tool_calls": control_actions / n,
        "mean_advised_tool_calls": advised_actions / n,
        "hints_emitted": active,
        "next_actions_changed_by_hints": changed,
        "bootstrap_samples": samples,
        "bootstrap_seed": bootstrap_seed,
    }


def experiment(traces, advisor, mode, repetitions, seed_namespace):
    """Give paired branches fresh common seeds and the same eleven decision slots."""
    if mode not in {"once", "repeat"} or repetitions < 1:
        raise ValueError("Invalid proxy experiment budget or mode")
    pairs = []
    for trace in traces:
        if trace["split"] != "test" or trace["case"]["split"] != "test":
            raise ValueError("Policy evaluation requires held-out states")
        for i in range(repetitions):
            seed = f"{seed_namespace}/{trace['id']}/{i}"
            pairs.append(
                {
                    "state_id": trace["id"],
                    "request_id": trace["case"]["id"],
                    "family": trace["family"],
                    "seed": seed,
                    "control": continuation(trace, seed),
                    "advised": continuation(trace, seed, advisor, mode),
                }
            )
    return pairs


def main():
    """Evaluate a trained checkpoint on Kaggle or run the inexpensive fixed controls locally."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", type=Path)
    group.add_argument("--baseline", choices=("fixed", "lexical", "silence"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("once", "repeat", "both"), default="once")
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--seed-namespace", default="heldout-policy-eval-v1")
    args = parser.parse_args()
    traces, digest = read_traces(args.data)
    if args.checkpoint is not None:
        import torch

        from . import load_advisor

        if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
            raise RuntimeError(
                "Full checkpoint evaluation requires a Kaggle GPU session"
            )
        raw_advisor = load_advisor(args.checkpoint)
        method = json.loads((args.checkpoint / "model.json").read_text())
    else:
        raw_advisor = {"silence": silence, "fixed": fixed, "lexical": lexical}[
            args.baseline
        ]
        method = args.baseline
    modes = ["once", "repeat"] if args.mode == "both" else [args.mode]
    evaluate_proxy(
        traces,
        digest,
        raw_advisor,
        method,
        args.output,
        modes,
        args.repetitions,
        args.seed_namespace,
    )


def read_traces(data_root):
    """Load held-out environment snapshots and exclude all stored outcomes from the inputs."""
    files = list(data_root.rglob("service-world/original/branch-runs.jsonl"))
    if len(files) != 1:
        raise ValueError(
            "Expected one service-world/original/branch-runs.jsonl under data root"
        )
    traces, digest = [], hashlib.sha256()
    with files[0].open("rb") as stream:
        for line in stream:
            digest.update(line)
            trace = json.loads(line)
            if trace["split"] == "test":
                traces.append({k: v for k, v in trace.items() if k != "arms"})
    return traces, digest.hexdigest()


def evaluate_proxy(
    traces,
    digest,
    raw_advisor,
    method,
    output,
    modes=("once", "repeat"),
    repetitions=4,
    seed_namespace="heldout-policy-eval-v1",
):
    """Execute and persist paired continuations for a selected advisor."""
    reports = []
    for mode in modes:
        adviser = CachedAdvice(raw_advisor)
        result = experiment(traces, adviser, mode, repetitions, seed_namespace)
        directory = output / mode
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "pairs.jsonl").open("w") as stream:
            for pair in result:
                stream.write(json.dumps(pair, ensure_ascii=False) + "\n")
        stats = quantify(result)
        stats.update(
            method=method,
            source_sha256=digest,
            mode=mode,
            paired_repetitions=repetitions,
            seed_namespace=seed_namespace,
            advisor_unique_calls=adviser.get.cache_info().misses,
            advisor_cache_hits=adviser.get.cache_info().hits,
            novel_context_inference_seconds=sum(adviser.timings),
        )
        (directory / "summary.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False)
        )
        print(json.dumps(stats, indent=2), flush=True)
        reports.append(stats)
    return reports


if __name__ == "__main__":
    main()
