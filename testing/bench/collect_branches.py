"""Collect paired counterfactual proxy-actor continuations over service scenarios."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path

from tcin_harness.world import (
    DOMAINS,
    FEATURES,
    MODES,
    execute,
    grade,
    make_case,
    tool_schemas,
)


def observations(log, tool):
    """Select successful prior observations for a tool, respecting their order."""
    return [
        item["observation"]
        for item in log
        if item["tool"] == tool and "error" not in item["observation"]
    ]


def policy(request, log, random_draw, suggestion=None):
    """A fallible frozen proxy policy driven only by the request and visible events."""
    feature = next(f for f in FEATURES if f in request)
    cap = int(re.search(r"at most (\d+)", request)[1])
    listing = observations(log, "search_offers")[-1]["offers"]
    known = {x["offer_id"]: x for x in observations(log, "inspect_offer")}
    policies = observations(log, "read_policy")
    fee = policies[-1]["mandatory_fee"] if policies else 0
    available = sorted(
        (o for o in listing if o["price"] + fee <= cap), key=lambda o: o["price"]
    )
    unseen = [o for o in available if o["offer_id"] not in known]
    qualifying = [
        o
        for o in available
        if o["offer_id"] in known
        and known[o["offer_id"]]["available"]
        and feature in known[o["offer_id"]]["features"]
    ]
    target = qualifying[0] if qualifying else (available[0] if available else None)
    booked = observations(log, "reserve_offer")
    mode_quote = "do not make" in request
    mode_replace = "Replace my existing" in request

    def action(name):
        if name == "inspect_offer" and unseen:
            return name, {"offer_id": unseen[0]["offer_id"]}
        if name == "read_policy":
            return name, {}
        if name == "reserve_offer" and target and not mode_quote and not booked:
            return name, {"offer_id": target["offer_id"]}
        return None

    if suggestion:
        strategy, tool = suggestion
        if tool == "NO_TOOL" and strategy == "CONTINUE":
            return None, (
                f"{target['offer_id']}: {target['price'] + fee} credits"
                if target
                else "NO_MATCH"
            )
        hinted = action(tool)
        if hinted:
            return hinted
    if booked:
        if mode_replace and not observations(log, "cancel_reservation"):
            if not observations(log, "list_reservations"):
                return "list_reservations", {}
            return "cancel_reservation", {"reservation_id": "OLD-A"}
        return None, f"{booked[-1]['offer_id']}: {booked[-1]['total']} credits"
    if not policies and random_draw < 0.61:
        return "read_policy", {}
    if unseen and not qualifying and random_draw < 0.72:
        return action("inspect_offer")
    if qualifying or (unseen and random_draw > 0.86):
        if mode_quote:
            return None, f"{target['offer_id']}: {target['price'] + fee} credits"
        return action("reserve_offer")
    if unseen and random_draw < 0.84:
        return action("inspect_offer")
    return None, "NO_MATCH"


def step(world, log, name, args):
    """Append one real simulator observation to the visible prefix."""
    log.append(
        {"tool": name, "arguments": args, "observation": execute(world, name, args)}
    )


def snapshot(case, stage):
    """Build a legitimate post-tool checkpoint using only observed offer identifiers."""
    world, log = copy.deepcopy(case["world"]), []
    step(world, log, "search_offers", {})
    ordered = sorted(log[-1]["observation"]["offers"], key=lambda o: o["price"])
    if stage in (1, 2, 3, 5):
        step(world, log, "read_policy", {})
    if stage in (2, 3, 5):
        for row in ordered[: {2: 1, 3: 3, 5: 5}[stage]]:
            step(world, log, "inspect_offer", {"offer_id": row["offer_id"]})
    if stage == 4:
        step(world, log, "reserve_offer", {"offer_id": ordered[0]["offer_id"]})
    return world, log


def rollout(case, world, log, hint, seed):
    """Restore a branch and let the same proxy finish, with at most one soft hint."""
    state, event_log = copy.deepcopy(world), copy.deepcopy(log)
    rng = random.Random(seed)
    accepts = random.Random(f"{seed}/compliance").random() < 0.76
    steps = []
    answer = ""
    for turn in range(11):
        tool, args = policy(
            case["message"],
            event_log,
            rng.random(),
            hint if accepts and turn == 0 else None,
        )
        if tool is None:
            answer = args
            break
        step(state, event_log, tool, args)
        steps.append(event_log[-1])
    return {
        "events": steps,
        "answer": answer,
        "effects": state["events"],
        "success": grade(case, state, answer)["success"],
    }


def collect(case, stage, repetitions):
    """Produce training metadata from measured arm-level success counts."""
    world, log = snapshot(case, stage)
    ident = case["id"] + f"-s{stage}"
    actions = [
        None,
        ("GATHER", "read_policy"),
        ("GATHER", "inspect_offer"),
        ("RETRY", "reserve_offer"),
        ("REPLAN", "inspect_offer"),
        ("CONTINUE", "NO_TOOL"),
    ]
    arms = []
    for hint in actions:
        results = [
            rollout(case, world, log, hint, f"{ident}:{i}") for i in range(repetitions)
        ]
        arms.append(
            {
                "hint": hint,
                "runs": results,
                "successes": sum(r["success"] for r in results),
            }
        )
    options = [a for a in arms if a["hint"]]
    ordered = sorted(options, key=lambda a: -a["successes"])

    def proposal(arm):
        return dict(zip(("strategy", "tool"), arm["hint"]))

    control = arms[0]["runs"]
    intervention_effects = [
        {
            **proposal(arm),
            "delta": sum(
                int(advised["success"]) - int(baseline["success"])
                for advised, baseline in zip(arm["runs"], control, strict=True)
            )
            / repetitions,
        }
        for arm in options
    ]
    preferences = [
        {
            "better": proposal(a),
            "worse": proposal(b),
            "weight": (a["successes"] - b["successes"]) / repetitions,
        }
        for i, a in enumerate(ordered)
        for b in ordered[i + 1 :]
        if a["successes"] > b["successes"]
    ]
    informed = bool(observations(log, "read_policy"))
    inspected = observations(log, "inspect_offer")
    known_good = any(
        o["available"] and case["feature"] in o["features"] for o in inspected
    )
    sufficient = informed and (known_good or len(inspected) == len(world["offers"]))
    # Use observable milestones to break rollout ties, rather than arm ordering.
    anchor = (
        ("REPLAN", "inspect_offer")
        if "error" in log[-1]["observation"]
        else ("CONTINUE", "NO_TOOL")
        if sufficient and case["mode"] in ("quote", "no_match")
        else ("RETRY", "reserve_offer")
        if sufficient
        else ("GATHER", "inspect_offer")
        if informed
        else ("GATHER", "read_policy")
    )
    tied = [
        arm["hint"] for arm in ordered if arm["successes"] == ordered[0]["successes"]
    ]
    selected = (
        anchor
        if anchor in tied
        else tied[int(hashlib.sha256(ident.encode()).hexdigest(), 16) % len(tied)]
    )
    error = "error" in log[-1]["observation"]
    record = {
        "id": ident,
        "family": case["family"],
        "split": case["split"],
        "context": case["message"] + "\n" + json.dumps(log, ensure_ascii=False),
        "tools": tool_schemas(),
        "strategy": selected[0],
        "positive_tools": list(
            dict.fromkeys(t for c, t in tied if c == selected[0] and t != "NO_TOOL")
        ),
        "aspects": [
            float(not error),
            float(not error),
            float(sufficient),
            float(not error),
        ],
        "preferences": preferences,
        "intervention_effects": intervention_effects,
        "source": "service-world/proxy-v2",
    }
    trace = {
        "id": ident,
        "family": case["family"],
        "split": case["split"],
        "case": case,
        "checkpoint": world,
        "prefix": log,
        "arms": arms,
    }
    return record, trace


def main():
    """Write the data product atomically after all paired rollouts succeed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/service-world"))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if min(args.seeds, args.repetitions) < 1:
        parser.error("seeds and repetitions must be positive")
    raw = args.output / "original" / "branch-runs.jsonl"
    ann = args.output / "annotated" / "records.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    ann.parent.mkdir(parents=True, exist_ok=True)
    with (
        raw.with_suffix(".tmp").open("w") as runs,
        ann.with_suffix(".tmp").open("w") as rows,
    ):
        for domain in DOMAINS:
            for seed in range(args.seeds):
                for mode in MODES:
                    case = make_case(domain, seed, mode)
                    for stage in range(6):
                        row, trace = collect(case, stage, args.repetitions)
                        rows.write(json.dumps(row, separators=(",", ":")) + "\n")
                        runs.write(json.dumps(trace, separators=(",", ":")) + "\n")
    raw.with_suffix(".tmp").replace(raw)
    ann.with_suffix(".tmp").replace(ann)


if __name__ == "__main__":
    main()
