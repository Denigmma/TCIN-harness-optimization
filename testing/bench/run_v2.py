"""Run one arm of the frozen, two-turn Workbench v2 benchmark."""

import argparse
import hashlib
import json
import os
import platform
import sys
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean

from tcin_harness import catalog, run_turn
from tcin_harness.context import DEFAULT_MODE, MODES
from tcin_harness.policies import build_policy
from testing.bench import journal
from testing.bench.v2_grader import grade

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/workbench-v2"
FINAL = {"completed", "actor_failure", "infrastructure_error", "unknown_outcome"}
METRICS = (
    "model_calls",
    "tool_calls",
    "advisor_calls",
    "feedback_messages",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "billed_cost_calls",
    "provider_reported_cost_usd",
    "estimated_cost_usd",
    "elapsed_seconds",
    "serialized_actor_input_bytes",
)


def corpus(folder):
    """Verify public cases and hidden outcome records before any model calls."""
    manifest = journal.read_json(folder / "manifest.json")
    collections = []
    for name in ("original/cases.jsonl", "annotated/outcomes.jsonl"):
        p = folder / name
        buf = p.read_bytes()
        if hashlib.sha256(buf).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Corpus digest mismatch: {name}")
        rows = [json.loads(line) for line in buf.splitlines()]
        if [r["id"] for r in rows] != manifest["ids"] or len(
            set(manifest["ids"])
        ) != len(rows):
            raise ValueError(f"Invalid panel ordering or duplicate IDs in {name}")
        collections.append({r["id"]: r for r in rows})
    if (
        len(collections[0]) != manifest["cases"]
        or any(
            len(c["messages"]) != manifest["turns_per_case"]
            for c in collections[0].values()
        )
        or any(
            len(g["turns"]) != manifest["turns_per_case"]
            for g in collections[1].values()
        )
    ):
        raise ValueError("Invalid protocol length")
    return manifest, *collections


def arm_identity(
    actor,
    harness,
    condition,
    seed,
    context_mode,
    manifest,
    checkpoint=None,
    *,
    registered_hashes=None,
):
    """Derive a reusable arm ID from explicit factors, omitting checkpoint data in silence."""
    if checkpoint is not None and registered_hashes is not None:
        raise ValueError("Choose registered or on-disk checkpoint identity")
    if (condition in {"checkpoint", "support-ranker"}) != (
        checkpoint is not None or registered_hashes is not None
    ):
        raise ValueError("This condition and the supplied checkpoint are incompatible")
    weights = (
        registered_hashes
        if registered_hashes is not None
        else journal.checkpoint_hashes(checkpoint)
    )
    weights = weights or {}
    if (
        condition in {"checkpoint", "support-ranker"}
        and not {
            "model.json",
            "heads.safetensors",
            "adapter/adapter_config.json",
            "adapter/adapter_model.safetensors",
        }
        <= weights.keys()
    ):
        raise ValueError("Incomplete checkpoint")
    return {
        "benchmark": manifest["benchmark"],
        "corpus_sha256": manifest["sha256"],
        "actor": actor,
        "harness": harness,
        "condition": condition,
        "seed": seed,
        "context_mode": context_mode,
        "checkpoint_sha256": weights,
    }


def protocol_fingerprint(registry=None):
    """Identify executable inference, evaluator, actual actor registry and backend dependencies."""
    fingerprint = journal.protocol_hashes()
    for path in (
        Path(__file__).resolve(),
        Path(__file__).with_name("v2_grader.py").resolve(),
    ):
        fingerprint[str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    fingerprint["effective_actor_registry"] = journal.digest(
        catalog() if registry is None else registry
    )
    fingerprint["python_implementation"] = (
        f"{sys.implementation.name}-{sys.version_info[:3]}"
    )
    for package in (
        "openai",
        "openai-agents",
        "langgraph",
        "claude-agent-sdk",
        "httpx",
        "torch",
        "transformers",
        "peft",
        "safetensors",
        "accelerate",
        "bitsandbytes",
        "tokenizers",
    ):
        try:
            fingerprint["package:" + package] = version(package)
        except PackageNotFoundError:
            fingerprint["package:" + package] = "absent"
    fingerprint["host_architecture"] = f"{platform.system()}-{platform.machine()}"
    if (
        os.getenv("TCIN_ENABLE_LIVE") == "1"
        and fingerprint["package:torch"] != "absent"
    ):
        import torch

        if torch.cuda.is_available():
            fingerprint["inference_device"] = str(
                (
                    torch.cuda.get_device_name(0),
                    torch.cuda.get_device_capability(0),
                    torch.version.cuda,
                )
            )
        else:
            fingerprint["inference_device"] = "cpu"
    return fingerprint


def verify_live_base(checkpoint):
    """Reject an unrelated local backbone override before a provider can see the first turn."""
    if checkpoint is None:
        return
    spec = journal.read_json(checkpoint / "model.json")["encoder"]
    override = os.getenv("TCIN_BASE_MODEL_DIR")
    base = (
        Path(override)
        if override
        else Path(os.getenv("TCIN_BASE_MODEL_ROOT", ROOT / "outputs/backbones"))
        / spec["model_id"]
        / spec["revision"]
    )
    manifest = base / "tcin-snapshot.json"
    if not override and not manifest.is_file():
        return  # The model loader requests the pinned Hugging Face model ID and revision.
    if not manifest.is_file():
        raise ValueError(
            "Paid local backbone overrides require the verified tcin-snapshot.json"
        )
    snapshot = journal.read_json(manifest)
    if any(
        snapshot.get(k) != spec[k] for k in ("model_id", "revision")
    ) or not snapshot.get("sha256"):
        raise ValueError("Local backbone metadata differs from the planned checkpoint")


def location(out, identity):
    """Give control and treatment arms stable directories independent of subset selection."""
    return out / f"{identity['condition']}-{journal.digest(identity)[:24]}"


def metrics(rows):
    """Accumulate real observed costs and local serialized input sizes across completed calls."""
    return {k: sum(r["metrics"].get(k, 0) for r in rows) for k in METRICS}


def execute(
    case,
    contracts,
    identity,
    advisor,
    folder,
    prior,
    *,
    turn_options=None,
    failure_metadata=None,
    wave_checkpoint=None,
):
    """Place a write-ahead receipt before each billed boundary and persist every finished turn."""
    path = folder / "receipts" / (case["id"] + ".json")
    entry = prior or {
        "id": case["id"],
        "family": case["family"],
        "status": "ready",
        "turns": [],
    }
    if entry["status"] == "in_flight":
        entry.update(
            status="unknown_outcome",
            problem="Interrupted while a turn may have been billed",
        )
        journal.save(path, entry)
        return entry
    if entry["status"] in FINAL:
        return entry
    history, state = [], case["world"]
    if entry["turns"]:
        latest = entry["turns"][-1]
        history, state = latest["history"], latest["state"]
    for i in range(len(entry["turns"]), len(case["messages"])):
        entry.update(status="in_flight", active_turn=i + 1)
        journal.save(path, entry)

        def record_usage(observed):
            entry["active_turn_metrics"] = observed
            journal.save(path, entry)

        try:
            options = turn_options(i + 1) if turn_options is not None else {}
            turn = run_turn(
                message=case["messages"][i],
                history=history,
                state=state,
                actor_id=identity["actor"],
                harness_id=identity["harness"],
                seed=identity["seed"],
                advisor=advisor,
                context_mode=identity["context_mode"],
                capture_errors=True,
                usage_callback=record_usage
                if identity["actor"] != "offline-scripted"
                else None,
                **options,
            )
            # Retain transport telemetry even if scoring the returned turn raises.
            entry["turns"].append(
                {
                    **turn,
                    "grade": {
                        "success": False,
                        "checks": {},
                        "receipt": None,
                        "response_format": "unscored",
                    },
                }
            )
            entry.pop("active_turn_metrics", None)
            deferred = (
                wave_checkpoint is not None
                and turn.get("error_class") == "AdvisorDeferred"
            )
            if not deferred:
                entry["turns"][-1]["grade"] = grade(
                    case,
                    contracts,
                    i,
                    turn["state"],
                    turn["answer"] or "",
                    turn["trace"],
                )
            if turn["status"] != "completed":
                entry["status"] = (
                    "infrastructure_error"
                    if turn["status"] == "infrastructure_error"
                    else "actor_failure"
                )
                entry["problem"] = turn.get("error_class", turn["status"])
                if failure_metadata and entry["problem"] == "AdvisorTimeout":
                    entry["advisor_request_id"] = failure_metadata["advisor_request_id"]
            else:
                history, state = turn["history"], turn["state"]
                entry["status"] = (
                    "ready" if i + 1 < len(case["messages"]) else "completed"
                )
            if wave_checkpoint is not None:
                wave_checkpoint(entry, turn)
        except Exception as exc:  # noqa: BLE001 - preserve partial externally billed episodes
            entry.update(status="infrastructure_error", problem=type(exc).__name__)
        entry["metrics"] = metrics(
            entry["turns"]
            + (
                [{"metrics": entry["active_turn_metrics"]}]
                if "active_turn_metrics" in entry
                else []
            )
        )
        entry["success"] = entry["status"] == "completed" and all(
            t["grade"]["success"] for t in entry["turns"]
        )
        entry.pop("active_turn", None)
        journal.save(path, entry)
        if entry["status"] in FINAL or entry["status"] == "awaiting_gpu":
            break
    return entry


def summarize(expected, rows):
    """Distinguish observed task failures, infra failures, uncertain billing and missing cases."""
    statuses = Counter(r["status"] for r in rows)
    task = [r for r in rows if r["status"] in ("completed", "actor_failure")]
    passed = sum(r["success"] for r in task)
    sample = [t for r in rows for t in r["turns"]]
    partial = [
        {"metrics": r["active_turn_metrics"]}
        for r in rows
        if "active_turn_metrics" in r
    ]
    all_metrics = metrics(sample + partial)
    return {
        "expected_cases": len(expected),
        "recorded_cases": len(rows),
        "missing": sorted(set(expected) - {r["id"] for r in rows}),
        "status_counts": dict(statuses),
        "known_task_outcomes": len(task),
        "successful_cases": passed,
        "task_success_rate": passed / len(task) if task else None,
        "acknowledged_partial_turns": len(partial),
        "episodes_with_uncertain_final_billing": sum(
            r["status"] in ("unknown_outcome", "in_flight", "infrastructure_error")
            for r in rows
        ),
        "observed_turn_receipts": len(sample),
        "completed_turns": sum(t["status"] == "completed" for t in sample),
        "response_formats": dict(
            Counter(t["grade"]["response_format"] for t in sample)
        ),
        "passed_turns": sum(
            t["status"] == "completed" and t["grade"]["success"] for t in sample
        ),
        "observed_metrics": all_metrics,
        "family_success": {
            f: {
                "passed": sum(r["success"] for r in task if r["family"] == f),
                "known": sum(r["family"] == f for r in task),
            }
            for f in sorted({r["family"] for r in rows})
        },
    }


def paired(rows, control_folder):
    """Report within-case rescues and harms against the same immutable silence receipts."""
    wins = losses = draws = 0
    by_family = {}
    unmatched = []
    for r in rows:
        path = control_folder / "receipts" / (r["id"] + ".json")
        if not path.exists():
            unmatched.append(r["id"])
            continue
        c = journal.read_json(path)
        if c["status"] not in ("completed", "actor_failure") or r["status"] not in (
            "completed",
            "actor_failure",
        ):
            unmatched.append(r["id"])
            continue
        change = int(r["success"]) - int(c["success"])
        wins += change > 0
        losses += change < 0
        draws += change == 0
        by_family.setdefault(r["family"], []).append(change)
    return {
        "matched": wins + losses + draws,
        "rescued": wins,
        "harmed": losses,
        "tied": draws,
        "unmatched": unmatched,
        "delta_success": (wins - losses) / (wins + losses + draws)
        if wins + losses + draws
        else None,
        "mean_delta_by_template": {f: mean(values) for f, values in by_family.items()},
    }


def run(args):
    """Select the frozen subset and resume one compatible actor/harness/condition."""
    from tcin_harness.actors import supports_actor

    manifest, cases, outcomes = corpus(args.data)
    registry = catalog()
    if args.actor not in {a["id"] for a in registry["actors"]} or args.harness not in {
        a["id"] for a in registry["harnesses"]
    }:
        raise ValueError("Unknown actor or harness")
    if not supports_actor(args.harness, args.actor, registry):
        raise ValueError("Incompatible actor/harness pair")
    if args.actor != "offline-scripted" and (
        not args.live
        or os.getenv("TCIN_ENABLE_LIVE") != "1"
        or not os.getenv("OPENROUTER_API_KEY")
    ):
        raise ValueError(
            "A live run requires --live, TCIN_ENABLE_LIVE=1 and an OpenRouter key"
        )
    if args.condition == "fixture" and args.actor != "offline-scripted":
        raise ValueError("Fixture advice is available only in the offline smoke")
    selected = args.case_id or manifest["ids"]
    if (
        len(set(selected)) != len(selected)
        or set(selected) - set(cases)
        or args.limit is not None
        and args.limit < 1
    ):
        raise ValueError("Invalid case selection")
    selected = selected[: args.limit]
    identity = arm_identity(
        args.actor,
        args.harness,
        args.condition,
        args.seed,
        args.context_mode,
        manifest,
        args.checkpoint,
    )
    folder = location(args.output, identity)
    if getattr(args, "expected_arm_id", None) and args.expected_arm_id != folder.name:
        raise ValueError("Checkpoint or corpus differs from the parent study arm")
    fingerprint = protocol_fingerprint(registry)
    if getattr(
        args, "expected_protocol", None
    ) and args.expected_protocol != journal.digest(fingerprint):
        raise ValueError(
            "Child runtime or registry differs from the parent study protocol"
        )
    if args.actor != "offline-scripted":
        verify_live_base(args.checkpoint)
    rows = []
    new_uncertain = []
    with journal.run_lock(folder):
        journal.verify_run(
            folder,
            "arm.json",
            {"identity": identity, "protocol_sha256": fingerprint},
            args.resume,
        )
        journal.durable_directory(folder / "receipts")
        advisor = None
        loaded = False
        for key in selected:
            file = folder / "receipts" / (key + ".json")
            old = journal.read_json(file) if file.exists() else None
            old_status = old["status"] if old else None
            if (not old or old["status"] == "ready") and not loaded:
                advisor = (
                    build_policy(args.condition, checkpoint=args.checkpoint)
                    if args.condition != "silence"
                    else None
                )
                loaded = True
            if old and (
                old.get("id") != key or old.get("family") != cases[key]["family"]
            ):
                raise ValueError("Receipt does not match the requested case")
            rows.append(
                execute(
                    cases[key], outcomes[key]["turns"], identity, advisor, folder, old
                )
            )
            if rows[-1]["status"] in {"unknown_outcome", "infrastructure_error"} and (
                old is None or old_status not in FINAL
            ):
                new_uncertain.append(key)
                if getattr(args, "stop_on_uncertain", False):
                    # Existing later receipts are still counted; unstarted tasks remain missing.
                    for pending in selected[len(rows) :]:
                        saved = folder / "receipts" / (pending + ".json")
                        if saved.exists():
                            rows.append(journal.read_json(saved))
                    break
        info = summarize(selected, rows)
        info["new_uncertain_cases"] = new_uncertain
        info["arm_id"] = folder.name
        info["case_ids"] = selected
        if args.condition != "silence":
            control = arm_identity(
                args.actor,
                args.harness,
                "silence",
                args.seed,
                args.context_mode,
                manifest,
            )
            control_folder = location(args.output, control)
            header = control_folder / "arm.json"
            if (
                header.exists()
                and journal.read_json(header)["protocol_sha256"] != fingerprint
            ):
                raise ValueError("Stored control was run with a different protocol")
            info["comparison_to_silence"] = paired(rows, control_folder)
        journal.save(
            folder / ("summary-" + journal.digest(selected)[:12] + ".json"), info
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def main():
    """Expose the single-arm benchmark for local offline or explicitly enabled live use."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument(
        "--condition",
        required=True,
        choices=("silence", "checkpoint", "support-ranker", "fixture"),
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--case-id", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--context-mode", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-on-uncertain",
        action="store_true",
        help="Pause after a newly uncertain or infrastructure-failed case",
    )
    parser.add_argument("--expected-arm-id", help=argparse.SUPPRESS)
    parser.add_argument("--expected-protocol", help=argparse.SUPPRESS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
