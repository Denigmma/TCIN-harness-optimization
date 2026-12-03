"""Export verified aggregate free-GPU session statistics without contacting any provider."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.remote_advisor_kaggle import PREDICTION_HASH, ROOT, SLUG
from scripts.remote_advisor_supervisor import (
    checked_proof,
    digest,
    read,
    readonly,
    verify_result,
)
from scripts.remote_advisor_verify import describe_timing
from tcin_harness.remote_advisor import (
    MODEL_FILES_HASH,
    PROTOCOL,
    TIERS,
    verify_weights,
)
from tcin_harness.remote_advisor_crypto import FILE_TRANSPORT


def bracket_quota(before, after_samples, controller, sessions):
    """Report a tightly bracketed account change, never bill it to one kernel."""
    result = {"session_attributable_quota_seconds": None}
    start = controller.get("submitted_at")
    stop = controller.get("completed_at")
    if not start or not stop or not before:
        return {**result, "status": "missing_submission_or_completion_evidence"}
    if not 0 <= start - before["observed_at"] <= 120:
        return {**result, "status": "no_nearby_pre_submission_sample"}
    candidates = [
        sample for sample in after_samples if 0 <= sample["observed_at"] - stop <= 120
    ]
    if not candidates:
        return {**result, "status": "no_nearby_post_completion_sample"}
    after = min(candidates, key=lambda x: x["observed_at"])
    lo, hi = before["observed_at"], after["observed_at"]
    if any(
        c.get("session") != controller.get("session")
        and c.get("submitted_at") is not None
        and c["submitted_at"] <= hi
        and (c.get("completed_at") or float("inf")) >= lo
        for c in sessions
    ):
        return {**result, "status": "overlap_with_another_observed_session"}
    if (
        before["reset"] != after["reset"]
        or before["allowed_seconds"] != after["allowed_seconds"]
        or any(
            q["pay_to_scale"] is not False or q["reserved_seconds"]
            for q in (before, after)
        )
    ):
        return {**result, "status": "incomparable_account_samples"}
    used = after["used_seconds"] - before["used_seconds"]
    decrease = (
        before["reported_unreserved_seconds"] - after["reported_unreserved_seconds"]
    )
    if used < 0 or abs(used - decrease) > 0.1:
        return {**result, "status": "inconsistent_account_samples"}
    return {
        **result,
        "status": "account_interval_only",
        "sample_before_utc": lo,
        "sample_after_utc": hi,
        "remaining_after_seconds": after["reported_unreserved_seconds"],
        "observed_decrease_seconds": decrease,
        "reset_utc": after["reset"],
    }


def classify(records, probes, terminal_count=None):
    """Separate unique verified native forwards from synthetic prewarm calls."""
    identifiers = {r["id"] for r in records}
    if len(identifiers) != len(records):
        raise ValueError("Duplicate GPU result identifiers")
    if terminal_count is not None and (
        terminal_count != len(records) or not probes <= identifiers
    ):
        raise ValueError("Terminal receipt differs from durable verified records")
    grouped = defaultdict(list)
    for row in records:
        if row["id"] not in probes:
            grouped[row["tier"]].append(row)
    summaries = {}
    for tier in TIERS:
        group = grouped[tier]
        summaries[tier] = {
            "unique_states": len(group),
            "hints_emitted": sum(r["intervene"] for r in group),
            "predictor_seconds": describe_timing(r["gpu_seconds"] for r in group),
            "devices": dict(Counter(r["gpu"] for r in group)),
        }
    return {
        "verified_native_forwards": len(records),
        "verified_probe_forwards": len(probes & identifiers),
        "ordinary_unique_model_states": len(identifiers - probes),
        "ordinary_by_tier": summaries,
    }


def check_admission(home, submitted_at, ordinary):
    """Match a recent signed-off backlog by exact set digest without publishing IDs."""
    events = home / "wave-events.jsonl"
    if not submitted_at or not events.is_file():
        return {"status": "no_admission_manifest"}
    starts = [
        row
        for row in map(json.loads, events.read_text().splitlines())
        if row["event"] in {"explicit_one_wave", "wave_start"}
        and 0 <= submitted_at - row["utc"] <= 300
    ]
    for start in reversed(starts):
        initial = sorted(r["id"] for r in ordinary if r["enqueued_at"] <= start["utc"])
        if (
            len(initial) == start["natural_pending"]
            and digest(initial) == start["pending_sha256"]
        ):
            return {
                "status": "exact_initial_set_verified",
                "kind": start["kind"],
                "initial_unique_states": len(initial),
                "new_arrivals_scored": len(ordinary) - len(initial),
            }
    return {"status": "initial_set_unverified" if starts else "no_admission_manifest"}


def summarize_session(home, folder, controller, samples, controls):
    """Check receipt links and each durable row before computing public counts."""
    version = controller.get("version")
    phase = controller.get("phase")
    result = {
        "version": version,
        "controller_phase": phase,
        "kaggle_status": controller.get("kaggle_status"),
        "submitted_at_utc": controller.get("submitted_at"),
        "first_running_at_utc": controller.get("first_running_at"),
        "terminal_at_utc": controller.get("completed_at"),
        "terminal_receipt_sha256": None,
        "prewarm_receipt_sha256": None,
        "worker_wall_seconds": None,
    }
    before = folder / "quota-at-submission.json"
    result["quota"] = bracket_quota(
        read(before) if before.is_file() else None, samples, controller, controls
    )
    if not (home / "remote.sqlite3").is_file():
        return {**result, "status": "missing_private_queue"}, []
    with readonly(home) as db:
        raw = db.execute(
            "SELECT id, payload, result FROM jobs WHERE owner=? AND result IS NOT NULL",
            (folder.name,),
        ).fetchall()
    if not (folder / "verified-smoke.json").is_file():
        status = (
            "failed_before_verified_prewarm"
            if phase == "failed"
            else "awaiting_verified_prewarm"
        )
        if phase == "complete":
            status = "missing_prewarm_for_terminal_version"
        return {
            **result,
            "status": status,
            "native_rows_without_published_proof": len(raw),
            "verified_native_forwards": 0,
            "verified_probe_forwards": 0,
            "ordinary_unique_model_states": 0,
        }, []
    evidence = checked_proof(home, folder.name)
    smoke = read(folder / "verified-smoke.json")
    probes = {v["id"] for v in smoke["predictions"]}
    result["prewarm_receipt_sha256"] = evidence["prewarm_receipt_sha256"]
    result["verified_prewarm_at_utc"] = smoke["verified_at"]
    result["prewarm_probe_states"] = smoke["distinct_states"]
    result["prewarm_forwards_by_tier"] = dict(
        Counter(r["tier"] for r in smoke["predictions"])
    )
    file_mode = evidence.get("transport") == FILE_TRANSPORT
    result["transport"] = evidence.get("transport", "historical_warm")
    records = []
    for key, payload, encoded in raw:
        tier = json.loads(payload)["tier"]
        provenance = verify_result(home, key, tier)
        if (
            provenance is None
            or provenance["session"] != folder.name
            or provenance["prewarm_receipt_sha256"]
            != evidence["prewarm_receipt_sha256"]
        ):
            raise ValueError(
                "Verified result is absent or belongs to another authenticated session"
            )
        if key not in probes:
            available = (
                provenance["completed_at"] if file_mode else provenance["claimed_at"]
            )
            if available is None or available + 0.001 < smoke["verified_at"]:
                raise ValueError("Missing proof before ordinary work became available")
        value = json.loads(encoded)
        records.append(
            {
                "id": key,
                "tier": tier,
                "enqueued_at": provenance["enqueued_at"],
                "intervene": value["value"]["intervene"],
                "gpu_seconds": provenance["gpu_seconds"],
                "gpu": value["gpu"],
            }
        )
    receipt_path = folder / "remote-advisor.json"
    terminal_count = None
    status = (
        "running_partial_verified"
        if phase not in {"failed", "complete"}
        else "failed_after_verified_prewarm"
    )
    if phase == "complete":
        status = "missing_terminal_receipt"
        if receipt_path.is_file():
            receipt = read(receipt_path)
            metadata = (
                {
                    k: v
                    for k, v in receipt.items()
                    if k not in {"outputs", "signature", "probe_ids"}
                }
                if file_mode
                else receipt
            )
            if (
                metadata != controller.get("receipt")
                or controller.get("kaggle_status") != "complete"
                or receipt["session"] != folder.name
                or receipt["worker_public"] != evidence["worker_public"]
                or receipt["predictor_source"] != PREDICTION_HASH
                or receipt["protocol"] != PROTOCOL
            ):
                raise ValueError(
                    "Private terminal evidence does not match the pinned controller"
                )
            verify_weights(receipt["sha256"])
            terminal_count = receipt["completed"]
            result["terminal_receipt_sha256"] = hashlib.sha256(
                receipt_path.read_bytes()
            ).hexdigest()
            result["worker_wall_seconds"] = receipt["wall_seconds"]
            result["first_observed_running_to_terminal_receipt_seconds"] = (
                controller["completed_at"] - controller["first_running_at"]
                if controller.get("first_running_at")
                else None
            )
            status = "complete_verified"
    ordinary = [
        r for r in records if r["id"] not in probes and status == "complete_verified"
    ]
    if status == "complete_verified":
        result["admission"] = check_admission(
            home, controller.get("submitted_at"), ordinary
        )
        if file_mode:
            manifest = read(folder / "packet-manifest.json")
            expected = set(manifest["ids"]) - probes
            if expected != {row["id"] for row in ordinary}:
                raise ValueError(
                    "Authenticated packet differs from its ordinary state manifest"
                )
            result["sealed_file_packet"] = {
                "exact_input_set_verified": True,
                "ordinary_states_at_packaging": len(expected),
                "all_predictions_published_after_local_verification": True,
                "format": FILE_TRANSPORT,
            }
    return {
        **result,
        "status": status,
        **classify(records, probes, terminal_count),
    }, ordinary


def export(homes):
    """Read archived sessions and show missing versions explicitly."""
    found, pending, sources = {}, [], {}
    controls = []
    samples = []
    for home in homes:
        if not (home / "sessions").is_dir():
            sources[home.name] = "private_archive_unavailable"
            continue
        sources[home.name] = "present"
        log = home / "quota-samples.jsonl"
        if log.is_file():
            samples.extend(
                json.loads(line) for line in log.read_text().splitlines() if line
            )
        for folder in sorted((home / "sessions").iterdir()):
            meta = folder / "controller.json"
            if not meta.is_file():
                pending.append(
                    {"version": None, "status": "no_versioned_controller_record"}
                )
                continue
            c = read(meta)
            controls.append(c)
            if c.get("version") is None:
                pending.append(
                    {
                        "version": None,
                        "status": "no_pinned_version",
                        "controller_phase": c.get("phase"),
                    }
                )
                continue
            version = c["version"]
            if version in found:
                raise ValueError(
                    f"Multiple controller owners for kernel version {version}"
                )
            found[version] = home, folder, c
    sessions, ordinary = [], []
    for version in range(1, max(found, default=0) + 1):
        if version not in found:
            sessions.append(
                {"version": version, "status": "private_archive_unavailable"}
            )
            continue
        summary, rows = summarize_session(*found[version], samples, controls)
        sessions.append(summary)
        ordinary.extend(rows)
    closed = [s for s in sessions if s["status"] == "complete_verified"]
    registry = {
        r["encoder"]: r
        for r in read(ROOT / "testing/bench/results/trained-summary.json")
        if r["encoder"] in TIERS and r["variant"] == "full"
    }
    verify_weights(
        {
            tier: {
                key: value["sha256"]
                for key, value in row["checkpoint"]["files"].items()
            }
            for tier, row in registry.items()
        }
    )
    return {
        "kernel_slug": SLUG,
        "registered_model_kernels": {
            tier: row["kernel"] for tier, row in registry.items()
        },
        "predictor_source_sha256": PREDICTION_HASH,
        "registered_checkpoint_manifest_sha256": MODEL_FILES_HASH,
        "scope": "Two registered advisors. Ordinary counts are distinct authenticated model-state pairs. P95 is nearest rank. Pooled timings include only reconciled terminal versions.",
        "quota_scope": "Kaggle reports account-wide samples. An interval can include other account activity. There is no per-kernel allocation ledger in these inputs; session-attributable quota is null and account intervals are never summed.",
        "archives": sources,
        "sessions": sessions + pending,
        "terminal_totals": {
            "verified_versions": len(closed),
            "ordinary_unique_model_states": len(ordinary),
            "verified_probe_forwards": sum(
                s["verified_probe_forwards"] for s in closed
            ),
            "verified_native_forwards": sum(
                s["verified_native_forwards"] for s in closed
            ),
            "worker_wall_seconds_sum": sum(s["worker_wall_seconds"] for s in closed),
            "ordinary_by_tier": classify(ordinary, set())["ordinary_by_tier"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queue",
        type=Path,
        action="append",
        help="Private queue directory, repeatable",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "testing/bench/results/variant-a-v1/gpu-sessions.json",
    )
    args = parser.parse_args()
    data = export(
        args.queue
        or [ROOT / "runs/remote-advisor-smoke", ROOT / "runs/variant-a-v1/advisor"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"{data['terminal_totals']['verified_versions']} verified terminal versions in {args.output}"
    )


if __name__ == "__main__":
    main()
