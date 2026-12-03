"""Verify that two trained predictors handled both frozen synthetic smoke states."""

import hashlib
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from functools import lru_cache

from scripts.remote_advisor_kaggle import PREDICTION_HASH
from tcin_harness.remote_advisor import PROTOCOL, TIERS, request, verify_weights
from tcin_harness.remote_advisor_crypto import FILE_TRANSPORT, digest, verify_packet


def describe_timing(values):
    """Summarize distinct-state timings with a nearest-rank 95th percentile."""
    data = sorted(v for v in values if v is not None)
    if not data:
        return {"n": 0}
    return {
        "n": len(data),
        "sum": sum(data),
        "median": statistics.median(data),
        "p95_nearest_rank": data[math.ceil(0.95 * len(data)) - 1],
        "max": data[-1],
    }


def runtime_metrics(queue):
    """Aggregate unique GPU calls and queue times without exporting actor transcripts."""
    session_probes = {}
    for path in (queue.home / "sessions").glob("*/verified-smoke.json"):
        evidence = json.loads(path.read_bytes())
        session_probes[path.parent.name] = {r["id"] for r in evidence["predictions"]}
    by_scope = defaultdict(list)
    with queue.connect() as db:
        rows = db.execute("""SELECT id,owner,payload,result,claimed_at-created
            FROM jobs WHERE result IS NOT NULL""")
        for key, owner, payload, result, delay in rows:
            scope = "unclassified"
            if owner in session_probes:
                scope = "prewarm" if key in session_probes[owner] else "ordinary"
            r = json.loads(result)
            by_scope[(scope, json.loads(payload)["tier"])].append(
                (r["gpu_seconds"], delay, r["value"]["intervene"], r["gpu"])
            )
    data = []
    for (scope, tier), vals in sorted(by_scope.items()):
        data.append(
            {
                "scope": scope,
                "tier": tier,
                "unique_states": len(vals),
                "sent_hints": sum(row[2] for row in vals),
                "devices": dict(Counter(row[3] for row in vals)),
                "predictor_seconds": describe_timing(row[0] for row in vals),
                "queue_seconds": describe_timing(row[1] for row in vals),
            }
        )
    return {
        "observed_at": time.time(),
        "counts": queue.status(),
        "distinct_gpu_calls": data,
    }


def validate_packet(packet, manifest):
    """Verify the signed, ordered response to this exact private input packet."""
    verify_packet(packet)
    verify_weights(packet["sha256"])
    answers = packet["outputs"]
    ids = [r["id"] for r in answers]
    if (
        packet["transport"] != FILE_TRANSPORT
        or packet["protocol"] != PROTOCOL
        or packet["mode"] != "batch"
        or packet["predictor_source"] != PREDICTION_HASH
        or packet["session"] != manifest["session"]
        or packet["input_sha256"] != manifest["input_sha256"]
        or packet["probe_ids"] != manifest["probe_ids"]
        or packet["probe_ids"] != [ids[:2], ids[2:4]]
        or len(ids) < 4
        or len(ids) != len(set(ids))
        or ids != manifest["ids"]
        or packet["completed"] != len(ids)
        or not 0 < packet["probe_wall_seconds"] <= packet["wall_seconds"]
    ):
        raise ValueError(
            "Private output does not match the exact versioned input manifest"
        )


def verify_states(items, packet, manifest):
    """Validate all native predictions before making even one state available."""
    validate_packet(packet, manifest)
    if digest(items) != manifest["input_sha256"]:
        raise ValueError("Input records differ from the submitted manifest")
    if items[0]["record"] == items[2]["record"]:
        raise ValueError("Two distinct observable probe states are required")
    for a, b in (items[:2], items[2:4]):
        if a["record"] != b["record"] or {a["tier"], b["tier"]} != set(TIERS):
            raise ValueError("Each probe requires both registered advisors")
    probes = []
    for index, (job, answer) in enumerate(zip(items, packet["outputs"], strict=True)):
        value = answer["value"]
        names = {s["name"] for s in job["record"]["tools"]} | {"NO_TOOL"}
        if (
            request(job["tier"], job["record"]) != job
            or answer["id"] != job["id"]
            or value["tool"] not in names
            or value["strategy"] not in value["strategies"]
            or set(value["tools"]) != set(value["strategies"])
            or any(set(options) != names for options in value["tools"].values())
            or len(value["aspects"]) != 4
            or len(value["strategies"]) != 4
            or not isinstance(value["feedback"], str)
            or not isinstance(value["intervene"], bool)
            or value["intervene"] != bool(value["feedback"])
            or not math.isfinite(answer["gpu_seconds"])
            or answer["gpu_seconds"] <= 0
            or not isinstance(answer["gpu"], str)
            or not answer["gpu"]
        ):
            raise ValueError("Incomplete native checkpoint prediction")
        if index < 4:
            probes.append(
                {
                    "id": job["id"],
                    "tier": job["tier"],
                    "gpu": answer["gpu"],
                    "predictor_seconds": answer["gpu_seconds"],
                    "strategy": value["strategy"],
                    "tool": value["tool"],
                    "intervene": value["intervene"],
                }
            )
    return probes


def archive_digests(folder, meta):
    """Recheck after any file replacement, caching only verified output hashes."""
    paths = [folder / "remote-advisor.json", folder / "packet-manifest.json"]
    stamps = tuple(
        (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        for s in (p.stat() for p in paths)
    )
    return _archive_digests(
        folder,
        stamps,
        meta["terminal_receipt_sha256"],
        meta["worker_public"],
        meta["version"],
    )


@lru_cache(maxsize=16)
def _archive_digests(folder, stamps, receipt_sha, public_key, version):
    raw = (folder / "remote-advisor.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt_sha:
        raise ValueError("Archived file receipt digest changed")
    packet = json.loads(raw)
    validate_packet(packet, json.loads((folder / "packet-manifest.json").read_bytes()))
    if (
        packet["session"] != folder.name
        or packet["worker_public"] != public_key
        or version < 1
    ):
        raise ValueError("Conflicting signed session")
    return {item["id"]: digest(item) for item in packet["outputs"]}
