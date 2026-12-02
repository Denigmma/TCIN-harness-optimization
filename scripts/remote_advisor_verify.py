"""Verify that two trained predictors handled both frozen synthetic smoke states."""

import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict

from tcin_harness.remote_advisor import TIERS, canonical, request, verify_weights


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


def smoke_report(queue, registration, logs):
    """Verify local predictions against a complete, pinned private Kaggle session."""
    meta = registration["receipt"]
    verify_weights(meta["sha256"])
    owner = registration["session"]
    if (
        registration["phase"] != "complete"
        or meta.get("session") != owner
        or meta.get("mode") != "warm"
        or meta.get("completed") != 4
    ):
        raise ValueError(
            "Expected four completions in the finished private smoke session"
        )
    waves = list(map(int, re.findall(r"Scored (\d+) private requests", logs)))
    if waves != [2, 2]:
        raise ValueError(
            "The pinned Kaggle log did not attest two consecutive two-state waves"
        )
    reports = verified_states(queue, owner)
    return {
        "version": registration["version"],
        "mode": "private warm notebook",
        "wave_sizes": waves,
        "distinct_states": 2,
        "predictions": reports,
        "worker_wall_seconds": meta["wall_seconds"],
        "scope": "Native-predictor transport and reuse across waves on synthetic states.",
    }


def verified_states(queue, owner, ids=None):
    """Revalidate the persisted native decisions for the same two states and two models."""
    rows = []
    counts = Counter()
    probe_states = {}
    with queue.connect() as db:
        jobs = db.execute("SELECT payload,result FROM jobs WHERE owner=?", (owner,))
        for encoded, completed in jobs:
            job = json.loads(encoded)
            if ids is not None and job["id"] not in ids:
                continue
            if request(job["tier"], job["record"]) != job or not completed:
                raise ValueError("Missing or invalid durable smoke record")
            answer = json.loads(completed)
            value = answer["value"]
            names = {s["name"] for s in job["record"]["tools"]} | {"NO_TOOL"}
            if (
                answer["id"] != job["id"]
                or value["tool"] not in names
                or set(value["tools"][value["strategy"]]) != names
                or len(value["aspects"]) != 4
                or len(value["strategies"]) != 4
                or value["intervene"] != bool(value["feedback"])
                or not answer["gpu_seconds"] > 0
                or not answer["gpu"]
            ):
                raise ValueError("Incomplete checkpoint prediction")
            counts[job["tier"]] += 1
            probe_states.setdefault(canonical(job["record"]), set()).add(job["tier"])
            rows.append(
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
    if (
        counts != {t: 2 for t in TIERS}
        or len(probe_states) != 2
        or any(tiers != set(TIERS) for tiers in probe_states.values())
    ):
        raise ValueError(
            "Each predictor must answer the exact same pair of probe states"
        )
    return sorted(rows, key=lambda x: x["id"])


class LiveProbe:
    """Require two distinct authenticated GPU waves before enabling ordinary inference."""

    def __init__(self, items):
        self.groups = [items[:2], items[2:]]
        self.ids = [[r["id"] for r in group] for group in self.groups]
        self.proofs = []
        self.evidence = None

    def next_ids(self):
        return self.ids[len(self.proofs)] if len(self.proofs) < 2 else None

    def finish(self, broker, body):
        from scripts.remote_advisor_kaggle import PREDICTION_HASH
        from tcin_harness.remote_advisor import MODEL_FILES_HASH

        proof = body.get("probe")
        if proof is None:
            if self.next_ids():
                raise ValueError(
                    "An authenticated probe receipt is required before ordinary work"
                )
            return
        stage = proof["stage"]
        if (
            stage not in (0, 1)
            or set(proof["ids"]) != set(self.ids[stage])
            or (
                set(proof["ids"]) != {o["id"] for o in body["outputs"]}
                or proof["session"] != broker.session
                or proof["worker_public"] != broker.peer
                or proof["predictor_source"] != PREDICTION_HASH
            )
        ):
            raise ValueError("Wrong probe identity, model source, worker or input set")
        verify_weights(proof["sha256"])
        if stage < len(self.proofs):
            if self.proofs[stage] != proof:
                raise ValueError("Inconsistent replayed probe evidence")
            return
        if stage != len(self.proofs):
            raise ValueError("Out-of-order probe")
        if stage == 0:
            self.proofs.append(proof)
            broker.queue.submit(self.groups[1])
            return
        results = verified_states(
            broker.queue, broker.session, set(self.ids[0] + self.ids[1])
        )
        self.evidence = {
            "version": broker.version,
            "session": broker.session,
            "worker_public": broker.peer,
            "predictor_source": PREDICTION_HASH,
            "checkpoint_files_sha256": MODEL_FILES_HASH,
            "mode": "private warm notebook",
            "wave_sizes": [2, 2],
            "distinct_states": 2,
            "predictions": results,
            "worker_wall_seconds": proof["wall_seconds"],
            "verified_at": time.time(),
            "scope": "Two sequential native-predictor waves before enabling ordinary episodes.",
        }
        self.proofs.append(proof)
