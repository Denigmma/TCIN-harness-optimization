"""Read-only Metal proofs, independent of the weights, replay corpus and PyTorch.

The activation, ephemeral public key and receipts travel with the study archive.
Signatures bind each publication to the same worker as its warm-up. Archive
integrity still depends on retaining the study's independent snapshot digest.
"""

import fcntl
import hashlib
import json
import math
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from tcin_harness.remote_advisor import (
    MODEL_FILES_HASH,
    MODEL_HASH,
    PROTOCOL,
    TIERS,
    canonical,
    verify_weights,
)
from tcin_harness.remote_advisor_crypto import digest, verify_packet
from tcin_model.data import ASPECTS, STRATEGIES, describe_tools
from tcin_model.decision import decision

TRANSPORT = "local-metal-v1"
VERSION = 1
MAX_HEARTBEAT_AGE = 60
ROOT = Path(__file__).resolve().parents[1]
# Frozen before serving. Includes both independent Metal replays, the /15
# packet, model inventories, source hashes and 34 exact decision/text digests.
REFERENCE_SHA256 = "51cdb58168f9e62387aef9707fc41b57b3cbb061e62a77625695fb9389e201d1"
SESSION = re.compile(r"metal-[0-9a-f]{32}")
HEX = re.compile(r"[0-9a-f]{64}")


def require(condition, message):
    """Reject incomplete evidence even under optimized Python."""
    if not condition:
        raise ValueError(message)


def sha(path):
    """Stream large files without allocating a second model."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    """Read UTF-8 JSON."""
    return json.loads(Path(path).read_bytes())


def sources():
    """Identify inference code separately from the queue implementation."""
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in [
            *(
                ROOT / "local_inference" / f"{name}.py"
                for name in ("prepare", "replay", "nf4")
            ),
            *(
                ROOT / "src/tcin_model" / f"{name}.py"
                for name in ("data", "decision", "encoder", "network", "predict")
            ),
        ]
    }


def worker_sources():
    """Bind the live executor and verifier to their exact source files."""
    return {n: sha(ROOT / "local_inference" / n) for n in ("worker.py", "evidence.py")}


def activation(home, design=None):
    """Check the migration boundary, including every extra field in its digest."""
    value = read(Path(home) / "local/activation.json")
    require(
        value["transport"] == TRANSPORT
        and HEX.fullmatch(value["design_sha256"])
        and type(value["through_billing_id"]) is int
        and value["through_billing_id"] >= 0,
        "Invalid local activation",
    )
    if design is not None:
        require(value["design_sha256"] == digest(design), "Different study design")
        verify_weights({t: design["checkpoints"][t]["sha256"] for t in TIERS})
    with closing(readonly(home)) as db:
        row = db.execute("SELECT document FROM local_transition WHERE id=1").fetchone()
    require(
        row and canonical(json.loads(row[0])) == canonical(value),
        "Migration receipt differs",
    )
    return digest(value)


def validate_job(job, state, tier):
    """Recover the request identity without relying on mutable external files."""
    require(
        tier in TIERS
        and HEX.fullmatch(state)
        and set(job) == {"id", "tier", "record"}
        and job["tier"] == tier
        and job["id"] == state,
        "Wrong job or tier",
    )
    require(
        digest(
            {
                "protocol": PROTOCOL,
                "model": MODEL_HASH[tier],
                "tier": tier,
                "record": job["record"],
            }
        )
        == state,
        "Incorrect request hash",
    )


def action(value):
    """Match the exact intervention and UTF-8 message, allowing numerical drift."""
    return digest({k: value[k] for k in ("strategy", "tool", "intervene", "feedback")})


def validate_value(job, value):
    """Check catalogue support, calibrated scores, gate and exact rendered feedback."""
    names, _ = describe_tools(job["record"])

    def ordered(seq, data):
        require(set(seq) == set(data), "Mismatched score labels")
        return {k: data[k] for k in seq}

    aspects = ordered(ASPECTS, value["aspects"])
    strategies = ordered(STRATEGIES, value["strategies"])

    def grid(data):
        return {k: ordered(names, row) for k, row in ordered(STRATEGIES, data).items()}

    tools = grid(value["tools"])
    effects = value["conditional_effects"]
    if effects is not None:
        effects = grid(effects)
    require(all(0 <= v <= 1 for v in aspects.values()), "Invalid diagnostics")
    for row in [strategies, *tools.values()]:
        require(
            all(0 <= v <= 1 for v in row.values())
            and abs(sum(row.values()) - 1) < 1e-5,
            "Invalid probabilities",
        )
    expected = decision(aspects, strategies, tools, effects)
    # Entropy can differ in the final libm bit when verifying on a different CPU.
    for key, number in expected["uncertainty"].items():
        require(
            math.isclose(number, value["uncertainty"][key], abs_tol=1e-12),
            "Invalid entropy",
        )
        expected["uncertainty"][key] = value["uncertainty"][key]
    require(canonical(expected) == canonical(value), "Invalid decision or feedback")


def readonly(home):
    """Use a normal read-only SQLite snapshot, including concurrent WAL commits."""
    uri = (Path(home) / "remote.sqlite3").resolve().as_uri()
    return sqlite3.connect(uri + "?mode=ro", uri=True, timeout=30)


def folder(home, owner):
    """Validate an owner before using it as a path component."""
    require(
        isinstance(owner, str) and SESSION.fullmatch(owner), "Foreign worker identity"
    )
    return Path(home) / "local/sessions" / owner


def packet(path, owner, activation_sha, public=None):
    """Verify one independently stored session-scoped signed document."""
    value = read(path)
    verify_packet(value)
    require(
        value["session"] == owner
        and value["transport"] == TRANSPORT
        and value["version"] == VERSION
        and value["activation_sha256"] == activation_sha
        and (public is None or value["worker_public"] == public),
        "Conflicting signed evidence",
    )
    return value


def checked_action(item, evidence):
    """Verify an exact control prediction against the two frozen local repeats."""
    require(
        evidence["state_id"] == item["id"]
        and evidence["tier"] == item["tier"]
        and evidence["action_sha256"] == item["action_sha256"]
        and HEX.fullmatch(evidence["value_sha256"])
        and 0 < evidence["gpu_seconds"] < math.inf,
        "Metal reference mismatch",
    )


def session_proof(home, owner, activation_sha):
    """Verify the archived four warm-ups without loading either model."""
    path = folder(home, owner) / "session.json"
    entry = packet(path, owner, activation_sha)
    ref = entry["reference"]
    require(
        digest(ref) == REFERENCE_SHA256
        and len(ref["items"]) == 34
        and entry["checkpoint_files_sha256"] == MODEL_FILES_HASH,
        "Unregistered Metal reference",
    )
    require(len(entry["probes"]) == 4, "Incomplete warm-up")
    for item, probe in zip(ref["items"], entry["probes"]):
        checked_action(item, probe)
        require(
            action(probe["value"]) == probe["action_sha256"]
            and digest(probe["value"]) == probe["value_sha256"],
            "Inconsistent warm-up output",
        )
    proof = {
        "transport": TRANSPORT,
        "session": owner,
        "version": VERSION,
        "prewarm_receipt_sha256": sha(path),
        "worker_public": entry["worker_public"],
        "predictor_source": digest(ref["sources"]),
        "checkpoint_files_sha256": MODEL_FILES_HASH,
    }
    return entry, proof


def facts(job, owner, raw, created, claimed, finished, clock_owner):
    """Derive the same immutable timing and identity fields before and after commit."""
    result = json.loads(raw)
    require(
        clock_owner == owner
        and 0 < created <= claimed <= finished + 0.002
        and math.isfinite(finished),
        "Invalid completion clock",
    )
    require(
        result["id"] == job["id"]
        and result["gpu"] == "Apple Metal (MPS)"
        and 0 < result["gpu_seconds"] < math.inf
        and raw == canonical(result),
        "Invalid Metal result",
    )
    validate_value(job, result["value"])
    return {
        "state_id": job["id"],
        "tier": job["tier"],
        "payload_sha256": digest(job),
        "result_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "action_sha256": action(result["value"]),
        "value_sha256": digest(result["value"]),
        "enqueued_at": created,
        "claimed_at": claimed,
        "completed_at": finished,
        "queue_seconds": max(0, claimed - created),
        "gpu_seconds": result["gpu_seconds"],
        "observed_to_completion_seconds": max(0, finished - created),
    }


def _verify_local(home, state, tier):
    with closing(readonly(home)) as db:
        db.execute("BEGIN")
        row = db.execute(
            "SELECT payload,owner,result,error,created,claimed_at FROM jobs WHERE id=?",
            (state,),
        ).fetchone()
        require(row is not None, "Missing advisor state")
        payload, owner, raw, error, created, claimed = row
        job = json.loads(payload)
        validate_job(job, state, tier)
        require(
            payload == canonical(job) and error is None,
            "Damaged or failed advisor state",
        )
        known = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='local_result_evidence'"
        ).fetchone()
        anchor = (
            db.execute(
                "SELECT owner,session_sha256,receipt_sha256 FROM local_result_evidence WHERE id=?",
                (state,),
            ).fetchone()
            if known
            else None
        )
        if raw is None:
            require(anchor is None, "Missing published result")
            return None
        require(anchor and anchor[0] == owner, "No matching Metal publication")
        clock = db.execute(
            "SELECT finished_at,owner FROM wave_completion_clock WHERE id=?", (state,)
        ).fetchone()
        require(clock, "Missing completion stamp")
    mark = activation(home)
    session, proof = session_proof(home, owner, mark)
    path = folder(home, owner) / "results" / f"{state}.json"
    receipt = packet(path, owner, mark, proof["worker_public"])
    require(
        anchor[1] == receipt["session_sha256"] == proof["prewarm_receipt_sha256"]
        and anchor[2] == sha(path),
        "Changed publication evidence",
    )
    actual = facts(job, owner, raw, created, claimed, *clock)
    require(
        canonical(actual) == canonical(receipt["facts"]),
        "Queue differs from independent receipt",
    )
    for item in session["reference"]["items"]:
        if state == item["id"]:
            checked_action(item, actual)
    return {**proof, **actual, "receipt_sha256": anchor[2]}


def verify_local(home, request_id, tier):
    """Verify a committed publication or return None for a pending job only."""
    try:
        return _verify_local(Path(home), request_id, tier)
    except (
        OSError,
        sqlite3.Error,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as exc:
        raise ValueError("Unreadable Metal evidence") from exc


def verify_live(home, design):
    """Require a running sole owner and a full 34-state local admission check."""
    try:
        home = Path(home)
        mark = activation(home, design)
        base = home / "local"
        with (base / "worker.lock").open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError("No local worker lock")
            beat = read(base / "heartbeat.json")
            owner = beat["session"]
            record, proof = session_proof(home, owner, mark)
            verify_packet(beat)
            require(
                beat["status"] in ("ready", "busy")
                and type(beat["pid"]) is int
                and beat["pid"] > 0
                and -2 <= time.time() - beat["updated_at"] <= MAX_HEARTBEAT_AGE
                and beat["activation_sha256"] == mark
                and all(beat[k] == v for k, v in proof.items()),
                "Metal worker unavailable",
            )
            os.kill(beat["pid"], 0)
            require(
                record["worker_sources"] == worker_sources()
                and record["reference"]["sources"] == sources(),
                "Worker source changed",
            )
            path = folder(home, owner) / "ready.json"
            ready = packet(path, owner, mark, proof["worker_public"])
            require(
                sha(path) == beat["ready_sha256"]
                and ready["session_sha256"] == proof["prewarm_receipt_sha256"]
                and len(ready["controls"]) == 30,
                "Incomplete Metal admission",
            )
            for item, result in zip(
                record["reference"]["items"][4:], ready["controls"]
            ):
                checked_action(item, result)
            return {
                **proof,
                "status": beat["status"],
                "updated_at": beat["updated_at"],
                "ready_sha256": beat["ready_sha256"],
                "pid": beat["pid"],
            }
    except (
        OSError,
        sqlite3.Error,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as exc:
        raise ValueError("Unreadable live Metal evidence") from exc
