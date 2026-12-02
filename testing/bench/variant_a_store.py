"""Private, reproducible SQLite projections of the Variant A ordinary-arm receipts."""

import argparse
import contextlib
import hashlib
import itertools
import json
import math
import os
import re
import sqlite3
import uuid
from collections import Counter
from pathlib import Path

from tcin_harness.workbench import FIELDS
from testing.bench import journal

DATABASE = "outcomes.sqlite3"
NAMESPACE = uuid.UUID("4078f383-e846-4259-9552-a85b4191f466")
STATES = {
    "awaiting_gpu",
    "ready",
    "in_flight",
    "unknown_outcome",
    "infrastructure_error",
    "actor_failure",
    "completed",
}
INTEGER_METRICS = (
    "model_calls",
    "tool_calls",
    "advisor_calls",
    "feedback_messages",
    "input_tokens",
    "output_tokens",
    "billed_cost_calls",
    "serialized_actor_input_bytes",
)
REAL_METRICS = (
    "cost_usd",
    "provider_reported_cost_usd",
    "estimated_cost_usd",
    "elapsed_seconds",
    "advisor_seconds",
)
TELEMETRY = {
    **dict.fromkeys(INTEGER_METRICS, "INTEGER"),
    **dict.fromkeys(REAL_METRICS, "REAL"),
}
METRIC_SQL = ", ".join(f"{key} {type_name}" for key, type_name in TELEMETRY.items())
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY, actor TEXT NOT NULL, harness TEXT NOT NULL,
    condition TEXT NOT NULL, case_id TEXT NOT NULL, family TEXT NOT NULL, status TEXT NOT NULL,
    scored_success INTEGER, receipt_sha256 TEXT NOT NULL, receipt_path TEXT NOT NULL,
    receipt_bytes INTEGER NOT NULL, turn_count INTEGER NOT NULL, recovery_count INTEGER NOT NULL,
    {METRIC_SQL}, UNIQUE(actor,harness,condition,case_id)
);
CREATE INDEX IF NOT EXISTS episodes_by_cell ON episodes(actor,harness,condition,family,status);
CREATE TABLE IF NOT EXISTS turns (
    episode_id TEXT NOT NULL REFERENCES episodes(episode_id) ON DELETE CASCADE,
    turn_number INTEGER NOT NULL, status TEXT NOT NULL, is_partial INTEGER NOT NULL,
    scored_success INTEGER, grade_success INTEGER, response_format TEXT, checks_json TEXT,
    trace_ref TEXT, grade_ref TEXT, tool_names_json TEXT,
    remote_cache_hits INTEGER, remote_gpu_seconds REAL, remote_queue_seconds REAL,
    {METRIC_SQL}, PRIMARY KEY(episode_id,turn_number)
);
"""


def _name(value):
    """Validate path components before accessing a registered private file."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,150}", value
    ):
        raise ValueError("Invalid study identifier")
    return value


def _path(job):
    actor, harness, cond, case = job
    slug = "--".join(_name(s) for s in actor.split("/"))
    return Path(
        "arms", slug, _name(harness), _name(cond), "receipts", _name(case) + ".json"
    )


def _registered(design):
    config = design["config"]
    jobs = itertools.product(
        (a["id"] for a in config["actors"]),
        (h["id"] for h in config["harnesses"]),
        config["conditions"],
        itertools.chain.from_iterable(design["blocks"]),
    )
    result = {}
    for job in jobs:
        path = _path(job)
        if path in result:
            raise ValueError("Two registered jobs address the same receipt path")
        result[path] = job
    return result


@contextlib.contextmanager
def _database(study, *, readonly=False):
    """Use one consistent snapshot; make creation private even with a permissive umask."""
    path = Path(study) / DATABASE
    if readonly:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    else:
        journal.durable_directory(path.parent)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(fd)
        db = sqlite3.connect(path, timeout=60)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        if readonly:
            db.execute("PRAGMA query_only=ON")
        else:
            db.execute("PRAGMA synchronous=FULL")
            db.executescript(SCHEMA)
        db.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
        with db:
            yield db
    finally:
        db.close()


def _metrics(metrics):
    out = {}
    for k in TELEMETRY:
        v = metrics.get(k)
        if v is not None and (
            type(v) not in (int, float)
            or not math.isfinite(v)
            or v < 0
            or k in INTEGER_METRICS
            and not isinstance(v, int)
        ):
            raise ValueError("Invalid numeric receipt metric: " + k)
        out[k] = v
    return out


def _telemetry(trace):
    """Only keep counts, numeric timings and safe tool names from trace events."""
    tools = Counter()
    gpu = {}
    queues = []
    flags = []
    for event in trace:
        if event.get("event") != "tool":
            continue
        name = event.get("tool", "")
        # Model-supplied invalid tool names may contain prompt fragments.
        if isinstance(name, str) and name in FIELDS:
            tools[name] += 1
        else:
            tools["other"] += 1
        adv = event.get("advisor")
        remote = adv.get("remote_advisor") if isinstance(adv, dict) else None
        if not isinstance(remote, dict):
            continue
        hit = remote.get("cache_hit")
        if type(hit) is bool:
            flags.append(hit)
        for key in ("queue_seconds", "gpu_seconds"):
            val = remote.get(key)
            if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
                continue
            if key == "queue_seconds" and hit is not True:
                queues.append(val)
            if key == "gpu_seconds" and isinstance(remote.get("id"), str):
                ident = remote["id"]
                gpu[ident] = max(gpu.get(ident, 0), val)
    return (
        json.dumps(tools, sort_keys=True),
        sum(flags) if flags else None,
        sum(gpu.values()) if gpu else None,
        sum(queues) if queues else None,
    )


def _turn(episode, number, turn, path, *, partial=False):
    status = turn["status"]
    _name(status)
    grade = turn.get("grade") or {}
    checks = grade.get("checks")
    if checks is not None and (
        not isinstance(checks, dict)
        or any(
            not re.fullmatch(
                r"(?:[a-z][a-z0-9_]{0,79}|draft_[A-Z0-9][A-Z0-9-]{0,70})", k
            )
            or type(v) is not bool
            for k, v in checks.items()
        )
    ):
        raise ValueError("Invalid grader checks")
    verdict = grade.get("success")
    if verdict is not None and type(verdict) is not bool:
        raise ValueError("Invalid grader verdict")
    fmt = grade.get("response_format")
    if fmt not in {None, "json", "natural", "unparsed", "unscored"}:
        raise ValueError("Invalid grader format")
    scored = (
        int(verdict)
        if status == "completed" and verdict is not None and fmt != "unscored"
        else 0
        if status
        in {
            "actor_failure",
            "actor_output_limited",
            "actor_output_stopped",
            "budget_exhausted",
        }
        else None
    )
    root = path.as_posix() + f"#/turns/{number - 1}/"
    tools, hits, gpu, queue = _telemetry(turn.get("trace", []))
    return {
        "episode_id": episode,
        "turn_number": number,
        "status": status,
        "is_partial": int(partial),
        "scored_success": scored,
        "grade_success": None if verdict is None else int(verdict),
        "response_format": fmt,
        "checks_json": json.dumps(checks, sort_keys=True)
        if checks is not None
        else None,
        "trace_ref": root + "trace" if "trace" in turn else None,
        "grade_ref": root + "grade" if grade else None,
        "tool_names_json": tools,
        "remote_cache_hits": hits,
        "remote_gpu_seconds": gpu,
        "remote_queue_seconds": queue,
        **_metrics(turn.get("metrics", {})),
    }


def _project(job, path, raw, receipt):
    actor, harness, cond, case = job
    if (
        receipt["id"] != case
        or receipt["family"] != case.rsplit("-", 1)[0]
        or receipt["status"] not in STATES
    ):
        raise ValueError("Ordinary receipt identity or state mismatch")
    episode = str(
        uuid.uuid5(NAMESPACE, json.dumps(job, ensure_ascii=True, separators=(",", ":")))
    )
    status = receipt["status"]
    turns = [
        _turn(
            episode,
            i,
            t,
            path,
            partial=status == "awaiting_gpu" and i == len(receipt["turns"]),
        )
        for i, t in enumerate(receipt["turns"], 1)
    ]
    if status == "completed" and (
        len(turns) != 2
        or any(t["status"] != "completed" or t["scored_success"] is None for t in turns)
        or type(receipt.get("success")) is not bool
        or receipt["success"] != all(t["scored_success"] for t in turns)
    ):
        raise ValueError("Completed receipt disagrees with its grades")
    if status == "actor_failure" and receipt.get("success") is not False:
        raise ValueError("Invalid actor-failure outcome")
    result = (
        int(receipt["success"]) if status in {"completed", "actor_failure"} else None
    )
    recorded = len(turns)
    active = receipt.get("active_turn_metrics")
    if active is not None or receipt.get("active_turn") is not None:
        n = receipt.get("active_turn", recorded + 1)
        if n != recorded + 1:
            raise ValueError("Invalid pending turn number")
        turns.append(
            _turn(
                episode,
                n,
                {"status": status, "metrics": active or {}},
                path,
                partial=True,
            )
        )
    # During write-ahead, the prior top-level totals may still refer to the preceding turn.
    overall = _metrics(receipt.get("metrics", {}))
    if active is not None or receipt.get("active_turn") is not None:
        for k in TELEMETRY:
            xs = [t[k] for t in turns if t[k] is not None]
            overall[k] = sum(xs) if xs else None
    return (
        {
            "episode_id": episode,
            "actor": actor,
            "harness": harness,
            "condition": cond,
            "case_id": case,
            "family": receipt["family"],
            "status": status,
            "scored_success": result,
            "receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "receipt_path": path.as_posix(),
            "receipt_bytes": len(raw),
            "turn_count": recorded,
            "recovery_count": len(receipt.get("recovery", [])),
            **overall,
        },
        turns,
    )


def _write(db, table, row):
    keys = ",".join(row)
    binds = ",".join("?" for _ in row)
    db.execute(f"INSERT INTO {table}({keys}) VALUES({binds})", tuple(row.values()))


def _replace(db, episode, turns):
    db.execute("DELETE FROM episodes WHERE episode_id=?", (episode["episode_id"],))
    _write(db, "episodes", episode)
    for t in turns:
        _write(db, "turns", t)


def index_episode(study, job, receipt):
    """Project the authoritative fsynced receipt, including when a stale callback arrives."""
    if receipt.get("id") != job[3]:
        raise ValueError("Caller receipt does not identify this job")
    path = _path(job)
    with _database(study) as db:
        raw = (Path(study) / path).read_bytes()
        current = json.loads(raw)
        episode, turns = _project(job, path, raw, current)
        _replace(db, episode, turns)
    return {
        "episode_id": episode["episode_id"],
        "receipt_sha256": episode["receipt_sha256"],
        "turn_rows": len(turns),
        "caller_receipt_was_current": current == receipt,
    }


def _sources(study, design):
    study = Path(study)
    registered = _registered(design)
    for file in sorted(study.glob("arms/*/*/*/receipts/*.json")):
        path = file.relative_to(study)
        if path not in registered:
            raise ValueError("Unregistered ordinary receipt: " + str(path))
        raw = file.read_bytes()
        yield _project(registered[path], path, raw, json.loads(raw))


def rebuild(study, design):
    """Atomically reconstruct the index in one SQLite transaction from main receipts."""
    count = turns = 0
    with _database(study) as db:
        db.execute("DELETE FROM episodes")
        for ep, ts in _sources(study, design):
            _replace(db, ep, ts)
            count += 1
            turns += len(ts)
    return {"episodes": count, "turns": turns}


def check(study, design):
    """Compare all projections and hashes. Use a quiescent receipt tree for a final check."""
    problems = []
    count = turns = 0
    with _database(study, readonly=True) as db:
        existing = {r[0] for r in db.execute("SELECT episode_id FROM episodes")}
        for ep, ts in _sources(study, design):
            key = ep["episode_id"]
            found = db.execute(
                "SELECT * FROM episodes WHERE episode_id=?", (key,)
            ).fetchone()
            original = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM turns WHERE episode_id=? ORDER BY turn_number",
                    (key,),
                )
            ]
            if found is None or dict(found) != ep or original != ts:
                problems.append(ep["receipt_path"])
            existing.discard(key)
            count += 1
            turns += len(ts)
        orphaned = len(list(db.execute("PRAGMA foreign_key_check")))
    return {
        "ok": not (problems or existing or orphaned),
        "episodes": count,
        "turns": turns,
        "mismatched_receipts": problems,
        "stale_episode_ids": sorted(existing),
        "foreign_key_errors": orphaned,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["rebuild", "check"])
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument(
        "--design",
        type=Path,
        default=Path(__file__).with_name("manifests") / "variant-a-v1.json",
    )
    args = parser.parse_args()
    result = (rebuild if args.command == "rebuild" else check)(
        args.study, journal.read_json(args.design)
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result.get("ok", True) else 1)
