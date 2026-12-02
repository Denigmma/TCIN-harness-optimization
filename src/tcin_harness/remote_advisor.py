"""A durable local queue for the two released TCIN Workbench advisors."""

import hashlib
import json
import math
import os
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

TIERS = ("harrier-0.6b", "qwen3-8b")
MODEL_HASH = {
    "harrier-0.6b": "60e69d99eeb5d70a38388aa2ee8e00e56029ac610070be90eb0406b6376297d1",
    "qwen3-8b": "51b289bd261714ef27747207d416507ee195d98042b0bb526c979aae00829660",
}
MODEL_FILES_HASH = {
    "harrier-0.6b": "d868abc9cc82ee3f61206f1533123d22af2ba93b9e75cc6ffd8bbf6fa308864c",
    "qwen3-8b": "6159654c8a4f10f2e497f8246c75e1d76d2268eb67aa4461ba6043581e681771",
}
DEFAULT_QUEUE = Path("runs/variant-a-v1/advisor")
PROTOCOL = "tcin-remote-native-single-v1"


class AdvisorUnavailable(RuntimeError):
    """The transport or verified GPU inference could not complete this request."""


class AdvisorTimeout(AdvisorUnavailable):
    """The local wait expired; the same digest can be read on a later attempt."""


def canonical(obj):
    """Serialize a wire object consistently on both sides."""
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def verify_weights(files):
    """Verify the complete archived maps, including heads, adapters and calibration."""
    hashes = {
        tier: hashlib.sha256(canonical(registered).encode()).hexdigest()
        for tier, registered in files.items()
    }
    if hashes != MODEL_FILES_HASH:
        raise ValueError(
            "Remote receipt differs from the two released checkpoint manifests"
        )


@lru_cache(maxsize=1)
def registered_goals():
    """Limit remote data to the frozen synthetic first goals and matching catalogues."""
    embedded = Path(__file__).with_name("remote_advisor_panel.json")
    if embedded.exists():
        return json.loads(embedded.read_bytes())
    from .context import MAX_CHARS, clip
    from .workbench import schemas

    panel = (
        Path(__file__).resolve().parents[2] / "data/workbench-v2/original/cases.jsonl"
    )
    content = panel.read_bytes()
    if (
        hashlib.sha256(content).hexdigest()
        != "9b7db2bafc728def418bf3d2d058271854b10cc4310d31ef569fefa1835b1bcc"
    ):
        raise ValueError("Unexpected public Workbench manifest")
    allow = {}
    for line in content.splitlines():
        case = json.loads(line)
        signature = hashlib.sha256(
            canonical(schemas(case["world"])).encode()
        ).hexdigest()
        allow.setdefault(signature, []).append(
            clip(case["messages"][0], min(1100, MAX_CHARS // 10))
        )
    return allow


def request(tier, record):
    """Restrict the exported shape to synthetic Workbench states and public schemas."""
    if tier not in TIERS:
        raise ValueError(f"Unknown remote advisor tier: {tier}")
    context, tools = record["context"], record["tools"]
    if not isinstance(context, str) or not context or not isinstance(tools, list):
        raise ValueError("Invalid Workbench record")
    names = [s.get("name") for s in tools if isinstance(s, dict)]
    if (
        not names
        or len(names) != len(tools)
        or len(set(names)) != len(names)
        or not all(isinstance(n, str) and n.startswith("desk_") for n in names)
    ):
        raise ValueError("Remote advisor requires a Workbench desk catalogue")
    clean = {
        "context": context,
        "tools": [
            {k: s[k] for k in ("name", "description", "parameters")} for s in tools
        ],
    }
    signature = hashlib.sha256(canonical(clean["tools"]).encode()).hexdigest()
    lines = "\n" + context + "\n"
    if (
        len(context) > 8192
        or "\nCurrent result: " not in lines
        or not any(
            ("\nGoal: " + goal + "\n") in lines
            for goal in registered_goals().get(signature, [])
        )
    ):
        raise ValueError(
            "Context or catalogue is outside the frozen synthetic Workbench panel"
        )
    payload = {
        "protocol": PROTOCOL,
        "model": MODEL_HASH[tier],
        "tier": tier,
        "record": clean,
    }
    key = hashlib.sha256(canonical(payload).encode()).hexdigest()
    return {"id": key, "tier": tier, "record": clean}


class AdvisorQueue:
    """Atomically enqueue requests, lease finite batches and retain verified results."""

    def __init__(self, path):
        self.home = Path(path)
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.home / "remote.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL, created REAL NOT NULL,
                owner TEXT, until REAL, result TEXT, error TEXT, claimed_at REAL)""")
            if "claimed_at" not in {
                r[1] for r in db.execute("PRAGMA table_info(jobs)")
            }:
                db.execute("ALTER TABLE jobs ADD COLUMN claimed_at REAL")
        os.chmod(self.path, 0o600)

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def submit(self, items):
        """Idempotently register even when multiple actor processes share the same state."""
        with self.connect() as db:
            db.executemany(
                "INSERT OR IGNORE INTO jobs(id,payload,created) VALUES(?,?,?)",
                [(item["id"], canonical(item), time.time()) for item in items],
            )

    def claim(self, owner, limit, lease=900, only_ids=None):
        """Lease pending records in arrival order, recovering abandoned claims by expiry."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute(
                "SELECT payload FROM jobs WHERE owner=? AND result IS NULL AND error IS NULL ORDER BY created,id",
                (owner,),
            ).fetchall()
            if previous:
                db.execute(
                    "UPDATE jobs SET until=? WHERE owner=? AND result IS NULL AND error IS NULL",
                    (time.time() + lease, owner),
                )
                return [json.loads(v) for (v,) in previous]
            eligible = (
                (" AND id IN (" + ",".join("?" for _ in only_ids) + ")")
                if only_ids
                else ""
            )
            rows = db.execute(
                """SELECT id,payload FROM jobs WHERE result IS NULL AND error IS NULL
                AND (owner IS NULL OR until < ?)"""
                + eligible
                + " ORDER BY created,id LIMIT ?",
                (time.time(), *(only_ids or []), limit),
            ).fetchall()
            db.executemany(
                "UPDATE jobs SET owner=?, until=?,claimed_at=COALESCE(claimed_at,?) WHERE id=?",
                [(owner, time.time() + lease, time.time(), k) for k, _ in rows],
            )
        return [json.loads(v) for _, v in rows]

    def finish(self, owner, outputs):
        """Commit a batch atomically, accepting idempotent repeats from the same lease."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for item in outputs:
                key = item["id"]
                found = db.execute(
                    "SELECT owner,result,error FROM jobs WHERE id=?", (key,)
                ).fetchone()
                if not found or found[0] != owner:
                    raise AdvisorUnavailable("Stale or unknown remote lease")
                if found[1] is not None or found[2] is not None:
                    continue
                result = item.get("value")
                if result is None and not item.get("error"):
                    raise ValueError("Missing completion")
                if result is not None and (
                    not isinstance(result.get("feedback"), str)
                    or not isinstance(result.get("intervene"), bool)
                    or result["intervene"] != bool(result["feedback"])
                    or not isinstance(item.get("gpu"), str)
                    or not item["gpu"]
                    or not isinstance(item.get("gpu_seconds"), (int, float))
                    or not math.isfinite(item["gpu_seconds"])
                    or item["gpu_seconds"] < 0
                ):
                    raise ValueError("Invalid native advisor output")
                db.execute(
                    "UPDATE jobs SET result=?, error=?, until=NULL WHERE id=?",
                    (
                        canonical(item) if result is not None else None,
                        item.get("error"),
                        key,
                    ),
                )

    def status(self):
        """Count pending, leased, completed and failed distinct input states."""
        with self.connect() as db:
            rows = db.execute(
                """SELECT CASE WHEN error IS NOT NULL THEN 'failed'
                WHEN result IS NOT NULL THEN 'done' WHEN owner IS NOT NULL AND until >= ?
                THEN 'leased' ELSE 'pending' END, count(*) FROM jobs GROUP BY 1""",
                (time.time(),),
            )
            return dict(rows)

    def release(self, owner):
        """Return uncommitted leases after independent confirmation of worker termination."""
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET owner=NULL, until=NULL WHERE owner=? AND result IS NULL AND error IS NULL",
                (owner,),
            )

    def tiers(self, keys):
        """Report which verified model served each accepted state."""
        with self.connect() as db:
            return {
                json.loads(v)["tier"]
                for (v,) in db.execute(
                    f"SELECT payload FROM jobs WHERE id IN ({','.join('?' for _ in keys)})",
                    keys,
                )
            }

    def waiting_times(self, keys):
        """Return elapsed seconds from original enqueue until the first GPU worker claim."""
        with self.connect() as db:
            return dict(
                db.execute(
                    f"SELECT id, max(claimed_at - created, 0) FROM jobs WHERE id IN ({','.join('?' for _ in keys)})",
                    keys,
                )
            )

    def read(self, keys):
        with self.connect() as db:
            return {
                key: (value, error)
                for key, value, error in db.execute(
                    f"SELECT id,result,error FROM jobs WHERE id IN ({','.join('?' for _ in keys)})",
                    keys,
                )
            }


class RemoteAdvisor:
    """A synchronous callable shared safely between independent study episodes."""

    def __init__(self, tier, queue_dir=DEFAULT_QUEUE, *, timeout=1800, poll=0.25):
        if tier not in TIERS:
            raise ValueError("Unknown TCIN tier")
        self.tier = tier
        self.queue = AdvisorQueue(queue_dir)
        self.timeout = timeout
        self.poll = poll

    def __call__(self, record):
        return self.predict_batch([record])[0]

    def predict_batch(self, records):
        """Wait for ordered, deduplicated answers, preserving timing separately from the model."""
        if not records:
            return []
        items = [request(self.tier, r) for r in records]
        keys = list(dict.fromkeys(i["id"] for i in items))
        started = time.monotonic()
        cached = {k for k, (v, _) in self.queue.read(keys).items() if v}
        self.queue.submit(items)
        while True:
            rows = self.queue.read(keys)
            for _, err in rows.values():
                if err:
                    raise AdvisorUnavailable(err)
            if len(rows) == len(keys) and all(v for v, _ in rows.values()):
                elapsed = time.monotonic() - started
                outputs = []
                queue_seconds = self.queue.waiting_times(keys)
                for i in items:
                    r = json.loads(rows[i["id"]][0])
                    outputs.append(
                        {
                            **r["value"],
                            "remote_advisor": {
                                "id": i["id"],
                                "tier": self.tier,
                                "wait_seconds": elapsed,
                                "gpu_seconds": 0.0
                                if i["id"] in cached
                                else r["gpu_seconds"],
                                "origin_gpu_seconds": r["gpu_seconds"],
                                "queue_seconds": 0.0
                                if i["id"] in cached
                                else queue_seconds[i["id"]],
                                "origin_queue_seconds": queue_seconds[i["id"]],
                                "cache_hit": i["id"] in cached,
                                "gpu": r["gpu"],
                            },
                        }
                    )
                return outputs
            if time.monotonic() - started >= self.timeout:
                raise AdvisorTimeout(
                    "Timed out waiting for the remote TCIN batch; queued records are retained"
                )
            time.sleep(self.poll)
