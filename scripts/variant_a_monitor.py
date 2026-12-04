"""Watch an already running Variant A dispatcher. Never dispatch, repair or resume.

Run with python -u -m scripts.variant_a_monitor. Each output line is a small
allowlisted JSON object. Exit 0 means fully sealed (or healthy in --once mode),
2 means intervention is needed, and 3 means an intentional early stop. A final
scientific report still requires full archive verification and regrading.

SQLite reads use brief read-only WAL snapshots. Billing updates follow audit
IDs, new physical request IDs and all pending requests. Queue updates follow
new rowids and outstanding jobs. Full scans periodically recheck both caches.
The optional private log is the only write. No response text, API credentials,
participant identifiers, arbitrary exception strings or study paths are logged.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_inference import evidence

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "testing/bench/manifests/variant-a-v1.json"
PICO = 10**12
ISOLATED = {
    "quarantined_429",
    "quarantined_incomplete",
    "quarantined_price_refusal",
    "quarantined_undelivered_504",
    "quarantined_undelivered_responses",
}
FINAL = ISOLATED | {"settled", "rejected"}
KNOWN = {"completed", "actor_failure"}
PLANNED = {"cost_stop", "planned_boundary_stop", "operator_drain"}
BOUNDED = {
    "bounded_429_hold",
    "bounded_504_hold",
    "bounded_responses_hold",
    "bounded_provider_transfer_hold",
}
REFRESH = 300
IN_FLIGHT = 720
THROTTLE = 245
IDLE = 900
READ_ERRORS = (
    OSError,
    sqlite3.Error,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    OverflowError,
)


def read(path):
    return json.loads(path.read_bytes())


def locked(path):
    """Probe a pre-existing lease without creating or truncating its file."""
    if not path.is_file():
        return False
    with path.open("rb") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def metal(home, design, now):
    """Use the worker lease and signed freshness without sending a process signal."""
    root = home / "local"
    evidence.require(locked(root / "worker.lock"), "Worker lock absent")
    activation = evidence.activation(home, design)
    beat = read(root / "heartbeat.json")
    owner = beat["session"]
    record, proof = evidence.session_proof(home, owner, activation)
    evidence.verify_packet(beat)
    age = now - beat["updated_at"]
    evidence.require(
        beat["status"] in {"ready", "busy"}
        and -2 <= age <= evidence.MAX_HEARTBEAT_AGE
        and beat["activation_sha256"] == activation
        and all(beat[k] == v for k, v in proof.items())
        and record["worker_sources"] == evidence.worker_sources()
        and record["reference"]["sources"] == evidence.sources(),
        "Stale worker evidence",
    )
    path = evidence.folder(home, owner) / "ready.json"
    ready = evidence.packet(path, owner, activation, proof["worker_public"])
    evidence.require(
        evidence.sha(path) == beat["ready_sha256"]
        and ready["session_sha256"] == proof["prewarm_receipt_sha256"]
        and len(ready["controls"]) == 30,
        "Unverified worker admission",
    )
    for item, result in zip(record["reference"]["items"][4:], ready["controls"]):
        evidence.checked_action(item, result)
    return max(0, int(age))


@contextmanager
def snapshot(path):
    """Never create a missing DB, upgrade a schema or keep a transaction across polls."""
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        yield db


class Events:
    """Follow complete JSON lines. Reset per-process alerts on a new admission."""

    def __init__(self):
        self.offset = 0
        self.inode = None
        self.sealed = {}
        self.closed_at = {}
        self.identity = None
        self.start = 0
        self.stop = None
        self.phase = None
        self.wait_until = 0
        self.problem = None

    def poll(self, path):
        with path.open("rb") as f:
            stat = os.fstat(f.fileno())
            if self.inode != stat.st_ino or stat.st_size < self.offset:
                self.__init__()
                self.inode = stat.st_ino
            f.seek(self.offset)
            while (line := f.readline()).endswith(b"\n"):
                self.accept(json.loads(line))
                self.offset = f.tell()

    def accept(self, event):
        name = event["event"]
        if name == "ordinary_dispatcher":
            self.identity = event.get("identity")
            self.start = event["utc"]
            self.stop = self.phase = self.problem = None
            self.wait_until = 0
        elif name == "block_end":
            if event["holds"]:
                self.problem = "block_hold"
            else:
                self.sealed[event["block"]] = event["completed"]
                self.closed_at[event["block"]] = event["utc"]
        elif name in PLANNED:
            self.stop = name
            if name == "operator_drain" and (
                event.get("holds") or not event.get("index_ok")
            ):
                self.problem = "drain_hold"
        elif name == "route_price_parking":
            self.phase = event.get("phase")
        elif name == "route_price_released":
            self.phase = None
        elif name == "episode_hold" and event.get("reason") not in {
            "PaidError",
            "AwaitingOtherBilling",
            "ProviderCooldown",
        }:
            self.problem = "episode_hold"
        elif name == "audited_resume":
            self.problem = None
        deadline = event.get("not_before_utc")
        if isinstance(deadline, (float, int)) and math.isfinite(deadline):
            self.wait_until = max(self.wait_until, deadline)


def changed(db, sql, column, previous, additional):
    """Fetch the new suffix plus only existing rows that can have changed."""
    if previous is None:
        yield from db.execute(sql)
        return
    last = max(previous, default=0)
    yield from db.execute(sql + f" WHERE {column}>?", (last,))
    ids = sorted(k for k in additional if k <= last)
    for start in range(0, len(ids), 400):
        part = ids[start : start + 400]
        marks = ",".join("?" for _ in part)
        yield from db.execute(sql + f" WHERE {column} IN ({marks})", part)


def ordinary_429(db, rid):
    """Apply the longer grace period only to a documented upstream pre-output 429."""
    row = db.execute(
        """SELECT created_utc,
        json_extract(details_json,'$.wire.limit_source')='upstream_provider_shared_pool'
        AND coalesce(json_extract(details_json,'$.malformed_cost'),0)=0
        AND length(json_extract(details_json,'$.wire.generation_id'))>0
        AND json_extract(details_json,'$.wire.generation_id')=
            (SELECT generation_id FROM paid_requests WHERE id=paid_audits.request_id)
        AND json_extract(details_json,'$.wire.http_status')=429
        AND json_extract(details_json,'$.wire.error_code')=429
        AND json_type(details_json,'$.wire.has_output')='false'
        AND json_extract(details_json,'$.wire.response_type')='json_error' AS expected
        FROM paid_audits WHERE request_id=? AND event='unknown' ORDER BY id DESC LIMIT 1""",
        (rid,),
    ).fetchone()
    return row[0] if row and row[1] else None


class Ledger:
    """Monitor every physical send, including concurrent requests and all historical holds."""

    def __init__(self):
        self.rows = {}
        self.audit = 0
        self.bound = 0
        self.bound_time = 0
        self.refresh = 0

    def poll(self, path, now, started, force=False):
        full = force or now >= self.refresh
        previous = None if full else self.rows
        update = {k for k, v in self.rows.items() if v[0] not in FINAL}
        audit = 0 if full else self.audit
        bound, stamp = (0, 0) if full else (self.bound, self.bound_time)
        with snapshot(path) as db:
            for r in db.execute(
                "SELECT id,request_id,event,created_utc FROM paid_audits WHERE id>? ORDER BY id",
                (audit,),
            ):
                audit = r["id"]
                if r["request_id"] is not None:
                    update.add(r["request_id"])
                if r["event"] in BOUNDED:
                    bound, stamp = r["request_id"], r["created_utc"]
            rows = {} if full else self.rows.copy()
            sql = """SELECT id,phase,status,created_utc,cost_pico,reserved_pico,
                     error_code='unexpected_http_429' AS throttled FROM paid_requests"""
            for r in changed(db, sql, "id", previous, update):
                status = r["status"]
                since = r["created_utc"]
                normal = False
                if status == "unknown" and r["throttled"] and r["cost_pico"] is None:
                    observed = ordinary_429(db, r["id"])
                    if observed is not None:
                        normal = True
                        since = observed
                actual = r["cost_pico"] or 0
                held = (
                    0
                    if status in {"settled", "rejected"}
                    else max(0, r["reserved_pico"] - actual)
                )
                if (
                    actual < 0
                    or r["reserved_pico"] < 0
                    or status == "settled"
                    and r["cost_pico"] is None
                    or r["phase"] not in {"qualification", "ordinary"}
                ):
                    raise ValueError("Invalid billing")
                rows[r["id"]] = (
                    status,
                    actual,
                    held,
                    since,
                    normal,
                    r["phase"] == "qualification",
                )
            meta = dict(
                db.execute(
                    "SELECT key,value FROM paid_metadata WHERE key IN ('429_not_before','provider_transfer_hold')"
                )
            )
        self.rows = rows
        self.audit, self.bound, self.bound_time = audit, bound, stamp
        if full:
            self.refresh = now + REFRESH
        faults = set()
        suspect = set()
        sums = Counter()
        oldest = 0
        oldest_id = None
        for rid, (status, paid, reserve, since, throttle, qual) in rows.items():
            sums["paid"] += paid
            sums["held"] += reserve
            sums["qualification"] += (paid + reserve) if qual else 0
            if status in ISOLATED:
                sums["isolated"] += 1
                sums["non_rate"] += status != "quarantined_429"
            if status in FINAL:
                continue
            age = max(0, int(now - since))
            if oldest_id is None or age > oldest:
                oldest_id, oldest = rid, age
            if status in {"in_flight", "received"}:
                sums["active"] += 1
                reason = "stale_request" if age >= IN_FLIGHT else None
            elif throttle:
                sums["throttled"] += 1
                reason = "stale_429" if age >= THROTTLE else None
            else:
                sums["unknown"] += 1
                reason = "billing_unknown"
            if reason:
                faults.add(reason)
                suspect.add(rid)
        if sums["paid"] + sums["held"] > 36 * PICO or sums["qualification"] > PICO:
            faults.add("budget_exceeded")
        if sums["active"] > 30:
            faults.add("parallel_limit")
        if bound and stamp >= started:
            faults.add("bounded_retry_hold")
            suspect.add(bound)
        if "provider_transfer_hold" in meta:
            faults.add("provider_transfer_hold")
        until = float(meta.get("429_not_before", 0))
        return (
            {
                "last": max(rows, default=0),
                "active": sums["active"],
                "rate_pending": sums["throttled"],
                "unknown": sums["unknown"],
                "oldest_id": oldest_id,
                "age_s": oldest,
                "isolated": sums["isolated"],
                "other_isolated": sums["non_rate"],
                "usd": round(sums["paid"] / PICO, 8),
                "held": round(sums["held"] / PICO, 8),
                "remaining": round((36 * PICO - sums["paid"] - sums["held"]) / PICO, 8),
                "suspect_ids": sorted(suspect)[:30],
            },
            faults,
            until,
        )


class Queue:
    """Ignore exactly the retired synthetic probes. Count every other durable error."""

    def __init__(self):
        self.rows = {}
        self.refresh = 0

    def poll(self, path, now, force=False):
        full = force or now >= self.refresh
        previous = None if full else self.rows
        pending = [k for k, v in self.rows.items() if v == "pending"]
        rows = {} if full else self.rows.copy()
        sql = """SELECT rowid,CASE WHEN error='abandoned synthetic prewarm' AND result IS NULL THEN 'retired'
               WHEN error IS NOT NULL THEN 'error' WHEN result IS NULL THEN 'pending'
               ELSE 'ready' END FROM jobs"""
        with snapshot(path) as db:
            rows.update(changed(db, sql, "rowid", previous, pending))
        self.rows = rows
        if full:
            self.refresh = now + REFRESH
        return Counter(rows.values())


def outcomes(path, case_map):
    """Count only terminal outcomes as progress and keep infrastructure separate."""
    counts = Counter()
    blocks = Counter()
    with snapshot(path) as db:
        for case, status, n in db.execute(
            "SELECT case_id,status,count(*) FROM episodes GROUP BY case_id,status"
        ):
            counts[status] += n
            if status in KNOWN:
                blocks[case_map[case]] += n
    return blocks, counts


class Watch:
    """Collect one coherent-enough observation. Confirm transient inconsistencies outside this method."""

    def __init__(self, study, design):
        self.study = study
        self.design = design
        self.cases = {case: i for i, b in enumerate(design["blocks"], 1) for case in b}
        self.total = len(design["blocks"])
        self.size = design["jobs_per_block"]
        self.events = Events()
        self.ledger = Ledger()
        self.queue = Queue()
        self.hashes = {}
        self.progress = None
        self.changed_at = 0
        self.design_sha = evidence.digest(design)

    def backup(self, index):
        """Re-hash a closed archive only at first appearance or after replacement."""
        archive = self.study / "backups" / f"block-{index:02}.zip"
        checksum = archive.with_suffix(".sha256")
        if not archive.is_file() or not checksum.is_file():
            return False
        stat = archive.stat()
        key = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self.hashes.get(index, (None,))[0] != key:
            with archive.open("rb") as f:
                self.hashes[index] = (key, hashlib.file_digest(f, "sha256").hexdigest())
        return checksum.read_text(encoding="ascii").strip() == self.hashes[index][1]

    def poll(self, now):
        study = self.study
        dispatch = study / "dispatcher"
        active = locked(dispatch / ".run.lock")
        self.events.poll(study / "events.jsonl")
        events = self.events
        blocks, counts = outcomes(study / "outcomes.sqlite3", self.cases)
        known = sum(blocks.values())
        total = self.total * self.size
        money, faults, cooldown = self.ledger.poll(
            study / "billing.sqlite3", now, events.start, not active
        )
        home = study / "advisor"
        queue = self.queue.poll(home / "remote.sqlite3", now, not active)
        if queue["error"]:
            faults.add("advisor_error")
        if events.problem:
            faults.add(events.problem)
        if events.phase == "waiting_for_route":
            faults.add("waiting_for_route")
        sealed = 0
        for i in range(1, self.total + 1):
            if i not in events.sealed:
                break
            if events.sealed[i] != self.size or blocks[i] != self.size:
                faults.add("seal_count_mismatch")
                break
            if not self.backup(i):
                # block_end precedes the atomic ZIP rename and its checksum.
                if (
                    not active
                    or now - events.closed_at[i] >= 180
                    or i < max(events.sealed)
                ):
                    faults.add("missing_or_changed_backup")
                break
            sealed = i
        if len(events.sealed) > sealed + 1 or any(
            i > sealed + 1 for i in events.sealed
        ):
            faults.add("noncontiguous_seals")
        progress = (known, money["last"], money["isolated"], queue["ready"], sealed)
        if progress != self.progress:
            self.progress = progress
            self.changed_at = now
        deadline = max(cooldown, events.wait_until)
        complete = known == total and sealed == self.total
        metal_age = None
        if active:
            if (
                not events.identity
                or events.identity.get("design_sha256") != self.design_sha
                or read(dispatch / "active.json") != events.identity
                or not locked(dispatch / "wave-owner.lock")
            ):
                faults.add("dispatcher_identity")
            try:
                metal_age = metal(home, self.design, now)
            except READ_ERRORS:
                faults.add("metal_unavailable")
            if now - max(self.changed_at, deadline) >= IDLE:
                faults.add("dispatcher_stalled")
        elif complete:
            if (
                money["active"]
                or money["rate_pending"]
                or queue["pending"]
                or sum(counts.values()) != known
            ):
                faults.add("unfinished_at_close")
        elif not events.stop:
            faults.add("dispatcher_released")
        elif money["active"] or money["rate_pending"]:
            faults.add("open_billing_at_stop")
        state = (
            "running"
            if active
            else "complete"
            if complete
            else events.stop or "stopped"
        )
        return {
            "utc": int(now),
            "state": state,
            "known": known,
            "total": total,
            "sealed": sealed,
            "parked": counts["awaiting_gpu"],
            "technical": counts["infrastructure_error"] + counts["unknown_outcome"],
            "metal_age_s": metal_age,
            "advisor_pending": queue["pending"],
            "retired": queue["retired"],
            "backoff_s": max(0, int(deadline - now)),
            **money,
            "alerts": sorted(faults),
        }


def emit(row, path):
    """Print only compact allowlisted data. Optional logging never opens a study ledger."""
    text = json.dumps(row, separators=(",", ":"), allow_nan=False)
    if path:
        fd = os.open(
            path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600
        )
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text, flush=True)


def monitor(watch, *, once=False, interval=20, every=50, log=None):
    """Debounce cross-file races. Stay silent unless the operator learns something new."""
    previous = None
    pending_since = None
    budget_band = 0
    while True:
        now = time.time()
        try:
            row = watch.poll(now)
        except READ_ERRORS:
            row = {
                "utc": int(now),
                "state": "unreadable",
                "alerts": ["snapshot_unavailable"],
            }
        if row["alerts"]:
            if pending_since is None:
                pending_since = now
            if once or now - pending_since >= 6:
                emit(row, log)
                return 2
            time.sleep(3)
            continue
        pending_since = None
        state = row["state"]
        band = sum(row["remaining"] <= limit for limit in (7.2, 3.6, 1.8, 0.5))
        budget_band = max(budget_band, band)
        signal = (
            state,
            row["known"] // every,
            row["sealed"],
            row["other_isolated"],
            budget_band,
        )
        if signal != previous:
            emit(row, log)
            previous = signal
        if state != "running":
            return 0 if state == "complete" else 3
        if once:
            return 0
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/variant-a-v1"))
    parser.add_argument(
        "--interval", type=int, default=20, help="Seconds between routine checks"
    )
    parser.add_argument(
        "--every", type=int, default=50, help="Terminal outcome milestone"
    )
    parser.add_argument(
        "--once", action="store_true", help="Emit one immediate snapshot and exit"
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Append sanitized lines to study/monitor.jsonl",
    )
    args = parser.parse_args()
    if args.interval <= 0 or args.every <= 0:
        parser.error("Positive interval and milestone required")
    watch = Watch(args.study, read(DESIGN))
    return monitor(
        watch,
        once=args.once,
        interval=args.interval,
        every=args.every,
        log=args.study / "monitor.jsonl" if args.log else None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
