"""Batch genuine parked Workbench states into finite, attested, free Kaggle sessions."""

import argparse
import base64
import fcntl
import hashlib
import io
import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import zipfile
from functools import lru_cache
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.remote_advisor import (
    atomic,
    quota_snapshot,
    restricted_environment,
)
from scripts.remote_advisor_kaggle import PREDICTION_HASH, ROOT
from scripts.remote_advisor_verify import archive_digests
from tcin_harness.remote_advisor import (
    DEFAULT_QUEUE,
    MODEL_FILES_HASH,
    PROTOCOL,
    TIERS,
    canonical,
    request,
)
from tcin_harness.remote_advisor_crypto import FILE_TRANSPORT

WAVE_PROTOCOL = "variant-a-gpu-waves-v1"
MAX_HEARTBEAT_AGE = 45


class WaveUnavailable(RuntimeError):
    """The registered study cannot use this worker or durable result."""


class WaveWaiting(WaveUnavailable):
    """The authentic supervisor or quota is temporarily unavailable for new paid work."""


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as err:
        raise WaveUnavailable(f"Missing or invalid {path.name}") from err


def readonly(home):
    path = (Path(home) / "remote.sqlite3").resolve()
    if not path.is_file():
        raise WaveUnavailable("No registered advisor queue")
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)


def checked_proof(home, session):
    """Validate the immutable signed-channel evidence against a specific local session."""
    if (
        not isinstance(session, str)
        or len(session) != 32
        or any(c not in "0123456789abcdef" for c in session)
    ):
        raise WaveUnavailable("Invalid remote owner identity")
    folder = Path(home) / "sessions" / session
    meta = read(folder / "controller.json")
    path = folder / "verified-smoke.json"
    proof = read(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        proof.get("session") != session
        or meta.get("session") != session
        or proof.get("version") != meta.get("version")
        or proof.get("worker_public") != meta.get("worker_public")
        or proof.get("predictor_source") != PREDICTION_HASH
        or proof.get("checkpoint_files_sha256") != MODEL_FILES_HASH
        or proof.get("wave_sizes") != [2, 2]
        or proof.get("distinct_states") != 2
        or not proof.get("worker_public")
        or not isinstance(proof.get("version"), int)
    ):
        raise WaveUnavailable("Session or checkpoint evidence mismatch")
    rows = proof.get("predictions", [])
    if (
        len(rows) != 4
        or len({r.get("id") for r in rows}) != 4
        or any(sum(r.get("tier") == t for r in rows) != 2 for t in TIERS)
        or any(not r.get("gpu") or not r.get("predictor_seconds", 0) > 0 for r in rows)
    ):
        raise WaveUnavailable("Missing two actual predictor passes per checkpoint")
    claimed_sha = meta.get("prewarm_receipt_sha256")
    if claimed_sha is not None and claimed_sha != sha:
        raise WaveUnavailable("Changed probe receipt")
    extra = {}
    if meta.get("transport") is not None or proof.get("transport") is not None:
        if (
            meta.get("transport") != FILE_TRANSPORT
            or proof.get("transport") != FILE_TRANSPORT
            or meta.get("phase") not in {"verified", "complete"}
            or meta["terminal_receipt_sha256"] != proof.get("terminal_receipt_sha256")
        ):
            raise WaveUnavailable("Inconsistent private packet registration")
        archive_digests(folder, meta)
        extra = {
            "transport": FILE_TRANSPORT,
            "terminal_receipt_sha256": meta["terminal_receipt_sha256"],
            "kernel_slug": meta["kernel"],
        }
    return {
        **extra,
        "session": session,
        "version": proof["version"],
        "prewarm_receipt_sha256": sha,
        "worker_public": proof["worker_public"],
        "predictor_source": PREDICTION_HASH,
        "checkpoint_files_sha256": MODEL_FILES_HASH,
    }


def _verify_result(queue_dir, request_id, tier):
    """Return exact result provenance, or None only for a valid known unresolved state."""
    home = Path(queue_dir)
    with readonly(home) as db:
        row = db.execute(
            "SELECT payload,owner,result,error,created,claimed_at FROM jobs WHERE id=?",
            (request_id,),
        ).fetchone()
        if row is None:
            raise WaveUnavailable("Advisor state is missing")
        payload, owner, raw, error, created, claimed = row
        job = json.loads(payload)
        if (
            tier not in TIERS
            or job["tier"] != tier
            or job != request(tier, job["record"])
            or job["id"] != request_id
        ):
            raise WaveUnavailable("Advisor state identity or tier differs")
        if error:
            raise WaveUnavailable("Durable remote inference error")
        if raw is None:
            return None
        completed = None
        if db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='wave_completion_clock'"
        ).fetchone():
            saved = db.execute(
                "SELECT owner,finished_at FROM wave_completion_clock WHERE id=?",
                (request_id,),
            ).fetchone()
            if saved:
                if saved[0] != owner:
                    raise WaveUnavailable("Conflicting completion provenance")
                completed = saved[1]
    if (owner or "").startswith("metal-"):
        from local_inference.evidence import verify_local

        return verify_local(home, request_id, tier)
    evidence = checked_proof(home, owner)
    if evidence.get("transport") == FILE_TRANSPORT:
        folder = home / "sessions" / owner
        hashes = archive_digests(folder, read(folder / "controller.json"))
        if hashes.get(request_id) != hashlib.sha256(raw.encode()).hexdigest():
            raise WaveUnavailable("Private result differs from the signed packet")
    result = json.loads(raw)
    value = result["value"]
    names = {r["name"] for r in job["record"]["tools"]} | {"NO_TOOL"}
    if (
        result["id"] != request_id
        or value["tool"] not in names
        or value["intervene"] != bool(value["feedback"])
        or not result.get("gpu_seconds", 0) > 0
    ):
        raise WaveUnavailable("Invalid native advisor record")
    return {
        **evidence,
        "state_id": request_id,
        "tier": tier,
        "result_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "enqueued_at": created,
        "claimed_at": claimed,
        "completed_at": completed,
        "queue_seconds": None if claimed is None else max(0, claimed - created),
        "gpu_seconds": result["gpu_seconds"],
        "observed_to_completion_seconds": None
        if completed is None
        else max(0, completed - created),
    }


def verify_result(queue_dir, request_id, tier):
    """Fail closed on corrupt records while retaining None for genuine pending work."""
    try:
        return _verify_result(queue_dir, request_id, tier)
    except (ValueError, TypeError, KeyError, sqlite3.Error) as err:
        raise WaveUnavailable("Corrupt or unreadable advisor evidence") from err


def install_clock(home):
    """Timestamp an ordinary completion in the transaction that makes it visible."""
    with sqlite3.connect(Path(home) / "remote.sqlite3", timeout=30) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS wave_completion_clock(
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, finished_at REAL NOT NULL
            );
            CREATE TRIGGER IF NOT EXISTS wave_stamp_completion AFTER UPDATE OF result ON jobs
            WHEN OLD.result IS NULL AND NEW.result IS NOT NULL
            BEGIN
                INSERT INTO wave_completion_clock VALUES(NEW.id, NEW.owner,
                    (julianday('now') - 2440587.5) * 86400.0);
            END;
        """)


def publish_frontier(queue_dir, block, parked_ids):
    """Publish a complete block frontier after all currently runnable work has been visited."""
    home = Path(queue_dir)
    ids = list(parked_ids)
    if not ids or not isinstance(block, int) or block < 1:
        raise WaveUnavailable("A genuine nonempty parked frontier is required")
    with readonly(home) as db:
        unique = sorted(set(ids))
        statuses = dict(
            db.execute(
                "SELECT id,(result IS NULL AND error IS NULL) FROM jobs WHERE id IN ("
                + ",".join("?" for _ in unique)
                + ")",
                unique,
            )
        )
        if len(statuses) != len(unique):
            raise WaveUnavailable("Unknown advisor ID in frontier")
    atomic(
        home / "wave-frontier.json",
        {
            "protocol": WAVE_PROTOCOL,
            "block": block,
            "waiting": True,
            "registered_jobs": 450,
            "parked_jobs": len(ids),
            "request_ids": [k for k in unique if statuses[k]],
            "updated_utc": time.time(),
        },
    )


def clear_frontier(queue_dir):
    (Path(queue_dir) / "wave-frontier.json").unlink(missing_ok=True)


def _verify_supervisor(queue_dir, design):
    """Verify the live local supervisor and its last known two-tier GPU attestation."""
    home = Path(queue_dir)
    binding = read(home / "wave-identity.json")
    envelope = read(home / "wave-supervisor.json")
    state = envelope["state"]
    try:
        with (home / "wave-supervisor.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise WaveWaiting("Wave supervisor is not running")
        public = Ed25519PublicKey.from_public_bytes(
            base64.b64decode(binding["public"], validate=True)
        )
        public.verify(
            base64.b64decode(envelope["signature"], validate=True),
            canonical(state).encode(),
        )
    except (OSError, ValueError, InvalidSignature) as err:
        raise WaveUnavailable("Unverified supervisor heartbeat") from err
    now = time.time()
    if (
        state["protocol"] != WAVE_PROTOCOL
        or state.get("transport") != FILE_TRANSPORT
        or state["nonce"] != binding["nonce"]
        or state["queue"] != str(home.resolve())
        or {tier: digest(v["sha256"]) for tier, v in design["checkpoints"].items()}
        != MODEL_FILES_HASH
    ):
        raise WaveUnavailable(
            "Incompatible supervisor, queue or checkpoint registration"
        )
    if (
        not 0 <= now - state["heartbeat"] <= MAX_HEARTBEAT_AGE
        or not 0 <= now - state["main_updated"] <= 180
        or state["status"]
        not in {"buffering", "adopting", "queued", "running", "collecting"}
        or state["quota"]["pay_to_scale"] is not False
        or not 0 <= now - state["quota"]["observed_at"] <= 3600
        or state["quota"]["reported_unreserved_seconds"] < state["reserve_seconds"]
        or (
            state["status"] == "buffering"
            and state["quota"]["reported_unreserved_seconds"]
            < state["reserve_seconds"] + 1500
        )
    ):
        raise WaveWaiting(
            f"Supervisor or quota temporarily unavailable: {state['status']}"
        )
    proof = checked_proof(home, state["last_verified_session"])
    if proof["prewarm_receipt_sha256"] != state["last_verified_hash"]:
        raise WaveUnavailable("Registered warm proof differs from supervisor binding")
    return {**state, "last_attestation": proof}


def verify_supervisor(queue_dir, design):
    try:
        return _verify_supervisor(queue_dir, design)
    except (ValueError, TypeError, KeyError, sqlite3.Error) as err:
        raise WaveUnavailable("Invalid wave-supervisor attestation") from err


@lru_cache(maxsize=256)
def stage_probe_ids(notebook):
    """Read only the registered probe identifiers from the private packaged configuration."""
    doc = read(Path(notebook))
    for cell in doc["cells"]:
        code = "".join(cell.get("source", []))
        match = re.search(r'blob = base64.b64decode\("([A-Za-z0-9+/=]+)"\)', code)
        if match:
            with zipfile.ZipFile(
                io.BytesIO(base64.b64decode(match[1], validate=True))
            ) as z:
                groups = json.loads(z.read("remote.json")).get("probe_ids", [])
            return frozenset(k for group in groups for k in group)
    raise WaveUnavailable("Unrecognized staged research notebook")


def natural_pending(home):
    excluded = set()
    for folder in (home / "sessions").glob("*"):
        registered = folder / "probe-registration.json"
        verified = folder / "verified-smoke.json"
        notebook = folder / "stage/remote-advisor.ipynb"
        if registered.is_file():
            data = read(registered)
            expected = data.pop("sha256", None)
            if (
                expected != digest(data)
                or data["session"] != folder.name
                or data["protocol"] != PROTOCOL
            ):
                raise WaveUnavailable("Corrupt synthetic probe registration")
            excluded.update(k for group in data["probe_ids"] for k in group)
        if verified.is_file():
            excluded.update(r["id"] for r in read(verified)["predictions"])
        elif notebook.is_file() and not registered.is_file():
            excluded.update(stage_probe_ids(str(notebook)))
    with readonly(home) as db:
        rows = db.execute(
            """SELECT id FROM jobs WHERE result IS NULL AND error IS NULL
            AND (owner IS NULL OR until < ?)""",
            (time.time(),),
        )
        return {key for (key,) in rows if key not in excluded}


def latest_proof(home):
    paths = sorted(
        home.glob("sessions/*/verified-smoke.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not paths:
        raise WaveUnavailable(
            "Warm both advisors in a real attested session before paid admission"
        )
    return checked_proof(home, paths[0].parent.name)


def wave_kind(home, pending, minimum, now):
    """Launch a broad backlog or a still-current complete frontier, never a speculative state."""
    if len(pending) >= minimum:
        return "backlog"
    path = home / "wave-frontier.json"
    if not pending or not path.is_file():
        return None
    front = read(path)
    ids = set(front["request_ids"])
    if (
        front.get("protocol") == WAVE_PROTOCOL
        and front.get("waiting") is True
        and 0 <= now - front.get("updated_utc", 0) <= 45
        and ids
        and pending <= ids
    ):
        return "tail"
    return None


def worker_args(home, marker, kind, pending, done, available, reserve):
    """Reserve enough reported free time for the complete outer Kaggle timeout."""
    permitted = int(available - reserve - 900)
    maximum = min(1800 if kind == "backlog" else 1200, permitted)
    if maximum < 600:
        return None
    return [
        sys.executable,
        str(ROOT / "scripts/remote_advisor.py"),
        "batch",
        "--queue-dir",
        str(home),
        "--publish-probe-to",
        str(marker),
        "--batch-size",
        str(min(pending, 300)),
        "--max-seconds",
        str(maximum),
        "--free-reserve-seconds",
        str(reserve),
    ]


class Heartbeat:
    """Publish signed local liveness while the separate admission loop calls the quota API."""

    def __init__(self, home, minimum, reserve, proof, quota):
        self.home = home
        self.lock = threading.Lock()
        self.finished = threading.Event()
        self.key = Ed25519PrivateKey.generate()
        ident = {
            "public": base64.b64encode(
                self.key.public_key().public_bytes_raw()
            ).decode(),
            "nonce": secrets.token_hex(16),
        }
        atomic(home / "wave-identity.json", ident)
        self.state = {
            "protocol": WAVE_PROTOCOL,
            "transport": FILE_TRANSPORT,
            "nonce": ident["nonce"],
            "queue": str(home.resolve()),
            "pid": os.getpid(),
            "minimum_pending": minimum,
            "reserve_seconds": reserve,
            "status": "buffering",
            "quota": quota,
            "last_verified_session": proof["session"],
            "last_verified_hash": proof["prewarm_receipt_sha256"],
            "main_updated": time.time(),
        }
        self.thread = threading.Thread(target=self.repeat, daemon=True)

    def publish(self):
        with self.lock:
            state = {**self.state, "heartbeat": time.time()}
            signature = base64.b64encode(
                self.key.sign(canonical(state).encode())
            ).decode()
            atomic(
                self.home / "wave-supervisor.json",
                {"state": state, "signature": signature},
            )

    def update(self, **changes):
        with self.lock:
            self.state.update(changes, main_updated=time.time())
        self.publish()

    def repeat(self):
        while not self.finished.wait(5):
            self.publish()

    def start(self):
        self.publish()
        self.thread.start()

    def stop(self):
        self.finished.set()
        self.thread.join(timeout=8)
        self.update(status="stopped")


def worker_locked(home):
    path = home / "dispatcher.lock"
    if not path.exists():
        return False
    with path.open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def record(home, event, **info):
    with (home / "wave-events.jsonl").open("a") as stream:
        stream.write(canonical({"event": event, "utc": time.time(), **info}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def supervise(args):
    """Observe an existing warm job, then obtain a GPU only for eligible genuine work."""
    home = args.queue_dir.resolve()
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (home / "wave-supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (home / "local/activation.json").exists():
            raise WaveUnavailable("This study has switched to local inference")
        proof = latest_proof(home)
        install_clock(home)
        quota = quota_snapshot()
        if quota["pay_to_scale"] is not False:
            raise WaveUnavailable("Paid Kaggle scale is not allowed")
        hb = Heartbeat(home, args.min_pending, args.reserve_seconds, proof, quota)
        armed = not getattr(args, "adopt_only", False)
        hb.state["admissions_enabled"] = armed
        hb.start()
        child = None
        failed_versions = 0
        cooldown = 0.0
        last_quota = time.monotonic()
        record(
            home,
            "started",
            minimum=args.min_pending,
            prior_verified_version=proof["version"],
        )
        try:
            while True:
                release = home / "wave-admit.json"
                if (
                    not armed
                    and release.exists()
                    and read(release).get("nonce") == hb.state["nonce"]
                ):
                    armed = True
                    hb.update(admissions_enabled=True)
                    record(home, "admission_enabled")
                if time.monotonic() - last_quota >= 300:
                    last_quota = time.monotonic()
                    try:
                        quota = quota_snapshot()
                    except (OSError, ValueError, RuntimeError) as error:
                        record(home, "quota_read_error", reason=type(error).__name__)
                active = worker_locked(home)
                if child is not None and child.poll() is not None:
                    record(home, "worker_closed", returncode=child.returncode)
                    if child.returncode:
                        last = read(home / "current.json")
                        declined = last.get("submission_refusal", "").lower()
                        temporary = any(
                            v in declined
                            for v in (
                                "maximum batch",
                                "current free quota",
                                "quota could not",
                            )
                        )
                        if not temporary:
                            failed_versions += 1
                        cooldown = time.monotonic() + 60
                        last_quota = 0.0
                    else:
                        failed_versions = 0
                    child = None
                stopping = (home / "wave-stop").exists()
                if stopping and child is None:
                    break
                if failed_versions >= 2:
                    hb.update(status="transport_hold", quota=quota)
                    time.sleep(5)
                    continue
                if (
                    quota["pay_to_scale"] is not False
                    or time.time() - quota["observed_at"] > 3600
                    or quota["reported_unreserved_seconds"] < args.reserve_seconds
                    or (
                        not active
                        and child is None
                        and quota["reported_unreserved_seconds"]
                        < args.reserve_seconds + 1500
                    )
                ):
                    hb.update(status="quota_hold", quota=quota)
                    time.sleep(5)
                    continue
                proof = latest_proof(home)
                current = (
                    read(home / "current.json")
                    if (home / "current.json").exists()
                    else {}
                )
                if active or child is not None:
                    status = (
                        "adopting"
                        if child is None
                        else (
                            "queued"
                            if current.get("kaggle_status") == "queued"
                            else "running"
                        )
                    )
                    hb.update(
                        status=status,
                        quota=quota,
                        last_verified_session=proof["session"],
                        last_verified_hash=proof["prewarm_receipt_sha256"],
                    )
                    time.sleep(3)
                    continue
                if not armed:
                    hb.update(status="admission_hold", quota=quota)
                    time.sleep(3)
                    continue
                if current.get("phase") not in {"complete", "failed", None}:
                    if (
                        current.get("transport") != FILE_TRANSPORT
                        or current.get("phase") == "submitting"
                    ):
                        hb.update(status="transport_hold", quota=quota)
                        time.sleep(5)
                        continue
                    if time.monotonic() >= cooldown:
                        cmd = [
                            sys.executable,
                            str(ROOT / "scripts/remote_advisor.py"),
                            "recover",
                            "--queue-dir",
                            str(home),
                            "--publish-probe-to",
                            str(args.probe_marker.resolve()),
                            "--free-reserve-seconds",
                            str(args.reserve_seconds),
                        ]
                        with (home / "wave-worker.log").open("a") as stream:
                            child = subprocess.Popen(
                                cmd,
                                cwd=ROOT,
                                stdout=stream,
                                stderr=stream,
                                env=restricted_environment(),
                            )
                        record(
                            home,
                            "resume_private_packet",
                            version=current.get("version"),
                        )
                    time.sleep(3)
                    continue
                if time.monotonic() < cooldown:
                    hb.update(status="transport_hold", quota=quota)
                    time.sleep(3)
                    continue
                pending = natural_pending(home)
                kind = wave_kind(home, pending, args.min_pending, time.time())
                hb.update(
                    status="buffering",
                    quota=quota,
                    pending=len(pending),
                    last_verified_session=proof["session"],
                    last_verified_hash=proof["prewarm_receipt_sha256"],
                )
                if kind:
                    with readonly(home) as db:
                        done = db.execute(
                            "SELECT COUNT(*) FROM jobs WHERE result IS NOT NULL"
                        ).fetchone()[0]
                    cmd = worker_args(
                        home,
                        args.probe_marker.resolve(),
                        kind,
                        len(pending),
                        done,
                        quota["reported_unreserved_seconds"],
                        args.reserve_seconds,
                    )
                    if cmd is None:
                        hb.update(status="quota_hold", quota=quota)
                    else:
                        log = home / "wave-worker.log"
                        with log.open("a") as stream:
                            child = subprocess.Popen(
                                cmd,
                                cwd=ROOT,
                                stdout=stream,
                                stderr=stream,
                                env=restricted_environment(),
                            )
                        record(
                            home,
                            "wave_start",
                            kind=kind,
                            natural_pending=len(pending),
                            done=done,
                            pending_sha256=digest(sorted(pending)),
                            prior_verified_version=proof["version"],
                        )
                time.sleep(3)
        finally:
            hb.stop()
            record(
                home, "stopped", child_active=child is not None and child.poll() is None
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["serve", "resume", "release", "stop", "status"]
    )
    parser.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument(
        "--probe-marker",
        type=Path,
        default=Path("runs/remote-advisor-smoke/verified-smoke.json"),
    )
    parser.add_argument("--min-pending", type=int, default=160)
    parser.add_argument("--reserve-seconds", type=int, default=300)
    parser.add_argument(
        "--adopt-only",
        action="store_true",
        help="Require an explicit local release before submitting any new GPU version",
    )
    args = parser.parse_args()
    if not 1 <= args.min_pending <= 300 or args.reserve_seconds < 300:
        parser.error(
            "Choose 1 to 300 natural parked states and a free-quota reserve of at least 300 seconds"
        )
    if args.command in {"serve", "resume"}:
        if (args.queue_dir / "local/activation.json").exists():
            raise SystemExit(
                "Kaggle submissions are disabled after the local transition"
            )
        if args.command == "resume":
            (args.queue_dir / "wave-stop").unlink(missing_ok=True)
        if (args.queue_dir / "wave-stop").exists():
            raise SystemExit(
                "Previous explicit stop remains; use a new intentional resume"
            )
        supervise(args)
    elif args.command == "stop":
        (args.queue_dir / "wave-stop").touch()
    elif args.command == "release":
        state = read(args.queue_dir / "wave-supervisor.json")["state"]
        atomic(
            args.queue_dir / "wave-admit.json",
            {"nonce": state["nonce"], "utc": time.time()},
        )
    else:
        print(canonical(read(args.queue_dir / "wave-supervisor.json")["state"]))


if __name__ == "__main__":
    main()
