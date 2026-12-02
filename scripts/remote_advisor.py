"""Launch, resume or inspect a finite private Kaggle advisor session for Workbench v2."""

import argparse
import fcntl
import hashlib
import json
import os
import queue as threadsafe_queue
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cryptography.exceptions import InvalidTag

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.remote_advisor_batch import dispatch_batches, reconcile_batch
from scripts.remote_advisor_kaggle import (
    PREDICTION_HASH,
    ROOT,
    SLUG,
    SubmissionRefused,
    create_stage,
)
from scripts.remote_advisor_verify import LiveProbe, runtime_metrics, smoke_report
from tcin_harness.remote_advisor import (
    DEFAULT_QUEUE,
    PROTOCOL,
    TIERS,
    AdvisorQueue,
    canonical,
    request,
    verify_weights,
)
from tcin_harness.remote_advisor_crypto import (
    cipher,
    new_key,
    open_packet,
    public,
    seal,
)

HANDLE = "denismuradyan/" + SLUG


def atomic(path, value):
    """Persist a journal change before acknowledging its effect."""
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def publish_warm(current, session_dir, state):
    """Keep immutable session identities available when the next version becomes current."""
    session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic(session_dir / "controller.json", state)
    atomic(current, state)


def retire_unfinished_probes(q, folder):
    """Keep aborted synthetic probes in the audit database and out of subsequent GPU waves."""
    manifest = folder / "probe-registration.json"
    if not manifest.is_file():
        return
    data = json.loads(manifest.read_bytes())
    expected = data.pop("sha256", None)
    valid = expected == hashlib.sha256(canonical(data).encode()).hexdigest()
    if not valid or data["session"] != folder.name or data["protocol"] != PROTOCOL:
        raise ValueError("Invalid probe registration")
    keys = [key for group in data["probe_ids"] for key in group]
    with q.connect() as db:
        db.executemany(
            """UPDATE jobs SET owner=NULL,until=NULL,error='abandoned synthetic prewarm'
            WHERE id=? AND result IS NULL AND error IS NULL""",
            [(key,) for key in keys],
        )


def restricted_environment():
    """Never pass provider or project credentials to the relay or the Kaggle subprocess."""
    allow = (
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "KAGGLE_CONFIG_DIR",
        "KAGGLE_API_TOKEN",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
    )
    return {k: os.environ[k] for k in allow if k in os.environ}


def kaggle(*args):
    """Use only the authenticated official CLI for private submission and attestation."""
    binary = ROOT / ".venv/bin/kaggle"
    return subprocess.run(
        [str(binary), *args],
        check=False,
        capture_output=True,
        text=True,
        env=restricted_environment(),
        timeout=100,
    )


class AttestationLog:
    """Read only the worker's public handshake from the pinned live Kaggle log."""

    def __init__(self, pin, session):
        self.matches = threadsafe_queue.SimpleQueue()
        self.pattern = re.compile(
            r"TCIN-ATTEST " + re.escape(session) + r" ([\w=-]{44})"
        )
        self.process = subprocess.Popen(
            [str(ROOT / ".venv/bin/kaggle"), "kernels", "logs", "--follow", pin],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=restricted_environment(),
        )
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        with self.process.stdout as stream:
            for line in stream:
                match = self.pattern.search(line)
                if match:
                    self.matches.put(match.group(1))
                    return

    def peer(self):
        try:
            return self.matches.get_nowait()
        except threadsafe_queue.Empty:
            return None

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class Broker:
    """Expose just an authenticated job exchange, never a forwarding proxy."""

    def __init__(self, queue, session, key, home, limit, stop_after, second_wave=None):
        self.queue = queue
        self.session = session
        self.key = key
        self.home = home
        self.limit = limit
        self.stop_after = stop_after
        self.aead = None
        self.peer = None
        self.lock = threading.Lock()
        self.stopped = False
        self.last_seen = None
        self.last_work = None
        self.warmed = set()
        self.second_wave = second_wave
        self.probe = None
        self.version = None
        self.publish_probe_to = None
        self.probe_hash = None

    def attest(self, peer):
        """Trust only the ephemeral key read from this private Kaggle version's log."""
        if self.peer and self.peer != peer:
            raise ValueError("Worker attestation changed")
        self.aead = cipher(self.key, peer, self.session)
        self.peer = peer

    def handle(self, env):
        if (
            not self.aead
            or self.stopped
            or env["session"] != self.session
            or env["worker"] != self.peer
        ):
            raise PermissionError
        ticket = env["packet"]
        body = json.loads(
            open_packet(self.aead, ticket, ("request:" + self.session).encode())
        )
        with self.lock:
            self.last_seen = time.time()
            if body["op"] == "finish":
                self.queue.finish(self.session, body["outputs"])
                if self.probe:
                    self.probe.finish(self, body)
                    if self.probe.evidence and not self.probe_hash:
                        evidence = self.probe.evidence
                        atomic(self.home / "verified-smoke.json", evidence)
                        if self.publish_probe_to is not None:
                            atomic(self.publish_probe_to, evidence)
                        self.probe_hash = hashlib.sha256(
                            canonical(evidence).encode()
                        ).hexdigest()
                self.last_work = self.last_seen
                self.warmed.update(self.queue.tiers([r["id"] for r in body["outputs"]]))
                if self.second_wave and self.warmed == set(TIERS):
                    self.queue.submit(self.second_wave)
                    self.second_wave = None
            elif body != {"op": "claim"}:
                raise ValueError("Unknown job exchange")
            stats = self.queue.status()
            draining = (
                (self.home / "drain").exists()
                or (self.queue.home / "serve-drain").exists()
                or self.stop_after
                and stats.get("done", 0) >= self.stop_after
            )
            if body.get("close") is True or (
                draining and not stats.get("pending", 0) and not stats.get("leased", 0)
            ):
                cmd = {"op": "stop"}
            else:
                items = self.queue.claim(
                    self.session,
                    self.limit,
                    only_ids=self.probe.next_ids() if self.probe else None,
                )
                cmd = {"op": "work", "items": items} if items else {"op": "wait"}
            result = seal(
                self.aead, canonical(cmd).encode(), ("reply:" + ticket).encode()
            )
        return {"packet": result}

    def server(self, port=0):
        broker = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.path != "/v1/advice":
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 24 * 1024 * 1024:
                        raise ValueError("Bad packet length")
                    self.connection.settimeout(8)
                    data = canonical(
                        broker.handle(json.loads(self.rfile.read(size)))
                    ).encode()
                except (
                    KeyError,
                    ValueError,
                    TypeError,
                    PermissionError,
                    OSError,
                    InvalidTag,
                ):
                    self.send_error(403)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def smoke_items(nonce=""):
    """Create two independent observable states under both model tiers."""
    from tcin_harness.context import observable_context
    from tcin_harness.workbench import schemas

    panel = {
        v["id"]: v
        for v in map(
            json.loads,
            (ROOT / "data/workbench-v2/original/cases.jsonl").read_text().splitlines(),
        )
    }
    items = []
    for ident in ("source-search-01", "service-book-01"):
        case = panel[ident]
        tool = schemas(case["world"])
        history = [{"role": "user", "content": case["messages"][0]}]
        event = {
            "tool": tool[0]["name"],
            "arguments": {},
            "observation": {"status": "synthetic transport smoke" + nonce},
        }
        record = {"context": observable_context(history, event), "tools": tool}
        items.extend(request(tier, record) for tier in TIERS)
    return items


def quota_snapshot():
    """Read the accelerator allowance and whether account-level overage billing is enabled."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetAcceleratorQuotaStatisticsRequest,
    )

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
            ApiGetAcceleratorQuotaStatisticsRequest()
        )
    quota = response.gpu_quota
    used = quota.time_used.total_seconds()
    reserved = quota.time_reserved.total_seconds()
    allowed = quota.total_time_allowed.total_seconds()
    return {
        "observed_at": time.time(),
        "used_seconds": used,
        "reserved_seconds": reserved,
        "allowed_seconds": allowed,
        "reported_unreserved_seconds": max(0, allowed - used - reserved),
        "minimum_seconds": quota.minimum_time_allowed.total_seconds(),
        "pay_to_scale": quota.is_pay_to_scale_enabled,
        "reset": response.quota_refresh_time.isoformat(),
    }


def submit(stage, seconds, *, free_reserve=None):
    """Require a confirmed version number; a quota or admission reply is not a launch."""
    try:
        quota = quota_snapshot()
    except Exception as error:
        raise SubmissionRefused(
            "Kaggle quota could not be verified before submission"
        ) from error
    atomic(stage.parent / "quota-at-submission.json", quota)
    if quota["pay_to_scale"] is not False:
        raise SubmissionRefused(
            "Free-only inference requires Kaggle pay-to-scale to be disabled"
        )
    if (
        free_reserve is not None
        and quota["reported_unreserved_seconds"] < seconds + free_reserve
    ):
        raise SubmissionRefused(
            "Current free quota does not cover this bounded version and reserve"
        )
    reply = kaggle(
        "kernels",
        "push",
        "-p",
        str(stage),
        "--accelerator",
        "NvidiaTeslaT4",
        "-t",
        str(seconds),
    )
    info = reply.stdout + "\n" + reply.stderr
    if "Kernel push error:" in info:
        raise SubmissionRefused(
            "Kaggle refused the private GPU submission: " + info[-650:]
        )
    match = re.search(
        r"\bkernel version\s+(\d+)\s+successfully pushed\b", info, re.IGNORECASE
    )
    if reply.returncode or not match:
        raise RuntimeError(
            "Private GPU submission lacks a confirmed version: " + info[-1300:]
        )
    return int(match.group(1))


def warm(args, q, second_wave=None, probe=None):
    """Start a local single-route relay and stop all local processes on completion."""
    if not q.status().get("pending", 0) and probe is None:
        raise SystemExit("No pending records. No GPU was started.")
    session = secrets.token_hex(16)
    home = q.home / "sessions" / session
    home.mkdir(parents=True, mode=0o700)
    if probe:
        registration = {
            "session": session,
            "protocol": PROTOCOL,
            "probe_ids": probe.ids,
        }
        atomic(
            home / "probe-registration.json",
            {
                **registration,
                "sha256": hashlib.sha256(canonical(registration).encode()).hexdigest(),
            },
        )
        q.submit(probe.groups[0])
    key = new_key()
    broker = Broker(
        q, session, key, home, args.batch_size, args.stop_after, second_wave
    )
    broker.probe = probe
    broker.publish_probe_to = args.publish_probe_to
    server = broker.server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    relay = None
    log_reader = None
    meta = {
        "session": session,
        "mode": "warm",
        "phase": "local",
        "idle_seconds": args.idle_seconds,
        "max_seconds": args.max_seconds,
        "prewarm_required": bool(probe),
    }
    active = q.home / "current.json"
    try:
        # The relay can reach just the ephemeral loopback port of the advice-only HTTP handler.
        logfile = home / "relay.log"
        with logfile.open("w") as log:
            relay = subprocess.Popen(
                [
                    args.cloudflared,
                    "tunnel",
                    "--no-autoupdate",
                    "--protocol",
                    "http2",
                    "--url",
                    f"http://127.0.0.1:{server.server_port}",
                ],
                stdout=log,
                stderr=log,
                env={
                    k: v
                    for k, v in restricted_environment().items()
                    if not k.startswith("KAGGLE_")
                },
            )
        deadline = time.monotonic() + 70
        url = None
        while time.monotonic() < deadline and relay.poll() is None:
            urls = re.findall(
                r"https://[a-z0-9-]+\.trycloudflare\.com", logfile.read_text()
            )
            if urls:
                url = urls[0]
                break
            time.sleep(0.5)
        if not url:
            raise RuntimeError(
                "Temporary relay was not available; no GPU was submitted"
            )
        cfg = {
            "mode": "warm",
            "url": url,
            "controller": public(key),
            "session": session,
            "idle_seconds": args.idle_seconds,
            "max_seconds": args.max_seconds,
            "attest_seconds": 600,
            "outage_seconds": 150,
            "probe_ids": probe.ids if probe else [],
        }
        stage = home / "stage"
        create_stage(cfg, stage)
        publish_warm(active, home, {**meta, "phase": "submitting"})
        try:
            version = submit(
                stage, args.max_seconds + 900, free_reserve=args.free_reserve_seconds
            )
        except SubmissionRefused as refused:
            retire_unfinished_probes(q, home)
            publish_warm(
                active,
                home,
                {**meta, "phase": "failed", "submission_refusal": str(refused)[:650]},
            )
            raise
        meta.update(version=version, phase="submitted", submitted_at=time.time())
        broker.version = version
        publish_warm(active, home, meta)
        print(f"Submitted private GPU version {version}; queue {q.home}", flush=True)
        started = time.monotonic()
        while time.monotonic() - started < args.max_seconds + args.queue_seconds + 1000:
            try:
                status = kaggle("kernels", "status", f"{HANDLE}/{version}")
            except subprocess.SubprocessError:
                time.sleep(8)
                continue
            text = (status.stdout + status.stderr).lower()
            status_match = re.search(r"kernelworkerstatus\.([a-z]+)", text)
            if (
                status.returncode == 0
                and status_match
                and status_match[1] != meta.get("kaggle_status")
            ):
                meta["kaggle_status"] = status_match[1]
                meta["status_changed_at"] = time.time()
                if status_match[1] == "running":
                    meta["first_running_at"] = time.time()
                publish_warm(active, home, meta)
            if status.returncode == 0 and "complete" in text:
                break
            if status.returncode == 0 and any(
                x in text for x in ("error", "cancelled", "canceled", "failed")
            ):
                raise RuntimeError(
                    "Private GPU worker ended without completing: " + text[:350]
                )
            if not broker.peer and ("running" in text or "complete" in text):
                if log_reader is None:
                    log_reader = AttestationLog(f"{HANDLE}/{version}", session)
                peer = log_reader.peer()
                if peer:
                    broker.attest(peer)
                    log_reader.close()
                    log_reader = None
                    meta.update(
                        phase="attested",
                        worker_public=broker.peer,
                        attested_at=time.time(),
                    )
                    publish_warm(active, home, meta)
                    print(
                        "Worker attestation verified via the pinned private Kaggle log",
                        flush=True,
                    )
                elif (
                    log_reader.process.poll() is not None
                    and not log_reader.reader.is_alive()
                ):
                    log_reader.close()
                    log_reader = None
            if broker.last_seen:
                publish_warm(
                    active,
                    home,
                    {
                        **meta,
                        "phase": "prewarming"
                        if probe and not broker.probe_hash
                        else "connected",
                        "last_seen": broker.last_seen,
                        "last_work": broker.last_work,
                        "prewarm_receipt_sha256": broker.probe_hash,
                        "warmed_tiers": sorted(broker.warmed),
                        "counts": q.status(),
                    },
                )
            if relay.poll() is not None:
                raise RuntimeError(
                    "Relay exited; finite worker will stop automatically"
                )
            time.sleep(40 if "queued" in text else (10 if broker.peer else 3))
        else:
            raise RuntimeError("No terminal GPU receipt before local deadline")
        out = kaggle(
            "kernels",
            "output",
            f"{HANDLE}/{version}",
            "-p",
            str(home),
            "--file-pattern",
            r"(^|/)remote-advisor\.json$",
            "-o",
            "-q",
        )
        if out.returncode:
            raise RuntimeError("Could not retrieve verified final GPU receipt")
        receipt = read_receipt(home, session)
        publish_warm(
            active,
            home,
            {
                **meta,
                "phase": "complete",
                "completed_at": time.time(),
                "prewarm_receipt_sha256": broker.probe_hash,
                "counts": q.status(),
                "receipt": receipt,
            },
        )
        print("Closed GPU session:", q.status(), flush=True)
    finally:
        if log_reader is not None:
            log_reader.close()
        server.shutdown()
        server.server_close()
        if relay is not None:
            relay.terminate()
            try:
                relay.wait(timeout=10)
            except subprocess.TimeoutExpired:
                relay.kill()


def read_receipt(home, session):
    files = list(home.rglob("remote-advisor.json"))
    if len(files) != 1:
        raise ValueError("Missing or ambiguous private GPU receipt")
    value = json.loads(files[0].read_bytes())
    if value["session"] != session or value["protocol"] != PROTOCOL:
        raise ValueError("GPU receipt identity mismatch")
    verify_weights(value["sha256"])
    if "predictor_source" in value and value["predictor_source"] != PREDICTION_HASH:
        raise ValueError("GPU receipt prediction implementation mismatch")
    return value


def await_next_demand(q, seconds):
    """Keep only the local controller alive while waiting for the next finite GPU wave."""
    deadline = time.monotonic() + seconds
    while True:
        if (q.home / "serve-drain").exists():
            return False
        if q.status().get("pending", 0):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def ready_now(state, *, now, grace=30):
    """Require two verified tiers and enough idle and lifetime headroom for a first actor turn."""
    return (
        state.get("phase") == "connected"
        and (
            not state.get("prewarm_required")
            or bool(state.get("prewarm_receipt_sha256"))
        )
        and set(state.get("warmed_tiers", [])) == set(TIERS)
        and now - state.get("last_seen", 0) <= 150
        and now + grace < (state.get("last_work") or 0) + state.get("idle_seconds", 0)
        and now + grace
        < (state.get("first_running_at") or 0) + state.get("max_seconds", 0)
    )


def recover_warm(q, version=None):
    """Release leases only after the previous attested worker's terminal status is verified."""
    path = q.home / "current.json"
    if not path.exists():
        return
    old = json.loads(path.read_bytes())
    if old["phase"] in {"complete", "failed"}:
        return
    if not old.get("version") and not version:
        raise RuntimeError(
            "Interrupted submission needs its confirmed --recover-version"
        )
    if old.get("version") and version and old["version"] != version:
        raise ValueError("Warm recovery version differs from the submitted version")
    version = old.get("version", version)
    pin = f"{HANDLE}/{version}"
    status = kaggle("kernels", "status", pin)
    phase = (status.stdout + status.stderr).lower()
    if status.returncode or not re.search(
        r"\b(complete|failed|cancelled|canceled|error)\b", phase
    ):
        raise RuntimeError(
            "Previous private worker unresolved; keep this journal and retry recovery"
        )
    if re.search(r"\bcomplete\b", phase):
        home = q.home / "sessions" / old["session"]
        response = kaggle(
            "kernels",
            "output",
            pin,
            "-p",
            str(home),
            "--file-pattern",
            r"(^|/)remote-advisor\.json$",
            "-o",
            "-q",
        )
        if response.returncode:
            raise RuntimeError("Could not retrieve the previous worker's receipt")
        old["receipt"] = read_receipt(home, old["session"])
        old["phase"] = "complete"
    else:
        old["phase"] = "failed"
        retire_unfinished_probes(q, q.home / "sessions" / old["session"])
    q.release(old["session"])
    publish_warm(
        path,
        q.home / "sessions" / old["session"],
        {**old, "version": version, "counts": q.status()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "serve",
            "status",
            "seed-smoke",
            "verify-smoke",
            "drain",
            "batch",
            "serve-batches",
            "ready",
            "quota",
            "metrics",
            "recover",
        ],
    )
    parser.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument(
        "--cloudflared",
        default=str(ROOT / ".kaggle-staging/remote-advisor-tools/cloudflared"),
    )
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument("--idle-seconds", type=int, default=120)
    parser.add_argument("--max-seconds", type=int, default=7200)
    parser.add_argument("--free-reserve-seconds", type=int)
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=1,
        help="Permit additional finite warm versions only in response to unfinished work",
    )
    parser.add_argument("--standby-seconds", type=int, default=300)
    parser.add_argument("--queue-seconds", type=int, default=4 * 3600)
    parser.add_argument("--min-batch", type=int, default=8)
    parser.add_argument("--coalesce-seconds", type=float, default=30)
    parser.add_argument(
        "--flush",
        action="store_true",
        help="Allow a final small batch instead of waiting",
    )
    parser.add_argument("--recover-version", type=int)
    parser.add_argument(
        "--publish-probe-to",
        type=Path,
        help="Also persist verified live evidence at this local study marker",
    )
    parser.add_argument(
        "--smoke-waves",
        action="store_true",
        help="In a fresh test queue, enqueue the second pair only after both initial answers",
    )
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help="Enqueue four fresh synthetic probes before starting the finite worker",
    )
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 256 or not 1 <= args.min_batch <= 256:
        parser.error("Choose a batch size between 1 and 256")
    if args.max_sessions < 1 or args.standby_seconds < 0:
        parser.error(
            "A positive session bound and nonnegative local standby are required"
        )

    q = AdvisorQueue(args.queue_dir)
    if args.command == "quota":
        snapshot = canonical(quota_snapshot())
        with (q.home / "quota-samples.jsonl").open("a") as audit:
            fcntl.flock(audit, fcntl.LOCK_EX)
            audit.write(snapshot + "\n")
            audit.flush()
            os.fsync(audit.fileno())
        print(snapshot)
    elif args.command == "ready":
        if not (q.home / "current.json").exists():
            raise SystemExit("No attested GPU worker")
        state = json.loads((q.home / "current.json").read_bytes())
        if (q.home / "serve-drain").exists() or not ready_now(state, now=time.time()):
            raise SystemExit(
                "Two active warmed advisors with at least 30s of idle and lifetime headroom are required"
            )
        print("Both pinned advisors are ready")
    elif args.command == "status":
        print(q.status())
    elif args.command == "metrics":
        report = runtime_metrics(q)
        atomic(q.home / "inference-metrics.json", report)
        print(canonical(report))
    elif args.command == "seed-smoke":
        items = smoke_items()
        q.submit(items)
        print([i["id"] for i in items])
    elif args.command == "verify-smoke":
        saved = json.loads((q.home / "current.json").read_bytes())
        logs = kaggle("kernels", "logs", f"{HANDLE}/{saved['version']}")
        if logs.returncode:
            raise RuntimeError("Pinned private smoke logs unavailable")
        report = smoke_report(q, saved, logs.stdout)
        atomic(q.home / "verified-smoke.json", report)
        print(canonical(report))
    elif args.command == "drain":
        (q.home / "serve-drain").touch()
        dispatcher = q.home / "batch-controller.json"
        if dispatcher.exists() and json.loads(dispatcher.read_bytes()).get("active"):
            (q.home / "batch-drain").touch()
            return
        current = q.home / "current.json"
        if current.exists():
            active = json.loads(current.read_bytes())
            (q.home / "sessions" / active["session"] / "drain").touch()
    else:
        with (q.home / "dispatcher.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            batch_mode = args.command in {"batch", "serve-batches"}
            recover_warm(q, args.recover_version if not batch_mode else None)
            if args.command == "recover":
                return
            if batch_mode:
                options = {
                    "launch": submit,
                    "collect_receipt": read_receipt,
                    "kaggle_call": kaggle,
                    "handle": HANDLE,
                    "persist": atomic,
                }
                if args.command == "batch":
                    reconcile_batch(args, q, **options)
                else:
                    flag = q.home / "batch-controller.json"
                    (q.home / "batch-drain").unlink(missing_ok=True)
                    atomic(flag, {"active": True})
                    try:
                        dispatch_batches(args, q, **options)
                    finally:
                        atomic(flag, {"active": False})
            else:
                atomic(q.home / "batch-controller.json", {"active": False})
                batch = q.home / "batch.json"
                if batch.exists() and json.loads(batch.read_bytes())["phase"] in {
                    "submitting",
                    "submitted",
                }:
                    raise RuntimeError(
                        "Resolve the pinned batch before starting a new warm worker"
                    )
                second = None
                if args.smoke_waves:
                    if args.prewarm or q.status() or args.batch_size < 2:
                        raise ValueError(
                            "Two-wave smoke requires an empty queue, batch size >=2 and no prewarm"
                        )
                    probes = smoke_items()
                    q.submit(probes[:2])
                    second = probes[2:]
                    args.stop_after = 4
                (q.home / "serve-drain").unlink(missing_ok=True)
                for number in range(args.max_sessions):
                    probe = None
                    if args.prewarm:
                        probe = LiveProbe(smoke_items(secrets.token_hex(8)))
                    warm(args, q, second, probe)
                    if args.smoke_waves or number + 1 == args.max_sessions:
                        break
                    if not await_next_demand(q, args.standby_seconds):
                        break


if __name__ == "__main__":
    main()
