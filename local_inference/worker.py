"""Serve the existing SQLite queue with two resident, offline Metal predictors.

Run from the repository root with the environment used for the two local replays::

    python -m local_inference.worker --home runs/variant-a-v1/advisor

The operator migrates the queue and writes local/activation.json first. Wait for
a signed ready heartbeat before starting the dispatcher. SIGINT or SIGTERM
drains the current prediction. Run the same command after interruption.

Each start checks both model inventories, replay code and package versions.
Four /15 warm-ups run outside the queue. The next 30 states must reproduce the
decision and literal feedback of both local reference passes. Earlier CUDA
answers are never replaced. For those states, a separate local shadow receipt
records the comparison. Restart verifies completed work and restores the tool
cache without publishing those decisions again.

A single process lock fences crashed owners. Each result is fsynced and signed
before its queue row, completion stamp and receipt digest become visible in one
SQLite commit. An interrupted write can leave an unreferenced session file.
Only committed rows count. The reported gpu_seconds covers a synchronized,
single predict call including tokenization, cache access and postprocessing.
It excludes queue time, model loading, warm-up and publication. This is local
service time, not a device kernel profile or a measure of CUDA parity.
"""

import argparse
import base64
import fcntl
import hashlib
import json
import os
import platform
import signal
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from local_inference import evidence as ev
from local_inference.evidence import read, require, sha
from tcin_harness.remote_advisor import (
    DEFAULT_QUEUE,
    MODEL_FILES_HASH,
    TIERS,
    AdvisorQueue,
    canonical,
    request,
    verify_weights,
)
from tcin_harness.remote_advisor_crypto import digest
from tcin_model.data import describe_tools

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
DESIGN = ROOT.parent / "testing/bench/manifests/variant-a-v1.json"
RUNS = {"harrier-0.6b": "metal-fp16", "qwen3-8b": "metal-nf4-fp16"}


def save(path, value):
    """Publish complete signed JSON by atomic rename and durable directory sync."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write((canonical(value) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temp, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            temp.unlink(missing_ok=True)


def references():
    """Read only small manifests and both local repeats. Pin their combined digest."""
    hashes = {}

    def load(path):
        hashes[str(path.relative_to(ROOT))] = sha(path)
        return read(path)

    packet = ART / "packets/15"
    data = load(packet / "inputs.json")
    manifest = load(packet / "packet-manifest.json")
    jobs = data["items"]
    ids = [j["id"] for j in jobs]
    require(
        len(set(ids)) == len(ids) == 34
        and ids == manifest["ids"]
        and manifest["probe_ids"] == [ids[:2], ids[2:4]]
        and digest(jobs) == manifest["input_sha256"],
        "Invalid /15 packet",
    )
    verify_weights({tier: m["files"] for tier, m in data["models"].items()})
    expected = {}
    packages = None
    for tier, name in RUNS.items():
        bundle = ART / "models" / tier / "verified.json"
        require(
            load(bundle)["files"] == data["models"][tier]["files"],
            "Different checkpoint",
        )
        for run in (name, "repeat-fp16"):
            base = ROOT / "results" / run / tier
            runtime = load(base / "runtime.json")
            packages = packages or runtime["packages"]
            require(
                runtime["tier"] == tier
                and runtime["precision"] == "float16"
                and bool(runtime["nf4"]) == (tier == "qwen3-8b")
                and runtime["packages"] == packages
                and runtime["verified_bundle_sha256"] == sha(bundle)
                and runtime["implementation_sha256"] == sha(ROOT / "replay.py"),
                "Different replay environment",
            )
            saved = load(base / "15/predictions.json")
            require(
                saved["tier"] == tier
                and saved["input_sha256"] == manifest["input_sha256"]
                and saved["session"] == manifest["session"]
                and [x["id"] for x in saved["outputs"]]
                == [j["id"] for j in jobs if j["tier"] == tier],
                "Incomplete local repeat",
            )
            for item in saved["outputs"]:
                job = jobs[item["index"]]
                require(
                    item["probe"] == (item["index"] < 4)
                    and job["id"] == item["id"]
                    and request(tier, job["record"]) == job,
                    "Invalid local replay identity",
                )
                value = item["value"]
                ev.validate_value(job, value)
                compare = {
                    "id": job["id"],
                    "tier": tier,
                    "action_sha256": ev.action(value),
                }
                require(
                    expected.setdefault(job["id"], compare) == compare,
                    "Local repeats disagree",
                )
    ref = {
        "files": hashes,
        "sources": ev.sources(),
        "packages": packages,
        "items": [expected[k] for k in ids],
    }
    require(
        digest(ref) == ev.REFERENCE_SHA256,
        "Local replay evidence differs from the frozen reference",
    )
    return jobs, ref


class Metal:
    """Keep one predictor per tier, with the same loaders and precision as replay."""

    def __init__(self, ref):
        for name in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY",
        ):
            os.environ[name] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        require(
            all(version(k) == v for k, v in ref["packages"].items()),
            "Use the pinned local replay environment",
        )
        import torch

        from local_inference.replay import LocalEncoder, Predictor

        require(torch.backends.mps.is_available(), "Metal is required")
        self.torch = torch
        self.models = {}
        self.runtime = {
            "machine": platform.machine(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "precision": "float16",
            "models": {},
        }
        for tier in TIERS:
            root = ART / "models" / tier
            bundle = root / "verified.json"
            require(
                sha(bundle) == ref["files"][str(bundle.relative_to(ROOT))],
                "Changed model inventory",
            )
            inventory = read(bundle)
            for folder, field in (("checkpoint", "files"), ("backbone", "backbone")):
                base = root / folder
                actual = {
                    str(p.relative_to(base)): sha(p)
                    for p in base.rglob("*")
                    if p.is_file()
                }
                require(
                    actual == inventory[field],
                    "Local model files differ from the frozen inventory",
                )
            meta = read(root / "checkpoint/model.json")
            require(
                meta["encoder"] == inventory["encoder"], "Changed encoder configuration"
            )
            torch.manual_seed(0)
            start = time.perf_counter()
            model = LocalEncoder(root, meta["encoder"], "float16", tier == "qwen3-8b")
            self.models[tier] = Predictor(model, meta["temperatures"])
            torch.mps.synchronize()
            self.runtime["models"][tier] = {
                "nf4": model.quantization,
                "load_seconds": time.perf_counter() - start,
                "inventory_sha256": sha(bundle),
            }

    def predict(self, job):
        """Measure one full prediction with the same boundaries used by replay."""
        predictor = self.models[job["tier"]]
        self.torch.mps.synchronize()
        start = time.perf_counter()
        value = predictor.predict(job["record"])
        self.torch.mps.synchronize()
        return value, time.perf_counter() - start

    def prime(self, job):
        """Reconstruct the replay's schema batching without repeating a finished decision."""
        with self.torch.inference_mode():
            self.models[job["tier"]].model.tool_vectors(
                describe_tools(job["record"])[1]
            )


@contextmanager
def exclusive(home):
    """Fence old leases before opening the queue or replacing the heartbeat."""
    with (home / "local/worker.lock").open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Session:
    """Sign all receipts with one ephemeral key and maintain a liveness heartbeat."""

    def __init__(self, home, mark, stop):
        self.home = home
        self.mark = mark
        self.stop = stop
        self.owner = "metal-" + uuid.uuid4().hex
        self.folder = ev.folder(home, self.owner)
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.key = Ed25519PrivateKey.generate()
        self.common = {
            "session": self.owner,
            "version": ev.VERSION,
            "transport": ev.TRANSPORT,
            "activation_sha256": mark,
            "worker_public": base64.b64encode(
                self.key.public_key().public_bytes_raw()
            ).decode(),
        }
        self.lock = threading.Lock()
        self.state = {
            "pid": os.getpid(),
            "status": "loading",
            "processed": 0,
            "prewarm_receipt_sha256": None,
        }
        self.failed = threading.Event()
        self.done = threading.Event()

    def write(self, path, **fields):
        """Bind an immutable receipt to this process and activation."""
        data = {**self.common, **fields}
        signature = base64.b64encode(self.key.sign(canonical(data).encode())).decode()
        save(path, dict(data, signature=signature))

    def beat(self, **updates):
        """Replace the signed heartbeat under the same lock as state transitions."""
        with self.lock:
            self.state.update(updates)
            self.write(
                self.home / "local/heartbeat.json", updated_at=time.time(), **self.state
            )

    def pulse(self):
        """Continue reporting liveness during slow model loads and inference."""
        while not self.done.wait(5):
            try:
                self.beat()
            except (OSError, RuntimeError, TypeError, ValueError):
                self.failed.set()
                self.stop.set()
                return

    @contextmanager
    def running(self):
        """Record only the error class when a session stops abnormally."""
        self.beat()
        thread = threading.Thread(target=self.pulse, daemon=True)
        thread.start()
        try:
            yield
            require(not self.failed.is_set(), "Heartbeat failed")
            self.beat(status="stopping")
        except BaseException as exc:
            self.beat(status="error", error_type=type(exc).__name__)
            raise
        else:
            self.beat(status="stopped")
        finally:
            self.done.set()
            thread.join()


def setup(queue):
    """Use the same publication clock as the archived file-backed worker."""
    from scripts.remote_advisor_supervisor import install_clock

    install_clock(queue.home)
    with closing(queue.connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS local_result_evidence(
                   id TEXT PRIMARY KEY, owner TEXT NOT NULL,
                   session_sha256 TEXT NOT NULL, receipt_sha256 TEXT NOT NULL)""")


def take(queue, session, expected=None):
    """Claim exactly one pending state. Never overwrite foreign work or any result."""
    with closing(queue.connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if session.stop.is_set():
            return None
        columns = "SELECT id,payload,owner,result,error FROM jobs "
        if expected is None:
            row = db.execute(
                columns
                + "WHERE result IS NULL AND error IS NULL ORDER BY created,id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
        else:
            row = db.execute(columns + "WHERE id=?", (expected["id"],)).fetchone()
            require(row is not None, "Missing migrated /15 state")
        ident, payload, owner, raw, error = row
        job = json.loads(payload)
        require(
            error is None
            and job["id"] == ident
            and payload == canonical(job)
            and request(job["tier"], job["record"]) == job
            and (expected is None or expected == job),
            "Unregistered or failed work item",
        )
        if raw is not None:
            require(owner, "Completed state without owner")
            return job, owner, raw
        require(
            owner is None or ev.SESSION.fullmatch(owner), "Foreign lease still active"
        )
        require(
            not db.execute(
                "SELECT 1 FROM local_result_evidence WHERE id=?", (ident,)
            ).fetchone()
            and not db.execute(
                "SELECT 1 FROM wave_completion_clock WHERE id=?", (ident,)
            ).fetchone(),
            "Missing previously committed result",
        )
        now = time.time()
        db.execute(
            "UPDATE jobs SET owner=?,until=?,claimed_at=COALESCE(claimed_at,?) WHERE id=?",
            (session.owner, now + 900, now, ident),
        )
        return job, session.owner, None


def measure(model, job, expected=None):
    """Verify the complete machine decision before admitting it to the queue."""
    value, seconds = model.predict(job)
    ev.validate_value(job, value)
    summary = {
        "state_id": job["id"],
        "tier": job["tier"],
        "action_sha256": ev.action(value),
        "value_sha256": digest(value),
        "gpu_seconds": seconds,
    }
    if expected is not None:
        ev.checked_action(expected, summary)
    return {
        "id": job["id"],
        "value": value,
        "gpu": "Apple Metal (MPS)",
        "gpu_seconds": seconds,
    }, summary


def publish(queue, session, job, result):
    """Commit a queue row only when its independent evidence has reached disk."""
    state = job["id"]
    raw = canonical(result)
    require(ev.activation(queue.home) == session.mark, "Activation changed")
    with closing(queue.connect()) as db, db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        update = db.execute(
            """UPDATE jobs SET result=?,until=NULL
               WHERE id=? AND payload=? AND owner=? AND result IS NULL AND error IS NULL""",
            (raw, state, canonical(job), session.owner),
        )
        require(update.rowcount == 1, "Lost lease or changed job")
        times = db.execute(
            """SELECT j.created,j.claimed_at,c.finished_at,c.owner FROM jobs j
                       JOIN wave_completion_clock c ON j.id=c.id WHERE j.id=?""",
            (state,),
        ).fetchone()
        require(times, "Missing publication stamp")
        actual = ev.facts(job, session.owner, raw, *times)
        path = session.folder / "results" / f"{state}.json"
        require(not path.exists(), "Duplicate result receipt")
        seal = session.state["prewarm_receipt_sha256"]
        session.write(path, session_sha256=seal, facts=actual)
        db.execute(
            "INSERT INTO local_result_evidence VALUES(?,?,?,?)",
            (state, session.owner, seal, sha(path)),
        )
    session.beat(processed=session.state["processed"] + 1)
    return actual


def control(queue, session, model, job, owner, raw, expected):
    """Recheck local outputs and shadow historical CUDA rows without changing them."""
    if raw is None:
        result, _ = measure(model, job, expected)
        return dict(publish(queue, session, job, result), mode="published")
    if ev.SESSION.fullmatch(owner):
        proof = ev.verify_local(queue.home, job["id"], job["tier"])
        require(proof is not None, "Missing local publication")
        ev.checked_action(expected, proof)
        model.prime(job)
        return dict(proof, mode="reused")
    marker = read(queue.home / "local/activation.json")
    require(owner == marker["previous_session"], "Unrelated historical prediction")
    historical = hashlib.sha256(raw.encode()).hexdigest()
    path = queue.home / "local/shadow" / (job["id"] + ".json")
    if path.exists():
        source = read(path)["session"]
        _, proof = ev.session_proof(queue.home, source, session.mark)
        saved = ev.packet(path, source, session.mark, proof["worker_public"])
        require(
            saved["historical_result_sha256"] == historical
            and saved["historical_owner"] == owner
            and saved["session_sha256"] == proof["prewarm_receipt_sha256"],
            "Changed historical control",
        )
        summary = saved["comparison"]
        ev.checked_action(expected, summary)
        model.prime(job)
    else:
        result, summary = measure(model, job, expected)
        session.write(
            path,
            historical_result_sha256=historical,
            historical_owner=owner,
            session_sha256=session.state["prewarm_receipt_sha256"],
            comparison=summary,
            result=result,
        )
    return dict(
        summary,
        mode="shadow",
        historical_result_sha256=historical,
        shadow_sha256=sha(path),
    )


def serve(queue, session):
    """Admit both resident predictors before servicing new work in arrival order."""
    jobs, ref = references()
    model = Metal(ref)
    session.beat(status="warming")
    probes = []
    for job, item in zip(jobs[:4], ref["items"]):
        if session.stop.is_set():
            return
        result, summary = measure(model, job, item)
        probes.append({**summary, "value": result["value"]})
    session.write(
        session.folder / "session.json",
        reference=ref,
        probes=probes,
        runtime=model.runtime,
        checkpoint_files_sha256=MODEL_FILES_HASH,
        worker_sources=ev.worker_sources(),
    )
    _, proof = ev.session_proof(queue.home, session.owner, session.mark)
    session.beat(**proof)
    controls = []
    for job, item in zip(jobs[4:], ref["items"][4:]):
        claim = take(queue, session, job)
        if claim is None:
            return
        controls.append(control(queue, session, model, *claim, item))
        session.beat(controls=len(controls))
    path = session.folder / "ready.json"
    session.write(
        path, session_sha256=proof["prewarm_receipt_sha256"], controls=controls
    )
    session.beat(status="ready", ready_sha256=sha(path))
    while not session.stop.is_set():
        require(ev.activation(queue.home) == session.mark, "Activation changed")
        claim = take(queue, session)
        if claim is None:
            session.stop.wait(0.25)
            continue
        job, _, _ = claim
        session.beat(status="busy")
        result, _ = measure(model, job)
        publish(queue, session, job, result)
        session.beat(status="ready")


def run(home, design, stop):
    """Run with the sole writer lock. A restart may immediately reclaim an orphan."""
    home = Path(home)
    mark = ev.activation(home, design)
    require((home / "remote.sqlite3").is_file(), "Migrate the existing queue first")
    with exclusive(home):
        queue = AdvisorQueue(home)
        setup(queue)
        session = Session(home, mark, stop)
        with session.running():
            serve(queue, session)


def main():
    """Start in the offline replay environment. No network listener is created."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--design", type=Path, default=DESIGN)
    args = parser.parse_args()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    try:
        run(args.home, read(args.design), stop)
    except BlockingIOError:
        parser.exit(1, "Another Metal worker holds the queue lock.\n")
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        KeyError,
        ImportError,
        sqlite3.Error,
    ) as exc:
        parser.exit(
            1,
            f"Metal worker stopped ({type(exc).__name__}). Check local evidence and input manifests.\n",
        )


if __name__ == "__main__":
    main()
