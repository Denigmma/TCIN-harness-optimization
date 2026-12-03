"""Recover exactly one authenticated private Kaggle file packet at a time."""

import hashlib
import json
import os
import re
import secrets
import subprocess
import time

from scripts.remote_advisor_kaggle import (
    PREDICTION_HASH,
    SubmissionRefused,
    create_stage,
)
from scripts.remote_advisor_verify import verify_states
from tcin_harness.remote_advisor import MODEL_FILES_HASH, PROTOCOL
from tcin_harness.remote_advisor_crypto import FILE_TRANSPORT, digest

TERMINAL = {"complete", "failed"}


def load_items(queue, manifest):
    """Resolve immutable submitted order from the retained local queue."""
    keys = manifest["ids"]
    marks = ",".join("?" for _ in keys)
    with queue.connect() as db:
        rows = dict(
            db.execute(f"SELECT id,payload FROM jobs WHERE id IN ({marks})", keys)
        )
    items = [json.loads(rows[k]) for k in keys]
    if digest(items) != manifest["input_sha256"]:
        raise ValueError("Local packet content changed after registration")
    return items


def pinned_status(cli, pin):
    """A temporary status failure leaves the same confirmed version pinned."""
    try:
        reply = cli("kernels", "status", pin)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if reply.returncode:
        return None
    match = re.search(
        r"\b(complete|running|queued|error|cancelled|canceled|failed)\b",
        reply.stdout.lower(),
    )
    return match.group(1) if match else None


def confirm_source(cli, handle, version, folder):
    """Resolve ambiguous acknowledgements only against the exact private code cells."""
    archive = folder / f"pinned-source-{version}"
    archive.mkdir(exist_ok=True)
    result = cli("kernels", "pull", f"{handle}/{version}", "-p", str(archive), "-m")
    if result.returncode:
        raise RuntimeError(
            "Could not confirm the private source of this Kaggle version"
        )
    metadata = json.loads((archive / "kernel-metadata.json").read_bytes())
    if metadata.get("is_private") is not True or metadata.get("id") != handle:
        raise ValueError("Expected a private version of the registered study notebook")

    def code(path):
        return [
            "".join(cell["source"]).strip()
            for cell in json.loads(path.read_bytes())["cells"]
            if cell["cell_type"] == "code"
        ]

    remote = code(archive / metadata["code_file"])
    if not remote or remote != code(folder / "stage/remote-advisor.ipynb"):
        raise ValueError(
            "Pinned notebook does not match the submitted private file packet"
        )


def download(cli, pin, folder):
    """Use the official version-pinned output endpoint and an atomic local move."""
    destination = folder / "remote-advisor.json"
    if not destination.is_file():
        tmp = folder / "download"
        tmp.mkdir(exist_ok=True)
        result = cli(
            "kernels",
            "output",
            pin,
            "-p",
            str(tmp),
            "--file-pattern",
            r"(^|/)remote-advisor\.json$",
            "-o",
            "-q",
        )
        if result.returncode:
            raise RuntimeError(
                "Pinned output not yet available; resume the same file packet"
            )
        os.replace(tmp / "remote-advisor.json", destination)
    return destination.read_bytes()


def reconcile_batch(
    args, queue, *, launch, kaggle_call, handle, persist, probes, pending, retire
):
    """Commit exactly the verified packet, including after interruption at each durable phase."""
    journal = queue.home / "current.json"
    old = json.loads(journal.read_bytes()) if journal.exists() else {}
    recovering = old.get("phase") not in TERMINAL | {None}
    if recovering and old.get("transport") != FILE_TRANSPORT:
        raise RuntimeError(
            "An unfinished historical controller requires separate reconciliation"
        )
    owner = old["session"] if recovering else secrets.token_hex(16)
    folder = queue.home / "sessions" / owner
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)

    def save(**changes):
        state.update(changes)
        persist(journal, state)
        persist(folder / "controller.json", state)

    def fail(**changes):
        retire(queue, folder)
        queue.release(owner)
        save(phase="failed", completed_at=time.time(), **changes)

    if recovering:
        state = old
        manifest = json.loads((folder / "packet-manifest.json").read_bytes())
        items = load_items(queue, manifest)
    else:
        if args.recover_version is not None:
            raise RuntimeError("No interrupted file submission to recover")
        keys = pending(queue.home)
        if not keys:
            return
        with queue.connect() as db:
            selected = [
                json.loads(raw)
                for key, raw in db.execute(
                    "SELECT id,payload FROM jobs WHERE result IS NULL AND error IS NULL ORDER BY created,id"
                )
                if key in keys
            ][: args.batch_size]
        if not selected:
            return
        checks = probes(owner)
        items = checks + selected
        ids = [r["id"] for r in items]
        groups = [ids[:2], ids[2:4]]
        manifest = {
            "session": owner,
            "ids": ids,
            "probe_ids": groups,
            "input_sha256": digest(items),
        }
        registration = {"session": owner, "protocol": PROTOCOL, "probe_ids": groups}
        persist(
            folder / "probe-registration.json",
            {**registration, "sha256": digest(registration)},
        )
        persist(folder / "packet-manifest.json", manifest)
        queue.submit(checks)
        state = {
            "mode": "batch",
            "transport": FILE_TRANSPORT,
            "session": owner,
            "kernel": handle,
            "ordinary_states": len(selected),
            "max_seconds": args.max_seconds,
        }
        save(phase="prepared")
    if state["phase"] == "prepared":
        claimed = queue.claim(
            owner,
            len(items),
            lease=args.queue_seconds + args.max_seconds + 1800,
            only_ids=manifest["ids"],
        )
        if {r["id"] for r in claimed} != set(manifest["ids"]):
            fail()
            raise RuntimeError("Could not exclusively lease the whole packet")
        stage = folder / "stage"
        create_stage(
            {
                "mode": "batch",
                "transport": FILE_TRANSPORT,
                "session": owner,
                "items": items,
                "probe_ids": manifest["probe_ids"],
            },
            stage,
        )
        save(phase="submitting", submission_started_at=time.time())
        try:
            version = launch(
                stage, args.max_seconds + 900, free_reserve=args.free_reserve_seconds
            )
        except SubmissionRefused as error:
            fail(submission_refusal=str(error))
            raise
        save(phase="submitted", version=version, submitted_at=time.time())
    if state["phase"] == "submitting":
        if not args.recover_version:
            raise RuntimeError(
                "Ambiguous upload: identify the matching private version before using --recover-version"
            )
        confirm_source(kaggle_call, handle, args.recover_version, folder)
        save(
            phase="submitted",
            version=args.recover_version,
            submitted_at=state["submission_started_at"],
        )
    if args.recover_version and args.recover_version != state["version"]:
        raise ValueError("Recovery cannot replace a confirmed private version")
    pin = f"{handle}/{state['version']}"
    if state["phase"] == "submitted":
        deadline = time.monotonic() + args.queue_seconds + args.max_seconds + 900
        while time.monotonic() < deadline:
            status = pinned_status(kaggle_call, pin)
            if status and status != state.get("kaggle_status"):
                if status == "running":
                    state.setdefault("first_running_at", time.time())
                save(kaggle_status=status, status_changed_at=time.time())
            if status == "complete":
                save(phase="collecting")
                break
            if status in {"error", "failed", "cancelled", "canceled"}:
                fail()
                raise RuntimeError("Private version terminated without results")
            time.sleep(15)
        else:
            raise RuntimeError("Version unresolved; resume the same packet")
    raw = download(kaggle_call, pin, folder)
    packet = json.loads(raw)
    predictions = verify_states(items, packet, manifest)
    terminal_sha = hashlib.sha256(raw).hexdigest()
    verified_at = state.get("verified_at", time.time())
    proof = {
        "version": state["version"],
        "session": owner,
        "transport": FILE_TRANSPORT,
        "mode": "batch",
        "worker_public": packet["worker_public"],
        "predictor_source": PREDICTION_HASH,
        "checkpoint_files_sha256": MODEL_FILES_HASH,
        "wave_sizes": [2, 2],
        "distinct_states": 2,
        "predictions": predictions,
        "verified_at": verified_at,
        "terminal_receipt_sha256": terminal_sha,
        "worker_wall_seconds": packet["probe_wall_seconds"],
    }
    summary = {
        k: v
        for k, v in packet.items()
        if k not in {"outputs", "signature", "probe_ids"}
    }
    save(
        phase="verified",
        verified_at=verified_at,
        worker_public=packet["worker_public"],
        receipt=summary,
        terminal_receipt_sha256=terminal_sha,
        prewarm_receipt_sha256=digest(proof),
    )
    persist(folder / "verified-smoke.json", proof)
    queue.finish(owner, packet["outputs"])
    if args.publish_probe_to is not None:
        args.publish_probe_to.parent.mkdir(parents=True, exist_ok=True)
        persist(args.publish_probe_to, proof)
    save(phase="complete", completed_at=time.time())
    print(
        f"Verified private {pin}: {len(items) - 4} ordinary states and four probes",
        flush=True,
    )
