"""One private offline batch version per wave, with durable collection after interruption."""

import hashlib
import json
import re
import time
from copy import copy

from scripts.remote_advisor_kaggle import SubmissionRefused, create_stage
from tcin_harness.remote_advisor import canonical


def reconcile_batch(
    args, queue, *, launch, collect_receipt, kaggle_call, handle, persist
):
    """Resume the pinned batch first; submit only genuinely new groups of records."""
    journal = queue.home / "batch.json"

    def save(state):
        destination = queue.home / "batches" / state["session"]
        destination.mkdir(parents=True, exist_ok=True)
        persist(destination / "controller.json", state)
        persist(journal, state)

    old = json.loads(journal.read_bytes()) if journal.exists() else {}
    if old.get("phase") in {"submitting", "submitted"}:
        batch = old
        if not batch.get("version"):
            if not args.recover_version:
                raise RuntimeError(
                    "An interrupted submission requires its Kaggle version via --recover-version"
                )
            batch["version"] = args.recover_version
            batch["phase"] = "submitted"
            save(batch)
    else:
        ready = queue.status().get("pending", 0)
        if ready == 0 or ready < args.min_batch and not args.flush:
            print("Waiting for a full batch; pending =", ready, flush=True)
            return
        batch_id = str(time.time_ns())
        tier_owner = "batch-" + batch_id
        jobs = queue.claim(
            tier_owner,
            args.batch_size,
            lease=args.queue_seconds + args.max_seconds + 900,
        )
        digest = hashlib.sha256(canonical(jobs).encode()).hexdigest()
        home = queue.home / "batches" / batch_id
        stage = home / "stage"
        create_stage({"mode": "batch", "session": batch_id, "items": jobs}, stage)
        batch = {
            "phase": "submitting",
            "session": batch_id,
            "owner": tier_owner,
            "ids": [r["id"] for r in jobs],
            "sha256": digest,
            "mode": "batch",
        }
        save(batch)
        try:
            batch["version"] = launch(stage, args.max_seconds + 900)
        except SubmissionRefused:
            queue.release(batch["owner"])
            batch["phase"] = "failed"
            save(batch)
            raise
        batch["phase"] = "submitted"
        save(batch)
    pin = f"{handle}/{batch['version']}"
    deadline = time.monotonic() + args.max_seconds + args.queue_seconds + 900
    while time.monotonic() < deadline:
        p = kaggle_call("kernels", "status", pin)
        state = (p.stdout + p.stderr).lower()
        if p.returncode == 0 and re.search(r"\bcomplete\b", state):
            break
        if p.returncode == 0 and any(
            v in state for v in ("error", "cancelled", "canceled", "failed")
        ):
            batch["phase"] = "failed"
            save(batch)
            queue.release(batch["owner"])
            raise RuntimeError("Private batch failed; the same inputs remain pending")
        time.sleep(20)
    else:
        raise RuntimeError(
            "GPU version still unresolved; resume this batch before submitting another"
        )
    home = queue.home / "batches" / batch["session"]
    output = kaggle_call(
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
    if output.returncode:
        raise RuntimeError(
            "Private batch output not downloaded; rerun to recover without a new job"
        )
    receipt = collect_receipt(home, batch["session"])
    values = receipt["outputs"]
    if {r["id"] for r in values} != set(batch["ids"]) or len(values) != len(
        batch["ids"]
    ):
        raise ValueError("Pinned batch does not contain all requested state IDs")
    queue.finish(batch["owner"], values)
    batch["phase"] = "complete"
    save(batch)
    print(
        "Verified private batch",
        batch["version"],
        "with",
        len(values),
        "GPU answers",
        flush=True,
    )


def dispatch_batches(args, queue, **callbacks):
    """Keep collecting bounded private waves until drain or the local idle timeout."""
    drain = queue.home / "batch-drain"
    started = time.monotonic()
    waiting_since = None
    last_progress = started
    while time.monotonic() - started < args.queue_seconds + args.max_seconds:
        counts = queue.status()
        pending = counts.get("pending", 0)
        journal = queue.home / "batch.json"
        pinned = journal.exists() and json.loads(journal.read_bytes())["phase"] in {
            "submitting",
            "submitted",
        }
        now = time.monotonic()
        if pending and waiting_since is None:
            waiting_since = now
        if not pending:
            waiting_since = None
        force = drain.exists() or (
            args.flush
            and waiting_since is not None
            and now - waiting_since >= args.coalesce_seconds
        )
        if pinned or pending >= args.min_batch or (pending and force):
            wave = copy(args)
            wave.flush = force
            reconcile_batch(wave, queue, **callbacks)
            waiting_since = None
            last_progress = time.monotonic()
            continue
        if (drain.exists() and not pending and not counts.get("leased", 0)) or (
            now - last_progress >= args.idle_seconds
        ):
            break
        time.sleep(0.5)
