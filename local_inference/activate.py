"""Record the one-way switch of this registered study to the resident Metal worker."""

import fcntl
import json
import os
import sqlite3
import time
from contextlib import ExitStack, closing

from local_inference.prepare import ART, read, require, sha
from tcin_harness.remote_advisor import request
from tcin_harness.remote_advisor_crypto import digest
from testing.bench import journal
from testing.bench.variant_a_design import STUDY, plan
from testing.bench.variant_a_study import announce, snapshot

TRANSPORT = "local-metal-v1"
DRAIN = "operator-drain-0c5e91d1d5ef4d69ba9c19bebfc9b79a"
SEALED = "b81b1b5185fadcbb59523d4d5a8bc2b1abb2468d32ffaed3b7244aa308bb2d0a"
CUTOFF = 2536


def read_db(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def prefix(study, ids):
    """Bind the first 420 outcomes, the parked request IDs and the paid cutoff."""
    with closing(read_db(study / "billing.sqlite3")) as db:
        require(
            db.execute("SELECT max(id) FROM paid_requests").fetchone() == (CUTOFF,),
            "Paid cutoff changed",
        )
    finished, parked = {}, []
    with closing(read_db(study / "outcomes.sqlite3")) as db:
        for key, status, relative, h in db.execute(
            "SELECT episode_id,status,receipt_path,receipt_sha256 FROM episodes"
        ):
            p = study / relative
            require(sha(p) == h, "Episode receipt changed")
            if status == "awaiting_gpu":
                parked.append(read(p)["wave_checkpoint"]["request_id"])
            else:
                require(
                    status in {"completed", "actor_failure"}, "Unknown episode state"
                )
                finished[key] = h
    require(
        len(finished) == 420 and sorted(parked) == sorted(ids),
        "Different historical outcomes or parked states",
    )
    return finished


def release_pending(db, session, items):
    """Retire only the abandoned warmups and transfer only unresolved ordinary leases."""
    original = []
    for i, item in enumerate(items):
        key = item["id"]
        row = db.execute(
            "SELECT payload,owner,result,error,claimed_at FROM jobs WHERE id=?", (key,)
        ).fetchone()
        require(
            row is not None
            and json.loads(row[0]) == item == request(item["tier"], item["record"]),
            "Queue input differs",
        )
        _, owner, result, error, claimed = row
        if result is not None:
            require(owner == session and not error, "Unexpected completed lease")
            continue
        require(owner in (None, session), "Another worker owns this state")
        require(
            not db.execute(
                "SELECT 1 FROM wave_completion_clock WHERE id=?", (key,)
            ).fetchone(),
            "Missing completed result",
        )
        original.append(
            {
                "id": key,
                "prior_claimed_at": claimed,
                "previous_owner": owner,
                "probe": i < 4,
            }
        )
        if i < 4:
            require(
                error in (None, "abandoned synthetic prewarm"),
                "Unexpected probe failure",
            )
            db.execute(
                "UPDATE jobs SET owner=NULL,until=NULL,error='abandoned synthetic prewarm' WHERE id=? AND result IS NULL",
                (key,),
            )
        else:
            require(error is None, "Unresolved ordinary error")
            db.execute(
                "UPDATE jobs SET owner=NULL,until=NULL,claimed_at=NULL WHERE id=? AND result IS NULL AND error IS NULL",
                (key,),
            )
    return original


def activate(study):
    """Switch only with both former worker locks idle. Preserve every original result."""
    home = study / "advisor"
    marker = home / "local/activation.json"
    manifest = read(ART / "packets/15/packet-manifest.json")
    items = read(ART / "packets/15/inputs.json")["items"]
    require(
        digest(items) == manifest["input_sha256"]
        and len(items) == 34
        and [x["id"] for x in items] == manifest["ids"],
        "Unexpected version 15",
    )
    sid = manifest["session"]
    require(
        read(home / "sessions" / sid / "packet-manifest.json") == manifest,
        "Pinned source mismatch",
    )
    with journal.run_lock(study / "dispatcher"), ExitStack() as stack:
        for lock in ("wave-supervisor.lock", "dispatcher.lock"):
            f = stack.enter_context((home / lock).open("a"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require((home / "wave-stop").is_file(), "Disable remote admissions first")
        ctrl = read(home / "current.json")
        require(
            ctrl["version"] == 15 and ctrl["session"] == sid, "Different Kaggle version"
        )
        require(
            ctrl["phase"] in {"failed", "complete", "detached"},
            "Previous local importer still active",
        )
        require(
            sha(study / "backups" / (DRAIN + ".zip")) == SEALED,
            "Wrong pre-transition archive",
        )
        design = journal.digest(plan())
        require(
            read(study / "protocol/main.json")["design"] == design, "Design changed"
        )
        if marker.exists():
            raise ValueError("Already activated")
        finished = prefix(study, manifest["ids"][4:])
        journal.durable_directory(marker.parent)
        db = stack.enter_context(closing(sqlite3.connect(home / "remote.sqlite3")))
        db.execute("BEGIN IMMEDIATE")
        moved = release_pending(db, sid, items)
        transition = {
            "transport": TRANSPORT,
            "design_sha256": design,
            "through_billing_id": CUTOFF,
            "utc": time.time(),
            "previous_archive_sha256": SEALED,
            "previous_session": sid,
            "previous_version": 15,
            "previous_status": ctrl.get("kaggle_status"),
            "input_sha256": manifest["input_sha256"],
            "retained_outcomes": finished,
            "transferred": moved,
            "precision": {
                "harrier-0.6b": "fp16",
                "qwen3-8b": "nf4-double-reconstructed-fp16",
                "heads": "fp32",
            },
            "policy": "Keep all previously computed advice. All new states use the resident Metal worker. No automatic fallback.",
        }
        db.execute(
            "CREATE TABLE IF NOT EXISTS local_transition(id INTEGER PRIMARY KEY CHECK(id=1), document TEXT NOT NULL)"
        )
        existing = db.execute(
            "SELECT document FROM local_transition WHERE id=1"
        ).fetchone()
        if existing:
            saved = json.loads(existing[0])
            require(
                all(
                    saved[k] == v
                    for k, v in transition.items()
                    if k not in {"utc", "transferred"}
                ),
                "Conflicting recorded switch",
            )
            transition = saved
        else:
            db.execute(
                "INSERT INTO local_transition VALUES(1,?)",
                (json.dumps(transition, sort_keys=True),),
            )
        db.commit()
        journal.save(marker, transition)
        announce(
            study,
            "local_inference_transition",
            transport=TRANSPORT,
            through_billing_id=CUTOFF,
            retained=len(finished),
            activation_sha256=sha(marker),
        )
        snapshot(study, "metal-entry-2536")


if __name__ == "__main__":
    os.umask(0o077)
    activate(STUDY)
