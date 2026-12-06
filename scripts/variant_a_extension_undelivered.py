"""Verify undelivered extension requests while both dispatchers are stopped.

Inspection is local and read-only. Reconciliation only uses authenticated GETs.
A missing generation keeps its full reserve. The billing transport checks it
again immediately before any eligible replacement, after the original cooldown.
"""

import argparse
import json
import os
import time

from scripts import variant_a_extension_rate_limits as rates
from scripts import variant_a_glm_transition as glm
from tcin_harness import paid_responses as responses
from tcin_harness import paid_undelivered as chat
from testing.bench import variant_a_extension as x

paid = x.paid
require = x.require


def _policy(row):
    """Dispatch to the exact transport evidence rules for each endpoint."""
    return responses if row["endpoint"] == "responses" else chat


def _register(study):
    design = x.design()
    path = study / x.history.LEDGER
    require(
        path.is_file()
        and x.journal.read_json(study / "extension/design.json") == design,
        "Missing ledger or changed extension design",
    )
    x.register(design, path, moved=glm.active(study))
    return path, design


def _cohort(db, design, ids):
    """Require the complete drained set and an authentic undelivered last decision."""
    require(
        not db.execute("SELECT 1 FROM extension_scopes WHERE opened<>0").fetchone(),
        "Dispatcher has open admissions",
    )
    pending = sorted(x.history.finance(db)["unresolved"])
    cut = design["amendment"]["financial_prefix"]["requests"]
    require(
        pending and pending[0] > cut and (ids is None or pending == sorted(ids)),
        "Expected every outstanding extension request exactly once",
    )
    rows = []
    gate = paid._deadline(db)
    for rid in pending:
        row = dict(
            db.execute("SELECT * FROM paid_requests WHERE id=?", (rid,)).fetchone()
        )
        policy = _policy(row)
        info = policy.incident(db, row)
        require(
            row["status"] == "unknown" and info and row["input_tokens"] is None,
            f"Unverified delivery status for {rid}",
        )
        events = rates._events(db, rid, "unknown")
        wire = events[0][1]["wire"]
        require(
            (
                wire.get("has_output") is False
                or info.get("historical_46170") is True
                or info.get("historical_54259") is True
            )
            and (
                not wire.get("explicit_wait_header_present")
                or "retry_after_seconds" in wire
                or "rate_limit_reset_utc" in wire
            ),
            f"Ambiguous delivery or cooldown for {rid}",
        )
        scope = tuple(row[k] for k in paid.SCOPE_FIELDS)
        ordinal = paid.logical_ordinal(row["ordinal"])
        chain = paid._decision_rows(db, scope, ordinal)
        require(
            chain[-1]["id"] == rid
            and (
                responses.valid_prefix(db, chain)
                if policy is responses
                else len(chain) == 1 and row["ordinal"] > 0
            ),
            f"Replacement limit or conflicting chain for {rid}",
        )
        prior = rates._events(db, rid, policy.SNAPSHOT)
        prefix = policy.STATUS.removeprefix("quarantined_")
        require(
            not rates._events(db, rid, prefix + "_exact_record")
            and not rates._events(db, rid, prefix + "_pre_dispatch")
            and len(rates._events(db, rid, "extension_pair_started"))
            == len(rates._events(db, rid, "extension_pair_finished"))
            and all(
                e.get("generation_http") == e.get("content_http") == 404
                and e.get("generation_id") == info["generation_id"]
                for _, e in prior
            ),
            f"Earlier generation evidence needs review for {rid}",
        )
        gate = max(gate, info["provider_deadline"], prior[-1][0] + 60 if prior else 0)
        rows.append((row, info))
    return rows, gate


def inspect(study=x.STUDY, *, ids=None):
    """Validate the retained evidence without loading a credential or taking locks."""
    path, design = _register(study)
    x.verify_ledger(path, design)
    with x.history.db(path) as db:
        rows, gate = _cohort(db, design, ids)
        return {
            "lookup_not_before_utc": gate,
            "requests": [
                {
                    "id": r["id"],
                    "kind": _policy(r).STATUS,
                    "incident": r["error_code"],
                    "reserve_pico": max(
                        r["reserved_pico"], paid._record_ceiling(db, r)
                    ),
                    "retry_not_before_utc": chat.deadline(db, r, policy=_policy(r)),
                }
                for r, _ in rows
            ],
        }


def _round(db, key, rows, digest):
    """Commit positive evidence immediately. No returned content enters the ledger."""
    blocked = []
    ids = [r["id"] for r, _ in rows]
    for row, info in rows:
        rid = row["id"]
        policy = _policy(row)
        prefix = policy.STATUS.removeprefix("quarantined_")
        evidence = {**info, "dispatch_sha256": digest, "cohort": ids}
        paid._audit(db, rid, "extension_pair_started", evidence)
        db.commit()
        exact = chat._exact_pair(key, info["generation_id"])
        codes = (exact.get("generation_http"), exact.get("content_http"))
        if 200 in codes:
            chat._existing_record(db, row, info, exact, prefix + "_exact_record")
            blocked.append(rid)
        elif codes != (404, 404) or exact.get("incomplete_exact_evidence"):
            paid._audit(db, rid, prefix + "_unavailable", {**evidence, **exact})
            blocked.append(rid)
        else:
            paid._audit(db, rid, policy.SNAPSHOT, {**evidence, **exact})
        paid._audit(db, rid, "extension_pair_finished", {**evidence, **exact})
        db.commit()
    require(not blocked, f"Generation evidence requires review for {blocked}")


def _seal(db, rows, digest, funds):
    """Accept the whole negative group atomically using actual transport checks."""
    db.execute(
        "INSERT OR REPLACE INTO paid_metadata VALUES('429_dispatch_limit_pico',?)",
        (str(funds["dispatch_limit_pico"]),),
    )
    deadlines = {}
    for row, info in rows:
        rid = row["id"]
        policy = _policy(row)
        pair = rates._events(db, rid, policy.SNAPSHOT)[-2:]
        require(
            len(pair) == 2
            and pair[1][0] - pair[0][0] >= 60
            and all(
                e["dispatch_sha256"] == digest
                and e["cohort"] == [r["id"] for r, _ in rows]
                for _, e in pair
            ),
            "Inconsistent generation snapshots",
        )
        db.execute("UPDATE paid_requests SET status=? WHERE id=?", (policy.STATUS, rid))
        paid._audit(
            db,
            rid,
            policy.STATUS,
            {
                **info,
                "dispatch_sha256": digest,
                "cohort": pair[-1][1]["cohort"],
                "first_attempt_infrastructure_failure": row["ordinal"] > 0,
                "full_context_reserve_pico": row["reserved_pico"],
                "receipted_cost_pico": None,
                "known_spend_pico": funds["confirmed_pico"],
                "account_headroom_pico": funds["dispatch_limit_pico"]
                - funds["confirmed_pico"],
                "capacity": funds,
                "usable_delivery": False,
            },
        )
        updated = db.execute(
            "SELECT * FROM paid_requests WHERE id=?", (rid,)
        ).fetchone()
        require(policy.can_retry(db, updated), f"Transport cannot retry {rid}")
        deadlines[rid] = chat.deadline(db, updated, policy=policy)
    return deadlines


def reconcile(study=x.STUDY, *, ids=None, api_key=None):
    """Run two independent exact lookup rounds. Leave actual revalidation to POST admission."""
    with (
        x.journal.run_lock(study / "dispatcher"),
        x.journal.run_lock(x.history.child_of(study) / "dispatcher"),
    ):
        return reconcile_drained(study, ids=ids, api_key=api_key)


def reconcile_drained(study, *, ids, api_key=None):
    """Caller owns both dispatcher locks and has drained all workers."""
    path, design = _register(study)
    key = paid._key(api_key)
    with (
        paid._exclusive(path),
        paid._conn(path) as db,
    ):
        x.verify_ledger(path, design)
        db.execute("BEGIN IMMEDIATE")
        base = json.loads(
            db.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()[0]
        )
        require(base["binding"] == paid._binding(key), "Wrong bound key")
        rows, gate = _cohort(db, design, ids)
        for row, _ in rows:
            full = max(row["reserved_pico"], paid._record_ceiling(db, row))
            if full > row["reserved_pico"]:
                db.execute(
                    "UPDATE paid_requests SET reserved_pico=? WHERE id=?",
                    (full, row["id"]),
                )
                paid._audit(
                    db,
                    row["id"],
                    "extension_full_reserve",
                    {"previous": row["reserved_pico"], "full": full},
                )
                row["reserved_pico"] = full
        db.commit()
        digest = rates._dispatch(db)
        for _ in range(2):
            if time.time() < gate:
                time.sleep(max(0, gate - time.time()) + 0.1)
            x.verify_ledger(path, design)
            current, deadline = _cohort(db, design, ids)
            require(
                current == rows
                and rates._dispatch(db) == digest
                and time.time() >= max(gate, deadline),
                "Interrupted cohort, cooldown or dispatch drift",
            )
            _round(db, key, rows, digest)
            gate = time.time() + 60
        x.verify_ledger(path, design)
        db.execute("BEGIN IMMEDIATE")
        require(
            _cohort(db, design, ids)[0] == rows and rates._dispatch(db) == digest,
            "Changed final evidence",
        )
        funds = rates._capacity(db, key, base)
        deadlines = _seal(db, rows, digest, funds)
        db.commit()
        require(
            not x.verify_ledger(path, design)["unresolved"], "Review before dispatch"
        )
        for row, _ in rows:
            check = (
                paid.retry_undelivered_responses_not_before_utc
                if _policy(row) is responses
                else paid.retry_undelivered_504_not_before_utc
            )
            require(
                check(path, row["id"]) == deadlines[row["id"]],
                "Transport deadline changed",
            )
        return {
            "status": "quarantined",
            "retry_not_before_utc": deadlines,
            "held_pico": funds["held_pico"],
            "additional_posts": 0,
        }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", action="store_true")
    mode.add_argument("--reconcile", action="store_true")
    parser.add_argument("--ids", type=int, nargs="+")
    args = parser.parse_args()
    print(json.dumps((inspect if args.inspect else reconcile)(ids=args.ids)))


if __name__ == "__main__":
    main()
