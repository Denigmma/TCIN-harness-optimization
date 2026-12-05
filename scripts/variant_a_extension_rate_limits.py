"""Reconcile a drained extension's simultaneous upstream refusals using GETs only.

Run separately from both dispatchers. A missing generation is not evidence of a
zero charge. Each request keeps its full-context reserve even after quarantine.
"""

import argparse
import hashlib
import json
import os
import time

from testing.bench import variant_a_extension as x

paid = x.paid
require = x.require
RULE = "two_exact_404s_unchanged_dispatch_set_and_full_reserve"


def _events(db, rid, event):
    """Return time-ordered evidence for exactly one physical request."""
    return [
        (at, json.loads(raw))
        for at, raw in db.execute(
            "SELECT created_utc,details_json FROM paid_audits "
            "WHERE request_id=? AND event=? ORDER BY id",
            (rid, event),
        )
    ]


def _evidence(db, row):
    """Reject ambiguous errors and respect both provider and study cooldowns."""
    rid = row["id"]
    gen = row["generation_id"]
    route = paid.tariff.historical(db, row)[0]
    require(
        row["status"] == "unknown"
        and row["error_code"] == "unexpected_http_429"
        and paid._wire_id(gen, r"gen-[A-Za-z0-9._:-]{1,140}")
        and row["route_tag"] == route.tag
        and all(
            row[k] is None
            for k in (
                "cost_pico",
                "input_tokens",
                "output_tokens",
                "usage_json",
                "response_json",
            )
        ),
        f"Ambiguous request {rid}",
    )
    events = _events(db, rid, "unknown")
    require(len(events) == 1, f"Missing or duplicate error evidence for {rid}")
    at, detail = events[0]
    wire = detail["wire"]
    require(
        detail.get("reason") == row["error_code"]
        and not detail.get("malformed_cost")
        and wire.get("http_status") == wire.get("error_code") == 429
        and wire.get("generation_id") == gen
        and wire.get("limit_source") == "upstream_provider_shared_pool"
        and wire.get("response_type") == "json_error"
        and wire.get("provider_name") == route.provider
        and wire.get("has_output") is False
        and not any(
            wire.get(k)
            for k in (
                "usage_present",
                "usable_actor_output",
                "conflicting_generation_ids",
            )
        ),
        f"Unverified upstream refusal {rid}",
    )
    require(
        not wire.get("explicit_wait_header_present")
        or "retry_after_seconds" in wire
        or "rate_limit_reset_utc" in wire,
        f"Unparsed server wait for {rid}",
    )
    starts = _events(db, rid, "extension_429_lookup_started")
    ends = _events(db, rid, "extension_429_lookup_completed")
    require(len(starts) == len(ends), f"Interrupted generation lookup for {rid}")
    prior = _events(db, rid, "429_generation_get")
    require(
        all(
            e.get("http_status") == 404 and e.get("generation_id") == gen
            for _, e in prior
        ),
        f"Previous lookup requires review for {rid}",
    )
    return max(
        paid._deadline(db, row),
        at + max(60, wire.get("retry_after_seconds", 0)),
        wire.get("rate_limit_reset_utc", 0),
        prior[-1][0] + 60 if prior else 0,
    )


def _dispatch(db):
    """Use the same dispatch fingerprint as the single-request quarantine."""
    digest = hashlib.sha256()
    for row in db.execute(
        "SELECT id,payload_sha256,endpoint,status,cost_pico FROM paid_requests ORDER BY id"
    ):
        digest.update((paid._json(list(row)) + "\n").encode())
    return digest.hexdigest()


def _load(db, design, key):
    """Include every outstanding charge and require the original study key."""
    require(
        not db.execute("SELECT 1 FROM extension_scopes WHERE opened<>0").fetchone(),
        "Close all admissions before reconciliation",
    )
    base = json.loads(
        db.execute("SELECT value FROM paid_metadata WHERE key='baseline'").fetchone()[0]
    )
    require(base["binding"] == paid._binding(key), "Wrong key")
    money = x.history.finance(db)
    ids = money["unresolved"]
    cut = design["amendment"]["financial_prefix"]["requests"]
    require(len(ids) >= 2 and min(ids) > cut, "Expected multiple extension refusals")
    rows = [
        dict(db.execute("SELECT * FROM paid_requests WHERE id=?", (rid,)).fetchone())
        for rid in sorted(ids)
    ]
    gate = max(_evidence(db, row) for row in rows)
    return base, rows, gate


def _capacity(db, key, base):
    """Cover every outstanding reserve, including those from the sealed panel."""
    money = x.history.finance(db)
    paid_total, held = money["confirmed_pico"], money["held_pico"]
    account = paid.read_key_status(key)
    wallet = paid.read_credit_status(key)
    require(wallet.get("available"), "Wallet unavailable")
    credit = paid._money(wallet["remaining"])
    limited = base["key_remaining"] is not None or account.get("limit") is not None
    remaining = account.get("limit_remaining")
    require(not limited or remaining is not None, "Key headroom unavailable")
    remaining = None if remaining is None else paid._money(remaining)
    funds = credit if remaining is None else min(credit, remaining)
    delta = paid._money(account["usage"]) - base["key_usage"]
    past, _ = paid.study_offsets(db)
    limits = [paid_total + funds]
    limits.extend(
        base[k] for k in ("key_remaining", "credit_remaining") if base[k] is not None
    )
    limit = min(limits)
    require(
        delta <= paid_total + held + 10**6
        and paid_total + held <= min(limit, past + paid.HARD, past + paid.ORDINARY),
        "Unexplained spending or insufficient headroom",
    )
    return {
        "confirmed_pico": paid_total,
        "held_pico": held,
        "key_delta_pico": delta,
        "key_remaining_pico": remaining,
        "credit_remaining_pico": credit,
        "dispatch_limit_pico": limit,
    }


def _lookups(db, key, rows):
    """Commit each observation, even if a later member of the cohort fails."""
    for row in rows:
        rid, gen = row["id"], row["generation_id"]
        # A crash after seeing a positive receipt must never become a fresh negative.
        paid._audit(db, rid, "extension_429_lookup_started", {"generation_id": gen})
        db.commit()
        try:
            result = paid._exact_generation_status(key, gen)
        except Exception:
            paid._audit(db, rid, "extension_429_lookup_failed", {})
            db.commit()
            raise
        paid._audit(db, rid, "429_generation_get", {"generation_id": gen, **result})
        paid._audit(db, rid, "extension_429_lookup_completed", {"generation_id": gen})
        db.commit()
        require(result == {"http_status": 404}, f"Generation {rid} requires review")


def _seal(db, rows, snapshot):
    """Quarantine all or none, testing the transport's real retry chain in-transaction."""
    db.execute(
        "INSERT OR REPLACE INTO paid_metadata VALUES('429_dispatch_limit_pico',?)",
        (str(snapshot["dispatch_limit_pico"]),),
    )
    for row in rows:
        rid = row["id"]
        (at, first), (end, last) = _events(db, rid, "429_account_snapshot")[-2:]
        require(
            end - at >= 60
            and all(
                first[k] == last[k] == snapshot[k]
                for k in ("dispatch_sha256", "cohort", "confirmed_pico", "held_pico")
            ),
            "Dispatch set or reserve changed",
        )
        db.execute(
            "UPDATE paid_requests SET status='quarantined_429' WHERE id=?", (rid,)
        )
        paid._audit(
            db,
            rid,
            "quarantined_429",
            {
                "reconciliation_rule": RULE,
                "dispatch_sha256": snapshot["dispatch_sha256"],
                "cohort": snapshot["cohort"],
                "generation_identified": True,
                "full_context_reserve_pico": row["reserved_pico"],
                "receipted_cost_pico": None,
                "delay_seconds": end - at,
            },
        )
        updated = db.execute(
            "SELECT * FROM paid_requests WHERE id=?", (rid,)
        ).fetchone()
        require(
            paid._strong_negative(db, updated) and paid._retryable(db, updated),
            f"Transport blocks retry for {rid}",
        )


def reconcile(study=x.STUDY, *, api_key=None):
    """Wait for two independent checks under both dispatcher locks. Never issue a POST."""
    ledger = study / x.history.LEDGER
    design = x.design()
    require(
        ledger.is_file()
        and x.journal.read_json(study / "extension/design.json") == design,
        "Missing ledger or changed extension design",
    )
    key = paid._key(api_key)
    with (
        x.journal.run_lock(study / "dispatcher"),
        x.journal.run_lock(x.history.child_of(study) / "dispatcher"),
        paid._exclusive(ledger),
        paid._conn(ledger) as db,
    ):
        from scripts import variant_a_glm_transition as glm

        if glm.active(study):
            x.register(design, ledger, moved=True)
        else:
            x.register(design, ledger)
        x.verify_ledger(ledger, design)
        db.execute("BEGIN IMMEDIATE")
        _, rows, gate = _load(db, design, key)
        for row in rows:
            full = max(row["reserved_pico"], paid._record_ceiling(db, row))
            if full > row["reserved_pico"]:
                db.execute(
                    "UPDATE paid_requests SET reserved_pico=? WHERE id=?",
                    (full, row["id"]),
                )
                paid._audit(
                    db,
                    row["id"],
                    "extension_429_reserve",
                    {"previous": row["reserved_pico"], "full": full},
                )
                row["reserved_pico"] = full
        db.commit()
        ids = [r["id"] for r in rows]
        fingerprint = _dispatch(db)
        for _ in range(2):
            if time.time() < gate:
                time.sleep(max(0, gate - time.time()) + 0.1)
            x.verify_ledger(ledger, design)
            base, current, deadline = _load(db, design, key)
            require(
                current == rows
                and _dispatch(db) == fingerprint
                and time.time() >= max(deadline, gate),
                "Cohort changed or wait not over",
            )
            _lookups(db, key, rows)
            db.execute("BEGIN IMMEDIATE")
            snapshot = dict(
                _capacity(db, key, base),
                dispatch_sha256=fingerprint,
                cohort=ids,
                exact_generation_http_status=404,
            )
            require(_dispatch(db) == fingerprint, "Dispatches changed during checks")
            for rid in ids:
                paid._audit(db, rid, "429_account_snapshot", snapshot)
            db.commit()
            gate = time.time() + 60
        x.verify_ledger(ledger, design)
        db.execute("BEGIN IMMEDIATE")
        require(
            _load(db, design, key)[1] == rows and _dispatch(db) == fingerprint,
            "Final evidence changed",
        )
        _seal(db, rows, snapshot)
        db.commit()
        require(
            not x.verify_ledger(ledger, design)["unresolved"]
            and all(paid.retryable_429(ledger, rid) for rid in ids),
            "Review before resuming",
        )
        return {
            "status": "quarantined_429",
            "ids": ids,
            "held_pico": snapshot["held_pico"],
        }


def main():
    """Require an explicit operator action for this offline-dispatch maintenance step."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reconcile", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(reconcile()))


if __name__ == "__main__":
    main()
