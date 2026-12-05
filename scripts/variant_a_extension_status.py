"""Read local collection status and watch for changes or an overdue response."""

import argparse
import json
import time

from testing.bench import variant_a_extension as x


def status(study=x.STUDY, *, now=None, stale_seconds=600):
    """Read a consistent snapshot of each journal without a network connection."""
    now = time.time() if now is None else now
    ledger = study / x.history.LEDGER
    with x.history.db(ledger) as db:
        activated = bool(
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='extension_scope_guard'"
            ).fetchone()
        )
    if not activated:
        ledger = x.history.child_of(study) / x.history.LEDGER
    cut = x.journal.read_json(x.CONFIG)["financial_prefix"]["requests"]
    with x.history.db(ledger) as db:
        finance = x.history.finance(db, cut)
        last = db.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
        open_jobs = (
            db.execute(
                "SELECT count(*) FROM extension_scopes WHERE opened=1"
            ).fetchone()[0]
            if activated
            else 0
        )
        problems = []
        active = 0
        for rid, status, created in db.execute(
            "SELECT id,status,created_utc FROM paid_requests WHERE id>? AND status NOT IN ('settled','rejected')",
            (cut,),
        ):
            if status in {"in_flight", "received"}:
                active += 1
                if now - created > stale_seconds:
                    problems.append([rid, "overdue"])
            elif status not in x.history.ISOLATED:
                problems.append([rid, status])
    with x.store._database(study, readonly=True) as db:
        counts = dict(
            db.execute("SELECT status,count(*) FROM combined_panel GROUP BY status")
        )
        done = sum(counts.get(k, 0) for k in x.FINAL)
        if sum(counts.values()) != 11520:
            problems.append("coverage mismatch")
        problems.extend(sorted(set(counts) - x.FINAL - {"pending"}))
    return {
        "activated": activated,
        "stop_requested": (study / "extension" / "STOP").exists(),
        "observed": done,
        "remaining": 11520 - done,
        "counts": counts,
        "last_physical_id": last,
        "new_requests": finance["additional_physical"],
        "open_scopes": open_jobs,
        "in_flight": active,
        "confirmed_usd": finance["confirmed_pico"] / 1e12,
        "held_including_live_usd": finance["held_pico"] / 1e12,
        "extension_spent_usd": finance["additional_confirmed_pico"] / 1e12,
        "extension_held_usd": finance["additional_held_pico"] / 1e12,
        "operating_headroom_usd": 36
        - (finance["additional_confirmed_pico"] + finance["additional_held_pico"])
        / 1e12,
        "review": problems,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.interval < 5:
        parser.error("Use at least five seconds between checks")
    previous = None
    while True:
        current = status()
        if current != previous:
            print(json.dumps(current, sort_keys=True), flush=True)
        if current["review"]:
            raise SystemExit(2)
        if not args.watch or not current["remaining"] or current["stop_requested"]:
            break
        previous = current
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
