"""Move whole, untouched GLM scenarios to one new FP8 provider after shared-pool refusals."""

import argparse
import json
import os
import sqlite3
from contextlib import closing

from testing.bench import variant_a_extension as x

ACTOR = "z-ai/glm-5.3-flash"
FIRST = "calendar-book-07"
ORIGINAL = "near-ai/fp8"
TARGET = "siliconflow/fp8"
QUOTE = x.ROOT / "configs/variant_a_glm_route.json"
MARKER = "glm-transition.json"


def active(study):
    """Validate the frozen policy before installing a process-wide pin in a fresh dispatcher."""
    marker = study / "extension" / MARKER
    if not marker.exists():
        return False
    record = x.journal.read_json(marker)
    x.require(
        record["first"] == FIRST
        and record["actor"] == ACTOR
        and record["source"] == ORIGINAL
        and record["target"] == TARGET
        and record["quote_sha256"] == x.history.sha(QUOTE)
        and record["changed"] == 1264,
        "Changed GLM route amendment",
    )
    return True


def quote():
    actor = x.journal.read_json(QUOTE)["actor"]
    x.require(
        actor["id"] == ACTOR
        and actor["route"] == TARGET
        and actor["quantization"] == "fp8"
        and actor["canonical_slug"] == "z-ai/glm-5.3-flash-20260826",
        "Changed GLM identity",
    )
    return actor


def adjusted(scopes):
    """Preserve all old compatibility probes and the complete first scenario."""
    for episode, actor, harness, arm, phase, route in scopes:
        if (
            actor == ACTOR
            and phase == "ordinary"
            and not episode.endswith("/extend-" + FIRST)
        ):
            route = TARGET
        yield episode, actor, harness, arm, phase, route


def probes(design, attempt):
    x.require(attempt in (97, 98, 99), "Unknown GLM check")
    for a, h in x.probes(design):
        if a == ACTOR:
            yield (
                x.runner.episode_key(
                    "qualification",
                    a,
                    h,
                    "qualification",
                    f"qualification-stock-{attempt}",
                ),
                a,
                h,
                "qualification",
                "qualification",
                TARGET,
            )


def migrate(study=x.STUDY):
    """Change only never-started admissions, with both dispatchers and billing closed."""
    d = x.design()
    ledger = study / x.history.LEDGER
    folder = study / "extension"
    with (
        x.journal.run_lock(study / "dispatcher"),
        x.journal.run_lock(x.history.child_of(study) / "dispatcher"),
        x.paid._exclusive(ledger),
    ):
        x.require(not active(study), "GLM transfer already installed")
        x.require(not x.verify_ledger(ledger, d)["unresolved"], "Unresolved charges")
        with x.store._database(study, readonly=True) as db:
            rows = list(
                db.execute(
                    "SELECT case_id,status,receipt_path,receipt_sha256 FROM combined_panel WHERE actor=?",
                    (ACTOR,),
                )
            )
        x.require(
            len(rows) == 1280 and sum(r[0] == FIRST for r in rows) == 16,
            "Unexpected GLM panel",
        )
        for case, status, path, digest in rows:
            if case == FIRST:
                x.require(
                    (status == "pending" and not path)
                    or (
                        status in x.FINAL | {"infrastructure_error"}
                        and x.history.sha(study / path) == digest
                    ),
                    "Check every existing first-case GLM receipt",
                )
            else:
                x.require(
                    status == "pending" and not path, "Unexpected existing GLM receipt"
                )
        quote()
        x.snapshot(ledger, folder / "billing-before-glm.sqlite3")
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            x.require(
                not db.execute(
                    "SELECT 1 FROM extension_scopes WHERE opened<>0"
                ).fetchone(),
                "Active scope",
            )
            x.require(
                not db.execute(
                    "SELECT 1 FROM paid_requests WHERE actor_id=? AND (route_tag<>? OR (phase='ordinary' AND episode_id NOT LIKE ?))",
                    (ACTOR, ORIGINAL, "%/extend-" + FIRST),
                ).fetchone(),
                "GLM financial boundary changed",
            )
            cutoff = db.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
            count = db.execute(
                "UPDATE extension_scopes SET route=? WHERE actor=? AND phase='ordinary' AND route=? AND episode NOT LIKE ?",
                (TARGET, ACTOR, ORIGINAL, "%/extend-" + FIRST),
            ).rowcount
            x.require(count == 1264, "Unexpected transfer size")
            record = {
                "first": FIRST,
                "actor": ACTOR,
                "source": ORIGINAL,
                "target": TARGET,
                "changed": count,
                "after_request": cutoff,
                "quote_sha256": x.history.sha(QUOTE),
                "reason": "Repeated Near AI shared-pool 429. Keep every condition of a scenario on one provider.",
            }
            x.journal.save(
                folder / "glm-amendment-quote.json", x.journal.read_json(QUOTE)
            )
            x.journal.save(folder / MARKER, record)
        x.verify_ledger(ledger, d)
        print(record)


FINAL_MARKER = "glm-final-transition.json"
FINAL_KEY = "glm_final_transition"
FINAL_CUT = 71142
FINAL_GUARD = """CREATE TRIGGER glm_final_scope_guard BEFORE INSERT ON paid_requests
WHEN NEW.actor_id<>'z-ai/glm-5.3-flash' OR NEW.phase<>'ordinary'
 OR NEW.route_tag<>'siliconflow/fp8' OR NOT EXISTS (
   SELECT 1 FROM paid_metadata m, json_each(m.value,'$.episodes') e
   WHERE m.key='glm_final_transition' AND e.value=NEW.episode_id)
BEGIN SELECT RAISE(ABORT,'Outside final GLM admission set'); END"""


def _qualification(study, db):
    """Bind each target probe to its actual provider and both observed turns."""
    from scripts.variant_a_extension_report import reconcile_calls

    records = {}
    for episode, _, harness, *_ in probes(x.design(), 97):
        path = (
            study
            / "qualification"
            / ACTOR.replace("/", "--")
            / harness
            / "qualification-stock-97.json"
        )
        receipt = x.journal.read_json(path)
        rows = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM paid_requests WHERE episode_id=? ORDER BY id", (episode,)
            )
        ]
        x.require(
            receipt["actor"] == ACTOR
            and receipt["harness"] == harness
            and receipt["id"] == "qualification-stock-97"
            and receipt["status"] == "completed"
            and len(receipt["turns"]) == 2
            and receipt["passed"]
            and receipt["answers_match"]
            and reconcile_calls(rows, receipt) == (TARGET, quote()["provider_name"]),
            "Incomplete SiliconFlow qualification",
        )
        records[harness] = x.history.sha(path)
    x.require(len(records) == 4, "Four target harness probes required")
    return records


def final_record(study, db):
    """Authenticate the last migration from its file, ledger copy and audit boundary."""
    marker = study / "extension" / FINAL_MARKER
    value = db.execute(
        "SELECT value FROM paid_metadata WHERE key=?", (FINAL_KEY,)
    ).fetchone()
    events = list(
        db.execute(
            "SELECT id,request_id,details_json FROM paid_audits WHERE event=?",
            (FINAL_KEY,),
        )
    )
    guard = db.execute(
        "SELECT sql FROM sqlite_master WHERE name='glm_final_scope_guard'"
    ).fetchone()
    if not marker.exists():
        x.require(not value and not events and not guard, "Missing GLM final marker")
        return None
    record = x.journal.read_json(marker)
    wire = x.paid._json(record)
    x.require(
        active(study)
        and value
        and value[0] == wire
        and len(events) == 1
        and tuple(events[0]) == (record["prefix"]["audits"] + 1, None, wire)
        and guard
        and guard[0] == FINAL_GUARD
        and record["after_request"] == record["prefix"]["requests"] == FINAL_CUT
        and (record["actor"], record["first"], record["source"], record["target"])
        == (ACTOR, FIRST, ORIGINAL, TARGET)
        and record["quote_sha256"] == x.history.sha(QUOTE)
        and record["qualification"] == _qualification(study, db),
        "GLM final amendment evidence mismatch",
    )
    scopes = {
        row[0]
        for row in x.scopes(x.design())
        if row[1] == ACTOR
        and row[4] == "ordinary"
        and row[0].endswith("/extend-" + FIRST)
    }
    x.require(
        len(scopes) == 16
        and len(record["episodes"]) == 14
        and len(record["completed"]) == 2
        and record["episodes"] == sorted(scopes - set(record["completed"]))
        and sorted(record["receipts"]) == sorted(scopes),
        "Changed final GLM scope membership",
    )
    for episode, evidence in record["receipts"].items():
        if evidence is None:
            x.require(episode in record["episodes"], "Missing terminal GLM evidence")
            continue
        path = study / evidence["path"]
        if episode in record["episodes"] and (
            not path.is_file() or x.history.sha(path) != evidence["sha256"]
        ):
            path = path.with_suffix("." + evidence["digest"] + ".interrupted")
        x.require(
            path.is_file() and x.history.sha(path) == evidence["sha256"],
            "Changed pre-transfer GLM receipt",
        )
    x.require(
        x.history.prefix(db, record["prefix"]) == record["prefix"],
        "Changed pre-transfer financial history",
    )
    return record


def final_scope_rows(scopes, record):
    """Reassign only the unpaid suffix of the interrupted or unstarted episodes."""
    eligible = set(record["episodes"]) if record else set()
    for row in scopes:
        yield (*row[:-1], TARGET) if row[0] in eligible else row


def _panel_boundary(study):
    """Snapshot the exact unpaid set after all other benchmark cells have closed."""
    completed, pending, receipts = [], [], {}
    with x.store._database(study, readonly=True) as db:
        rows = list(
            db.execute(
                "SELECT * FROM combined_panel WHERE actor=? AND case_id=?",
                (ACTOR, FIRST),
            )
        )
        outside = db.execute(
            """SELECT count(*),sum(status IN ('completed','actor_failure'))
            FROM combined_panel WHERE NOT (actor=? AND case_id=?)""",
            (ACTOR, FIRST),
        ).fetchone()
        x.require(
            tuple(outside) == (11504, 11504) and len(rows) == 16,
            "Unexpected open cells",
        )
    for row in rows:
        episode = row["billing_id"]
        status = row["status"]
        x.require(
            status in x.FINAL | {"pending", "infrastructure_error"},
            "Unreviewed GLM state",
        )
        (completed if status in x.FINAL else pending).append(episode)
        path = x.store._path(tuple(row[k] for k in x.KEYS))
        if status == "pending":
            x.require(
                not row["receipt_path"] and not (study / path).exists(),
                "Unindexed receipt",
            )
            receipts[episode] = None
            continue
        receipt = x.journal.read_json(study / path)
        x.require(
            str(path) == row["receipt_path"]
            and x.history.sha(study / path) == row["receipt_sha256"]
            and receipt["status"] == status,
            "Changed first-case receipt",
        )
        receipts[episode] = {
            "path": str(path),
            "sha256": row["receipt_sha256"],
            "digest": x.journal.digest(receipt),
        }
    x.require(
        len(completed) == 2
        and len(pending) == 14
        and sum(v is None for v in receipts.values()) == 6,
        "Unexpected migration membership",
    )
    return sorted(completed), sorted(pending), receipts


def migrate_final(study=x.STUDY):
    """Authorize the final 14 suffixes only after the original pool fails in serial."""
    d = x.design()
    ledger = study / x.history.LEDGER
    folder = study / "extension"
    marker = folder / FINAL_MARKER
    with (
        x.journal.run_lock(study / "dispatcher"),
        x.journal.run_lock(x.history.child_of(study) / "dispatcher"),
        x.paid._exclusive(ledger),
    ):
        x.require(
            active(study) and not marker.exists(), "Unexpected GLM transition state"
        )
        x.require(
            not x.verify_ledger(ledger, d)["unresolved"],
            "Reconcile outstanding charges first",
        )
        completed, pending, receipts = _panel_boundary(study)
        x.snapshot(ledger, folder / "billing-before-glm-final.sqlite3")
        with closing(sqlite3.connect(ledger)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            x.require(
                not db.execute(
                    "SELECT 1 FROM extension_scopes WHERE opened<>0"
                ).fetchone(),
                "Active scope",
            )
            x.require(
                db.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
                == FINAL_CUT,
                "Changed transfer boundary",
            )
            last = db.execute(
                "SELECT episode_id,route_tag,status,error_code FROM paid_requests WHERE id=?",
                (FINAL_CUT,),
            ).fetchone()
            x.require(
                last[0] in pending
                and tuple(last)[1:]
                == (ORIGINAL, "quarantined_429", "unexpected_http_429"),
                "Review the final refusal",
            )
            cut = {
                k: db.execute(f"SELECT max(id) FROM paid_{k}").fetchone()[0]
                for k in ("requests", "audits")
            }
            record = {
                "actor": ACTOR,
                "first": FIRST,
                "source": ORIGINAL,
                "target": TARGET,
                "after_request": FINAL_CUT,
                "episodes": pending,
                "completed": completed,
                "receipts": receipts,
                "prefix": x.history.prefix(db, cut),
                "quote_sha256": x.history.sha(QUOTE),
                "qualification": _qualification(study, db),
                "reason": "Repeated shared-pool refusals during serial Near recovery. Preserve delivered decisions and switch only unpaid suffixes.",
            }
            for episode in pending:
                count = db.execute(
                    "UPDATE extension_scopes SET route=? WHERE episode=? AND actor=? AND phase='ordinary' AND route=? AND opened=0",
                    (TARGET, episode, ACTOR, ORIGINAL),
                ).rowcount
                x.require(count == 1, "Changed GLM scope")
            db.execute(
                "INSERT INTO paid_metadata(key,value) VALUES(?,?)",
                (FINAL_KEY, x.paid._json(record)),
            )
            x.paid._audit(db, None, FINAL_KEY, record)
            db.execute(FINAL_GUARD)
            x.journal.save(marker, record)
            final_record(study, db)
        x.verify_ledger(ledger, d)
        print(
            json.dumps(
                {
                    "after_request": FINAL_CUT,
                    "changed": len(pending),
                    "digest": x.journal.digest(record),
                }
            )
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--apply-final", action="store_true")
    if parser.parse_args().apply_final:
        migrate_final()
    else:
        migrate()
