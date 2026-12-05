"""Move whole, untouched GLM scenarios to one new FP8 provider after shared-pool refusals."""

import argparse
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


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", required=True)
    parser.parse_args()
    migrate()
