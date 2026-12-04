"""Build a private, paired file index after the primary and repeat collections close."""

import csv
import io
from collections import Counter, defaultdict
from decimal import Decimal

from scripts import variant_a_retry_once as retry
from testing.bench import journal
from testing.bench.variant_a_design import STUDY, ordered_jobs, plan


def dollars(pico):
    """Keep exact ledger precision when exporting costs."""
    return format(Decimal(pico) / retry.PICO, "f")


def charges(con):
    """Count physical sends and keep held charges distinct from confirmed usage."""
    result = defaultdict(Counter)
    for row in con.execute(
        "SELECT episode_id,status,cost_pico,reserved_pico,route_tag FROM paid_requests "
        "WHERE phase='ordinary'"
    ):
        entry = result[row["episode_id"]]
        paid = row["cost_pico"] or 0
        entry["requests"] += 1
        entry["paid"] += paid
        if row["status"] not in {"settled", "rejected"}:
            entry["held"] += max(0, row["reserved_pico"] - paid)
            entry["unverified"] += 1
        entry["route_" + row["route_tag"]] += 1
    return result


def packed(root, job, billing, expected=None):
    """Link to the actual receipt and verify its hash and terminal identity."""
    path = retry.receipt_path(root, job)
    digest = retry.sha(path)
    record = retry.read(path)
    retry.require(
        record["id"] == job[-1]
        and record["status"] in retry.FINAL
        and (expected is None or digest == expected),
        "Missing, changed or unfinished receipt",
    )
    key = retry.scope(job)
    money = billing.pop(key)
    return {
        "billing_id": key,
        "receipt": path.relative_to(root.parent).as_posix(),
        "sha256": digest,
        "status": record["status"],
        "last_turn_status": record["turns"][-1]["status"],
        "turns": len(record["turns"]),
        "physical_requests": money["requests"],
        "reported_usd": dollars(money["paid"]),
        "held_usd": dollars(money["held"]),
        "unverified_requests": money["unverified"],
        "routes": "|".join(sorted(k[6:] for k in money if k.startswith("route_"))),
    }


def collect(primary):
    """Join one primary observation to at most one fresh repeat, without replacing scores."""
    child = retry.child_of(primary)
    status = retry.read(child / "status.json")
    mark = retry.read(retry.marker(primary))
    retry.require(
        not mark["active"]
        and not mark.get("backup_pending")
        and not status["unresolved"],
        "Finish or reconcile the repeat first",
    )
    design = plan()
    jobs = [j for b in range(1, 9) for j in ordered_jobs(design, b)]
    with retry.db(primary / "outcomes.sqlite3") as db:
        index = {
            tuple(r[k] for k in ("actor", "harness", "condition", "case_id")): dict(r)
            for r in db.execute("SELECT * FROM episodes")
        }
    retry.require(
        set(jobs) == set(index) and len(index) == 3600, "Primary coverage mismatch"
    )
    failures = {
        j: index[j]["receipt_sha256"]
        for j in jobs
        if index[j]["status"] == "actor_failure"
    }
    repeats = {
        tuple(e["source"]): tuple(e["job"])
        for e in retry.assignments(failures, design["config"]["seed"])
    }
    retry.require(
        len(repeats) == status["eligible"] == status["terminal"],
        "Repeat coverage mismatch",
    )
    with retry.db(child / retry.LEDGER) as db:
        billing = charges(db)
        totals = retry.finance(db)
    rows = []
    for job in jobs:
        actor, harness, condition, case = job
        original = packed(primary, job, billing, index[job]["receipt_sha256"])
        row = dict(
            actor=actor,
            harness=harness,
            condition=condition,
            case_id=case,
            family=index[job]["family"],
            primary_id=index[job]["episode_id"],
            **original,
        )
        if job in repeats:
            saved = mark["records"][retry.scope(repeats[job])]
            second = packed(child, repeats[job], billing, saved["sha256"])
            row.update({"retry_" + k: v for k, v in second.items()})
        rows.append(row)
    retry.require(not billing and not totals["unresolved"], "Unmatched physical scope")
    output = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    journal.atomic_write(child / "paired-files.csv", output.getvalue())
    summary = {
        "primary": len(rows),
        "repeated": len(repeats),
        "primary_last_turn": dict(Counter(r["last_turn_status"] for r in rows)),
        "repeat_last_turn": dict(
            Counter(r["retry_last_turn_status"] for r in rows if "retry_status" in r)
        ),
        "study_including_qualification_usd": dollars(totals["confirmed_pico"]),
        "study_held_usd": dollars(totals["held_pico"]),
        "csv_sha256": retry.sha(child / "paired-files.csv"),
    }
    journal.save(child / "collection.json", summary)
    return summary


if __name__ == "__main__":
    print(collect(STUDY))
