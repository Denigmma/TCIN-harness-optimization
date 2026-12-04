"""Test the local handoff index without any external requests."""

import sqlite3

import pytest

from scripts import variant_a_collection as export
from scripts import variant_a_retry_once as retry
from testing.bench import journal


def test_paired_paths_keep_open_exposure_and_original_result(tmp_path):
    """The new attempt has a separate scope, charge, outcome and file hash."""
    primary = tmp_path / "main"
    child = retry.child_of(primary)
    job = ("actor", "native", "silence", "calendar-book-01")
    again = (*job[:3], "retry1-" + job[3])
    with sqlite3.connect(":memory:") as db:
        db.row_factory = sqlite3.Row
        db.execute(
            "create table paid_requests(episode_id,status,cost_pico,reserved_pico,route_tag,phase)"
        )
        db.executemany(
            "insert into paid_requests values(?,?,?,?,?,?)",
            [
                (retry.scope(job), "quarantined_incomplete", 0, 100, "one", "ordinary"),
                (retry.scope(again), "settled", 20, 100, "two", "ordinary"),
                ("excluded", "settled", 200, 1000, "one", "qualification"),
            ],
        )
        billing = export.charges(db)
    for root, scope, status in [
        (primary, job, "actor_failure"),
        (child, again, "completed"),
    ]:
        path = retry.receipt_path(root, scope)
        path.parent.mkdir(parents=True)
        journal.save(
            path, {"id": scope[-1], "status": status, "turns": [{"status": status}]}
        )
    with pytest.raises(retry.Stop):
        export.packed(primary, job, billing, "unverified")
    first = export.packed(primary, job, billing)
    second = export.packed(child, again, billing)
    assert not billing and first["receipt"] != second["receipt"]
    assert first["status"] == "actor_failure" and second["status"] == "completed"
    assert float(first["held_usd"]) == 1e-10 and second["held_usd"] == "0"
    assert float(second["reported_usd"]) == 2e-11
    assert first["unverified_requests"] == 1 and second["unverified_requests"] == 0
