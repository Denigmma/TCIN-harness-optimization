"""Check blinded vote decoding, clustered estimates and full assignment coverage."""

import json
import sqlite3

from testing.server.report import build_report
from testing.server.store import Store


def test_latest_vote_coverage_cluster_bootstrap_and_flags(tmp_path):
    database = tmp_path / "pilot.sqlite3"
    Store(database)
    with sqlite3.connect(database) as db:
        db.executemany(
            "INSERT INTO users VALUES(?,?,?,?)",
            [(i, f"fixture{i}", f"fixture{i}", "unused") for i in range(1, 5)],
        )
        examples = [
            ("one", 1, "actor", "A1", "b", 6),
            ("two", 1, "actor", "A1", "a", 7),
            ("three", 2, "actor", "A1", "a", 5),
            ("four", 3, "actor", "A1", "a", 5),
            ("five", 3, "actor", "A1", "b", 2),
            ("demo", 1, "offline-scripted", "demo", "a", 0),
        ]
        for chat, uid, actor, advisor, side, n in examples:
            db.execute(
                "INSERT INTO chats VALUES(?,?,?,?,?,?,0)",
                (chat, uid, actor, "native", advisor, side),
            )
            db.executemany(
                "INSERT INTO turns(chat,seq,request_id,prompt,attachments,a,b) VALUES(?,?,?,'','[]','{}','{}')",
                [(chat, i, str(i)) for i in range(1, n + 1)],
            )
        db.executemany(
            "INSERT INTO votes VALUES(?,?,?,?,?,0)",
            [
                ("one", 5, "a", "{}", "earlier"),
                (
                    "one",
                    6,
                    "b",
                    json.dumps({"b": ["facts", "facts"], "a": ["verify"]}),
                    "",
                ),
                ("two", 5, "tie", json.dumps({"a": ["context"], "b": ["context"]}), ""),
                ("three", 5, "b", "{}", ""),
            ],
        )
        assert db.execute(
            "SELECT preference FROM pilot_vote_outcomes WHERE chat_id='one' ORDER BY rated_turns"
        ).fetchall() == [("control",), ("tcin",)]
        assert (
            db.execute(
                "SELECT count(*) FROM pilot_vote_outcomes WHERE is_latest"
            ).fetchone()[0]
            == 3
        )
    assignments = tmp_path / "schedule.csv"
    assignments.write_text(
        "participant_id,actor,harness,advisor\n"
        "1,actor,native,A1\n1,actor,native,A1\n"
        "2,actor,native,A1\n3,actor,native,A1\n4,actor,native,A1\n"
        "4,actor,other,A2\n"
    )
    report = build_report(database, assignments=assignments, repetitions=400)
    assert len(report["configurations"]) == 2
    native, empty = report["configurations"]
    assert empty["planned_assignments"]["never_started"] == 1
    assert empty["preference"]["participant_balanced_score"]["ci95"] is None
    assert native["planned_assignments"] == {
        "assigned_participants": 4,
        "started": 3,
        "eligible": 3,
        "rated": 2,
        "never_started": 1,
        "started_without_rating": 1,
        "started_outside_plan": 0,
    }
    assert (
        native["chats"]["eligible_unrated"]
        == native["chats"]["unrated_below_five"]
        == 1
    )
    assert native["chats"]["created"] == 5
    assert native["chats"]["continued_after_last_rating"] == 1
    assert native["tcin_randomized_side"] == {"a": 3, "b": 2}
    p = native["preference"]
    assert (p["wins"], p["ties"], p["losses"]) == (1, 1, 1)
    assert p["participant_balanced_score"] == {"estimate": 0.375, "ci95": [0.0, 0.75]}
    flags = native["criteria"]["by_code"]
    assert (
        flags["facts"]["tcin_flagged"] == 1 and flags["verify"]["control_flagged"] == 1
    )
    assert (
        flags["context"]["both_flagged"] == 1 and flags["context"]["tcin_rate"] == 1 / 3
    )
    assert native["criteria"]["rated_chats_with_any_flag"] == 2
    with sqlite3.connect(database) as db:
        db.execute("DROP VIEW pilot_vote_outcomes")
    assert build_report(database, assignments=assignments, repetitions=400) == report
    demo = build_report(database, include_demo=True, repetitions=2)
    assert any(cell["actor"] == "offline-scripted" for cell in demo["configurations"])
    assert all(cell["planned_assignments"] is None for cell in demo["configurations"])
    assert "fixture1" not in json.dumps(report)
