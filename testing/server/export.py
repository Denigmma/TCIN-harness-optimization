"""Export one final, unblinded assessment per conversation without raw messages."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path

from .report import install_view


def export_votes(database: Path, destination: Path):
    """Write aggregate measurements and feedback from rated conversation prefixes."""
    fields = [
        "participant_id",
        "chat_id",
        "harness",
        "actor",
        "advisor",
        "rated_turns",
        "preference",
        "issues_tcin",
        "issues_control",
        "note",
        "metrics_tcin",
        "metrics_control",
    ]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if database.resolve() == destination.resolve():
        raise ValueError("The database and export must be different files")
    uri = database.resolve().as_uri() + "?mode=ro"
    with (
        sqlite3.connect(uri, uri=True) as db,
        destination.open("w", encoding="utf-8", newline="") as out,
    ):
        db.row_factory = sqlite3.Row
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        install_view(db, temporary=True)
        rows = db.execute("""
            SELECT c.*,v.seq,v.note,o.preference,o.issues_tcin,o.issues_control
            FROM pilot_vote_outcomes o JOIN chats c ON c.id=o.chat_id
            JOIN votes v ON v.chat=c.id AND v.seq=o.rated_turns
            WHERE o.is_latest ORDER BY c.created
        """)
        for r in rows:
            active = r["active_side"]
            control = "b" if active == "a" else "a"
            summed = {"a": {}, "b": {}}
            for turn in db.execute(
                "SELECT a,b FROM turns WHERE chat=? AND seq<=?", (r["id"], r["seq"])
            ):
                for arm in ("a", "b"):
                    for k, value in json.loads(turn[arm])["metrics"].items():
                        if isinstance(value, (int, float)) and not isinstance(
                            value, bool
                        ):
                            summed[arm][k] = summed[arm].get(k, 0) + value
            writer.writerow(
                {
                    "participant_id": r["uid"],
                    "chat_id": r["id"],
                    "harness": r["harness"],
                    "actor": r["actor"],
                    "advisor": r["advisor"],
                    "rated_turns": r["seq"],
                    "preference": r["preference"],
                    "issues_tcin": r["issues_tcin"],
                    "issues_control": r["issues_control"],
                    "note": (
                        "'" + r["note"]
                        if r["note"].lstrip().startswith(("=", "+", "-", "@"))
                        else r["note"]
                    ),
                    "metrics_tcin": json.dumps(summed[active]),
                    "metrics_control": json.dumps(summed[control]),
                }
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_votes(args.database, args.output)
