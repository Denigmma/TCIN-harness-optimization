"""Summarize a blinded pilot snapshot by actor, harness and trained checkpoint."""

import argparse
import csv
import json
import math
import random
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .runtime import ISSUES

OUTCOMES = """
SELECT c.uid AS participant_id, c.id AS chat_id, c.actor, c.harness, c.advisor,
       v.seq AS rated_turns, v.submitted, v.winner AS blinded_choice,
       CASE WHEN v.winner='tie' THEN 'tie'
            WHEN v.winner=c.active_side THEN 'tcin' ELSE 'control' END AS preference,
       COALESCE(json_extract(v.tags, '$.' || c.active_side), '[]') AS issues_tcin,
       COALESCE(json_extract(v.tags, CASE WHEN c.active_side='a' THEN '$.b' ELSE '$.a' END),
                '[]') AS issues_control,
       NOT EXISTS (SELECT 1 FROM votes later WHERE later.chat=v.chat AND later.seq>v.seq)
           AS is_latest
FROM votes v JOIN chats c ON c.id=v.chat
"""
KEY = ("actor", "harness", "advisor")
SCORE = {"tcin": 1.0, "tie": 0.5, "control": 0.0}


def install_view(db, *, temporary=False):
    """Install the decoded all-prefix view, including on legacy read-only snapshots."""
    scope = "TEMP " if temporary else ""
    db.execute(f"CREATE {scope}VIEW IF NOT EXISTS pilot_vote_outcomes AS " + OUTCOMES)


def read_assignments(path):
    """Read planned participant/configuration cells from a private study schedule."""
    if path is None:
        return None
    planned = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        expected = {"participant_id", *KEY}
        if not expected.issubset(rows.fieldnames or []):
            raise ValueError(
                "Assignments require participant_id,actor,harness,advisor columns"
            )
        for row in rows:
            key = tuple(row[col].strip() for col in KEY)
            uid = int(row["participant_id"])
            if not all(key) or uid <= 0:
                raise ValueError(
                    "Each assignment needs a positive participant ID and a configuration"
                )
            planned[key].add(uid)
    return planned


def bootstrap(scores, repetitions, seed):
    """Sample whole participants with replacement and give a percentile interval."""
    means = [statistics.fmean(user_scores) for user_scores in scores.values()]
    if not means:
        return {"estimate": None, "ci95": None}
    estimate = statistics.fmean(means)
    if len(means) < 2:
        return {"estimate": estimate, "ci95": None}
    rng = random.Random(seed)
    draws = sorted(
        statistics.fmean(rng.choices(means, k=len(means))) for _ in range(repetitions)
    )
    interval = []
    for percentile in (0.025, 0.975):
        position = percentile * (len(draws) - 1)
        low = math.floor(position)
        interval.append(
            draws[low] + (draws[math.ceil(position)] - draws[low]) * (position - low)
        )
    return {"estimate": estimate, "ci95": interval}


def summarize_cell(chats, assigned, repetitions, seed):
    """Count participation, latest preferences and optional issues in one configuration."""
    preferences = Counter()
    scores = defaultdict(list)
    issues = {k: Counter() for k in ISSUES}
    started, eligible, rated = set(), set(), set()
    coverage = Counter()
    sides = Counter()
    for row in chats:
        uid = row["participant_id"]
        started.add(uid)
        sides[row["active_side"]] += 1
        completed = row["completed_pairs"]
        coverage["empty"] += int(completed == 0)
        if completed >= 5:
            coverage["eligible"] += 1
            eligible.add(uid)
        pref = row["preference"]
        if pref is None:
            coverage["unrated_below_five" if completed < 5 else "eligible_unrated"] += 1
            continue
        preferences[pref] += 1
        rated.add(uid)
        scores[uid].append(SCORE[pref])
        coverage["continued_after_rating"] += int(completed > row["rated_turns"])
        tcin, control = (
            set(json.loads(row["issues_tcin"])),
            set(json.loads(row["issues_control"])),
        )
        coverage["rated_with_any_issue"] += bool(tcin or control)
        for key, counters in issues.items():
            counters["tcin"] += key in tcin
            counters["control"] += key in control
            counters["both"] += key in tcin and key in control
    n = sum(preferences.values())
    return {
        "participants": {
            "started": len(started),
            "eligible": len(eligible),
            "rated": len(rated),
            "started_without_rating": len(started - rated),
        },
        "chats": {
            "created": len(chats),
            "without_completed_pair": coverage["empty"],
            "eligible": coverage["eligible"],
            "rated": n,
            "unrated_below_five": coverage["unrated_below_five"],
            "eligible_unrated": coverage["eligible_unrated"],
            "continued_after_last_rating": coverage["continued_after_rating"],
            "rating_rate": n / len(chats) if chats else None,
        },
        "tcin_randomized_side": {"a": sides["a"], "b": sides["b"]},
        "planned_assignments": None
        if assigned is None
        else {
            "assigned_participants": len(assigned),
            "started": len(assigned & started),
            "eligible": len(assigned & eligible),
            "rated": len(assigned & rated),
            "never_started": len(assigned - started),
            "started_without_rating": len((assigned & started) - rated),
            "started_outside_plan": len(started - assigned),
        },
        "preference": {
            "wins": preferences["tcin"],
            "ties": preferences["tie"],
            "losses": preferences["control"],
            "participant_balanced_score": bootstrap(scores, repetitions, seed),
        },
        "criteria": {
            "rated_chats": n,
            "rated_chats_with_any_flag": coverage["rated_with_any_issue"],
            "by_code": {
                key: {
                    "tcin_flagged": c["tcin"],
                    "control_flagged": c["control"],
                    "both_flagged": c["both"],
                    "both_rate": c["both"] / n if n else None,
                    "tcin_rate": c["tcin"] / n if n else None,
                    "control_rate": c["control"] / n if n else None,
                }
                for key, c in issues.items()
            },
        },
    }


def build_report(
    database, *, assignments=None, include_demo=False, repetitions=5000, seed=42
):
    """Aggregate one vote per chat from a consistent, read-only snapshot."""
    if repetitions < 2:
        raise ValueError("At least two bootstrap replicates are required")
    planned = read_assignments(assignments)
    groups = defaultdict(list)
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        install_view(db, temporary=True)
        rows = db.execute("""
            SELECT c.uid AS participant_id,c.actor,c.harness,c.advisor,c.active_side,
                   (SELECT COUNT(*) FROM turns t WHERE t.chat=c.id AND t.a IS NOT NULL
                    AND t.b IS NOT NULL) AS completed_pairs,
                   o.preference,o.issues_tcin,o.issues_control,o.rated_turns
            FROM chats c LEFT JOIN pilot_vote_outcomes o ON o.chat_id=c.id AND o.is_latest
            ORDER BY c.uid,c.id
        """)
        for row in rows:
            groups[tuple(row[k] for k in KEY)].append(row)
    cells = []
    for key in sorted(set(groups) | set(planned or {})):
        if not include_demo and (key[0] == "offline-scripted" or key[2] == "demo"):
            continue
        cell = summarize_cell(
            groups[key], None if planned is None else planned[key], repetitions, seed
        )
        cells.append({**dict(zip(KEY, key, strict=True)), **cell})
    return {
        "include_demo": include_demo,
        "planned_schedule_supplied": planned is not None,
        "bootstrap_repetitions": repetitions,
        "seed": seed,
        "configurations": cells,
    }


def main():
    """Write the aggregate JSON to a private output path or standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--include-demo", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = build_report(
        args.database,
        assignments=args.assignments,
        include_demo=args.include_demo,
        repetitions=args.bootstrap,
        seed=args.seed,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        inputs = [p.resolve() for p in (args.database, args.assignments) if p]
        if args.output.resolve() in inputs:
            raise ValueError("The report must be separate from its inputs")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
