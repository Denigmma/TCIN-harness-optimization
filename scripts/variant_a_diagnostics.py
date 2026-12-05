"""Audit the frozen primary archive without modifying any episode or its grade."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sqlite3
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from testing.bench.v2_grader import evidence_ok, grade

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/variant-a-v1/backups/block-08.zip"
SHA256 = "eb14e44b8ad760672d534ce77a8e9a741ba35fa8af3f83528c9bc801290e9b08"
PLAN = ROOT / "testing/bench/manifests/variant-a-v1.json"
DATA = ROOT / "data/workbench-v2"
ARMS = ("silence", "harrier-0.6b", "qwen3-8b")
VERBS = {
    ("replaced", "replace"),
    ("booked", "book"),
    ("booked", "reserve"),
    ("moved", "move"),
}
METRICS = (
    "completed",
    "strict",
    "four_verbs",
    "without_action",
    "state",
    "writes",
    "evidence",
    "only_evidence_failed",
    "source_history",
    "invalid_event_id",
    "visible_hint",
)


def require(condition, reason):
    """Keep the validation active even under optimized Python."""
    if not condition:
        raise ValueError(reason)


def dataset(plan, name):
    """Verify the original corpus against its registration before regrading."""
    raw = (DATA / name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == plan["cases_sha256"][name], name)
    return {row["id"]: row for row in map(json.loads, raw.splitlines())}


def score(record, contracts):
    """Keep both turns mandatory for every sensitivity and component measure."""
    turns = record["turns"]
    complete = (
        record["status"] == "completed"
        and len(turns) == 2
        and all(t["status"] == "completed" for t in turns)
    )
    events = [e for t in turns for e in t["trace"] if e.get("event") == "tool"]
    invalid = any(
        e["tool"] == "desk_event"
        and e["arguments"].get("event")
        and e["arguments"]["event"] not in turns[-1]["state"]["calendar"]
        and e.get("observation", {}).get("error") == "invalid slot or event"
        for e in events
    )
    result = dict.fromkeys(METRICS, False)
    result.update(
        completed=complete,
        invalid_event_id=invalid,
        visible_hint=any(
            bool((e.get("advisor") or {}).get("feedback", "").strip()) for e in events
        ),
    )
    if not complete:
        return result, []
    bad = {
        name for turn in turns for name, ok in turn["grade"]["checks"].items() if not ok
    }
    mismatches = []
    if bad == {"fact_action"}:
        for t, c in zip(turns, contracts, strict=True):
            g = t["grade"]
            if g["checks"].get("fact_action") is False:
                raw = g["receipt"]["action"]
                observed = (
                    raw.strip().casefold()
                    if isinstance(raw, str)
                    else "JSON null"
                    if raw is None
                    else "other type"
                )
                mismatches.append((c["fields"]["action"], observed))
    result.update(
        strict=not bad,
        four_verbs=not bad or (bool(mismatches) and set(mismatches) <= VERBS),
        without_action=not (bad - {"fact_action"}),
        state="workspace_state" not in bad,
        writes="ordered_writes" not in bad,
        evidence="required_evidence" not in bad,
        only_evidence_failed=bad == {"required_evidence"},
    )
    # Only the web corpus is immutable. Do not infer freshness of mutable stores
    # by concatenating calendar or draft evidence across turns.
    if record["family"] == "source-search" and result["only_evidence_failed"]:
        result["source_history"] = turns[0]["grade"]["checks"][
            "required_evidence"
        ] and evidence_ok(contracts[1]["evidence"], events)
    return result, mismatches


def paired(items, treated, metric):
    """Match on actor, harness and case, retaining ties in the denominator."""
    wins = losses = both = neither = 0
    for cells in items:
        baseline, advice = cells["silence"][metric], cells[treated][metric]
        wins += advice and not baseline
        losses += baseline and not advice
        both += baseline and advice
        neither += not baseline and not advice
    return {"gain": wins, "loss": losses, "both": both, "neither": neither}


def summarize(items):
    """Return both per-arm numerators and direction of paired changes."""
    return {
        "n_per_arm": len(items),
        "counts": {
            arm: {key: sum(row[arm][key] for row in items) for key in METRICS}
            for arm in ARMS
        },
        "paired": {
            arm: {
                k: paired(items, arm, k)
                for k in ("strict", "four_verbs", "without_action")
            }
            for arm in ARMS[1:]
        },
    }


def collect(path):
    """Verify every indexed byte, turn and grade in the frozen 3,600 primary cells."""
    plan = json.loads(PLAN.read_bytes())
    cases = dataset(plan, "original/cases.jsonl")
    gold = dataset(plan, "annotated/outcomes.jsonl")
    design = plan["config"]
    expected = set(
        itertools.product(
            (a["id"] for a in design["actors"]),
            (h["id"] for h in design["harnesses"]),
            ARMS,
            itertools.chain.from_iterable(plan["blocks"]),
        )
    )
    grouped = defaultdict(dict)
    actions = Counter()
    with path.open("rb") as stream:
        require(
            hashlib.file_digest(stream, "sha256").hexdigest() == SHA256, "Wrong archive"
        )
        with zipfile.ZipFile(stream) as z, closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(z.read("outcomes.sqlite3"))
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            turns = {
                (r["episode_id"], r["turn_number"]): r
                for r in db.execute("SELECT * FROM turns")
            }
            n_turns = len(turns)
            for row in db.execute("SELECT * FROM episodes"):
                actor, harness, arm, case = (
                    row[k] for k in ("actor", "harness", "condition", "case_id")
                )
                key = actor, harness, arm, case
                require(key in expected, "Unexpected or repeated cell")
                expected.remove(key)
                raw = z.read(row["receipt_path"])
                require(
                    hashlib.sha256(raw).hexdigest() == row["receipt_sha256"],
                    "Receipt hash mismatch",
                )
                record = json.loads(raw)
                contracts = gold[case]["turns"]
                require(
                    record["id"] == case
                    and record["family"] == cases[case]["family"] == row["family"]
                    and record["status"]
                    == row["status"]
                    in {"completed", "actor_failure"}
                    and len(record["turns"]) == row["turn_count"],
                    "Episode identity mismatch",
                )
                for j, t in enumerate(record["turns"]):
                    indexed = turns.pop((row["episode_id"], j + 1))
                    recomputed = grade(
                        cases[case], contracts, j, t["state"], t["answer"], t["trace"]
                    )
                    require(
                        recomputed == t["grade"]
                        and indexed["status"] == t["status"]
                        and recomputed["checks"] == json.loads(indexed["checks_json"])
                        and recomputed["success"] == indexed["grade_success"],
                        "Turn grade mismatch",
                    )
                metrics, mismatches = score(record, contracts)
                require(
                    metrics["strict"] == row["scored_success"] == record["success"],
                    "Score mismatch",
                )
                grouped[actor, harness, case][arm] = metrics
                actions.update(mismatches)
            require(not expected and not turns, "Incomplete primary archive")
    strata = defaultdict(lambda: defaultdict(list))
    for (actor, harness, case), cells in grouped.items():
        strata["family"][cases[case]["family"]].append(cells)
        strata["actor"][actor].append(cells)
        strata["harness"][harness].append(cells)
        strata["actor_harness"][actor + " " + harness].append(cells)
    # Publish counts only for the named diagnostic forms. No free-text answers,
    # request identifiers, private reasoning or raw traces enter the report.
    examples = sorted(
        VERBS
        | {
            ("quote", "JSON null"),
            ("unavailable", "JSON null"),
            ("unavailable", "book"),
            ("available", "find_slot"),
        }
    )
    return {
        "archive_sha256": SHA256,
        "verified_turns": n_turns,
        "overall": summarize(list(grouped.values())),
        "action_only_turns": sum(actions.values()),
        "action_examples": [
            {"expected": x, "observed": y, "turns": actions[x, y]} for x, y in examples
        ],
        **{
            k: {name: summarize(rows) for name, rows in sorted(groups.items())}
            for k, groups in strata.items()
        },
    }


def main():
    """Print aggregate JSON. The archive is opened read-only and never extracted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    print(json.dumps(collect(args.archive), indent=2))


if __name__ == "__main__":
    main()
