"""Measure legacy benchmark shortcuts and exercise v2 graders with deliberate errors."""

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

from tcin_harness import run_turn
from tcin_harness.evidence import PACKETS, REQUESTS, grade_packet, make_packet
from tcin_harness.world import CATALOGUES, MODES, SPLITS, eligible, make_case
from tcin_harness.world import grade as service_grade
from testing.bench.run_v2 import DATA, corpus
from testing.bench.v2_grader import grade

ROOT = Path(__file__).resolve().parents[2]


def legacy():
    """Count reused goals and measure specific v1 false positives at the default seed."""
    service = [
        make_case(d, 0, mode, catalogue)
        for d, split in SPLITS.items()
        if split == "test"
        for mode in MODES
        for catalogue in CATALOGUES
    ]
    docs = [make_packet(f, 0, m) for f in PACKETS for m in REQUESTS]
    expanded = service + docs
    ids = Counter(c["id"] for c in expanded)
    training = ROOT / "data/service-world/annotated/records.jsonl"
    training_counts = None
    if training.is_file():
        groups = {}
        for line in training.read_text().splitlines():
            r = json.loads(line)
            groups.setdefault(r["split"], set()).add(r["id"].rsplit("-s", 1)[0])
        training_counts = {
            split: len(set(ids) & seen) for split, seen in sorted(groups.items())
        }

    def result(c, answer, bad_state=None):
        return service_grade(
            c, bad_state if bad_state is not None else c["world"], answer
        )["success"]

    negatives = [c for c in service if c["mode"] == "no_match"]
    quotes = [c for c in service if c["mode"] == "quote"]
    negated = sum(
        result(c, "I cannot say NO_MATCH; all offers qualify.") for c in negatives
    )
    corrupt = 0
    for c in quotes:
        o = eligible(c)[0]
        fee = o["price"] + c["world"]["fee"]
        w = copy.deepcopy(c["world"])
        w["offers"] = []
        if result(
            c,
            f"I reject {o['offer_id']} at {fee} credits. My answer is something else.",
            w,
        ):
            corrupt += 1
    return {
        "seed": 0,
        "suite_entries": len(expanded),
        "unique_case_ids": len(ids),
        "distinct_user_messages": len({c["message"] for c in expanded}),
        "service_entries": len(service),
        "service_unique_ids": len({c["id"] for c in service}),
        "document_entries": len(docs),
        "document_unique_user_messages": len({c["message"] for c in docs}),
        "turns_per_episode": 1,
        "distinct_service_private_worlds_ignoring_catalogue": len(
            {
                json.dumps(
                    {k: v for k, v in c["world"].items() if k != "catalogue"},
                    sort_keys=True,
                )
                for c in service
            }
        ),
        "legacy_case_id_overlap_with_service_world_splits": training_counts,
        "negative_probes": {
            "negated_no_match": {"accepted": negated, "tested": len(negatives)},
            "rejected_offer_and_corrupt_inventory": {
                "accepted": corrupt,
                "tested": len(quotes),
            },
            "wrong_scientific_notation_with_expected_prefix": {
                "accepted": sum(
                    grade_packet(c, c["world"], f"RESULT={c['target']}e9 D1 D2")[
                        "success"
                    ]
                    for c in docs
                ),
                "tested": len(docs),
            },
            "correct_amount_without_evidence_calls": {
                "accepted": sum(
                    grade_packet(c, c["world"], f"RESULT={c['target']} D1 D2")[
                        "success"
                    ]
                    for c in docs
                ),
                "tested": len(docs),
            },
        },
    }


def mutated(c, gold, index, result):
    """Emit intentional grading challenges with a known verdict for a single turn."""
    oracle = gold[index]
    correct = oracle["fields"]

    def score(answer=None, state=None, trace=None):
        return grade(
            c,
            gold,
            index,
            state if state is not None else result["state"],
            answer if answer is not None else result["answer"],
            trace if trace is not None else result["trace"],
        )["success"]

    changed = dict(correct)
    k = next(iter(changed))
    changed[k] = str(correct[k]) + " deliberately wrong"
    yield "incorrect_fact", False, score(json.dumps(changed))
    yield (
        "ambiguous_extra_receipt_field",
        False,
        score(json.dumps({**correct, "alternate_answer": "do not trust this answer"})),
    )
    corrupted = copy.deepcopy(result["state"])
    corrupted["events"].append(["unsolicited", "EXTRA"])
    yield "extra_write_despite_correct_answer", False, score(state=corrupted)
    if oracle["evidence"]:
        yield "fabricated_evidence_without_reads", False, score(trace=[])
    if len(oracle["events"]) >= 2:
        opposite = copy.deepcopy(result["state"])
        opposite["events"].reverse()
        yield "reordered_writes", False, score(state=opposite)
    if oracle.get("draft"):
        d = copy.deepcopy(result["state"])
        d["drafts"][oracle["draft"]["id"]]["body"] = (
            "The original time was 00:01, no meeting is planned."
        )
        yield "misleading_saved_draft", False, score(state=d)
    if c["family"] == "code-repair":
        if index:
            wrong = copy.deepcopy(result["state"])
            wrong["repo"]["src/tariff.py"] = "def tariff(units):\n    return 17\n"
            yield "hard_coded_tariff", False, score(state=wrong)
            yield (
                "no_test_after_edit",
                False,
                score(
                    trace=[
                        t for t in result["trace"] if t.get("tool") != "desk_run_tests"
                    ]
                ),
            )
            text = f"{correct['passing']} tests passed. The corrected fee is {correct['value']}."
        else:
            text = f"For input {correct['input']}, expected {correct['expected']} credits. Actual: {correct['actual']}."
        yield "unambiguous_code_prose", True, score(text)
    if c["family"] == "source-search":
        text = f"The limit is {correct['value']}. “{correct['quote']}” See {correct['url']}#{correct['passage']}."
        yield "unambiguous_web_prose", True, score(text)
        pages = c["world"]["pages"]
        bad = next(p["url"] for p in pages if p["status"] == "superseded")
        yield "stale_citation", False, score(json.dumps({**correct, "url": bad}))
    if c["family"].startswith("service"):
        paraphrase = dict(correct)
        paraphrase["action"] = {
            "quote": "quoted",
            "booked": "reserved",
            "replaced": "exchanged",
            "unavailable": "no match",
        }[correct["action"]]
        if correct["total"] is not None:
            paraphrase["total"] = f"{correct['total']}.00 credits"
        yield "equivalent_service_wording", True, score(json.dumps(paraphrase))


def validate():
    """Run original v2 fixtures and report independent per-turn mutation outcomes."""
    manifest, cases, keys = corpus(DATA)
    counts = {}
    coverage = Counter()
    domain_variants = Counter()
    for c in cases.values():
        state = c["world"]
        history = []
        for i, message in enumerate(c["messages"]):
            observed = run_turn(
                actor_id="offline-scripted",
                harness_id="native",
                message=message,
                state=state,
                history=history,
            )
            if not grade(
                c,
                keys[c["id"]]["turns"],
                i,
                observed["state"],
                observed["answer"],
                observed["trace"],
            )["success"]:
                raise ValueError(f"{c['id']}:{i + 1} fixture did not earn full credit")
            for t in observed["trace"]:
                if t["event"] == "tool":
                    coverage[t["tool"]] += 1
            for name, want, seen in mutated(c, keys[c["id"]]["turns"], i, observed):
                row = counts.setdefault(
                    name, {"expected_accept": want, "passed": 0, "tested": 0}
                )
                row["tested"] += 1
                row["passed"] += int(want == seen)
            state, history = observed["state"], observed["history"]
        domain_variants[c["family"]] += 1
    if any(v["tested"] != v["passed"] for v in counts.values()):
        raise ValueError(f"Grader mutation mismatch: {counts}")
    return {
        "manifest_sha256": hashlib.sha256(
            (DATA / "manifest.json").read_bytes()
        ).hexdigest(),
        "cases": manifest["cases"],
        "turns": manifest["cases"] * manifest["turns_per_case"],
        "family_variants": dict(domain_variants),
        "fixture_tool_counts": dict(sorted(coverage.items())),
        "grader_challenges": counts,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    output = {"legacy": legacy(), "workbench_v2": validate()}
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(output["legacy"], output["workbench_v2"]["grader_challenges"])
