"""Select redacted examples of observed success differences within complete common blocks.

Within each outcome stratum, sort by the SHA-256 of canonical JSON containing the
protocol, actor, harness, treatment and case ID. Take distinct case IDs up to the
registered stratum limit. A hint event means a nonempty message was attached to
the tool observation. Pair direction records the two observed grader outcomes.
"""

import argparse
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

from tcin_harness.workbench import FIELDS
from testing.bench import journal
from testing.bench import variant_a_store as store
from testing.bench.variant_a_design import FROZEN, STUDY
from testing.bench.variant_a_report import outcome, paired_counts

PROTOCOL = "variant-a-case-examples-v1"
LIMITS = {"rescued": 2, "harmed": 2, "both_passed": 1, "both_failed": 1}
OUTCOMES = {
    (False, False): "both_failed",
    (False, True): "rescued",
    (True, False): "harmed",
    (True, True): "both_passed",
}
STRATEGIES = {"CONTINUE", "GATHER", "RETRY", "REPLAN"}
CHECKS = {
    "receipt_fields",
    "ordered_writes",
    "workspace_state",
    "required_evidence",
    "held_out_regressions",
    "visible_tests_after_last_edit",
    "source_changed",
}
CHECKS.update(
    "fact_" + name
    for name in [
        "action",
        "actual",
        "draft",
        "event",
        "expected",
        "input",
        "offer",
        "passage",
        "passing",
        "quote",
        "room",
        "rows",
        "source",
        "start",
        "to",
        "total",
        "url",
        "value",
    ]
)
STATUS = {
    "completed",
    "budget_exhausted",
    "actor_output_stopped",
    "actor_output_limited",
}


def _prefix(report, design, cells):
    if report["design_sha256"] != journal.digest(design):
        raise ValueError("The independent report belongs to a different design")
    blocks = design["blocks"]
    count = 0
    for i, (cases, registered) in enumerate(zip(blocks, report["blocks"], strict=True)):
        expected = len(cases) * len(cells)
        known = registered["known"]
        if (
            registered["registered_cases"] != cases
            or registered["index"] != i + 1
            or registered["expected"] != expected
            or type(known) is not int
            or not 0 <= known <= expected
            or registered["complete"] is not (known == expected)
        ):
            raise ValueError("The independent report contradicts the registered block")
        if count == i and registered["complete"]:
            count += 1
    cases = list(itertools.chain.from_iterable(blocks[:count]))
    if (
        count != report["complete_prefix_blocks"]
        or len(cases) != len(set(cases))
        or len(cases) != report["paired_cases_per_contrast"]
    ):
        raise ValueError("The independent report's common prefix is inconsistent")
    return cases


def _index(study, cells, cases):
    result = {}
    params = ",".join("?" for _ in cases)
    with store._database(study, readonly=True) as db:
        for actor, harness, condition in cells:
            records = db.execute(
                f"""SELECT case_id,status,scored_success,receipt_sha256 FROM episodes
                WHERE actor=? AND harness=? AND condition=? AND case_id IN ({params})""",
                (actor, harness, condition, *cases),
            )
            for rec in records:
                if rec["status"] not in {"completed", "actor_failure"} or rec[
                    "scored_success"
                ] not in (0, 1):
                    raise ValueError("An indexed pair has an unscored member")
                key = actor, harness, condition, rec["case_id"]
                result[key] = (bool(rec["scored_success"]), rec["receipt_sha256"])
    if len(result) != len(cells) * len(cases):
        raise ValueError("The index does not cover the complete reported prefix")
    return result


def _strata(report, indexed, treatments, cases):
    contrasts = {
        (r["actor"], r["harness"], r["condition"]): r for r in report["contrasts"]
    }
    if len(contrasts) != len(report["contrasts"]) or set(contrasts) != set(treatments):
        raise ValueError("Independent contrasts do not match the design")
    strata = defaultdict(list)
    for (actor, harness, condition), contrast in contrasts.items():
        by_family = defaultdict(list)
        pairs = []
        for case in cases:
            control = indexed[actor, harness, "silence", case][0]
            treated = indexed[actor, harness, condition, case][0]
            pair = (control, treated)
            pairs.append(pair)
            by_family[case.rsplit("-", 1)[0]].append(pair)
            label = OUTCOMES[pair]
            strata[label].append((actor, harness, condition, case))
        if (
            contrast["control"] != "silence"
            or any(contrast[k] != v for k, v in paired_counts(pairs).items())
            or contrast["by_family"]
            != {f: paired_counts(items) for f, items in by_family.items()}
        ):
            raise ValueError(
                "Indexed paired outcomes differ from the independent report"
            )
    return strata


def _label(value, allowed):
    return value if isinstance(value, str) and value in allowed else "other"


def _turn_view(turn):
    if turn["status"] not in STATUS:
        raise ValueError("Unexpected status in a scored case")
    grade = turn.get("grade") or {}
    passed, failed = Counter(), Counter()
    for name, value in (grade.get("checks") or {}).items():
        if type(value) is not bool:
            raise ValueError("Malformed grader check")
        label = (
            name
            if name in CHECKS
            else "draft_contents"
            if name.startswith("draft_")
            else "other"
        )
        (passed if value else failed)[label] += 1
    events = []
    advice_count = 0
    for event in turn.get("trace", []):
        if event.get("event") != "tool":
            continue
        observed = {"tool": _label(event.get("tool"), FIELDS)}
        advisor = event.get("advisor")
        if (
            isinstance(advisor, dict)
            and isinstance(advisor.get("feedback"), str)
            and advisor["feedback"].strip()
        ):
            advice_count += 1
            observed["hint"] = {
                "strategy": _label(advisor.get("strategy"), STRATEGIES),
                "suggested_tool": _label(
                    advisor.get("tool"), set(FIELDS) | {"NO_TOOL"}
                ),
            }
        events.append(observed)
    measured = turn.get("metrics", {})
    if (
        "feedback_messages" in measured
        and measured["feedback_messages"] != advice_count
    ):
        raise ValueError("Recorded feedback count disagrees with delivered-hint events")
    return {
        "status": turn["status"],
        "passed_checks": dict(passed),
        "failed_checks": dict(failed),
        "tool_events": events,
    }


def _observed(study, job, indexed):
    path = (study / store._path(job)).resolve()
    if not path.is_relative_to(study.resolve()):
        raise ValueError("Receipt path leaves the study")
    raw = path.read_bytes()
    expected, digest = indexed[job]
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Selected receipt changed after indexing")
    receipt = json.loads(raw)
    if outcome(receipt, job[-1]) is not expected:
        raise ValueError("Selected receipt disagrees with the matched index entry")
    return {
        "success": expected,
        "status": receipt["status"],
        "turns": [_turn_view(t) for t in receipt["turns"]],
    }


def build(study, report, design):
    """Use only the frozen case matrix and scored paired outcomes before inspecting any trace."""
    cfg = design["config"]
    cells = list(
        itertools.product(
            [a["id"] for a in cfg["actors"]],
            [h["id"] for h in cfg["harnesses"]],
            cfg["conditions"],
        )
    )
    cases = _prefix(report, design, cells)
    result = {
        "selection": PROTOCOL,
        "complete_prefix_blocks": report["complete_prefix_blocks"],
        "paired_cases_per_contrast": len(cases),
        "examples": [],
    }
    if not cases:
        return result
    study = Path(study)
    indexed = _index(study, cells, cases)
    strata = _strata(report, indexed, [c for c in cells if c[2] != "silence"], cases)
    for label, limit in LIMITS.items():
        used = set()
        for job in sorted(
            strata[label], key=lambda j: (journal.digest([PROTOCOL, *j]), j)
        ):
            actor, harness, condition, case = job
            if len(used) == limit:
                break
            if case in used:
                continue
            used.add(case)
            result["examples"].append(
                {
                    "outcome": label,
                    "case_id": case,
                    "actor": actor,
                    "harness": harness,
                    "condition": condition,
                    "control": _observed(
                        study, (actor, harness, "silence", case), indexed
                    ),
                    "treatment": _observed(study, job, indexed),
                }
            )
    return result


def main():
    """Write the redacted deterministic JSON to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument(
        "--report", type=Path, help="Existing independent report for the same study"
    )
    args = parser.parse_args()
    report = journal.read_json(args.report or args.study / "independent-report.json")
    print(json.dumps(build(args.study, report, journal.read_json(FROZEN)), indent=2))


if __name__ == "__main__":
    main()
