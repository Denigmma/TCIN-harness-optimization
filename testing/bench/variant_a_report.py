"""Reconstruct registered paired effects and costs from private Variant A receipts."""

import argparse
import collections
import itertools
import json
import math
import random
import sqlite3
from pathlib import Path
from statistics import median

from testing.bench import journal
from testing.bench.variant_a_design import FROZEN

KNOWN = {"completed", "actor_failure"}
STATUS = KNOWN | {
    "ready",
    "in_flight",
    "unknown_outcome",
    "infrastructure_error",
    "missing",
}
PICO = 10**12


def read(path):
    return json.loads(path.read_bytes())


def arm_path(study, actor, harness, condition):
    return study / "arms" / actor.replace("/", "--") / harness / condition / "receipts"


def outcome(r, case):
    """Treat actor failures as failed tasks and keep infrastructure outside scored pairs."""
    if (
        r.get("id") != case
        or r.get("family") != case.rsplit("-", 1)[0]
        or r.get("status") not in STATUS - {"missing"}
    ):
        raise ValueError(f"Unregistered or malformed receipt: {case}")
    if r["status"] not in KNOWN:
        return None
    if r["status"] == "actor_failure":
        if r.get("success") is not False:
            raise ValueError("An actor failure cannot be a successful task")
        return False
    turns = r["turns"]
    if len(turns) != 2 or any(
        t.get("status") != "completed"
        or not isinstance(t.get("grade", {}).get("success"), bool)
        for t in turns
    ):
        raise ValueError(f"Incomplete graded episode marked complete: {case}")
    verdict = all(t["grade"]["success"] for t in turns)
    if verdict is not r.get("success"):
        raise ValueError(f"Terminal receipt contradicts turn grades: {case}")
    return verdict


def quantiles(xs):
    """Return observed median and nearest-rank p95 with an explicit measurement count."""
    if not xs:
        return {"n": 0, "p50": None, "p95": None}
    xs = sorted(xs)
    return {"n": len(xs), "p50": median(xs), "p95": xs[math.ceil(0.95 * len(xs)) - 1]}


def exposure(receipts):
    """Count feedback delivery and keep local wait, queue-only and GPU measurements distinct."""
    counts = collections.Counter()
    wait = []
    queue = []
    gpu = {}
    elapsed = []
    cache = []
    for r in receipts:
        at_least_one = False
        for t in r["turns"]:
            m = t.get("metrics", {})
            counts["tool_calls"] += m.get("tool_calls", 0)
            counts["advisor_calls"] += m.get("advisor_calls", 0)
            counts["feedback_messages"] += m.get("feedback_messages", 0)
            at_least_one |= m.get("feedback_messages", 0) > 0
            if "elapsed_seconds" in m:
                elapsed.append(m["elapsed_seconds"])
            for e in t.get("trace", []):
                advice = e.get("advisor") or {}
                remote = (
                    advice.get("remote_advisor", {}) if isinstance(advice, dict) else {}
                )
                if not remote:
                    continue
                counts["remote_observations"] += 1
                if isinstance(remote.get("cache_hit"), bool):
                    cache.append(remote["cache_hit"])
                if remote.get("wait_seconds") is not None:
                    wait.append(remote["wait_seconds"])
                if remote.get("queue_seconds") is not None and not remote.get(
                    "cache_hit"
                ):
                    queue.append(remote["queue_seconds"])
                if remote.get("gpu_seconds") is not None and remote.get("id"):
                    gpu[remote["id"]] = remote["gpu_seconds"]
        counts["feedback_exposed_episodes"] += int(at_least_one)
    return {
        "recorded_episodes": len(receipts),
        **{
            k: counts[k]
            for k in (
                "tool_calls",
                "advisor_calls",
                "feedback_messages",
                "feedback_exposed_episodes",
                "remote_observations",
            )
        },
        "turn_wall_seconds": quantiles(elapsed),
        "advisor_wait_seconds_including_transport_and_compute": quantiles(wait),
        "queue_seconds_on_measured_misses": quantiles(queue),
        "gpu_seconds_per_unique_remote_state": quantiles(gpu.values()),
        "unique_states_gpu_seconds_sum": sum(gpu.values()),
        "cache_hits": sum(cache),
        "cache_flag_observations": len(cache),
    }


def billing(study):
    """Read a single SQLite snapshot. No response bodies, prompts or credential metadata leave it."""
    path = study / "billing.sqlite3"
    if not path.exists():
        return [], False
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        return [
            dict(r)
            for r in db.execute("""SELECT actor_id,harness_id,condition,phase,episode_id,status,
            cost_pico,reserved_pico,input_tokens,output_tokens,usage_json FROM paid_requests""")
        ], True
    finally:
        db.close()


def costs(rows):
    counter = collections.Counter(r["status"] for r in rows)
    closed = {"settled", "rejected"}

    def detail(usage, names, name):
        return next(
            (
                d[name]
                for k in names
                if isinstance(d := usage.get(k), dict) and isinstance(d.get(name), int)
            ),
            None,
        )

    cached = []
    reason = []
    for r in rows:
        use = json.loads(r.get("usage_json") or "{}")
        value = detail(
            use, ("input_tokens_details", "prompt_tokens_details"), "cached_tokens"
        )
        if value is not None:
            cached.append(value)
        value = detail(
            use,
            ("output_tokens_details", "completion_tokens_details"),
            "reasoning_tokens",
        )
        if value is not None:
            reason.append(value)
    return {
        "dispatched_requests": len(rows),
        "status_counts": dict(counter),
        "incurred_usd": sum(r["cost_pico"] or 0 for r in rows) / PICO,
        "reserved_unsettled_usd": sum(
            max(r["reserved_pico"] - (r["cost_pico"] or 0), 0)
            for r in rows
            if r["status"] not in closed
        )
        / PICO,
        "known_input_tokens": sum(r["input_tokens"] or 0 for r in rows),
        "known_output_tokens": sum(r["output_tokens"] or 0 for r in rows),
        "requests_with_token_counts": sum(
            r["input_tokens"] is not None and r["output_tokens"] is not None
            for r in rows
        ),
        "known_cached_input_tokens": sum(cached) if cached else None,
        "cache_count_reported_requests": len(cached),
        "known_reasoning_tokens": sum(reason) if reason else None,
        "reasoning_count_reported_requests": len(reason),
    }


def paired_counts(pairs):
    rescued = sum(not b and t for b, t in pairs)
    harmed = sum(b and not t for b, t in pairs)
    return {
        "paired": len(pairs),
        "control_passed": sum(b for b, _ in pairs),
        "treatment_passed": sum(t for _, t in pairs),
        "rescued": rescued,
        "harmed": harmed,
        "tied": len(pairs) - rescued - harmed,
        "both_passed": sum(b and t for b, t in pairs),
        "both_failed": sum(not b and not t for b, t in pairs),
        "delta": (rescued - harmed) / len(pairs) if pairs else None,
    }


def contrast(pairs):
    """Resample complete families, preserving paired direction and shared cases across arms."""
    if not pairs:
        return {**paired_counts([]), "family_ci95": None, "by_family": {}}
    by = collections.defaultdict(list)
    for case, control, treatment in pairs:
        by[case.rsplit("-", 1)[0]].append((control, treatment))
    family = {f: paired_counts(v) for f, v in sorted(by.items())}
    groups = [(r["rescued"] - r["harmed"], r["paired"]) for r in family.values()]
    randomizer = random.Random(1701)
    draws = []
    for _ in range(2000):
        sampled = randomizer.choices(groups, k=len(groups))
        draws.append(sum(x for x, _ in sampled) / sum(n for _, n in sampled))
    draws.sort()
    return {
        **paired_counts([(b, t) for _, b, t in pairs]),
        "family_ci95": [draws[49], draws[1949]] if len(groups) > 1 else None,
        "by_family": family,
    }


def qualification(study, actor, harness, bills):
    folder = study / "qualification" / actor.replace("/", "--") / harness
    attempts = [read(p) for p in sorted(folder.glob("qualification-stock-*.json"))]
    if any((r["actor"], r["harness"]) != (actor, harness) for r in attempts):
        raise ValueError("Qualification receipt identity mismatch")
    n = len(attempts)
    closed = sum(r.get("status") not in {"ready", "in_flight"} for r in attempts)
    passed = sum(r.get("passed") is True for r in attempts)
    correct = sum(
        r.get("passed") is True and r.get("answers_match") is True for r in attempts
    )
    return {
        "actor": actor,
        "harness": harness,
        "attempts": n,
        "wire_passes": passed,
        "terminal_attempts": closed,
        "wire_pass_ratio": passed / closed if closed else None,
        "wire_and_answer_passes": correct,
        "wire_and_answer_ratio": correct / closed if closed else None,
        "status_counts": dict(collections.Counter(r["status"] for r in attempts)),
        "billing": costs(bills),
    }


def build(study, design=None):
    """Use only the consecutive fully-known common case blocks for any quality comparison."""
    study = Path(study)
    verify_archives = design is None
    design = design or read(FROZEN)
    if verify_archives:
        from testing.bench.run_v2 import DATA, corpus
        from testing.bench.v2_grader import grade

        manifest, worlds, references = corpus(DATA)
        if manifest["sha256"] != design["cases_sha256"]:
            raise ValueError(
                "Grader corpus differs from the pre-registered case digest"
            )
    cfg = design["config"]
    cells = list(
        itertools.product(
            [r["id"] for r in cfg["actors"]],
            [r["id"] for r in cfg["harnesses"]],
            cfg["conditions"],
        )
    )
    cases = [c for b in design["blocks"] for c in b]
    if len(cases) != len(set(cases)):
        raise ValueError("Repeated registered case")
    cache = {}
    verdicts = {}
    blocks = []
    for bi, ids in enumerate(design["blocks"], 1):
        statuses = collections.Counter()
        for cell, ident in itertools.product(cells, ids):
            file = arm_path(study, *cell) / (ident + ".json")
            if not file.exists():
                statuses["missing"] += 1
                continue
            r = read(file)
            verdict = outcome(r, ident)
            if verify_archives and r["status"] == "completed":
                for i, t in enumerate(r["turns"]):
                    checked = grade(
                        worlds[ident],
                        references[ident]["turns"],
                        i,
                        t["state"],
                        t["answer"] or "",
                        t["trace"],
                    )
                    if checked != t["grade"]:
                        raise ValueError(f"{ident} has an inconsistent saved grade")
            key = (*cell, ident)
            statuses[r["status"]] += 1
            if verdict is not None:
                verdicts[key] = verdict
            # Retain no prompts, hidden reasoning, large chat histories or tool observations.
            cache[key] = {
                "id": ident,
                "status": r["status"],
                "turns": [
                    {
                        "metrics": t.get("metrics", {}),
                        "trace": [
                            {"advisor": {"remote_advisor": remote}}
                            for e in t.get("trace", [])
                            if isinstance(a := e.get("advisor"), dict)
                            and (remote := a.get("remote_advisor"))
                        ],
                    }
                    for t in r["turns"]
                ],
            }
        expected = len(ids) * len(cells)
        known = sum(statuses[k] for k in KNOWN)
        blocks.append(
            {
                "index": bi,
                "registered_cases": ids,
                "expected": expected,
                "known": known,
                "missing": statuses["missing"],
                "status_counts": dict(statuses),
                "complete": known == expected,
            }
        )
    events = study / "events.jsonl"
    seen_seals = {}
    if events.exists():
        for line in events.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                continue
            e = json.loads(line)
            if e.get("event") == "block_end":
                seen_seals[e["block"]] = e
    for b in blocks:
        e = seen_seals.get(b["index"])
        b["logged_block_end"] = e is not None
        b["logged_complete"] = bool(
            e and e["completed"] == b["expected"] and not e["holds"]
        )
        b["backup_present"] = (
            study / "backups" / f"block-{b['index']:02}.zip"
        ).is_file()
        b["sealed_but_missing_known_receipts"] = (
            b["logged_complete"] and not b["complete"]
        )
    prefix = 0
    for b in blocks:
        if not b["complete"]:
            break
        prefix += 1
    included = [c for b in design["blocks"][:prefix] for c in b]
    full = set(included)
    raw, have_ledger = billing(study)
    charges = collections.defaultdict(list)
    qb = collections.defaultdict(list)
    for r in raw:
        key = (r["actor_id"], r["harness_id"], r["condition"])
        if r["phase"] == "ordinary":
            charges[key].append(r)
        elif r["phase"] == "qualification":
            qb[key[:2]].append(r)
    results = []
    quality = []
    candidates = []
    for cell in cells:
        actor, harness, arm = cell
        recs = [cache[(*cell, c)] for c in cases if (*cell, c) in cache]
        candidates.append(
            {
                "actor": actor,
                "harness": harness,
                "condition": arm,
                "all_billing": costs(charges[cell]),
                "observed": exposure(recs),
                "all_status_counts": dict(
                    collections.Counter(r["status"] for r in recs)
                ),
                "unattempted_cases": len(cases) - len(recs),
                "prefix_billing": costs(
                    [
                        r
                        for r in charges[cell]
                        if r["episode_id"].rsplit("/", 1)[-1] in full
                    ]
                ),
                "prefix_observed": exposure([r for r in recs if r["id"] in full]),
            }
        )
        if arm == "silence":
            results.append(qualification(study, actor, harness, qb[cell[:2]]))
            continue
        scores = contrast(
            [
                (
                    c,
                    verdicts[actor, harness, "silence", c],
                    verdicts[actor, harness, arm, c],
                )
                for c in included
            ]
        )
        primary = all(
            cfg["primary"].get(k) == v
            for k, v in [("actor", actor), ("harness", harness), ("condition", arm)]
        )
        quality.append(
            {
                "actor": actor,
                "harness": harness,
                "condition": arm,
                "control": "silence",
                "primary": primary,
                **scores,
            }
        )
    return {
        "study": cfg["name"],
        "design_sha256": journal.digest(design),
        "complete_prefix_blocks": prefix,
        "registered_blocks": len(blocks),
        "paired_cases_per_contrast": len(included),
        "registered_cases": len(cases),
        "expected_episodes": len(cases) * len(cells),
        "recorded_episodes": len(cache),
        "known_episodes": len(verdicts),
        "quality_status": "available" if prefix else "no_complete_common_block",
        "blocks": blocks,
        "contrasts": quality,
        "cells": candidates,
        "qualification": results,
        "ledger_present": have_ledger,
        "study_billing": costs(raw),
        "ordinary_billing": costs([r for r in raw if r["phase"] == "ordinary"]),
        "qualification_billing": costs(
            [r for r in raw if r["phase"] == "qualification"]
        ),
    }


def render(result):
    lines = [
        "# Variant A study report",
        "",
        (
            f"Complete prefix: {result['complete_prefix_blocks']} of {result['registered_blocks']} registered blocks. "
            f"Known outcomes: {result['known_episodes']} of {result['expected_episodes']}. "
            f"Cases per paired contrast: {result['paired_cases_per_contrast']}."
        ),
        "",
        (
            f"Confirmed study cost USD {result['study_billing']['incurred_usd']:.7f}. "
            f"Unsettled reserve USD {result['study_billing']['reserved_unsettled_usd']:.7f}."
        ),
        "",
    ]
    if result["quality_status"] != "available":
        lines.append(
            "The registered common prefix has no completed block. Paired effects and confidence intervals are unavailable."
        )
    else:
        lines.extend(
            [
                "Intervals resample full task families, 2,000 draws, seed 1701. The primary contrast is preregistered. Secondary intervals are unadjusted.",
                "",
                "| Actor | Harness | Advisor | Paired | Control / advised successes | Rescued / harmed / tied | Δ success, pp [95% CI] |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in result["contrasts"]:
            s, e = r["family_ci95"]
            label = r["condition"] + (" (primary)" if r["primary"] else "")
            lines.append(
                f"| {r['actor']} | {r['harness']} | {label} | {r['paired']} | {r['control_passed']} / {r['treatment_passed']} | "
                f"{r['rescued']} / {r['harmed']} / {r['tied']} | {100 * r['delta']:+.1f} [{100 * s:+.1f}, {100 * e:+.1f}] |"
            )
    lines.extend(
        [
            "",
            "## Qualification",
            "",
            "| Actor | Harness | Attempts | Delivered feedback and continued | Also answered both checks | USD |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for q in result["qualification"]:
        lines.append(
            f"| {q['actor']} | {q['harness']} | {q['attempts']} | {q['wire_passes']} | {q['wire_and_answer_passes']} | {q['billing']['incurred_usd']:.6f} |"
        )
    lines.extend(
        [
            "",
            "The companion JSON contains per-family paired outcomes, billing, token coverage, actual feedback exposure and measured GPU and queue latencies. Unknown costs and missing time measurements stay separate.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    study = parser.parse_args().study
    result = build(study)
    journal.save(study / "independent-report.json", result)
    journal.atomic_write(study / "independent-report.md", render(result))
    print(
        f"{result['complete_prefix_blocks']} complete blocks, {result['recorded_episodes']} receipts, {result['quality_status']}"
    )


if __name__ == "__main__":
    main()
