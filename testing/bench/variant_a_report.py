"""Reconstruct registered paired effects and costs from private Variant A receipts."""

import argparse
import collections
import hashlib
import itertools
import json
import math
import random
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

from tcin_harness.paid_transport import attempt_number, logical_ordinal
from testing.bench import journal
from testing.bench import variant_a_timeout_report as timeouts
from testing.bench import variant_a_wave_report as waves
from testing.bench.variant_a_design import FROZEN

KNOWN = {"completed", "actor_failure"}
STATUS = KNOWN | {
    "ready",
    "awaiting_gpu",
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
        turns = r["turns"]
        if not (
            1 <= len(turns) <= 2
            and all(t.get("status") == "completed" for t in turns[:-1])
            and turns[-1].get("status")
            in {"actor_output_limited", "actor_output_stopped", "budget_exhausted"}
        ):
            raise ValueError(
                "An actor failure requires its terminal actor-side failure receipt"
            )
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
    partial_elapsed = []
    advisor_elapsed = []
    actor_elapsed = []
    receipt_partial = 0
    cache = []
    for r in receipts:
        at_least_one = False
        for t in r["turns"]:
            m = t.get("metrics", {})
            counts["turn_receipts"] += int(not t.get("partial", False))
            receipt_partial += int(t.get("partial", False))
            for key in (
                "model_calls",
                "tool_calls",
                "advisor_calls",
                "feedback_messages",
            ):
                counts[key + "_measured_turns"] += int(key in m)
            counts["model_calls"] += m.get("model_calls", 0)
            if "advisor_seconds" in m and m.get("advisor_calls", 0) > 0:
                advisor_elapsed.append(m["advisor_seconds"])
            counts["tool_calls"] += m.get("tool_calls", 0)
            counts["advisor_calls"] += m.get("advisor_calls", 0)
            counts["feedback_messages"] += m.get("feedback_messages", 0)
            at_least_one |= m.get("feedback_messages", 0) > 0
            if "elapsed_seconds" in m:
                observed_times = partial_elapsed if t.get("partial") else elapsed
                observed_times.append(m["elapsed_seconds"])
            for e in t.get("trace", []):
                if e.get("event") == "actor" and e.get("seconds") is not None:
                    actor_elapsed.append(e["seconds"])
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
                if (
                    remote.get("gpu_seconds") is not None
                    and remote.get("id")
                    and remote.get("cache_hit") is not True
                ):
                    gpu[remote["id"]] = max(
                        gpu.get(remote["id"], 0), remote["gpu_seconds"]
                    )
        counts["feedback_exposed_episodes"] += int(at_least_one)
    return {
        "recorded_episodes": len(receipts),
        **{
            k: counts[k]
            for k in (
                "turn_receipts",
                "model_calls",
                "tool_calls",
                "advisor_calls",
                "feedback_messages",
                "feedback_exposed_episodes",
                "remote_observations",
            )
        },
        "partial_turn_metric_snapshots": receipt_partial,
        "measured_turns_by_counter": {
            k: counts[k + "_measured_turns"]
            for k in ("model_calls", "tool_calls", "advisor_calls", "feedback_messages")
        },
        "turn_wall_seconds": quantiles(elapsed),
        "observed_turn_wall_seconds_sum": sum(elapsed),
        "partial_attempt_wall_seconds": quantiles(partial_elapsed),
        "partial_attempt_wall_seconds_sum": sum(partial_elapsed),
        "actor_decision_wall_seconds_including_replays": quantiles(actor_elapsed),
        "advisor_time_per_turn_with_completed_call": quantiles(advisor_elapsed),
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
            for r in db.execute("""SELECT r.id AS billing_id,r.actor_id,r.harness_id,r.condition,r.phase,r.episode_id,r.turn,r.ordinal,r.status,
                r.route_tag,r.actual_provider,r.cost_pico,r.reserved_pico,r.input_tokens,r.output_tokens,r.usage_json,r.created_utc,
                first.amended_input_rate,first.amended_output_rate,
                first.first_observation_utc,coalesce(first.replay_events,0) AS replay_events,coalesce(first.bounded_hold,0) AS bounded_hold,
                coalesce(first.first_infra,0) AS first_attempt_infrastructure_failure, coalesce(first.timeout_retry,0) AS timeout_retry,
                coalesce(first.timeout_hold,0) AS timeout_hold, coalesce(first.price_refusal,0) AS price_refusal,
                coalesce(first.responses_delivery_failure,0) AS responses_delivery_failure,
                coalesce(first.responses_retry,0) AS responses_retry
                FROM paid_requests AS r LEFT JOIN (
                  SELECT request_id,min(CASE WHEN event IN ('received','unknown','rejected','audit_hold','settled')
                     THEN created_utc END) AS first_observation_utc,
                     sum(CASE WHEN event='replay' THEN 1 ELSE 0 END) AS replay_events,
                     max(CASE WHEN event='reserve' THEN json_extract(details_json,'$.tariff.input_rate') END) AS amended_input_rate,
                     max(CASE WHEN event='reserve' THEN json_extract(details_json,'$.tariff.output_rate') END) AS amended_output_rate,
                     max(CASE WHEN event='bounded_429_hold' THEN 1 ELSE 0 END) AS bounded_hold,
                     max(CASE WHEN event='quarantined_undelivered_504' AND json_extract(details_json,'$.first_attempt_infrastructure_failure')=1 THEN 1 ELSE 0 END) AS first_infra,
                     max(CASE WHEN event='retry_undelivered_504' THEN 1 ELSE 0 END) AS timeout_retry,
                     max(CASE WHEN event='bounded_504_hold' THEN 1 ELSE 0 END) AS timeout_hold,
                     max(CASE WHEN event='quarantined_price_refusal' THEN 1 ELSE 0 END) AS price_refusal,
                     max(CASE WHEN event='quarantined_undelivered_responses' THEN 1 ELSE 0 END) AS responses_delivery_failure,
                     max(CASE WHEN event='retry_undelivered_responses' THEN 1 ELSE 0 END) AS responses_retry
                  FROM paid_audits WHERE request_id IS NOT NULL GROUP BY request_id
                ) AS first ON first.request_id=r.id""")
        ], True
    finally:
        db.close()


def financial_amounts(rows):
    """Return receipted spend and remaining open financial exposure in picodollars."""
    incurred = sum(r["cost_pico"] or 0 for r in rows)
    held = sum(
        max(r["reserved_pico"] - (r["cost_pico"] or 0), 0)
        for r in rows
        if r["status"] not in {"settled", "rejected"}
    )
    return incurred, held


def tariff_periods(rows, actors):
    """Group physical sends by the price ceilings in force at reservation."""
    groups = collections.defaultdict(list)
    for actor in actors:
        if "input_usd_per_million" not in actor:
            continue
        for row in rows:
            if row["actor_id"] != actor["id"]:
                continue
            source = (
                "amendment"
                if row.get("amended_input_rate") is not None
                else "registration"
            )
            rates = (
                float(
                    row["amended_input_rate"]
                    if source == "amendment"
                    else actor["input_usd_per_million"]
                ),
                float(
                    row["amended_output_rate"]
                    if source == "amendment"
                    else actor["output_usd_per_million"]
                ),
            )
            groups[
                actor["id"],
                row.get("phase", "unknown"),
                row.get("route_tag", "unknown"),
                source,
                *rates,
            ].append(row)
    result = []
    for (
        actor,
        phase,
        route_tag,
        source,
        input_rate,
        output_rate,
    ), sends in groups.items():
        paid, held = financial_amounts(sends)
        result.append(
            {
                "actor": actor,
                "phase": phase,
                "route_tag": route_tag,
                "first_billing_id": min(
                    (r["billing_id"] for r in sends if "billing_id" in r), default=None
                ),
                "last_billing_id": max(
                    (r["billing_id"] for r in sends if "billing_id" in r), default=None
                ),
                "basis": source,
                "input_cap_per_million": input_rate,
                "output_cap_per_million": output_rate,
                "physical_requests": len(sends),
                "incurred_usd": paid / PICO,
                "reserved_unsettled_usd": held / PICO,
            }
        )
    return result


def provider_transition(epoch, rows):
    """Distinguish authorization time from the first ordinary reservation under it."""
    if not epoch:
        return None
    approval = epoch["approval"]
    cutoff = epoch["through_request_id"]
    later = [
        r
        for r in rows
        if r["actor_id"] == approval["actor"]
        and r["phase"] == "ordinary"
        and r["billing_id"] > cutoff
    ]
    if any(r["route_tag"] != approval["new_route"] for r in later):
        raise ValueError("Ordinary route disagrees with the activated provider")
    first = min(later, key=lambda r: r["billing_id"], default=None)
    return {
        "actor": approval["actor"],
        "old_route": approval["old_route"],
        "new_route": approval["new_route"],
        "mode": approval["mode"],
        "after_block": approval["after_block"],
        "activated_utc": epoch["activated_utc"],
        "through_request_id": cutoff,
        "first_new_ordinary_billing_id": first["billing_id"] if first else None,
        "first_new_ordinary_utc": first["created_utc"] if first else None,
    }


def costs(rows):
    counter = collections.Counter(r["status"] for r in rows)
    incurred, held = financial_amounts(rows)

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
    billed_input = []
    billed_output = []
    paired_tokens = reason_anomalies = response_only = 0
    times = []
    retry_times = []
    spans = collections.defaultdict(list)
    logical = set()
    for r in rows:
        use = json.loads(r.get("usage_json") or "{}")
        n_in = r["input_tokens"]
        n_out = r["output_tokens"]
        fallback_in = use.get("input_tokens", use.get("prompt_tokens"))
        fallback_out = use.get("output_tokens", use.get("completion_tokens"))
        response_only += int(
            n_in is None
            and type(fallback_in) is int
            or n_out is None
            and type(fallback_out) is int
        )
        n_in = fallback_in if n_in is None else n_in
        n_out = fallback_out if n_out is None else n_out
        if type(n_in) is int:
            billed_input.append(n_in)
        if type(n_out) is int:
            billed_output.append(n_out)
        paired_tokens += int(type(n_in) is int and type(n_out) is int)
        start = r.get("created_utc")
        end = r.get("first_observation_utc")
        if "episode_id" in r and "ordinal" in r:
            identity = tuple(
                r.get(k)
                for k in ("phase", "actor_id", "harness_id", "condition", "episode_id")
            )
            logical.add((*identity, r["turn"], logical_ordinal(r["ordinal"])))
            spans[identity].append((start, end))
        if start is not None and end is not None and end >= start:
            times.append(end - start)
            if r.get("ordinal", 0) < 0:
                retry_times.append(end - start)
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
            reason_anomalies += int(n_out is not None and value > n_out)
    complete_spans = [
        max(end for _, end in seq) - min(start for start, _ in seq)
        for seq in spans.values()
        if all(
            start is not None and end is not None and end >= start for start, end in seq
        )
    ]
    return {
        "dispatched_requests": len(rows),
        "physical_pinned_route_price_refusals": sum(
            bool(r.get("price_refusal") or r["status"] == "quarantined_price_refusal")
            for r in rows
        ),
        "unique_billing_decisions": len(logical),
        "dispatched_by_physical_attempt": dict(
            collections.Counter(
                attempt_number(r["ordinal"]) for r in rows if "ordinal" in r
            )
        ),
        "decisions_held_after_four_rate_limits": sum(
            r.get("bounded_hold", 0) for r in rows
        ),
        "first_attempt_undelivered_504": sum(
            r.get("first_attempt_infrastructure_failure", 0) for r in rows
        ),
        "undelivered_responses_errors": sum(
            bool(
                r.get("responses_delivery_failure")
                or r["status"] == "quarantined_undelivered_responses"
            )
            for r in rows
        ),
        "undelivered_responses_replacement_reservations": sum(
            r.get("responses_retry", 0) for r in rows
        ),
        "undelivered_504_replacement_reservations": sum(
            r.get("timeout_retry", 0) for r in rows
        ),
        "holds_after_undelivered_timeout_on_replacement": sum(
            r.get("timeout_hold", 0) for r in rows
        ),
        "retry_send_reservations": sum(r.get("ordinal", 0) < 0 for r in rows),
        "cached_response_replays": sum(r.get("replay_events", 0) for r in rows),
        "requests_with_confirmed_charge": sum(r["cost_pico"] is not None for r in rows),
        "requests_without_confirmed_charge": sum(r["cost_pico"] is None for r in rows),
        "send_to_first_recorded_outcome_seconds": quantiles(times),
        "retry_send_to_first_recorded_outcome_seconds": quantiles(retry_times),
        "observed_episode_first_send_to_last_outcome_seconds": quantiles(
            complete_spans
        ),
        "episodes_with_send_reservations": len(spans),
        "status_counts": dict(counter),
        "incurred_usd": incurred / PICO,
        "reserved_unsettled_usd": held / PICO,
        "known_input_tokens": sum(billed_input),
        "known_output_tokens": sum(billed_output),
        "requests_with_token_counts": paired_tokens,
        "requests_with_input_count": len(billed_input),
        "requests_with_output_count": len(billed_output),
        "requests_using_saved_response_token_counts": response_only,
        "requests_with_reported_reasoning_above_output_count": reason_anomalies,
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


def paired_actor_cost(cases, control, advised):
    """Bound incremental API cost on the same complete cases using physical reserves."""
    if not cases:
        return None
    bounds = []
    for arm in (control, advised):
        observed = {r["episode_id"].rsplit("/", 1)[-1] for r in arm}
        if not cases.issubset(observed):
            return None
        rows = [r for r in arm if r["episode_id"].rsplit("/", 1)[-1] in cases]
        confirmed, open_exposure = financial_amounts(rows)
        bounds.append((confirmed, confirmed + open_exposure))
    (c_low, c_high), (t_low, t_high) = bounds
    scale = PICO * len(cases)
    return {
        "paired_episodes_per_arm": len(cases),
        "control_usd_per_case_bounds": [c_low / scale, c_high / scale],
        "advised_usd_per_case_bounds": [t_low / scale, t_high / scale],
        "incremental_usd_per_case_bounds": [
            (t_low - c_high) / scale,
            (t_high - c_low) / scale,
        ],
    }


def contrast(pairs):
    """Resample complete families, preserving paired direction and shared cases across arms."""
    if not pairs:
        return {
            **paired_counts([]),
            "resampled_task_families": 0,
            "family_ci95": None,
            "by_family": {},
        }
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
        "resampled_task_families": len(groups),
        "family_ci95": [draws[49], draws[1949]] if len(groups) > 1 else None,
        "by_family": family,
    }


def inference_sensitivity(cases, cells, cache, verdicts, states):
    """Pair each retained treatment with its original control and stratify by actual inference."""
    groups = {name: [] for name in waves.STRATA}
    for actor, harness, arm in cells:
        for case in cases:
            key = actor, harness, arm, case
            control = actor, harness, "silence", case
            platform = waves.exposure_platform(cache[key], states)
            if waves.exposure_platform(cache[control], states) != "no_advisor":
                platform = "unknown"
            groups[platform].append((case, verdicts[control], verdicts[key]))
    return {
        "descriptive_only": True,
        "registered_pairs": sum(map(len, groups.values())),
        "by_platform": {k: contrast(v) for k, v in groups.items()},
        "without_mps_or_unknown": contrast(groups["cuda"] + groups["no_advisor"]),
    }


def provider_sensitivity(cases, actor, harness, arm, verdicts, charges):
    """Keep original-only and alternate-only contrasts separate on the same complete prefix."""
    from tcin_harness import paid_route_change as changed

    if actor != changed.ACTOR:
        return None
    cells = [(actor, harness, c) for c in ("silence", arm)]
    rows = [
        r
        for cell in cells
        for r in charges[cell]
        if r["episode_id"].rsplit("/", 1)[-1] in cases
    ]
    labels = changed.episode_labels(rows)
    groups = collections.defaultdict(list)
    for case in cases:
        pair = [
            labels.get("/".join(("variant-a-v1", "ordinary", *cell, case)))
            for cell in cells
        ]
        group = changed.pair_stratum(*pair)
        if group == "alternate":
            group = "alternate:" + pair[0]["attempted"][0]
        groups[group].append((case, *(verdicts[*cell, case] for cell in cells)))
    return {
        "registered_pairs": len(cases),
        "mixed_excluded": len(groups.pop("mixed", [])),
        "unclassified_excluded": len(groups.pop("unclassified", [])),
        "original_only": contrast(groups.pop("original", [])),
        "alternate_only": {tag: contrast(items) for tag, items in groups.items()},
        "descriptive_only": True,
    }


def candidate_report(study, bills):
    """Keep separately billed technical probes out of the original qualification ratios."""
    from tcin_harness import paid_provider_trial as trial
    from tcin_harness import paid_route_change as change

    results = []
    for tag in change.OPTIONS:
        for harness in trial.HARNESSES:
            path = trial.receipt_path(study, tag, harness)
            if not path.exists() and (tag, harness) not in bills:
                continue
            receipt = read(path) if path.exists() else {}
            results.append(
                {
                    "route": tag,
                    "harness": harness,
                    "status": receipt.get("status", "missing"),
                    "turns": len(receipt.get("turns", [])),
                    "task_passed": trial.passed(receipt),
                    "billing": costs(bills.get((tag, harness), [])),
                }
            )
    return results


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


def intervention_counts(turns):
    """Measure visible hints against the next actor decision in the same turn."""
    counts = collections.Counter(episodes=1)
    first_failure = None
    for number, turn in enumerate(turns, 1):
        status = turn["status"]
        if first_failure is None:
            if status in {
                "actor_output_limited",
                "actor_output_stopped",
                "budget_exhausted",
            }:
                first_failure = status
            elif status == "completed" and not turn["grade"]["success"]:
                first_failure = "grader"
            if first_failure:
                counts[f"first_failure_turn_{number}_{first_failure}"] += 1
        pending = []
        for event in turn.get("trace", []):
            if event.get("event") == "actor":
                calls = event.get("calls")
                if isinstance(calls, list):
                    counts["named_hints_with_next_decision"] += len(pending)
                    counts["next_decision_included_tool"] += sum(
                        tool in calls for tool in pending
                    )
                else:
                    counts["named_hints_missing_call_list"] += len(pending)
                pending.clear()
                continue
            if event.get("event") != "tool":
                continue
            advice = event.get("advisor") or {}
            if advice:
                counts["assessed_steps"] += 1
            feedback = advice.get("feedback") or ""
            if not feedback.strip():
                continue
            counts["attached_hints"] += 1
            strategy = advice.get("strategy")
            if strategy in {"CONTINUE", "GATHER", "RETRY", "REPLAN"}:
                counts["hint_" + strategy] += 1
            tool = advice.get("tool")
            if tool and tool != "NO_TOOL" and f"Suggested tool: {tool}." in feedback:
                pending.append(tool)
        counts["named_hints_without_next_decision"] += len(pending)
    if first_failure is None:
        counts["passed"] += 1
    return counts


def _telemetry_turn(t):
    """Project only costs, counts and timing fields used by this report."""
    events = []
    for e in t.get("trace", []):
        if e.get("event") == "actor" and e.get("seconds") is not None:
            events.append({"event": "actor", "seconds": e["seconds"]})
        a = e.get("advisor")
        remote = a.get("remote_advisor") if isinstance(a, dict) else None
        if remote:
            provenance = remote.get("wave_provenance") or {}
            if provenance.get("transport") == waves.LOCAL_TRANSPORT:
                delivered = {k: v for k, v in a.items() if k != "remote_advisor"}
                if journal.digest(delivered) != provenance.get("value_sha256"):
                    raise ValueError(
                        "Recorded advice differs from its local MPS publication"
                    )
            events.append(
                {
                    "advisor": {
                        "remote_advisor": {
                            k: remote[k]
                            for k in (
                                "id",
                                "wait_seconds",
                                "queue_seconds",
                                "gpu_seconds",
                                "cache_hit",
                                "tier",
                                "origin_gpu_seconds",
                                "wave_provenance",
                            )
                            if k in remote
                        }
                    }
                }
            )
    return {"metrics": t.get("metrics", {}), "trace": events}


def _archived_failures(receipt, path):
    """Read each referenced failed turn once, excluding previously completed prefix turns."""
    turns = []
    missing = 0
    visited = set()
    for e in receipt.get("recovery", []):
        if "archived_gpu_checkpoint" in e:
            continue
        digest = e["archive_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Invalid archive digest")
        if digest in visited:
            continue
        visited.add(digest)
        archive = path.parent.parent / "attempts" / receipt["id"] / (digest + ".json")
        if not archive.is_file():
            missing += 1
            continue
        previous = read(archive)
        if (
            journal.digest(previous) != digest
            or previous["id"] != receipt["id"]
            or previous["status"] != "infrastructure_error"
        ):
            raise ValueError("Archived failed attempt does not match its saved receipt")
        n = e["turn"]
        if (
            len(previous["turns"]) == n
            and previous["turns"][-1]["status"] != "completed"
        ):
            turns.append(_telemetry_turn(previous["turns"][-1]))
        elif len(previous["turns"]) == n - 1:
            turns.append(
                {
                    "partial": True,
                    "metrics": previous.get("active_turn_metrics", {}),
                    "trace": [],
                }
            )
        else:
            raise ValueError("Recovery does not identify a failed turn")
    return turns, missing


def _attempts(recs):
    latest = exposure(recs)
    old = [
        {"turns": r["archived_failure_turns"]}
        for r in recs
        if r["archived_failure_turns"]
    ]
    historical = exposure(old)
    return {
        "recovered_episodes": sum(
            bool(r["archived_failure_turns"] or r["missing_archives"]) for r in recs
        ),
        "missing_archives": sum(r["missing_archives"] for r in recs),
        "failed_attempt_wall_seconds": historical["turn_wall_seconds"],
        "observed_failed_attempt_wall_seconds_sum": historical[
            "observed_turn_wall_seconds_sum"
        ],
        "observed_all_attempt_turn_seconds_sum": latest[
            "observed_turn_wall_seconds_sum"
        ]
        + historical["observed_turn_wall_seconds_sum"]
        + latest["partial_attempt_wall_seconds_sum"]
        + historical["partial_attempt_wall_seconds_sum"],
        "failed_attempt_model_decisions_or_replays": historical["model_calls"],
        "failed_attempt_tool_calls": historical["tool_calls"],
        "failed_attempts_with_partial_counters": historical[
            "partial_turn_metric_snapshots"
        ],
        "failed_attempt_count": sum(len(r["turns"]) for r in old),
    }


def build(study, design=None, *, as_of=None):
    """Use only the consecutive fully-known common case blocks for any quality comparison."""
    study = Path(study)
    as_of = time.time() if as_of is None else as_of
    verify_archives = design is None
    design = design or read(FROZEN)
    from testing.bench.variant_a_study import verify_provider_record

    epoch = verify_provider_record(study, design, reporting=True)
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
            receipt_bytes = file.read_bytes()
            r = json.loads(receipt_bytes)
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
            current_turns = [_telemetry_turn(t) for t in r["turns"]]
            if r["status"] == "awaiting_gpu":
                if (
                    not current_turns
                    or r["turns"][-1].get("error_class") != "AdvisorDeferred"
                ):
                    raise ValueError("Parked episode lacks its deferred turn")
                current_turns[-1]["partial"] = True
            elif "active_turn_metrics" in r:
                current_turns.append(
                    {"partial": True, "metrics": r["active_turn_metrics"], "trace": []}
                )
            failed, missing_archives = _archived_failures(r, file)
            cache[key] = {
                "id": ident,
                "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
                "status": r["status"],
                "interventions": intervention_counts(r["turns"])
                if verdict is not None
                else {},
                "turns": current_turns,
                "completed_grades": [
                    t.get("grade", {}).get("success")
                    for t in r["turns"]
                    if t.get("status") == "completed"
                ],
                "wave": waves.project(r),
                "archived_failure_turns": failed,
                "missing_archives": missing_archives,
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
    timed_out = timeouts.affected_turns(raw)
    undelivered = timeouts.affected_turns(raw, include_responses=True)
    state_origins = waves.origins(study, cache)
    transition = waves.local_transition(study, design, cache, raw)

    def resources(rows):
        result = exposure(rows)
        scheduling = waves.summary(rows, state_origins, as_of, quantiles)
        result["scheduling"] = scheduling
        result["direct_miss_gpu_seconds_per_unique_state"] = result[
            "gpu_seconds_per_unique_remote_state"
        ]
        result["gpu_seconds_per_unique_remote_state"] = scheduling[
            "predictor_seconds_per_unique_state"
        ]
        result["unique_states_gpu_seconds_sum"] = scheduling[
            "unique_state_predictor_seconds_sum"
        ]
        return result

    charges = collections.defaultdict(list)
    qb = collections.defaultdict(list)
    trial_bills = collections.defaultdict(list)
    for r in raw:
        key = (r["actor_id"], r["harness_id"], r["condition"])
        if r["phase"] == "ordinary":
            charges[key].append(r)
        elif r["phase"] == "qualification":
            if r["episode_id"].rsplit("/", 1)[-1].startswith("provider-check-"):
                trial_bills[r["route_tag"], r["harness_id"]].append(r)
            else:
                qb[key[:2]].append(r)
    results = []
    quality = []
    candidates = []
    for cell in cells:
        actor, harness, arm = cell
        recs = [cache[(*cell, c)] for c in cases if (*cell, c) in cache]
        in_prefix = [r for r in recs if r["id"] in full]
        interventions = collections.Counter()
        for receipt in in_prefix:
            interventions.update(receipt["interventions"])
        candidates.append(
            {
                "actor": actor,
                "harness": harness,
                "condition": arm,
                "all_billing": costs(charges[cell]),
                "observed": resources(recs),
                "all_recovery": _attempts(recs),
                "prefix_recovery": _attempts(in_prefix),
                "prefix_interventions": dict(interventions),
                "prefix_status_counts": dict(
                    collections.Counter(r["status"] for r in in_prefix)
                ),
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
                "prefix_observed": resources(in_prefix),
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
                "actor_cost": paired_actor_cost(
                    full,
                    charges[actor, harness, "silence"],
                    charges[cell],
                ),
                "provider_sensitivity": provider_sensitivity(
                    included, actor, harness, arm, verdicts, charges
                ),
                "inference_sensitivity": inference_sensitivity(
                    included, [cell], cache, verdicts, state_origins
                ),
                "timeout_sensitivity": timeouts.sensitivity(
                    included,
                    ((actor, harness, "silence"), cell),
                    verdicts,
                    cache,
                    timed_out,
                    ledger_present=have_ledger,
                ),
                "delivery_sensitivity": timeouts.sensitivity(
                    included,
                    ((actor, harness, "silence"), cell),
                    verdicts,
                    cache,
                    undelivered,
                    ledger_present=have_ledger,
                ),
                **scores,
            }
        )
    # Resample families jointly across actors and harnesses, including the
    # shared control only once within each advisor comparison.
    pooled = []
    for advisor in cfg["conditions"]:
        if advisor == "silence":
            continue
        pairs = [
            (
                case,
                verdicts[actor, harness, "silence", case],
                verdicts[actor, harness, advisor, case],
            )
            for actor, harness, arm in cells
            if arm == advisor
            for case in included
        ]
        pooled.append(
            {
                "condition": advisor,
                "inference_sensitivity": inference_sensitivity(
                    included,
                    [cell for cell in cells if cell[2] == advisor],
                    cache,
                    verdicts,
                    state_origins,
                ),
                **contrast(pairs),
            }
        )
    return {
        "study": cfg["name"],
        "observation_clock_utc": as_of,
        "runtime_coverage": waves.runtime_coverage(study, raw),
        "local_transition": transition,
        "native_qwen_latency": waves.native_qwen(candidates),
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
        "exploratory_pooled_contrasts": pooled,
        "cells": candidates,
        "qualification": results,
        "candidate_qualification": candidate_report(study, trial_bills),
        "ledger_present": have_ledger,
        "ordinary_episodes_with_undelivered_decisions": len(undelivered)
        if have_ledger
        else None,
        "ordinary_episodes_with_undelivered_504": len(timed_out)
        if have_ledger
        else None,
        "prefix_observed": resources([r for r in cache.values() if r["id"] in full]),
        "ordinary_observed": resources(list(cache.values())),
        "study_billing": costs(raw),
        "study_tariff_periods": tariff_periods(raw, cfg["actors"]),
        "provider_transition": provider_transition(epoch, raw),
        "ordinary_billing": costs([r for r in raw if r["phase"] == "ordinary"]),
        "prefix_billing": costs(
            [
                r
                for r in raw
                if r["phase"] == "ordinary"
                and r["episode_id"].rsplit("/", 1)[-1] in full
            ]
        ),
        "ordinary_outside_prefix_billing": costs(
            [
                r
                for r in raw
                if r["phase"] == "ordinary"
                and r["episode_id"].rsplit("/", 1)[-1] not in full
            ]
        ),
        "qualification_billing": costs(
            [r for r in raw if r["phase"] == "qualification"]
        ),
    }


def _inference_tables(result, scheduling):
    """Render only the same complete prefix as the primary paired analysis."""
    platforms = scheduling.get("state_origins_by_platform", {})
    if not platforms:
        return []

    def median_time(values):
        return f"{values['p50']:.3f} ({values['n']})" if values["n"] else "n/a (0)"

    lines = [
        "",
        "### Predictor execution by device",
        "",
        (
            "Each state is counted once on the device that produced the cached result. "
            "This timing table includes incomplete episodes and results waiting to be consumed. "
            "A claim can precede Kaggle admission. The visible-result clock includes the queue and transfer. "
            "Medians are in seconds, with the measurement count in parentheses."
        ),
        "",
        "| Origin | States | Predictor total, s | Predictor median | Enqueue to claim | Enqueue to visible result |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("cuda", "Kaggle CUDA"),
        ("mps", "Apple MPS"),
        ("unknown", "Unverified origin"),
    ):
        p = platforms[key]
        lines.append(
            f"| {label} | {p['states']} | {p['predictor_seconds_sum']:.3f} | "
            f"{median_time(p['predictor_seconds'])} | {median_time(p['enqueue_to_claim_seconds'])} | "
            f"{median_time(p['enqueue_to_visible_seconds'])} |"
        )
    counts = scheduling["terminal_episodes_by_platform"]
    lines.extend(
        [
            "",
            (
                "Across all known episodes, including controls and partial blocks, the retained turns "
                f"used only CUDA in {counts.get('cuda', 0)}, only MPS in {counts.get('mps', 0)} and both in "
                f"{counts.get('mixed', 0)}. There were {counts.get('no_advisor', 0)} episodes without an advisor "
                f"call and {counts.get('unknown', 0)} with incomplete attribution."
            ),
        ]
    )
    if not result["complete_prefix_blocks"]:
        return lines
    lines.extend(
        [
            "",
            "### Sensitivity to the inference transition",
            "",
            (
                "The registered estimates retain every pair in the complete prefix. Here the advised arm "
                "determines the stratum from its actual predictor calls, including abstentions and cached results. "
                "Each pair keeps its original silence control. The last row per contrast retains CUDA and episodes "
                "with no advisor call. It overlaps the preceding strata. Missing evidence is unknown. "
                "Task mix, timing and the agent trajectory can affect device exposure, so these comparisons "
                "are descriptive. Intervals use the same task-family resampling as the main estimates."
            ),
            "",
            "| Actor | Harness | Advisor | Inference | Pairs | Rescued / harmed / tied | Difference, pp [95% CI] |",
            "| --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for row in [*result["contrasts"], *result["exploratory_pooled_contrasts"]]:
        data = row["inference_sensitivity"]
        for label, part in {
            **data["by_platform"],
            "CUDA or no call": data["without_mps_or_unknown"],
        }.items():
            if not part["paired"] and label != "CUDA or no call":
                continue
            diff = "n/a" if part["delta"] is None else f"{100 * part['delta']:+.1f}"
            ci = part["family_ci95"]
            interval = f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]" if ci else "[n/a]"
            lines.append(
                f"| {row.get('actor', 'Exploratory pool')} | {row.get('harness', 'all')} | "
                f"{row['condition']} | {label} | {part['paired']} | "
                f"{part['rescued']} / {part['harmed']} / {part['tied']} | {diff} {interval} |"
            )
    return lines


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
            if result["ledger_present"]
            else "The billing ledger is unavailable; expense and token coverage are unknown."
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
                "| Actor | Harness | Advisor | Paired | Control / advised successes | Rescued / harmed / tied | Δ success, pp [95% CI] | Δ API USD/case bounds |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in result["contrasts"]:
            ci = r["family_ci95"]
            interval = (
                f"[{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"
                if ci is not None
                else "[unavailable]"
            )
            label = r["condition"] + (" (primary)" if r["primary"] else "")
            expense = "unavailable"
            if r["actor_cost"] is not None:
                lo, hi = r["actor_cost"]["incremental_usd_per_case_bounds"]
                expense = f"[{lo:+.6f}, {hi:+.6f}]"
            lines.append(
                f"| {r['actor']} | {r['harness']} | {label} | {r['paired']} | {r['control_passed']} / {r['treatment_passed']} | "
                f"{r['rescued']} / {r['harmed']} / {r['tied']} | {100 * r['delta']:+.1f} {interval} | {expense} |"
            )
    if result.get("candidate_qualification"):
        lines.extend(
            [
                "",
                "## Separate provider checks",
                "",
                "These technical checks count toward the shared qualification budget. They do not enter scientific outcomes or the original qualification ratios. A task pass describes the stock exercise. Activation requires a separate verified financial record for all three harnesses.",
                "",
                "| Route | Harness | Turns | Task passed | Confirmed USD | Held USD |",
                "| --- | --- | ---: | --- | ---: | ---: |",
            ]
        )
        for item in result["candidate_qualification"]:
            lines.append(
                f"| {item['route']} | {item['harness']} | {item['turns']} | {item['task_passed']} | {item['billing']['incurred_usd']:.7f} | {item['billing']['reserved_unsettled_usd']:.7f} |"
            )
    provider_rows = [r for r in result["contrasts"] if r.get("provider_sensitivity")]
    if provider_rows:
        lines.extend(
            [
                "",
                "## DeepSeek provider sensitivity",
                "",
                "The registered contrasts above retain all complete pairs. These descriptive strata require both arms to use the same provider on every physical attempt. Mixed or unverifiable pairs are excluded from the strata. Timing and task differences can confound comparisons across providers.",
                "",
                "| Harness | Advisor | Route | Pairs | Rescued / harmed | Difference, pp | Mixed / unverifiable in contrast |",
                "| --- | --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in provider_rows:
            data = row["provider_sensitivity"]
            for tag, part in {
                "baidu/fp8": data["original_only"],
                **data["alternate_only"],
            }.items():
                delta = (
                    "unavailable"
                    if part["delta"] is None
                    else f"{100 * part['delta']:+.1f}"
                )
                lines.append(
                    f"| {row['harness']} | {row['condition']} | {tag} | {part['paired']} | {part['rescued']} / {part['harmed']} | {delta} | {data['mixed_excluded']} / {data['unclassified_excluded']} |"
                )
    lines.extend(
        timeouts.markdown(
            result["contrasts"],
            result["ordinary_episodes_with_undelivered_decisions"],
            result["ledger_present"],
        )
    )
    if result["ledger_present"]:
        lines.extend(
            [
                "",
                "## Recorded physical requests",
                "",
                "| Scope | Reservations / retries | Known charges / reservations | USD incurred / held | Input / output tokens observed | Requests with both token counts |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, key in (
            ("Qualification", "qualification_billing"),
            ("Ordinary, complete prefix", "prefix_billing"),
            ("Ordinary, outside prefix", "ordinary_outside_prefix_billing"),
            ("Study total", "study_billing"),
        ):
            b = result[key]
            lines.append(
                f"| {label} | {b['dispatched_requests']} / {b['retry_send_reservations']} | "
                f"{b['requests_with_confirmed_charge']} / {b['dispatched_requests']} | {b['incurred_usd']:.7f} / {b['reserved_unsettled_usd']:.7f} | "
                f"{b['known_input_tokens']} / {b['known_output_tokens']} | {b['requests_with_token_counts']} |"
            )
        if result["study_billing"]["physical_pinned_route_price_refusals"]:
            lines.append("")
            lines.append(
                f"The pinned route rejected {result['study_billing']['physical_pinned_route_price_refusals']} "
                "physical requests at the registered price. Pending episodes contribute to "
                "operational coverage until their task grades are available."
            )
        if transition := result.get("provider_transition"):
            stamp = datetime.fromtimestamp(transition["activated_utc"], UTC).isoformat()
            first = transition["first_new_ordinary_billing_id"]
            start = (
                f"First subsequent ordinary reservation for this actor was {first} at "
                f"{datetime.fromtimestamp(transition['first_new_ordinary_utc'], UTC).isoformat()}."
                if first is not None
                else "No new ordinary reservation for this actor yet."
            )
            boundary = (
                f"after sealed block {transition['after_block']}"
                if transition["after_block"] is not None
                else "during an unresolved rate incident"
            )
            lines.extend(
                [
                    "",
                    f"{transition['actor']} changed from {transition['old_route']} to {transition['new_route']} {boundary} at {stamp}, after physical reservation {transition['through_request_id']}. {start}",
                ]
            )
        if result.get("study_tariff_periods"):
            lines.extend(
                [
                    "",
                    "### Price ceilings across the study, including qualification",
                    "",
                    "| Actor | Phase | Pinned route | Basis | Input / output USD per million | Physical requests | Confirmed USD | Reserved USD |",
                    "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
                ]
            )
            for row in result["study_tariff_periods"]:
                lines.append(
                    f"| {row['actor']} | {row.get('phase', 'unknown')} | {row.get('route_tag', 'unknown')} | {row['basis']} | {row['input_cap_per_million']} / {row['output_cap_per_million']} | "
                    f"{row['physical_requests']} | {row['incurred_usd']:.7f} | {row['reserved_unsettled_usd']:.7f} |"
                )
    scheduling = result["ordinary_observed"]["scheduling"]
    lines.extend(
        [
            "",
            "## GPU queue and measured execution",
            "",
            (
                f"Ordinary receipts contain {scheduling['park_events']} park events, including "
                f"{scheduling['currently_parked_elapsed_seconds']['n']} currently open waits. "
                f"Original predictor time is available for {scheduling['unique_states_with_origin']} of "
                f"{scheduling['unique_requested_states']} distinct referenced states."
            ),
        ]
    )
    if transition := result.get("local_transition"):
        lines.extend(
            [
                "",
                (
                    f"The move to Apple MPS followed physical request {transition['through_billing_id']}. "
                    f"All {transition['retained_outcomes']} frozen outcomes match their saved hashes and have "
                    f"no subsequent charges. The queue transferred {transition['transferred_ordinary_states']} "
                    "ordinary states, excluding startup probes. Cached predictions retain their original device. "
                    "The local worker reconstructs the 8B NF4 weights in FP16. Numerical differences are possible."
                ),
            ]
        )
    lines.extend(_inference_tables(result, scheduling))
    if result["native_qwen_latency"]:
        lines.extend(
            [
                "",
                (
                    "Native Qwen timings across all recorded ordinary episodes, including incomplete blocks. "
                    "Each entry gives median seconds and the number of available observations."
                ),
                "",
                "| Actor | Condition | Physical actor request | Wave active per episode | Closed park per episode | Predictor per state |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )

        def measured(sample):
            return f"{sample['p50']:.3f} ({sample['n']})" if sample["n"] else "n/a (0)"

        for c in result["native_qwen_latency"]:
            fields = [
                "physical_send_to_first_outcome_seconds",
                "wave_active_episode_seconds",
                "closed_park_episode_seconds",
                "predictor_seconds_per_unique_state",
            ]
            lines.append(
                "| "
                + " | ".join(
                    [
                        c["actor"],
                        c["condition"],
                        *(measured(c["all_recorded"][k]) for k in fields),
                    ]
                )
                + " |"
            )
    p = result["prefix_observed"]
    if result["complete_prefix_blocks"]:
        lines.extend(
            [
                "",
                "## Exploratory averages across the fixed actor and harness panel",
                "",
                "Each case contributes one pair per actor and harness for each advisor. The interval resamples entire task families jointly. The same control appears in both comparisons.",
                "",
                "| Advisor | Pairs | Rescue / harm / tie | Change, pp | Family interval, pp |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in result.get("exploratory_pooled_contrasts", []):
            interval = row["family_ci95"]
            bounds = (
                f"{100 * interval[0]:+.2f} to {100 * interval[1]:+.2f}"
                if interval
                else "n/a"
            )
            lines.append(
                f"| {row['condition']} | {row['paired']} | {row['rescued']} / {row['harmed']} / {row['tied']} | "
                f"{100 * row['delta']:+.2f} | {bounds} |"
            )
        lines.extend(
            [
                "",
                "## Exposure on the same prefix",
                "",
                (
                    f"Observed {p['model_calls']} model decisions or replays and {p['tool_calls']} tool calls "
                    f"across {p['recorded_episodes']} episode receipts. Tool-call counters were present for "
                    f"{p['measured_turns_by_counter']['tool_calls']} returned turns or partial snapshots. "
                    f"Feedback was delivered in {p['feedback_exposed_episodes']} episodes; "
                    f"{p['turn_wall_seconds']['n']} turn durations were available."
                ),
            ]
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
    parser.add_argument(
        "--as-of-utc", type=float, help="Unix seconds for right-censored open wait ages"
    )
    args = parser.parse_args()
    study = args.study
    result = build(study, as_of=args.as_of_utc)
    journal.save(study / "independent-report.json", result)
    journal.atomic_write(study / "independent-report.md", render(result))
    print(
        f"{result['complete_prefix_blocks']} complete blocks, {result['recorded_episodes']} receipts, {result['quality_status']}"
    )


if __name__ == "__main__":
    main()
