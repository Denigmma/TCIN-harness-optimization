"""Summarize the closed Variant A panel without exporting examples or identifiers.

Run after variant_a_extension_report --require-complete, with both dispatchers idle.
The source can be the live study or its extracted private archive.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from scripts.variant_a_collection import dollars
from scripts.variant_a_extension_report import key
from testing.bench import journal
from testing.bench import variant_a_extension as x
from testing.bench import variant_a_report as frozen
from testing.bench.variant_a_extension import require

DEVICES = {
    "Apple Metal": "Apple Metal",
    "Apple Metal (MPS)": "Apple Metal",
    "Tesla T4": "Tesla T4",
}
PICO = 10**12


def duration(value):
    """Reject negative and nonfinite durations. Preserve measured zeroes."""
    if value is not None:
        require(
            type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "Invalid timer",
        )
    return value


def distribution(values):
    """Use the original nearest-rank p95 with explicit timer coverage."""
    present = [duration(x) for x in values if x is not None]
    return {
        **frozen.quantiles(present),
        "mean": math.fsum(present) / len(present) if present else None,
    }


def rate(n, d):
    """A missing denominator has no measured rate."""
    return n / d if d else None


def money(rows):
    """Keep integral ledger precision. The upper exposure includes held amounts."""
    paid, held = frozen.financial_amounts(rows)
    return {
        "physical": len(rows),
        "confirmed_usd": dollars(paid),
        "held_usd": dollars(held),
        "exposure_usd": dollars(paid + held),
    }


def first_receipts(study):
    """Exclude reconciliations that were first logged as unknown from response timing."""
    with x.history.db(study / x.history.LEDGER) as db:
        return dict(
            db.execute("""SELECT request_id,min(created_utc) FROM paid_audits
            WHERE request_id IS NOT NULL AND event IN ('received','unknown','rejected','audit_hold','settled')
            GROUP BY request_id HAVING min(CASE WHEN event='received' THEN created_utc END)=min(created_utc)""")
        )


def payment_stats(rows):
    """Aggregate every physical attempt, including retries, with separate replay counters."""
    details = frozen.costs(rows)
    timings = defaultdict(list)
    for row in rows:
        if row.get("first_received") is None or row["status"] != "settled":
            continue
        elapsed = duration(row["first_received"] - row["created_utc"])
        timings["resend" if row["ordinal"] < 0 else "first_send"].append(elapsed)
    keep = (
        "unique_billing_decisions",
        "retry_send_reservations",
        "cached_response_replays",
        "requests_with_confirmed_charge",
        "requests_without_confirmed_charge",
        "known_input_tokens",
        "known_output_tokens",
        "requests_with_token_counts",
        "requests_with_input_count",
        "requests_with_output_count",
        "requests_using_saved_response_token_counts",
        "known_cached_input_tokens",
        "cache_count_reported_requests",
        "known_reasoning_tokens",
        "reasoning_count_reported_requests",
        "requests_with_reported_reasoning_above_output_count",
        "observed_episode_first_send_to_last_outcome_seconds",
    )
    return {
        **money(rows),
        **{k: details[k] for k in keep},
        "settled_first_send_seconds": distribution(timings["first_send"]),
        "settled_resend_seconds": distribution(timings["resend"]),
        "outside_settled_response_timing": len(rows) - sum(map(len, timings.values())),
    }


@dataclass
class Inference:
    """Separate retained lookups from origin computations shared by many lookups."""

    origins: dict = field(default_factory=dict)
    misses: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    queue: list = field(default_factory=list)
    visible: int = 0

    def add(self, remote, visible):
        """Keep a cached state's original inference time only once, including cache-only states."""
        ident = remote["id"]
        origin = duration(remote.get("origin_gpu_seconds"))
        require(
            isinstance(ident, str) and ident and type(remote["cache_hit"]) is bool,
            "Invalid advisor event",
        )
        require(
            self.origins.setdefault(ident, origin) == origin,
            "Conflicting prediction origin timing",
        )
        waited = duration(remote.get("wait_seconds"))
        if remote["cache_hit"]:
            self.hits.append(waited)
        else:
            self.misses.append(waited)
            self.queue.append(duration(remote.get("queue_seconds")))
        self.visible += int(visible)

    def summary(self):
        """Describe inference and client time without claiming additive wall time."""
        return {
            "lookups": len(self.hits) + len(self.misses),
            "visible_hints": self.visible,
            "cache_hits": len(self.hits),
            "cache_misses": len(self.misses),
            "distinct_states": len(self.origins),
            "origin_predictor_seconds": distribution(self.origins.values()),
            "sum_measured_origin_seconds": math.fsum(
                t for t in self.origins.values() if t is not None
            ),
            "hit_wait_seconds": distribution(self.hits),
            "miss_wait_seconds": distribution(self.misses),
            "miss_queue_seconds": distribution(self.queue),
        }


def trace_counts(record, cohort, condition, inference):
    """Restrict tool names to the benchmark vocabulary and count each retained event once."""
    tools = Counter()
    counts = Counter(
        tool_error_fields=0, advisor_calls=0, feedback_messages=0, advisor_cache_hits=0
    )
    wall = []
    for turn in record["turns"]:
        wall.append(duration(turn["metrics"].get("elapsed_seconds")))
        for event in turn["trace"]:
            if event.get("event") != "tool":
                continue
            name = event.get("tool")
            tools[
                name if isinstance(name, str) and name in x.store.FIELDS else "other"
            ] += 1
            obs = event.get("observation")
            counts["tool_error_fields"] += int(isinstance(obs, dict) and "error" in obs)
            advice = event.get("advisor")
            if not advice:
                continue
            remote = advice["remote_advisor"]
            require(
                condition != "silence"
                and remote["tier"] == condition
                and remote.get("gpu") in DEVICES,
                "Unexpected predictor tier or device",
            )
            visible = bool((advice.get("feedback") or "").strip())
            inference[condition, cohort, DEVICES[remote["gpu"]]].add(remote, visible)
            counts["advisor_calls"] += 1
            counts["feedback_messages"] += int(visible)
            counts["advisor_cache_hits"] += int(remote["cache_hit"])
    counts["tool_calls"] = sum(tools.values())
    require(
        all(
            counts[k] == record["metrics"][k]
            for k in ("tool_calls", "advisor_calls", "feedback_messages")
        ),
        "Trace and receipt counts disagree",
    )
    counts.update(
        episodes=1,
        recorded_turns=len(wall),
        completed=int(record["status"] == "completed"),
        actor_stops=int(record["status"] == "actor_failure"),
        strict_passes=int(record["success"]),
        episodes_with_tool=int(bool(tools)),
        episodes_with_hint=int(bool(counts["feedback_messages"])),
        episodes_with_recovery=int(bool(record.get("recovery"))),
        recoveries=len(record.get("recovery", [])),
        parked_checkpoints=sum(
            "archived_gpu_checkpoint" in e for e in record.get("recovery", [])
        ),
    )
    elapsed = math.fsum(wall) if wall and None not in wall else None
    return counts, tools, elapsed


@dataclass
class Panel:
    """Accumulate one stratum. Its API ledger contains every matched physical attempt."""

    rows: list = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    tools: Counter = field(default_factory=Counter)
    timers: dict = field(default_factory=lambda: defaultdict(list))

    def add(self, record, bills, trace):
        """Keep interrupted, replayed and resent episodes visible in their own timing subset."""
        counts, tools, elapsed = trace
        self.rows.extend(bills)
        self.counts.update(counts)
        self.tools.update(tools)
        replay = any(r["replay_events"] for r in bills)
        resend = any(r["ordinal"] < 0 for r in bills)
        recovered = bool(counts["recoveries"] or replay or resend)
        self.counts["episodes_with_replay"] += int(replay)
        self.counts["episodes_with_resend"] += int(resend)
        self.counts["episodes_with_any_recovery_replay_or_resend"] += int(recovered)
        self.timers["retained_turn_sum_seconds"].append(elapsed)
        if counts["completed"] and not recovered:
            self.timers["completed_no_recovery_replay_or_resend_seconds"].append(
                elapsed
            )
        if recovered:
            self.timers["recovered_retained_turn_sum_seconds"].append(elapsed)
        if counts["parked_checkpoints"]:
            self.timers["recorded_park_seconds_per_parked_episode"].append(
                record.get("wave_parked_seconds")
            )

    def summary(self):
        """Use all primary episodes in resource denominators, including actor stops."""
        c = self.counts
        n = c["episodes"]
        cost = payment_stats(self.rows)
        paid, held = frozen.financial_amounts(self.rows)
        timers = (
            "retained_turn_sum_seconds",
            "completed_no_recovery_replay_or_resend_seconds",
            "recovered_retained_turn_sum_seconds",
            "recorded_park_seconds_per_parked_episode",
        )
        return {
            **c,
            "tools": dict(sorted(self.tools.items())),
            "tools_per_episode": rate(c["tool_calls"], n),
            "hints_per_episode": rate(c["feedback_messages"], n),
            "hint_share_of_lookups": rate(c["feedback_messages"], c["advisor_calls"]),
            "episode_hint_share": rate(c["episodes_with_hint"], n),
            "physical_attempts_per_episode": rate(len(self.rows), n),
            "usd_per_episode_bounds": [paid / (PICO * n), (paid + held) / (PICO * n)],
            "payments": cost,
            **{k: distribution(self.timers[k]) for k in timers},
        }


def collect(study):
    """Read terminal primary outcomes. Only build() can release a closed-panel report."""
    design = x.design()
    cells = set(x.cells(design))
    with x.store._database(study, readonly=True) as db:
        planned = list(
            db.execute(
                "SELECT * FROM combined_panel ORDER BY actor,harness,condition,case_id"
            )
        )
    require(
        len(planned) == 11520
        and len({key(r) for r in planned}) == 11520
        and all(key(r)[:3] in cells for r in planned),
        "Wrong panel",
    )
    original = {r["billing_id"] for r in planned if r["coverage_group"] == "original"}
    expansion = {r["billing_id"] for r in planned if r["coverage_group"] != "original"}
    repeats = {r["retry_billing_id"] for r in planned if r["retry_billing_id"]}
    require(
        len(original) == 3600
        and len(expansion) == 7920
        and len(repeats) == 653
        and not (original & expansion or (original | expansion) & repeats),
        "Payment scope drift",
    )
    bills, ok = frozen.billing(study)
    require(ok, "Missing ledger")
    first = first_receipts(study)
    cut = design["amendment"]["financial_prefix"]["requests"]
    groups, scopes = defaultdict(list), defaultdict(list)
    for row in bills:
        scope = row["episode_id"]
        new = row["billing_id"] > cut
        if row["phase"] == "qualification":
            group = "extension_probes" if new else "original_probes"
        else:
            require(row["phase"] == "ordinary", "Unexpected billing phase")
            if scope in repeats:
                group = "excluded_selected_repeats"
            else:
                require(
                    scope in original or scope in expansion, "Unmatched primary payment"
                )
                group = "original_primary" if scope in original else "extension_primary"
                row["first_received"] = first.get(row["billing_id"])
                scopes[scope].append(row)
            require(new == (group == "extension_primary"), "Billing period drift")
        groups[group].append(row)
    panels, inference = defaultdict(Panel), defaultdict(Inference)
    hashes = []
    for row in planned:
        if row["status"] not in x.FINAL:
            continue
        job = key(row)
        _, h, c, _ = job
        raw = (study / x.store._path(job)).read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == row["receipt_sha256"],
            "Changed primary receipt",
        )
        hashes.append([*job, row["receipt_sha256"]])
        record = json.loads(raw)
        require(
            (record["status"], record["success"])
            == (row["status"], row["scored_success"]),
            "Outcome drift",
        )
        cohort = "original" if row["coverage_group"] == "original" else "extension"
        trace = trace_counts(record, cohort, c, inference)
        physical = scopes.pop(row["billing_id"], [])
        require(
            physical
            and all(
                (r["actor_id"], r["harness_id"], r["condition"]) == job[:3]
                for r in physical
            ),
            "Mismatched episode billing",
        )
        for axis, label in (
            ("all", "panel"),
            ("condition", c),
            ("harness", h),
            ("harness_condition", h + " / " + c),
            ("acquisition", cohort),
        ):
            panels[axis, label].add(record, physical, trace)
    result = defaultdict(dict)
    for (axis, label), bucket in sorted(panels.items()):
        result[axis][label] = bucket.summary()
    return {
        "extension_including_probes": money(
            groups["extension_primary"] + groups["extension_probes"]
        ),
        "observed": len(hashes),
        "terminal_receipt_set_sha256": journal.digest(hashes),
        "unmatched_primary_scopes": len(scopes),
        "ledger": money(bills),
        "disjoint_spending": {k: money(v) for k, v in sorted(groups.items())},
        "strata": dict(result),
        "inference": {" / ".join(k): v.summary() for k, v in sorted(inference.items())},
    }


def build(study=x.STUDY):
    """Require the independent closure audit and reconcile all denominators before publication."""
    audit = journal.read_json(study / "extension/analysis/extension-report.json")
    require(audit.get("closed") is True, "Run the independent closure audit first")
    result = collect(study)
    require(
        result["observed"] == audit["observed"] == 11520
        and not result["unmatched_primary_scopes"]
        and result["terminal_receipt_set_sha256"]
        == audit["audit"]["terminal_receipt_set_sha256"],
        "The primary snapshot differs from the closure audit",
    )
    for label, source in (
        ("ledger", "all"),
        ("extension_including_probes", "extension"),
    ):
        total = result[label]
        approved = audit["billing"][source]
        require(
            (total["physical"], total["confirmed_usd"], total["held_usd"])
            == (approved["physical"], approved["paid_usd"], approved["held_usd"]),
            "Financial snapshot changed",
        )
    strata = result["strata"]
    for name, n in (("condition", 2880), ("harness", 2880), ("harness_condition", 720)):
        require(
            len(strata[name]) == 11520 // n
            and all(r["episodes"] == n for r in strata[name].values()),
            "Unbalanced comparison",
        )
    for condition, counts in audit["coverage"]["arm"].items():
        arm = strata["condition"][condition]
        require(
            (
                counts["observed"],
                counts["strict"],
                counts["physical"],
                dollars(counts["paid_pico"]),
                dollars(counts["held_pico"]),
            )
            == (
                arm["episodes"],
                arm["strict_passes"],
                arm["payments"]["physical"],
                arm["payments"]["confirmed_usd"],
                arm["payments"]["held_usd"],
            ),
            "Condition totals disagree with the audit",
        )
    panel = strata["all"]["panel"]
    require(
        panel["advisor_calls"]
        == sum(r["lookups"] for r in result["inference"].values()),
        "Predictor exposure mismatch",
    )
    return result


NOTES = [
    "Each harness and condition covers the same nine actors and 80 scenarios. Both user turns must pass. Actor stops remain in the denominator and can shorten a run.",
    "All physical reservations for a primary episode count toward its API spending, including unsuccessful sends and resends. Held amounts are unresolved exposure. The upper bound adds them to confirmed charges. Local compute and electricity are outside the API bill.",
    "Token totals use recorded counts, falling back to saved response usage when available. Missing counts stay unknown. Cached input and reasoning tokens are reported separately and can overlap provider totals.",
    "Request time runs from reservation to the first recorded receipt for settled calls. It includes transport and bookkeeping. Resends have their own distribution. Replaying a saved response creates no new network timing.",
    "Episode time sums retained turn timers. Earlier interrupted work and parked intervals can be absent. The restricted timing subset contains completed episodes without recovery, replay or resend. It is selected and can differ across conditions.",
    "Tool frequencies and hints describe retained traces. A hint is a nonempty feedback message attached to a tool observation. Its presence does not establish that the actor followed it.",
    "Predictor time counts each referenced state once per model and collection period, using the origin timer even when the retained lookup hit the cache. Hit and miss waits describe the client and may overlap queue and inference time. Historical deferred work can appear as cache hits.",
    "Origin timers describe the predictor as instrumented on each device. A state seen in both collection periods contributes once in each period. Total measured predictor time is a sum over these origins. It excludes model loading and states absent from the retained trajectories.",
    "Schedules, providers, queueing and devices changed during collection. Timings describe this deployment. They cannot isolate a causal latency penalty or be added across overlapping workers.",
]


def number(value):
    """Keep missing values distinct from zero in the tables."""
    return "n/a" if value is None else f"{value:.3f}"


def times(stats):
    """Show the median, upper tail and number of observations together."""
    if not stats["n"]:
        return "n/a"
    return f"{number(stats['p50'])} / {number(stats['p95'])} ({stats['n']})"


def render(result):
    """Create compact descriptive tables. JSON includes all counts and timing coverage."""
    strata = result["strata"]
    panel = strata["all"]["panel"]
    extension = result["extension_including_probes"]
    lines = [
        "Variant A operational measurements",
        "==================================",
        "",
        f"The closed panel contains {panel['episodes']:,} primary episodes. The comparisons below include every physical attempt linked to those episodes. Qualification and selected repeats appear only in the spending breakdown.",
        "",
        f"The extension, including its probes, has {extension['physical']:,} physical records, USD {extension['confirmed_usd']} confirmed and USD {extension['held_usd']} held.",
        "",
        "Spending across collection stages",
        "---------------------------------",
        "",
        "| Stage | Physical records | Confirmed USD | Held USD |",
        "|---|---:|---:|---:|",
    ]
    for name, row in result["disjoint_spending"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {row['physical']:,} | {row['confirmed_usd']} | {row['held_usd']} |"
        )
    lines.extend(
        [
            "",
            "Work per primary episode",
            "------------------------",
            "",
            "Each row pools its own episodes. Condition and harness tables reuse the same observations. Token columns show totals across attempts.",
            "",
            "| Group | Episodes | Passes | Actor stops | Sends | Input / output tokens | Both counts known | Confirmed / upper USD per episode | Tools per episode | Hints per episode |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for axis in ("all", "condition", "harness", "harness_condition"):
        for name, r in strata[axis].items():
            p = r["payments"]
            lo, hi = r["usd_per_episode_bounds"]
            lines.append(
                f"| {name} | {r['episodes']:,} | {r['strict_passes']:,} | {r['actor_stops']:,} | {p['physical']:,} | {p['known_input_tokens']:,} / {p['known_output_tokens']:,} | {p['requests_with_token_counts']:,} | {lo:.6f} / {hi:.6f} | {number(r['tools_per_episode'])} | {number(r['hints_per_episode'])} |"
            )
    lines.extend(
        [
            "",
            "Actor timings and recovery",
            "--------------------------",
            "",
            "Times are median / p95 seconds followed by the number of observations. Replay counts refer to saved API responses. Recovery counts include episodes with an interruption, replay or resend.",
            "",
            "| Group | First send | Resend | Retained turn sum | Restricted completed subset | Episodes with recovery | API replays |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for axis in ("all", "condition", "harness"):
        for name, r in strata[axis].items():
            p = r["payments"]
            lines.append(
                f"| {name} | {times(p['settled_first_send_seconds'])} | {times(p['settled_resend_seconds'])} | {times(r['retained_turn_sum_seconds'])} | {times(r['completed_no_recovery_replay_or_resend_seconds'])} | {r['episodes_with_any_recovery_replay_or_resend']:,} | {p['cached_response_replays']:,} |"
            )
    lines.extend(
        [
            "",
            "TCIN by model, collection period and device",
            "------------------------------------------",
            "",
            "Origin timing uses distinct states. Client wait uses lookup events. Times are median / p95 seconds (count).",
            "",
            "| Group | Lookups | Hints | Cache hits | Origin prediction | Miss wait | Hit wait | Miss queue |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, r in result["inference"].items():
        lines.append(
            f"| {name} | {r['lookups']:,} | {r['visible_hints']:,} | {r['cache_hits']:,} | {times(r['origin_predictor_seconds'])} | {times(r['miss_wait_seconds'])} | {times(r['hit_wait_seconds'])} | {times(r['miss_queue_seconds'])} |"
        )
    lines.extend(
        [
            "",
            "Tool use and feedback",
            "---------------------",
            "",
            "| Group | Advisor lookups | Hints | Episodes with hints | Hint share of lookups |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    columns = {**strata["condition"], **strata["harness"]}
    for name, r in columns.items():
        lines.append(
            f"| {name} | {r['advisor_calls']:,} | {r['feedback_messages']:,} | {r['episodes_with_hint']:,} | {number(r['hint_share_of_lookups'])} |"
        )
    lines.extend(
        [
            "",
            "The first four breakdowns group tool uses by condition. The remaining four group the same events by harness.",
            "",
            "| Recorded tool | Uses | " + " | ".join(columns) + " |",
            "|---|---:|" + "---:|" * len(columns),
        ]
    )
    for name, n in sorted(panel["tools"].items(), key=lambda item: (-item[1], item[0])):
        values = " | ".join(f"{r['tools'].get(name, 0):,}" for r in columns.values())
        lines.append(f"| {name} | {n:,} | {values} |")
    lines.extend(
        [
            "",
            "Interpretation",
            "--------------",
            "",
            *("- " + note for note in NOTES),
            "",
        ]
    )
    return "\n".join(lines)


def main():
    """Publish aggregates only after all closure checks pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=x.STUDY)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.study)
    args.output.mkdir(parents=True, exist_ok=True)
    journal.save(args.output / "extension-operations.json", {**result, "notes": NOTES})
    journal.atomic_write(args.output / "extension-operations.md", render(result))
    print(json.dumps({"observed": result["observed"], "ledger": result["ledger"]}))


if __name__ == "__main__":
    main()
