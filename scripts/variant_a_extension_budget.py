"""Estimate additional traffic from the sealed first-pass ledger, without provider calls."""

import argparse
import json
import math
from collections import Counter, defaultdict
from statistics import mean

from testing.bench import variant_a_extension as x

# The adapted Claude loop uses Chat and serializes an explicit cross-turn transcript.
# Measured proxy ratio on 106 fixed decisions. Provider tokenizers and behavior can differ.
CLAUDE_INPUT_FACTOR = 160190 / 138868
CUT = 19667


def profiles(db):
    """Impute missing usage at the mean of observed sends in the same source cell."""
    rows = db.execute(
        """SELECT phase,actor_id,harness_id,condition,count(*) AS n,
        avg(input_tokens) AS inp,avg(output_tokens) AS outp FROM paid_requests
        WHERE id<=? GROUP BY 1,2,3,4""",
        (CUT,),
    )
    table = {}
    qual = Counter()
    for phase, a, h, c, n, i, o in rows:
        x.require(i and o, "Missing source cell usage")
        if phase == "qualification":
            qual[h] += n
        else:
            table[a, h, c] = (n, n * i, n * o)
    x.require(
        len(table) == 45
        and sum(v[0] for v in table.values()) == 19594
        and sum(qual.values()) == 73,
        "Unexpected source traffic",
    )
    # Five original actors plus the DeepSeek route qualification on each harness.
    probes = {
        h: tuple(
            r / 6
            for r in db.execute(
                """SELECT count(*),count(*)*avg(input_tokens),
        count(*)*avg(output_tokens) FROM paid_requests WHERE id<=? AND
        phase='qualification' AND harness_id=?""",
                (CUT, h),
            ).fetchone()
        )
        for h in qual
    }
    return table, probes


def estimate(table, probes, actors, a, h, c, *, factor=CLAUDE_INPUT_FACTOR):
    """Price full input at published rates. Do not assume prompt cache hits."""
    harnesses = ("native", "langgraph") if h == x.CLAUDE else (h,)
    if c == "qualification":
        source = [probes[k] for k in harnesses]
        count = 1
    else:
        cond = ("harrier-0.6b", "qwen3-8b") if c == x.FOUR else (c,)
        names = {k[0] for k in table}
        source = [
            v
            for (m, k, t), v in table.items()
            if (m == a or a not in names) and k in harnesses and t in cond
        ]
        count = 80
    calls, inp, out = map(mean, zip(*source))
    if h == x.CLAUDE:
        inp *= factor
    rates = actors[a]
    cost = (
        inp * rates["input_usd_per_million"] + out * rates["output_usd_per_million"]
    ) / 1e6
    return Counter(
        episodes=count, requests=calls, input_tokens=inp, output_tokens=out, usd=cost
    )


def forecast(d, db):
    """Return disjoint totals plus explicitly overlapping marginal views."""
    table, qual = profiles(db)
    actors = {a["id"]: a for a in d["config"]["actors"]}
    sums = defaultdict(Counter)
    rows = []
    for a, h, c in x.cells(d):
        group = x.group(d, a, h, c)
        if group == "original":
            continue
        p = estimate(table, qual, actors, a, h, c)
        rows.append(dict(actor=a, harness=h, condition=c, group=group, **p))
        for name in (
            group,
            a,
            h,
            c,
            "ordinary",
            "all",
            "old_actors" if a in d["original_actors"] else "new_actors",
        ):
            sums[name].update(p)
        for f in (1, 2):
            sums[f"claude_factor_{f}"].update(
                estimate(table, qual, actors, a, h, c, factor=f)
            )
    for a, h in x.probes(d):
        p = estimate(table, qual, actors, a, h, "qualification")
        sums["qualification"].update(p)
        sums["all"].update(p)
    for p in sums.values():
        p["input_per_request"] = p["input_tokens"] / p["requests"]
        p["output_per_request"] = p["output_tokens"] / p["requests"]
    prefix = d["amendment"]["financial_prefix"]
    x.require(x.history.prefix(db, prefix) == prefix, "Historical charges changed")
    old = db.execute(
        """SELECT sum(coalesce(cost_pico,0)),sum(CASE WHEN status IN
        ('settled','rejected') THEN 0 ELSE max(reserved_pico-coalesce(cost_pico,0),0) END)
        FROM paid_requests WHERE id<=?""",
        (prefix["requests"],),
    ).fetchone()
    spent, held = [v / 1e12 for v in old]
    total = sums["all"]["usd"]
    x.require(
        sums["ordinary"]["episodes"] == 7920
        and sums["qualification"]["episodes"] == 21,
        "Coverage mismatch",
    )
    full = [estimate(table, qual, actors, *cell) for cell in x.cells(d)]
    extra_cases = {
        n: {
            "episodes": 144 * n,
            "requests": sum(p["requests"] for p in full) * n / 80,
            "usd": sum(p["usd"] for p in full) * n / 80,
        }
        for n in (8, 12, 16)
    }
    return {
        "design": x.journal.digest(d),
        "claude_input_factor": CLAUDE_INPUT_FACTOR,
        "optional_extra_cases": extra_cases,
        "previous_spend": spent,
        "previous_hold": held,
        "remaining_operating": 36 - spent - held,
        "combined_spend": spent + total,
        "combined_exposure": spent + held + total,
        "stress_125pct": total * 1.25,
        "optional_repeat_rough_usd": sums["ordinary"]["usd"]
        * 1.412935792
        / 7.001791227504,
        "totals": dict(sums),
        "cells": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=x.Path)
    args = parser.parse_args()
    with x.history.db(x.history.child_of(x.STUDY) / x.history.LEDGER) as db:
        report = forecast(x.design(), db)
    if args.output:
        x.journal.save(args.output, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"totals", "cells"}}, indent=2
        )
    )
    for name, p in report["totals"].items():
        print(
            name,
            p["episodes"],
            math.ceil(p["requests"]),
            round(p["input_per_request"]),
            round(p["output_per_request"]),
            round(p["usd"], 5),
        )


def next_block(study, d, jobs):
    """Apply the registered 25% margin to remaining cells before admitting a block."""
    from scripts.variant_a_collection import charges

    with x.history.db(x.history.child_of(study) / x.history.LEDGER) as source:
        table, qual = profiles(source)
    actors = {a["id"]: a for a in d["config"]["actors"]}
    from scripts import variant_a_glm_transition as glm

    if glm.active(study) and (
        (study / "extension" / glm.FINAL_MARKER).exists()
        or any(j[0] == glm.ACTOR and j[3] != glm.FIRST for j in jobs)
    ):
        actors[glm.ACTOR] = glm.quote()
    with x.history.db(study / x.history.LEDGER) as db:
        billing = charges(db)
        funds = x.history.finance(db)["remaining_pico"] / 1e12
    observed = defaultdict(lambda: defaultdict(list))
    with x.store._database(study, readonly=True) as db:
        for r in db.execute(
            "SELECT * FROM combined_panel WHERE coverage_group<>'original' AND status IN ('completed','actor_failure')"
        ):
            money = billing[r["billing_id"]]
            observed[r["actor"], r["harness"], r["condition"]][r["block"]].append(
                money["paid"] / 1e12
            )
    required = 0
    for cell, count in Counter(j[:3] for j in jobs).items():
        price = estimate(table, qual, actors, *cell)["usd"] / 80
        seen = observed[cell]
        if seen:
            price = max(
                price,
                mean(seen[max(seen)]),
                mean(v for vs in seen.values() for v in vs),
            )
        required += price * count
    allowance = required * d["config"]["forecast_margin"]
    return {
        "estimated_usd": required,
        "with_margin_usd": allowance,
        "available_usd": funds,
        "admit": allowance <= funds,
    }


if __name__ == "__main__":
    main()
