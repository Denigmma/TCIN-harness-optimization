"""Read a stationary block-one copy and compare cost scenarios, without scoring.

Run with --study pointing to an extracted private archive or a stopped study.
The JSON is descriptive only. It cannot authorize an expense or change a route.
"""

import argparse
import hashlib
import itertools
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "testing/bench/manifests/variant-a-v1.json"
ACTOR = "deepseek/deepseek-v4.1-flash"
OLD, NEW = "baidu/fp8", "coreweave/fp8"
PICO = 10**12
LIMIT = 36
# Endpoint quotes already include the advertised discount. The registered
# maximum for unresolved Baidu requests remains higher than its posted price.
PRICES = {
    OLD: {"input": 0.0504, "cached": 0.001008, "output": 0.2016, "hold": 0.316416},
    NEW: {"input": 0.13, "cached": 0.002, "output": 0.59, "hold": 0.13722112},
}
HELD = {
    "quarantined_429",
    "quarantined_price_refusal",
    "quarantined_undelivered_504",
    "quarantined_undelivered_responses",
}


def require(ok, reason):
    """Report only fixed, public diagnostics even on malformed private input."""
    if not ok:
        raise ValueError(reason)


def database(path):
    """Open a quiescent copy without creating SQLite sidecars or replaying WAL."""
    require(path.is_file(), "Missing database")
    for suffix in ("-wal", "-journal"):
        extra = path.with_name(path.name + suffix)
        require(
            not extra.exists() or not extra.stat().st_size,
            "Use a consolidated, stopped SQLite snapshot",
        )
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def digest(obj):
    wire = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode()).hexdigest()


def check_prefix(root, plan):
    """Match every final indexed job to the exact receipt bytes. Never parse answers or grades."""
    cfg = plan["config"]
    require(
        len(plan["blocks"]) == 8
        and plan["jobs_per_block"] == 450
        and cfg["limits"]["ordinary_usd"] == LIMIT
        and cfg["limits"]["qualification_usd"] == 1
        and cfg["limits"]["max_output_tokens"] == 1536,
        "Unexpected registered protocol",
    )
    require(
        json.loads((root / "protocol/main.json").read_bytes())["design"]
        == digest(plan),
        "Different design",
    )
    expected = set(
        itertools.product(
            [a["id"] for a in cfg["actors"]],
            [h["id"] for h in cfg["harnesses"]],
            cfg["conditions"],
            plan["blocks"][0],
        )
    )
    require(len(expected) == 450, "Expected 450 unique jobs")
    scopes = set()
    with closing(database(root / "outcomes.sqlite3")) as db:
        for actor, harness, arm, case, status, relative, sha in db.execute(
            "SELECT actor,harness,condition,case_id,status,receipt_path,receipt_sha256 FROM episodes"
        ):
            job = (actor, harness, arm, case)
            require(
                job in expected and status in {"completed", "actor_failure"},
                "Incomplete or out-of-block episode",
            )
            expected.remove(job)
            path = Path(
                "arms",
                actor.replace("/", "--"),
                harness,
                arm,
                "receipts",
                case + ".json",
            )
            require(relative == path.as_posix(), "Unexpected indexed receipt")
            with (root / path).open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest() == sha,
                    "Changed receipt",
                )
            scopes.add("variant-a-v1/ordinary/" + "/".join(job))
    require(not expected, "Missing final receipts")
    return scopes


def tokens(row):
    """Missing cache telemetry gives no assumed savings. Both API shapes are supported."""
    usage = json.loads(row["usage_json"] or "{}")
    n = row["input_tokens"]
    m = row["output_tokens"]
    if n is None:
        n = usage.get("input_tokens", usage.get("prompt_tokens"))
    if m is None:
        m = usage.get("output_tokens", usage.get("completion_tokens"))
    cached = next(
        (
            info["cached_tokens"]
            for key in ("input_tokens_details", "prompt_tokens_details")
            if isinstance(info := usage.get(key), dict)
            and info.get("cached_tokens") is not None
        ),
        None,
    )
    require(
        all(type(v) is int and v >= 0 for v in (n, m, cached or 0))
        and (cached or 0) <= n,
        "Invalid or incomplete DeepSeek token counts",
    )
    return Counter(
        input_tokens=n,
        output_tokens=m,
        cached_tokens=cached or 0,
        missing_cache=int(cached is None),
    )


def rows_by_group(root, scopes):
    """Count physical requests once, including replacements and the shared control."""
    groups = {
        name: Counter()
        for name in (
            "ordinary_deepseek",
            "ordinary_other",
            "qualification_original",
            "qualification_candidate",
            "probe_reference",
            "after_2263",
            "from_2263",
        )
    }
    seen = set()
    with closing(database(root / "billing.sqlite3")) as db:
        for r in db.execute("""SELECT id,episode_id,actor_id,harness_id,condition,phase,status,route_tag,
            error_code,cost_pico,reserved_pico,input_tokens,output_tokens,usage_json
            FROM paid_requests ORDER BY id"""):
            ordinary = r["phase"] == "ordinary"
            deep = r["actor_id"] == ACTOR
            probe = r["episode_id"].rsplit("/", 1)[-1].startswith("provider-check-")
            require(
                ordinary or r["phase"] == "qualification", "Unexpected billing phase"
            )
            if ordinary:
                job = "/".join(
                    (
                        r["actor_id"],
                        r["harness_id"],
                        r["condition"],
                        r["episode_id"].rsplit("/", 1)[-1],
                    )
                )
                require(
                    r["episode_id"] in scopes
                    and r["episode_id"] == "variant-a-v1/ordinary/" + job,
                    "Ordinary billing outside block one",
                )
                seen.add(r["episode_id"])
                key = "ordinary_deepseek" if deep else "ordinary_other"
            else:
                key = "qualification_candidate" if probe else "qualification_original"
            if probe:
                require(deep and r["route_tag"] == NEW, "Unexpected candidate route")
            elif deep:
                require(r["route_tag"] == OLD, "Block one must use Baidu")
            status = r["status"]
            require(
                status in HELD | {"settled", "rejected"},
                "Resolve outstanding financial ambiguity first",
            )
            paid = r["cost_pico"] or 0
            held = max(0, r["reserved_pico"] - paid) if status in HELD else 0
            require(
                paid >= 0
                and r["reserved_pico"] >= 0
                and (status in HELD or r["cost_pico"] is not None),
                "Missing or negative charge",
            )
            rate = status == "quarantined_429" or (
                status == "rejected"
                and r["error_code"]
                in {"http_429", "http_429_charged", "http_429_generation_observed"}
            )
            counts = Counter(
                physical=1,
                settled=int(status == "settled"),
                refusals=int(rate),
                paid=paid,
                held=held,
                rate_hold=held if rate else 0,
            )
            if deep and status == "settled":
                counts.update(tokens(r))
            groups[key].update(counts)
            if deep and ordinary:
                if r["id"] >= 2263:
                    groups["from_2263"].update(counts)
                if r["id"] > 2263:
                    groups["after_2263"].update(counts)
            elif deep and not probe:
                groups["probe_reference"].update(counts)
    require(seen == scopes, "Missing ordinary billing scopes")
    require(
        groups["ordinary_deepseek"]["settled"] and groups["probe_reference"]["settled"],
        "Missing DeepSeek workload or stock reference",
    )
    return groups


def reprice(group, route, cache):
    prices = PRICES[route]
    cached = group["cached_tokens"] if cache else 0
    return (
        (group["input_tokens"] - cached) * prices["input"]
        + cached * prices["cached"]
        + group["output_tokens"] * prices["output"]
    ) / 1e6


def summarize(group):
    return {
        **{
            k: group[k]
            for k in (
                "physical",
                "settled",
                "refusals",
                "input_tokens",
                "cached_tokens",
                "output_tokens",
                "missing_cache",
            )
        },
        "refusal_fraction": group["refusals"] / group["physical"]
        if group["physical"]
        else None,
        "confirmed_usd": group["paid"] / PICO,
        "held_usd": group["held"] / PICO,
        "held_429_usd": group["rate_hold"] / PICO,
    }


def interval(group):
    """Descriptive Wilson interval if individual attempts were independent."""
    n = group["physical"]
    if not n:
        return None
    p, z = group["refusals"] / n, 1.96
    center = p + z * z / (2 * n)
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return [
        max(0, (center - radius) / (1 + z * z / n)),
        min(1, (center + radius) / (1 + z * z / n)),
    ]


def scenario(groups, paid, held, route, cache, load, rates):
    """Invert the expected occupancy inequality. This is not the registered admission rule."""
    ds, other = groups["ordinary_deepseek"], groups["ordinary_other"]
    blocks = 7 * load
    fees = (
        reprice(groups["probe_reference"], NEW, cache)
        if route == NEW and not groups["qualification_candidate"]["physical"]
        else 0
    )
    parts = {
        "additional_probe_estimate_usd": fees,
        "future_other_confirmed_estimate_usd": blocks * other["paid"] / PICO,
        "future_other_holds_usd": blocks * other["held"] / PICO,
        "future_deepseek_settled_estimate_usd": blocks * reprice(ds, route, cache),
        "future_deepseek_non429_holds_usd": blocks
        * (ds["held"] - ds["rate_hold"])
        / PICO,
    }
    predicted_paid = (
        paid / PICO
        + fees
        + parts["future_other_confirmed_estimate_usd"]
        + parts["future_deepseek_settled_estimate_usd"]
    )
    predicted_held = (
        held / PICO
        + parts["future_other_holds_usd"]
        + parts["future_deepseek_non429_holds_usd"]
    )
    fixed = predicted_paid + predicted_held
    n = blocks * ds["settled"]
    factor = n * PRICES[route]["hold"]
    slack = LIMIT - fixed
    outcomes = []
    for label, p in rates.items():
        if p is None or p >= 1:
            continue
        retries = n * p / (1 - p)
        extra = retries * PRICES[route]["hold"]
        outcomes.append(
            {
                "rate_source": label,
                "p": p,
                "additional_429s": retries,
                "future_deepseek_429_holds_usd": extra,
                "total_expected_holds_usd": predicted_held + extra,
                "total_expected_occupancy_usd": fixed + extra,
                "margin_to_36_usd": slack - extra,
            }
        )
    return dict(
        route=route,
        cache="repeat_observed" if cache else "none",
        load_multiplier=load,
        projected_settled_deepseek=n,
        total_expected_payments_usd=predicted_paid,
        **parts,
        critical_refusal_fraction=slack / (slack + factor) if slack >= 0 else None,
        scenarios=outcomes,
    )


def build(root):
    """Return only aggregate technical metadata and monetary scenarios."""
    root = Path(root)
    plan = json.loads(PLAN.read_bytes())
    groups = rows_by_group(root, check_prefix(root, plan))
    actual = {
        k: summarize(groups[k])
        for k in (
            "ordinary_deepseek",
            "ordinary_other",
            "qualification_original",
            "qualification_candidate",
        )
    }
    # Historical cut windows and the qualification proxy overlap the four real groups.
    paid = sum(groups[k]["paid"] for k in actual)
    held = sum(groups[k]["held"] for k in actual)
    # Only DeepSeek is repriced. Do not suggest incomplete cross-actor token totals.
    for name in ("ordinary_other", "qualification_original"):
        for key in ("input_tokens", "output_tokens", "cached_tokens", "missing_cache"):
            actual[name].pop(key)
    q = (
        sum(
            groups[k]["paid"] + groups[k]["held"]
            for k in actual
            if k.startswith("qualification_")
        )
        / PICO
    )
    windows = {
        k: {**summarize(groups[k]), "wilson95_if_independent": interval(groups[k])}
        for k in ("ordinary_deepseek", "after_2263", "from_2263")
    }
    rates = {f"fixed_{n}pct": n / 100 for n in (0, 1, 3, 5)}
    rates.update({k: v["refusal_fraction"] for k, v in windows.items()})
    return {
        "advisory_only": True,
        "design_sha256": digest(plan),
        "verified_final_receipts": 450,
        "remaining_blocks": 7,
        "price_source": {
            "url": "https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash/endpoints",
            "observed_utc": "2026-12-04T13:17:13.794960Z",
            "snapshot_sha256": "045d862e622d459a168012dd8e535f2fc3681f99cc7184c9323e86e9b9776c9e",
            "rates_usd_per_million_and_hold_usd_per_unresolved_request": PRICES,
        },
        "actual": actual,
        "confirmed_usd": paid / PICO,
        "held_usd": held / PICO,
        "remaining_to_36_usd": (LIMIT * PICO - paid - held) / PICO,
        "remaining_qualification_usd": 1 - q,
        "candidate_one_full_hold_usd": PRICES[NEW]["hold"],
        "candidate_observed_in_ledger": bool(
            groups["qualification_candidate"]["physical"]
        ),
        "probe_reference": summarize(groups["probe_reference"]),
        "deepseek_rate_windows": windows,
        "assumptions": [
            "The four actual groups are disjoint. The reference and windows are subsets. All historical holds stay booked once.",
            "The whole window includes every physical DeepSeek ordinary request. after_2263 excludes 2263 and from_2263 includes it. Rates count identified 429s and closed gateway 429s.",
            "Each future block repeats first-block settled DeepSeek token volume and counts, other actors' actual spend and holds, and DeepSeek non-rate holds. The 1.2 multiplier scales all future ordinary traffic.",
            "Expected new refusals equal required settled calls times p/(1-p). Each carries the entire route hold. Unknown history is never assigned zero cost. Other new incidents and changing prices are not modelled.",
            "The same assumed p is applied to either route. CoreWeave reliability and cache transfer are unmeasured. Missing cache fields get no savings. Wilson intervals assume independent attempts. Clusters and case difficulty can widen uncertainty.",
            "Before a candidate trial its fee proxy reprices successful original DeepSeek technical calls once. After any trial reservation only observed trial amounts are counted. A partial trial has no estimate for unfinished work and does not authorize a switch.",
            "The $1 qualification allowance is inside $36. A trial refusal can add a full hold. The critical fraction is an expectation at $36, null if already infeasible at p=0. It omits per-send headroom and the registered block margin. Dispatch can stop earlier.",
        ],
        "projections": [
            scenario(groups, paid, held, route, cache, load, rates)
            for route, cache, load in itertools.product(PRICES, (True, False), (1, 1.2))
        ],
    }


def main():
    """Write safe JSON to stdout. Never echo an input record on error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.study), indent=2, allow_nan=False))
    except (
        OSError,
        sqlite3.Error,
        TypeError,
        KeyError,
        ValueError,
        OverflowError,
        AttributeError,
    ):
        parser.exit(
            2,
            '{"error":"Expected a stopped, complete, consistent block-one copy with no unresolved charges outside quarantine."}\n',
        )


if __name__ == "__main__":
    main()
