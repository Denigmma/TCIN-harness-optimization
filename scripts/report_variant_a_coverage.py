"""Describe the fixed four-actor first-block panel during the recorded Baidu price hold."""

import argparse
import itertools
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tcin_harness import paid_price_refusal as price
from testing.bench import journal
from testing.bench import variant_a_report as report
from testing.bench import variant_a_timeout_report as timeouts
from testing.bench.run_v2 import DATA, corpus
from testing.bench.v2_grader import grade
from testing.bench.variant_a_design import STUDY, ordered_jobs, plan
from testing.bench.variant_a_runner import episode_key


def price_reason(study):
    """Require the pinned, documented price refusal and retain only public quote fields."""
    path = (study / "billing.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(path, uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        proof = price.hold(db, price.ACTOR)
        if not proof:
            raise ValueError(
                "The fixed supplementary panel requires the recorded Baidu price hold"
            )
        row = db.execute(
            "SELECT * FROM paid_requests WHERE id=?", (proof["source_request_id"],)
        ).fetchone()
        if not row or not price.isolated(db, row):
            raise ValueError("Missing independently verified price-refusal evidence")
    return {
        k: proof[k]
        for k in (
            "actor_id",
            "registered_tag",
            "source_url",
            "checked_at",
            "input_usd_per_million",
            "output_usd_per_million",
            "input_cap_usd_per_million",
            "output_cap_usd_per_million",
        )
    }


def _spend(rows):
    paid, open_reserve = report.financial_amounts(rows)
    return {
        "physical_requests": len(rows),
        "retries": sum(r["ordinal"] < 0 for r in rows),
        "cached_replays": sum(r["replay_events"] for r in rows),
        "open_reserve_usd": open_reserve / report.PICO,
        "cost_usd_bounds": [paid / report.PICO, (paid + open_reserve) / report.PICO],
    }


def _receipt(study, job):
    return report.arm_path(study, *job[:3]) / (job[3] + ".json")


def _coverage(study, jobs):
    states = Counter()
    digests = {}
    for job in jobs:
        path = _receipt(study, job)
        if not path.is_file():
            states["missing"] += 1
            continue
        receipt = report.read(path)
        state = receipt["status"]
        if receipt["id"] != job[-1] or state not in report.STATUS - {"missing"}:
            raise ValueError("Unexpected receipt identity or state")
        if state in report.KNOWN:
            digests[job] = journal.digest(receipt)
        else:
            states[state] += 1
    return {
        "expected": len(jobs),
        "known": len(digests),
        "pending": dict(states),
    }, digests


def _checked_scores(study, design, digests):
    manifest, worlds, contracts = corpus(DATA)
    if manifest["sha256"] != design["cases_sha256"]:
        raise ValueError("Benchmark differs from the frozen design")
    verdicts, turns = {}, {}
    for job, digest in digests.items():
        case = job[-1]
        r = report.read(_receipt(study, job))
        if journal.digest(r) != digest:
            raise ValueError("A selected terminal receipt changed during the audit")
        verdicts[job] = report.outcome(r, case)
        checked = []
        for index, turn in enumerate(r["turns"]):
            if turn["status"] != "completed":
                continue
            result = grade(
                worlds[case],
                contracts[case]["turns"],
                index,
                turn["state"],
                turn["answer"] or "",
                turn["trace"],
            )
            if result != turn["grade"]:
                raise ValueError("A stored turn grade differs from the frozen grader")
            checked.append(result["success"])
        turns[job] = {"completed_grades": checked}
    return verdicts, turns


def build(study):
    """Withhold every success measure until all 360 outcomes are known on the same cases."""
    study = Path(study)
    design = plan()
    digest = journal.digest(design)
    if journal.read_json(study / "protocol/main.json")["design"] != digest:
        raise ValueError("The local registration differs from the original frozen plan")
    exclusion = price_reason(study)
    cases = design["blocks"][0]
    jobs = ordered_jobs(design, 1)
    included = [j for j in jobs if j[0] != price.ACTOR]
    excluded = [j for j in jobs if j[0] == price.ACTOR]
    cells = sorted({j[:3] for j in included})
    if (
        len(cases) != 10
        or len({c.rsplit("-", 1)[0] for c in cases}) != 10
        or len(excluded) != 90
        or len(cells) != 36
        or len(included) != 360
        or len({j[0] for j in included}) != 4
        or len({j[1] for j in included}) != 3
        or set(included) != {(*cell, c) for cell, c in itertools.product(cells, cases)}
        or sum(cell[2] == "silence" for cell in cells) != 12
    ):
        raise ValueError("Expected the original five-actor, ten-family first block")
    coverage, known = _coverage(study, included)
    outside, _ = _coverage(study, excluded)
    rows, present = report.billing(study)
    if not present:
        raise ValueError("The ordinary billing ledger is required")
    membership = {episode_key("ordinary", *j): j for j in jobs}
    grouped = defaultdict(list)
    charges = defaultdict(list)
    for row in rows:
        job = membership.get(row["episode_id"])
        if row["phase"] == "qualification":
            grouped["qualification"].append(row)
        elif row["phase"] == "ordinary" and job is None:
            if row["episode_id"].rsplit("/", 1)[-1] in cases:
                raise ValueError("First-block charge has no matching registered job")
            grouped["later_blocks"].append(row)
        elif row["phase"] == "ordinary" and job[:3] == (
            row["actor_id"],
            row["harness_id"],
            row["condition"],
        ):
            grouped["excluded" if job[0] == price.ACTOR else "supplementary"].append(
                row
            )
            charges[job[:3]].append(row)
        else:
            raise ValueError("Inconsistent billing scope")
    result = {
        "scope": "supplementary_descriptive_block_1",
        "generated_utc": datetime.now(UTC).isoformat(),
        "selection_rule": "During execution the recorded public price exceeded the registered cap. Exclude the entire pinned Baidu actor and retain all first-block cases of the four other actors.",
        "release_rule": "The supplementary panel requires 360 terminal outcomes. The registered first block requires all 450 outcomes in the separate main report.",
        "cost_rule": "Each physical request counts once. Bounds span confirmed charges through confirmed charges plus outstanding reserves.",
        "design_sha256": digest,
        "price_exclusion": exclusion,
        "cases": cases,
        "included_actors": sorted({j[0] for j in included}),
        "coverage": {
            "supplementary": coverage,
            "excluded": outside,
            "full_registered_known": coverage["known"] + outside["known"],
            "full_registered_expected": 450,
        },
        "api_cost": {
            k: _spend(grouped[k])
            for k in ("supplementary", "excluded", "later_blocks", "qualification")
        },
        "quality_status": "withheld_until_360",
        "arms": [],
        "contrasts": [],
    }
    if len(known) != 360:
        return result
    verdicts, turns = _checked_scores(study, design, known)
    affected = timeouts.affected_turns(grouped["supplementary"])
    for cell in cells:
        actor, harness, condition = cell
        identity = {"actor": actor, "harness": harness, "condition": condition}
        result["arms"].append(
            {
                **identity,
                "n": len(cases),
                "passed": sum(verdicts[*cell, c] for c in cases),
                "api_cost": _spend(charges[cell]),
            }
        )
        if condition == "silence":
            continue
        control = actor, harness, "silence"
        bounds = report.paired_actor_cost(set(cases), charges[control], charges[cell])
        if bounds is None:
            raise ValueError("Missing ordinary API receipts for a completed pair")
        result["contrasts"].append(
            {
                **identity,
                "control": "silence",
                **report.contrast(
                    [(c, verdicts[*control, c], verdicts[*cell, c]) for c in cases]
                ),
                "actor_cost": bounds,
                "timeout_sensitivity": timeouts.sensitivity(
                    cases,
                    (control, cell),
                    verdicts,
                    turns,
                    affected,
                    ledger_present=True,
                ),
            }
        )
    result["interval_method"] = (
        "Descriptive paired bootstrap over 10 task families, 2000 draws, seed 1701, unadjusted 95% intervals."
    )
    result["quality_status"] = "supplementary_descriptive_only"
    return result


def _bounds(values, scale=1):
    return (
        "["
        + ", ".join(
            f"{x * scale:.6f}" if scale == 1 else f"{x * scale:+.1f}" for x in values
        )
        + "]"
    )


def render(data):
    """Render coverage first and give each control arm a single row in the score table."""
    p = data["price_exclusion"]
    c = data["coverage"]
    stamp = datetime.fromtimestamp(p["checked_at"], UTC).isoformat()
    lines = [
        "# Supplementary descriptive panel, first block",
        "",
        f"Generated {data['generated_utc']}.",
        "",
        "## Why this panel exists",
        "",
        (
            f"The registered block covers 450 episodes across five actors. {c['full_registered_known']} outcomes are known. "
            "The main study report requires the complete registered block for its primary comparison. "
            "This additional panel was specified during execution after a route price change."
        ),
        "",
        (
            f"The sole exclusion is {p['actor_id']} on {p['registered_tag']}. On {stamp} the public input/output prices were "
            f"USD {p['input_usd_per_million']} and USD {p['output_usd_per_million']} per million tokens. "
            f"The registered caps were USD {p['input_cap_usd_per_million']} and USD {p['output_cap_usd_per_million']}. "
            f"The rule applies to every outcome of this actor, including completed cases. [Recorded route source]({p['source_url']})"
        ),
        "",
        "## Coverage and API expenditure",
        "",
        (
            "The four included actors use the same ten first-block cases, three harnesses and three conditions. "
            "Each physical request counts once, including retries. The lower bound sums confirmed charges. "
            "The upper bound adds outstanding reserves. Cache replays reuse earlier responses."
        ),
        "",
        "| Group | Known / planned | Physical requests | Retry requests | Cache replays | API cost bounds, USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group, m in data["api_cost"].items():
        n = (
            f"{c[group]['known']} / {c[group]['expected']}"
            if group in c
            else "separate"
        )
        lines.append(
            f"| {group.replace('_', ' ')} | {n} | {m['physical_requests']} | {m['retries']} | {m['cached_replays']} | {_bounds(m['cost_usd_bounds'])} |"
        )
    for group in ("supplementary", "excluded"):
        if c[group]["pending"]:
            details = ", ".join(
                f"{k} {v}" for k, v in sorted(c[group]["pending"].items())
            )
            lines.extend(["", f"Open episodes in {group} group include {details}."])
    if data["quality_status"] != "supplementary_descriptive_only":
        return "\n".join(
            [
                *lines,
                "",
                "All quality comparisons are withheld until all 360 supplementary outcomes are known.",
                "",
            ]
        )
    lines.extend(
        [
            "",
            "## Matched outcomes",
            "",
            (
                "The grader checks both turns. Terminal actor failures count as failed episodes. Each silence arm serves both "
                "advisor comparisons on its ten cases and appears once in the arm totals."
            ),
            "",
            "| Actor | Harness | Condition | Passed / 10 | Total API cost bounds, USD |",
            "| --- | --- | --- | ---: | ---: |",
        ]
    )
    for r in data["arms"]:
        lines.append(
            f"| {r['actor']} | {r['harness']} | {r['condition']} | {r['passed']} | {_bounds(r['api_cost']['cost_usd_bounds'])} |"
        )
    lines.extend(
        [
            "",
            "## Descriptive paired differences",
            "",
            (
                "Rescue means only the advised episode passed. Harm means only the control passed. Ties combine shared passes and failures. "
                "Differences use advised minus silence. The descriptive 95% intervals resample ten task families in pairs "
                "with 2,000 draws and seed 1701. The 24 intervals are unadjusted and each family has one case."
            ),
            "",
            "| Actor | Harness | Advisor | Rescue / harm / tie | Change, pp | Family interval, pp | Extra API USD per case, bounds |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in data["contrasts"]:
        lines.append(
            f"| {r['actor']} | {r['harness']} | {r['condition']} | {r['rescued']} / {r['harmed']} / {r['tied']} | "
            f"{100 * r['delta']:+.1f} | {_bounds(r['family_ci95'], 100)} | {_bounds(r['actor_cost']['incremental_usd_per_case_bounds'])} |"
        )
    lines.extend(
        [
            "",
            "## Sensitivity to undelivered 504 responses",
            "",
            (
                "The main paired rows score delivered answers. The service estimate counts an affected episode as failed. "
                "First-answer bounds vary unavailable original grades where earlier turns still allowed success. "
                "These bounds describe missing outcomes. The table lists affected comparisons only."
            ),
        ]
    )
    affected = [
        r
        for r in data["contrasts"]
        if r["timeout_sensitivity"]["affected_unique_cases"]
    ]
    if affected:
        lines.extend(
            [
                "",
                "| Actor | Harness | Advisor | Affected cases | Service change, pp | First-answer bounds, pp |",
                "| --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
    else:
        lines.extend(["", "The billing records contain zero affected comparisons."])
    for r in affected:
        s = r["timeout_sensitivity"]
        lines.append(
            f"| {r['actor']} | {r['harness']} | {r['condition']} | {s['affected_unique_cases']} | "
            f"{100 * s['delta_counting_undelivered_as_failed']:+.1f} | {_bounds(s['unknown_first_answer_delta_bounds'], 100)} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--format", choices=["json", "markdown"], default="json")
    args = parser.parse_args()
    data = build(args.study)
    print(render(data) if args.format == "markdown" else json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
