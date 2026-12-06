"""Read-only audit of the Variant A extension. Use a quiet snapshot for closure.

Run from the project root with python -m scripts.variant_a_extension_report.
The study directory and its retry-once sibling must retain the original layout.
Outcome and payment snapshots are read separately. During collection their
cutoffs may differ. Rerun after the dispatcher drains and publishes the CSV.
JSON deltas and intervals are fractions unless explicitly suffixed with pp.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.variant_a_collection import dollars
from scripts.variant_a_diagnostics import METRICS, score
from testing.bench import variant_a_extension as x
from testing.bench import variant_a_report as frozen
from testing.bench.v2_grader import grade
from testing.bench.variant_a_extension import require

PICO = 10**12
CONTROL = "silence"


def key(row):
    """Return the full observation identity, independent of its billing alias."""
    return tuple(row[k] for k in x.KEYS)


def inventory(study, design):
    """Copy small index rows, then release the SQLite reader before opening receipts."""
    index = x.history.child_of(study) / "paired-files.csv"
    require(
        x.history.sha(index) == design["amendment"]["parent_index_sha256"],
        "Index drift",
    )
    with index.open() as stream:
        old = {key(r): r for r in csv.DictReader(stream)}
    planned = {}
    for block, group, job in x.jobs(design):
        earlier = old.get(job, {})
        require(bool(earlier) == (group == "original"), "Original membership changed")
        planned[job] = (
            block,
            group,
            x.billing_id(job, bool(earlier)),
            earlier.get("retry_receipt") or None,
            earlier.get("retry_billing_id") or None,
        )
    require(len(planned) == 11520 and len(old) == 3600, "Unexpected panel size")
    with x.store._database(study, readonly=True) as db:
        require(
            db.execute("PRAGMA quick_check").fetchone()[0] == "ok"
            and db.execute("PRAGMA foreign_key_check").fetchone() is None,
            "Invalid outcomes database",
        )
        actual = {
            key(r): tuple(r)[4:] for r in db.execute("SELECT * FROM extension_plan")
        }
        require(actual == planned, "Plan or repeat linkage changed")
        rows = {key(r): dict(r) for r in db.execute("SELECT * FROM episodes")}
        turns = defaultdict(list)
        for row in db.execute("SELECT * FROM turns ORDER BY episode_id,turn_number"):
            turns[row["episode_id"]].append(dict(row))
    require(
        old.keys() <= rows.keys() <= planned.keys(),
        "Missing original or unplanned episode",
    )
    for job, past in old.items():
        row = rows[job]
        require(
            (past["primary_id"], past["status"], past["sha256"], past["billing_id"])
            == (
                row["episode_id"],
                row["status"],
                row["receipt_sha256"],
                planned[job][2],
            ),
            "Original identity changed",
        )
    return old, planned, rows, turns


def amounts(records):
    """Keep reserved exposure separate from confirmed charges, including physical retries."""
    paid = held = 0
    tokens = Counter()
    for r in records:
        cost = r["cost_pico"] or 0
        paid += cost
        if r["status"] not in {"settled", "rejected"}:
            held += max(0, r["reserved_pico"] - cost)
        for axis in ("input_tokens", "output_tokens"):
            if r[axis] is not None:
                tokens[axis] += r[axis]
                tokens[axis + "_observations"] += 1
    return {
        "physical": len(records),
        "status": dict(Counter(r["status"] for r in records)),
        "paid_pico": paid,
        "held_pico": held,
        "paid_usd": dollars(paid),
        "held_usd": dollars(held),
        "routes": dict(Counter(r["route_tag"] for r in records)),
        "delivered_routes": dict(
            Counter(
                r["route_tag"]
                for r in records
                if r["status"] in {"settled", x.paid.INCOMPLETE}
            )
        ),
        **tokens,
    }


def financial_snapshot(study, design, planned):
    """Use the descendant ledger once, partitioning the frozen prefix and all later requests."""
    ledger = study / x.history.LEDGER
    with x.history.db(ledger) as db:
        active = bool(
            db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='extension_scope_guard'"
            ).fetchone()
        )
    if not active:
        ledger = x.history.child_of(study) / x.history.LEDGER
    cut = design["amendment"]["financial_prefix"]
    with x.history.db(ledger) as db:
        require(x.history.prefix(db, cut) == cut, "Historical ledger drift")
        finance = x.history.finance(db, cut["requests"])
        opened = (
            db.execute(
                "SELECT count(*) FROM extension_scopes WHERE opened=1"
            ).fetchone()[0]
            if active
            else 0
        )
        requests = [
            dict(r)
            for r in db.execute("""SELECT id,episode_id,turn,harness_id,condition,
        actor_id,phase,ordinal,endpoint,route_tag,payload_sha256,reserved_pico,status,cost_pico,
        actual_provider,input_tokens,output_tokens,error_code FROM paid_requests ORDER BY id""")
        ]
    registered = {
        billing: (job[:3], group) for job, (_, group, billing, _, _) in planned.items()
    }
    registered.update(
        {
            retry: (job[:3], "selected_repeats")
            for job, (*_, retry) in planned.items()
            if retry
        }
    )
    scopes = defaultdict(list)
    categories = defaultdict(list)
    for r in requests:
        scope = r["episode_id"]
        new = r["id"] > cut["requests"]
        if r["phase"] == "qualification":
            category = "extension_qualification" if new else "original_qualification"
        else:
            require(scope in registered, "Unmatched ordinary payment")
            cell, category = registered[scope]
            require(
                cell == (r["actor_id"], r["harness_id"], r["condition"])
                and new == (category not in {"original", "selected_repeats"}),
                "Payment assigned to wrong cell or period",
            )
        categories[category].append(r)
        scopes[scope].append(r)
    extra = [r for r in requests if r["id"] > cut["requests"]]
    extension = amounts(extra)
    require(
        (extension["paid_pico"], extension["held_pico"])
        == (finance["additional_confirmed_pico"], finance["additional_held_pico"]),
        "Spend mismatch",
    )
    exposure = extension["paid_pico"] + extension["held_pico"]
    return scopes, {
        "activated": active,
        "last_request_id": requests[-1]["id"],
        "open_scopes": opened,
        "unresolved_requests": len(finance["unresolved"]),
        "all": amounts(requests),
        "extension": extension,
        "extension_headroom_usd": {
            str(cap): dollars(cap * PICO - exposure) for cap in (36, 40)
        },
        "disjoint_groups": {g: amounts(rs) for g, rs in sorted(categories.items())},
    }


def reconcile_calls(records, receipt):
    """Verify consecutive decisions by turn, retaining all attempts in cost estimates."""
    grouped = defaultdict(list)
    for r in records:
        grouped[r["turn"]].append(r)
    require(
        set(grouped) == set(range(1, 1 + len(receipt["turns"]))),
        "Missing or extra paid turn",
    )
    providers = set()
    for i, t in enumerate(receipt["turns"], 1):
        effective = x.paid.effective_rows(grouped[i])
        require(
            sorted(effective) == list(range(1, 1 + t["metrics"]["model_calls"]))
            and all(
                r["status"] in {"settled", x.paid.INCOMPLETE}
                for r in effective.values()
            ),
            "Unmatched or unresolved logical call",
        )
        providers.update(
            (r["route_tag"], r["actual_provider"]) for r in effective.values()
        )
    if len(providers) == 1:
        route, provider = next(iter(providers))
        if provider:
            return route, provider
    return None


def regrade(record, case, contracts, *, repeat=False):
    """Recompute every recorded turn and enforce the frozen actor-stop policy."""
    case_id = case["id"]
    require(
        record["family"] == case["family"]
        and record["id"] == ("retry1-" if repeat else "") + case_id,
        "Receipt identity mismatch",
    )
    success = frozen.outcome({**record, "id": case_id}, case_id)
    require(success is not None, "Unfinished observation")
    for i, t in enumerate(record["turns"]):
        require(
            grade(case, contracts, i, t["state"], t["answer"], t["trace"])
            == t["grade"],
            "Independent turn grade mismatch",
        )
    metrics, _ = score(record, contracts)
    require(metrics["strict"] == success, "Independent episode grade mismatch")
    return metrics


def qualifications(study, design, scopes):
    """Count each actor and harness once even when an explicit diagnostic probe was needed."""
    passed = set()
    probes = set(x.probes(design))
    attempts = []
    first = design["amendment"]["qualification_attempt"]
    for actor, harness in sorted(probes):
        folder = study / "qualification" / actor.replace("/", "--") / harness
        for path in sorted(folder.glob("qualification-stock-*.json")):
            ident = path.stem
            if int(ident.rsplit("-", 1)[1]) < first:
                continue
            scope = x.runner.episode_key(
                "qualification", actor, harness, "qualification", ident
            )
            r = x.journal.read_json(path)
            require(
                (r["id"], r["actor"], r["harness"]) == (ident, actor, harness),
                "Probe identity mismatch",
            )
            ok = bool(r.get("passed") and r.get("answers_match"))
            if r["status"] == "completed":
                require(len(r["turns"]) == 2, "Invalid probe turn count")
                reconcile_calls(scopes[scope], r)
            if ok:
                require(
                    r["status"] == "completed", "Nonterminal probe counted as passed"
                )
                from scripts import variant_a_glm_transition as glm

                first_valid = (
                    97
                    if actor == glm.ACTOR and glm.active(study)
                    else x.first_probe(design, actor, harness)
                )
                if int(ident.rsplit("-", 1)[1]) >= first_valid:
                    passed.add((actor, harness))
            attempts.append(
                {
                    "actor": actor,
                    "harness": harness,
                    "probe": ident,
                    "status": r["status"],
                    "passed": ok,
                    "receipt_sha256": x.history.sha(path),
                    "money": amounts(scopes[scope]),
                }
            )
    return {
        "expected": len(probes),
        "passed": len(passed),
        "pairs": sorted(passed),
        "attempts": attempts,
    }


def observe(study, old, planned, rows, turns, scopes):
    """Validate sealed links and exact projections, skipping mutable unfinished receipts."""
    _, cases, gold = x.corpus(x.DATA)
    data = {}
    repeats = Counter()
    stops = Counter()
    hashes = []
    graded = 0
    for job, row in sorted(rows.items()):
        saved_turns = turns.pop(row["episode_id"], [])
        if row["status"] not in x.FINAL:
            continue
        case = cases[job[-1]]
        contracts = gold[job[-1]]["turns"]
        path = x.store._path(job)
        raw = (study / path).read_bytes()
        r = json.loads(raw)
        require(
            x.store._project(job, path, raw, r) == (row, saved_turns),
            "Receipt digest or SQL projection mismatch",
        )
        _, _, billing, retry_path, retry = planned[job]
        metrics = regrade(r, case, contracts)
        require(metrics["strict"] == row["scored_success"], "Indexed score mismatch")
        require(
            job[2] != CONTROL or not metrics["visible_hint"],
            "Control received feedback",
        )
        calls = scopes[billing]
        provider = reconcile_calls(calls, r)
        data[job] = {"metrics": metrics, "provider": provider, "money": amounts(calls)}
        hashes.append([*job, row["receipt_sha256"]])
        graded += len(r["turns"])
        if r["status"] == "actor_failure":
            stops[r["turns"][-1]["status"]] += 1
        if retry:
            require(r["status"] == "actor_failure", "Repeat outside selected stops")
            raw = (study.parent / retry_path).read_bytes()
            require(
                hashlib.sha256(raw).hexdigest() == old[job]["retry_sha256"],
                "Repeat hash drift",
            )
            repeated = json.loads(raw)
            result = regrade(repeated, case, contracts, repeat=True)
            reconcile_calls(scopes[retry], repeated)
            repeats.update(
                episodes=1,
                turns=len(repeated["turns"]),
                completed=int(result["completed"]),
                passed=int(result["strict"]),
            )
    require(not turns and repeats["episodes"] == 653, "Orphan turns or missing repeats")
    return data, {
        "terminal_receipt_set_sha256": x.journal.digest(hashes),
        "terminal_receipts": len(data),
        "turns_regraded": graded,
        "actor_stops": dict(stops),
        "excluded_selected_repeats": dict(repeats),
    }


def paired(items):
    """Compute paired effects only on known intersections. A shared family is one cluster."""
    pairs = [
        (case, base["metrics"]["strict"], arm["metrics"]["strict"])
        for case, base, arm in items
    ]
    result = frozen.contrast(pairs)
    result.pop("by_family")
    result["distinct_cases"] = len({case for case, _, _ in items})
    result["delta_pp"] = None if not items else round(100 * result["delta"], 6)
    result["same_delivered_route"] = frozen.paired_counts(
        [
            (b["metrics"]["strict"], a["metrics"]["strict"])
            for _, b, a in items
            if b["provider"] and b["provider"] == a["provider"]
        ]
    )
    result["component_pairs"] = {
        name: frozen.paired_counts(
            [(b["metrics"][name], a["metrics"][name]) for _, b, a in items]
        )
        for name in ("completed", "state", "writes", "evidence", "four_verbs")
    }
    result["incremental_usd_per_pair_bounds"] = None
    if items:

        def bounds(i):
            low = sum(t[i]["money"]["paid_pico"] for t in items)
            return low, low + sum(t[i]["money"]["held_pico"] for t in items)

        b0, b1 = bounds(1)
        a0, a1 = bounds(2)
        result["incremental_usd_per_pair_bounds"] = [
            (a0 - b1) / (len(items) * PICO),
            (a1 - b0) / (len(items) * PICO),
        ]
    return result


def comparisons(jobs, data, *, stratify=True):
    """Keep empty cells visible and match by exact actor, harness and case."""
    groups = defaultdict(list)
    eligible = Counter()
    for a, h, c, k in sorted(jobs):
        if c == CONTROL:
            continue
        labels = [("pooled", c)]
        if stratify:
            labels += [
                ("actor", a, c),
                ("harness", h, c),
                ("family", k.rsplit("-", 1)[0], c),
                ("actor_harness", a, h, c),
            ]
        base, arm = data.get((a, h, CONTROL, k)), data.get((a, h, c, k))
        for label in labels:
            eligible[label] += 1
            if base and arm:
                groups[label].append((k, base, arm))
    out = defaultdict(dict)
    for (axis, *parts), n in sorted(eligible.items()):
        out[axis][" | ".join(parts)] = {"eligible": n, **paired(groups[(axis, *parts)])}
    return dict(out)


def prefix(blocks, jobs, data):
    """Stop the common prefix before the first block with any unknown outcome."""
    complete = []
    for cases in blocks:
        block = [j for j in jobs if j[-1] in cases]
        if any(j not in data for j in block):
            break
        complete.append(block)
    return len(complete), [j for block in complete for j in block]


def coverage(planned, rows, data):
    """Summarize explicit missingness and diagnostic numerators per cell and group."""
    counts = defaultdict(Counter)
    for job, (block, group, *_) in planned.items():
        status = rows.get(job, {}).get("status", "pending")
        for label in (
            ("group", group),
            ("block", str(block)),
            ("cell", " | ".join(job[:3])),
            ("arm", job[2]),
        ):
            entry = counts[label]
            entry["planned"] += 1
            entry["status_" + status] += 1
            if job in data:
                entry["observed"] += 1
                entry.update({k: int(v) for k, v in data[job]["metrics"].items()})
                for field in (
                    "physical",
                    "paid_pico",
                    "held_pico",
                    "input_tokens",
                    "output_tokens",
                    "input_tokens_observations",
                    "output_tokens_observations",
                ):
                    entry[field] += data[job]["money"].get(field, 0)
    result = defaultdict(dict)
    for (axis, name), v in sorted(counts.items()):
        result[axis][name] = {
            **v,
            "remaining": v["planned"] - v["observed"],
            "observed": v["observed"],
        }
    return dict(result)


def verify_csv(study, planned, rows, data):
    """At closure check every exported identity, indexed outcome, diagnostic and charge."""
    remaining = set(planned)
    path = study / "combined-panel.csv"
    fields = {
        *x.KEYS,
        "block",
        "coverage_group",
        "billing_id",
        "retry_receipt",
        "retry_billing_id",
        "status",
        "episode_id",
        "family",
        "scored_success",
        "receipt_path",
        "receipt_sha256",
        "turn_count",
        "model_calls",
        "input_tokens",
        "output_tokens",
        "feedback_messages",
        "tool_calls",
        "elapsed_seconds",
        "advisor_seconds",
        "requests",
        "paid_usd",
        "held_usd",
        "routes",
        "delivered_routes",
        *METRICS,
    }
    with path.open() as f:
        reader = csv.DictReader(f)
        require(
            set(reader.fieldnames or ()) == fields
            and len(reader.fieldnames) == len(fields),
            "Unexpected joined CSV columns",
        )
        for line in reader:
            job = key(line)
            require(job in remaining, "Unknown or duplicate CSV observation")
            remaining.remove(job)
            block, group, billing, retry_path, retry = planned[job]
            money = data[job]["money"]
            expected = {
                **rows[job],
                "block": block,
                "coverage_group": group,
                "billing_id": billing,
                "retry_receipt": retry_path,
                "retry_billing_id": retry,
                "requests": money["physical"],
                "paid_usd": money["paid_usd"],
                "held_usd": money["held_usd"],
                "routes": "|".join(sorted(money["routes"])),
                "delivered_routes": "|".join(sorted(money["delivered_routes"])),
                **{k: int(data[job]["metrics"][k]) for k in METRICS},
            }
            require(
                all(
                    k in expected
                    and value == ("" if expected[k] is None else str(expected[k]))
                    for k, value in line.items()
                ),
                "Joined CSV disagrees with audited sources",
            )
    require(not remaining, "Missing CSV observations")
    return x.history.sha(path)


def verify_final_transfers(study):
    """Recheck pinned quotes, replacement proofs and charged rates in the final suffix."""
    from tcin_harness import paid_glm as route
    from tcin_harness import paid_transport as paid

    with x.history.db(study / x.history.LEDGER) as db:
        grant = route.epoch(db)
        require(grant is not None, "Missing final GLM authority")
        episodes = set()
        transfers = 0
        count = 0
        for row in db.execute(
            "SELECT * FROM paid_requests WHERE id>? ORDER BY id", (route.CUT,)
        ):
            require(
                row["status"] == "settled" and row["actor_id"] == route.ACTOR,
                "Unexpected final purchase",
            )
            scope = tuple(row[k] for k in paid.SCOPE_FIELDS)
            chain = paid._decision_rows(db, scope, paid.logical_ordinal(row["ordinal"]))
            require(chain[-1]["id"] == row["id"], "Unexpected repeated final purchase")
            require(
                paid.tariff.verify_charge(
                    db,
                    row["id"],
                    row["input_tokens"],
                    row["output_tokens"],
                    row["cost_pico"],
                ),
                "Final charge exceeded its quote",
            )
            require(
                row["actual_provider"] == route.target().provider,
                "Unexpected final provider",
            )
            transfers += int(len(chain) > 1)
            episodes.add(row["episode_id"])
            count += 1
        require(episodes == set(grant["episodes"]), "Missing final GLM suffix")
        return {
            "episodes": len(episodes),
            "verified_sends": count,
            "replaced_refusals": transfers,
        }


def build(study=x.STUDY):
    """Build a content-free report. Closure requires all cells, probes and financial checks."""
    design = x.design()
    old, planned, rows, turns = inventory(study, design)
    scopes, billing = financial_snapshot(study, design, planned)
    probes = qualifications(study, design, scopes)
    data, audit = observe(study, old, planned, rows, turns, scopes)
    n, common = prefix(design["blocks"], planned, data)
    report = {
        "closed": False,
        "planned": len(planned),
        "observed": len(data),
        "remaining": len(planned) - len(data),
        "design_sha256": x.journal.digest(design),
        "audit": audit,
        "billing": billing,
        "qualification": probes,
        "coverage": coverage(planned, rows, data),
        "expanded_common_blocks": n,
    }
    if (
        len(data) == len(planned)
        and probes["passed"] == probes["expected"]
        and billing["activated"]
        and sum(a["money"]["physical"] for a in probes["attempts"])
        == billing["disjoint_groups"]["extension_qualification"]["physical"]
        and not billing["open_scopes"]
        and not billing["unresolved_requests"]
    ):
        x.verify_ledger(study / x.history.LEDGER, design)
        paths = {
            p.relative_to(study) for p in (study / "arms").glob("*/*/*/receipts/*.json")
        }
        require(paths == {x.store._path(j) for j in planned}, "Unindexed receipt files")
        audit["combined_csv_sha256"] = verify_csv(study, planned, rows, data)
        report["closed"] = True
    original = comparisons(old, data)
    p = design["config"]["primary"]
    report["registered"] = {
        "definition": p,
        "result": original["actor_harness"][
            " | ".join(p[k] for k in ("actor", "harness", "condition"))
        ],
    }
    report["original"] = original
    report["expanded_available_exploratory"] = comparisons(planned, data)
    from scripts import variant_a_glm_transition as glm

    if (study / "extension" / glm.FINAL_MARKER).exists():
        if report["closed"]:
            audit["final_transfers"] = verify_final_transfers(study)
        affected = [j for j in planned if j[0] == glm.ACTOR and j[3] == glm.FIRST]
        require(len(affected) == 16, "Unexpected GLM sensitivity block")
        report["glm_route_sensitivity"] = {
            "excluded_cells": len(affected),
            "delivered_routes_by_episode": dict(
                Counter(
                    "|".join(sorted(data[j]["money"]["delivered_routes"]))
                    for j in affected
                    if j in data
                )
            ),
            "without_block": comparisons(
                [j for j in planned if j not in affected], data, stratify=False
            )["pooled"],
        }
    # Classify each pair by the treatment acquisition group. Older controls
    # remain available when a 4B observation extends an existing stratum.
    report["extension_by_treatment_group_exploratory"] = {
        group: comparisons(
            [j for j, p in planned.items() if p[1] == group], data, stratify=False
        ).get("pooled", {})
        for group in x.GROUPS
        if group != "original"
    }
    report["expanded_common_prefix_exploratory"] = comparisons(
        common, data, stratify=False
    )
    conditions = design["config"]["conditions"]
    balanced = [
        j for j in planned if all((*j[:2], c, j[-1]) in data for c in conditions)
    ]
    report["four_arm_intersection_exploratory"] = comparisons(
        balanced, data, stratify=False
    )
    report["four_arm_direct_exploratory"] = {}
    treated = [c for c in conditions if c != CONTROL]
    for i, base in enumerate(treated):
        for arm in treated[i + 1 :]:
            items = [
                (k, data[a, h, base, k], data[a, h, arm, k])
                for a, h, c, k in balanced
                if c == base
            ]
            report["four_arm_direct_exploratory"][f"{arm} vs {base}"] = paired(items)
    return report


def render(report):
    """Produce a short companion note. JSON retains the detailed strata and checks."""
    b = report["billing"]["extension"]
    audit = report["audit"]
    lines = [
        "Variant A extension audit",
        "=========================",
        "",
        "The full panel passed the closure checks."
        if report["closed"]
        else "The panel is still open.",
        f"Recorded {report['observed']} of {report['planned']} planned episodes.",
        f"Qualified {report['qualification']['passed']} of {report['qualification']['expected']} new actor and harness combinations.",
        f"Regraded {audit['turns_regraded']} primary turns. Excluded {audit['excluded_selected_repeats']['episodes']} selected repeats.",
        f"Extension only, including probes, has {b['physical']} physical request records, USD {b['paid_usd']} confirmed and USD {b['held_usd']} held.",
        "",
        "The strict outcome requires both turns to pass. Actor stops count as failures. Pending outcomes have no score.",
        "Pairs share the actor, harness and scenario. Intervals resample whole task families 2,000 times with seed 1701.",
        "The original registered comparison retains its frozen panel. Expansion followed inspection of earlier outcomes.",
        "Additional contrasts are exploratory and share controls. Partial intersections can differ in composition.",
        "There are ten task families. Intervals are descriptive for exploratory comparisons, without multiplicity correction.",
        "Provider and execution period can differ across arms. The same 80 scenarios appear in multiple conditions.",
        "Same-route sensitivity uses reported providers and tags of delivered decisions only. Costs include all physical attempts.",
        "Token counts cover reported ledger fields only. Cell spending covers terminal cases. Ledger totals include unfinished work.",
        f"The full expanded panel shares {report['expanded_common_blocks']} consecutive complete blocks.",
        "",
    ]

    lines.extend(
        [
            "Physical requests by collection group",
            "-------------------------------------",
            "",
            "| Group | Requests | Confirmed USD | Held USD |",
            "|---|---:|---:|---:|",
        ]
    )
    for label, row in report["billing"]["disjoint_groups"].items():
        lines.append(
            f"| {label} | {row['physical']} | {row['paid_usd']} | {row['held_usd']} |"
        )
    lines.append("")

    def table(title, groups):
        lines.extend(
            [
                title,
                "-" * len(title),
                "",
                "| Contrast vs silence | Pairs / eligible | Control | TCIN | Gains | Losses | Change (pp) | Family 95% interval (pp) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, row in groups.items():
            ci = row["family_ci95"]
            interval = " to ".join(f"{100 * x:.2f}" for x in ci) if ci else "n/a"
            delta = f"{row['delta_pp']:.2f}" if row["delta_pp"] is not None else "n/a"
            lines.append(
                f"| {label.replace(' | ', ' / ')} | {row['paired']} / {row['eligible']} | {row['control_passed']} | {row['treatment_passed']} | {row['rescued']} | {row['harmed']} | {delta} | {interval} |"
            )
        lines.append("")

    p = report["registered"]
    table(
        "Registered comparison",
        {
            " / ".join(
                p["definition"][k] for k in ("actor", "harness", "condition")
            ): p["result"]
        },
    )
    table("Original panel", report["original"]["pooled"])
    table(
        "Expanded available pairs", report["expanded_available_exploratory"]["pooled"]
    )
    if "glm_route_sensitivity" in report:
        change = report["glm_route_sensitivity"]
        lines.append(
            "Near AI returned repeated rate refusals during serial recovery. For GLM on calendar-book-07 we retained every delivered decision and routed the remaining requests to SiliconFlow. Both routes served the pinned FP8 revision. The CSV records all attempted routes and the subset that delivered model decisions separately."
        )
        lines.extend(
            ["", "| Delivered routes in this block | Episodes |", "|---|---:|"]
        )
        for routes, count in sorted(change["delivered_routes_by_episode"].items()):
            lines.append(f"| {routes.replace('|', ' + ')} | {count} |")
        lines.append("")
        table(
            "Sensitivity excluding all 16 GLM cells for calendar-book-07",
            change["without_block"],
        )
    table(
        "Consecutive blocks shared by the full panel",
        report["expanded_common_prefix_exploratory"].get("pooled", {}),
    )
    table(
        "Matched across all four arms",
        report["four_arm_intersection_exploratory"].get("pooled", {}),
    )
    lines.extend(
        [
            "Direct comparisons on the four-arm intersection",
            "------------------------------------------------",
            "",
            "Changes use the second model as the reference. All three comparisons share the same observations.",
            "",
            "| Contrast | Pairs | Gains | Losses | Change (pp) | Family 95% interval (pp) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, row in report["four_arm_direct_exploratory"].items():
        ci = row["family_ci95"]
        interval = " to ".join(f"{100 * v:.2f}" for v in ci) if ci else "n/a"
        delta = f"{row['delta_pp']:.2f}" if row["delta_pp"] is not None else "n/a"
        lines.append(
            f"| {label} | {row['paired']} | {row['rescued']} | {row['harmed']} | {delta} | {interval} |"
        )
    lines.append("")
    for axis in ("actor", "harness", "family", "actor_harness"):
        table(
            axis.replace("_", " ").title(),
            report["expanded_available_exploratory"][axis],
        )
    return "\n".join(lines)


def main():
    """Write aggregate files only when requested. Fail closed on any integrity discrepancy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=x.STUDY)
    parser.add_argument(
        "--output",
        type=Path,
        help="Directory for extension-report.json and extension-report.md",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Exit 2 after reporting an incomplete panel",
    )
    args = parser.parse_args()
    report = build(args.study.resolve())
    if args.output:
        args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        x.journal.save(args.output / "extension-report.json", report)
        x.journal.atomic_write(args.output / "extension-report.md", render(report))
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "closed",
                        "observed",
                        "remaining",
                        "expanded_common_blocks",
                        "audit",
                    )
                }
            )
        )
    else:
        print(json.dumps(report, indent=2))
    if args.require_complete and not report["closed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
