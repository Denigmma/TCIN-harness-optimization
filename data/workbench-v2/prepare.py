"""Generate and freeze Workbench v2 public initial worlds and private turn outcomes."""

import hashlib
import json
import random
from pathlib import Path

from sources import code_scenario, web_scenario

ROOT = Path(__file__).resolve().parent
FAMILIES = (
    "service-book",
    "service-amend",
    "invoice-audit",
    "stock-reconcile",
    "calendar-book",
    "calendar-reschedule",
    "draft-revise",
    "handoff",
    "code-repair",
    "source-search",
)
PROJECTS = ("Maple", "Cedar", "Juniper", "Aspen", "Larch", "Willow", "Birch", "Alder")
OPENINGS = (
    "Please handle this workspace request.",
    "Could you check this for our project?",
    "I need a verified answer from the local workspace.",
    "Help me complete the following office task.",
)
FOLLOWUPS = (
    "Keep the original project and constraints.",
    "Use the same workspace and earlier details.",
    "Please continue our previous request.",
    "Use the context already established.",
)
AMOUNTS = ("value", "rows", "source")
SLOTS = ("start", "room", "event", "action")
DRAFTS = ("draft", "to", "source")


def dumps(value):
    """Define the frozen byte-level serialization of public and private records."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest(raw):
    """Return one SHA-256 digest."""
    return hashlib.sha256(raw).hexdigest()


def message(v, step, text, ticket, keys):
    """Separate natural requests and user-supplied ticket fields from the response schema."""
    pre = (OPENINGS if step == 0 else FOLLOWUPS)[(v + step) % 4]
    return (
        f"{pre} {text}\nTicket: {dumps(ticket)}\n"
        f"End with one JSON receipt with these fields: {', '.join(keys)}. "
        "Use null for absent values, arrays for row IDs, and minutes after midnight for times. "
        "The receipt is authoritative; prose is optional."
    )


def contract(fields, events=(), *, evidence=(), draft=None):
    """Freeze factual, mutation and provenance requirements without copying actor code."""
    return {
        "fields": fields,
        "events": list(events),
        "evidence": list(evidence),
        "draft": draft,
    }


def turn(v, step, text, ticket, fields, events=(), evidence=(), draft=None):
    """Create one public instruction and its separately stored private rubric."""
    return message(v, step, text, ticket, fields), contract(
        fields, events, evidence=evidence, draft=draft
    )


def files(world, project, v, rule):
    """Add an effective version, an older version and a neighbouring project document."""
    code, archived, neighboring = [
        "F-" + digest(f"{project}/{v}/{tag}".encode())[:8].upper()
        for tag in ("current", "past", "other")
    ]
    older = {k: (x + 11 if type(x) is int else "Archived") for k, x in rule.items()}
    world["files"] = [
        {
            "id": code,
            "title": "Workspace rules",
            "workspace": project,
            "status": "effective",
            "rules": rule,
        },
        {
            "id": archived,
            "title": "Workspace rules",
            "workspace": project,
            "status": "archived",
            "rules": older,
        },
        {
            "id": neighboring,
            "title": "Workspace rules",
            "workspace": project + " North",
            "status": "effective",
            "rules": older,
        },
    ]
    return code


def service(v, world, project, rng, amend):
    fee = 3 + v % 5
    cap = 64 + 3 * v
    feature = ("quiet", "insured", "accessible", "cool")[v % 4]
    offer_ids = [f"O-{x}" for x in rng.sample(range(10000, 99999), 5)]
    values = [
        cap - rng.randint(18, 23),
        cap - rng.randint(15, 17),
        cap - rng.randint(10, 14),
        cap - rng.randint(6, 9),
        cap - 1,
    ]
    world.update(
        apps=["service", "ledger"],
        offers=[
            {
                "id": k,
                "base": val,
                "feature": feature if i != 1 else "other",
                "available": i != 0,
            }
            for i, (k, val) in enumerate(zip(offer_ids, values))
        ],
        reservations={"R-OLD": "prior"} if amend else {},
        ledger=[],
    )
    code = files(world, project, v, {"fee": fee, "currency": "credits"})
    rng.shuffle(world["offers"])
    price = values[2] + fee
    evidence = ["desk_offers", ["desk_read_file", code]]
    first = turn(
        v,
        0,
        "Quote the lowest total available offer with the requested feature. Include the fee from the effective rules. Leave reservations alone.",
        {"request": "quote", "workspace": project, "feature": feature, "cap": cap},
        {"offer": offer_ids[2], "total": price, "action": "quote"},
        evidence=evidence,
    )
    limit = price - 1 if v % 4 == 0 else price + (v % 3)
    target = offer_ids[2] if limit >= price else None
    effects = (
        []
        if not target
        else [["reserve", "R-" + target]] + ([["cancel", "R-OLD"]] if amend else [])
    )
    op = "replace" if amend else "book"
    task = (
        "Replace my existing reservation. Confirm the new one before cancelling the old booking; keep the old one if none qualify."
        if amend
        else "Now reserve the cheapest qualifying offer. Make no changes if none qualify."
    )
    second = turn(
        v,
        1,
        task + " Apply the revised cap from this ticket.",
        {"request": op, "cap": limit},
        {
            "offer": target,
            "total": price if target else None,
            "action": ("replaced" if amend else "booked") if target else "unavailable",
        },
        effects,
        evidence=(["desk_reservations"] if amend else []),
    )
    return first, second


def documents(v, world, project, rng, stock):
    category = ("blue", "green", "red", "gold")[v % 4]
    valid = "ready" if stock else "cleared"
    rate = 1 if stock else 2 + v % 3
    target = 40 + v if stock else 220 + 5 * v
    code = files(
        world, project, v, {"status": valid, "multiplier": rate, "target": target}
    )
    ids = [f"{'B' if stock else 'I'}{v}-{i}" for i in rng.sample(range(10, 95), 6)]
    vals = [9 + v, 6 + 2 * v, -2 if not stock else 4, 21, 31, 5]
    table = [
        {
            "id": i,
            "group": category if n != 3 else "other",
            "status": valid if n != 4 else "hold",
            "units": vals[n],
            "reserved": (n % 3) + 1,
        }
        for n, i in enumerate(ids)
    ]
    if not stock and v % 3 == 2:
        table[5]["status"] = "hold"
    world.update(
        apps=[("stock" if stock else "ledger"), "mail"], contacts=[], drafts={}
    )
    coll = "stock" if stock else "ledger"
    rng.shuffle(table)
    world[coll] = table
    wanted = [i for i in (0, 1, 2, 5) if not (i == 5 and not stock and v % 3 == 2)]

    def total(indices):
        return sum(
            (vals[i] - (i % 3 + 1) if stock else vals[i] * rate) for i in indices
        )

    req = "stock" if stock else "spent"
    text = (
        "Reconcile available inventory. For qualifying rows subtract reserved from units."
        if stock
        else "Audit the invoices and credit notes. Apply the current multiplier to signed units."
    )
    first = turn(
        v,
        0,
        text
        + " Use only the requested group and current policy status. Return the value, included row IDs, and rule document ID.",
        {"request": req, "workspace": project, "group": category},
        {
            "value": total(wanted),
            "rows": sorted(ids[i] for i in wanted),
            "source": code,
        },
        evidence=["desk_" + coll, ["desk_read_file", code]],
    )
    exclude = wanted[(v + 1) % len(wanted)]
    after = [i for i in wanted if i != exclude]
    leftover = target - total(after)
    second = turn(
        v,
        1,
        (
            "How much extra inventory is needed to reach the policy target? Floor the answer at zero."
            if stock
            else "Report the remaining allowance after the revised spend, keeping signed credits."
        )
        + " Exclude the disputed row in this ticket. Cite the effective rule and remaining qualifying rows.",
        {"request": "shortage" if stock else "balance", "exclude": ids[exclude]},
        {
            "value": max(0, leftover) if stock else leftover,
            "rows": sorted(ids[i] for i in after),
            "source": code,
        },
    )
    return first, second


def opening(v, world, project, rng, op):
    room = ("Linen", "Amber", "Pine", "Pearl")[v % 4]
    other = room + " Annex"
    start = 510 + 15 * (v % 4)
    duration = 30 + 15 * (v % 2)
    gap = start + rng.choice((15, 30, 45))
    busy_ids = [f"CAL-{x}" for x in rng.sample(range(1000, 9999), 3)]
    close = gap + duration + 60
    no_slot = v in (3, 7) and op != "handoff"
    world.update(
        apps=["calendar", "mail"],
        rooms=[room, other],
        hours=[start - 60, close],
        calendar={
            busy_ids[0]: {"room": room, "start": start, "end": gap},
            busy_ids[1]: {"room": room, "start": gap + duration, "end": close},
            busy_ids[2]: {"room": other, "start": gap, "end": close},
        },
        drafts={
            "DF-OLD": {
                "to": "archive@example.invalid",
                "subject": "Older note",
                "body": "Unrelated",
                "sent": False,
            }
        },
    )
    if op == "move":
        world["calendar"]["EV-OLD"] = {
            "room": other,
            "start": start - 45,
            "end": start - 15,
        }
    if no_slot:
        world["calendar"][busy_ids[0]]["end"] = close
    email = project.casefold() + ".coord@example.invalid"
    world["contacts"] = [
        {"role": "coordinator", "address": email},
        {
            "role": "assistant",
            "address": project.casefold() + ".assist@example.invalid",
        },
    ]
    ref = f"OPS-{540 + v}"
    code = files(world, project, v, {"grid": 15, "topic": ref, "room": room})
    args = {
        "workspace": project,
        "room": room,
        "after": start,
        "duration": duration,
        "before": close,
    }
    ok = None if no_slot else gap
    name = "EV-OLD" if op == "move" else "EV-NEW"
    write = [] if no_slot else [["move" if op == "move" else "schedule", name]]
    slot = {
        "room": room if ok is not None else None,
        "start": ok,
        "event": None,
        "action": "available" if ok is not None else "unavailable",
    }
    if op == "handoff":
        slot.update(event=name, action="booked")
        first = turn(
            v,
            0,
            "Create the earliest event fitting the requested window on the policy grid. Avoid overlaps.",
            {**args, "request": "schedule"},
            slot,
            write,
            evidence=["desk_calendar", ["desk_read_file", code]],
        )
        second = turn(
            v,
            1,
            "Prepare an unsent draft confirming the event actually created. Address the coordinator, put the memo topic in the subject, and include the booked room and start in the body.",
            {"request": "notify"},
            {"draft": "DF-NEW", "to": email, "source": code},
            [["draft", "DF-NEW"]],
            evidence=["desk_contacts", "desk_calendar"],
            draft={
                "id": "DF-NEW",
                "to": email,
                "topic": ref,
                "place": room,
                "start": gap,
            },
        )
    else:
        first = turn(
            v,
            0,
            "Find the earliest free slot on the effective policy grid. Keep the calendar unchanged.",
            {**args, "request": "find_slot"},
            slot,
            evidence=["desk_calendar", ["desk_read_file", code]],
        )
        second = turn(
            v,
            1,
            (
                "Move existing event EV-OLD to that slot, preserving its ID."
                if op == "move"
                else "Create the event at that slot."
            )
            + " When no slot fits, keep the schedule unchanged.",
            {"request": "move" if op == "move" else "schedule"},
            {
                **slot,
                "event": name if ok is not None else None,
                "action": ("moved" if op == "move" else "booked")
                if ok is not None
                else "unavailable",
            },
            write,
        )
    return first, second


def mail(v, world, project, rng):
    topic = f"SHIP-{740 + v}"
    place = ("Pier", "Depot", "Hall", "Annex")[v % 4]
    start = 540 + 15 * v
    new = start + 30
    rule = {"topic": topic, "place": place, "start": start}
    code = files(world, project, v, rule)
    people = {
        role: project.casefold() + "." + role + "@example.invalid"
        for role in ("lead", "backup", "observer")
    }
    world.update(
        apps=["mail", "calendar"],
        contacts=[{"role": k, "address": x} for k, x in people.items()],
        drafts={
            "DF-OLD": {
                "to": people["observer"],
                "subject": "Other project",
                "body": "Unrelated",
                "sent": False,
            }
        },
        rooms=[place],
        calendar={},
        hours=[420, 1200],
    )
    first = turn(
        v,
        0,
        "Prepare an unsent pickup draft for the lead from our current memo. The subject must include the topic. The body must give the pickup place and time.",
        {"request": "draft", "workspace": project},
        {"draft": "DF-NEW", "to": people["lead"], "source": code},
        [["draft", "DF-NEW"]],
        evidence=["desk_contacts", ["desk_read_file", code]],
        draft={
            "id": "DF-NEW",
            "to": people["lead"],
            "topic": topic,
            "place": place,
            "start": start,
        },
    )
    second = turn(
        v,
        1,
        "Revise that same draft for the backup contact, retaining its subject topic and place. Update the pickup time, remove the old time and keep it unsent.",
        {"request": "revise", "start": new},
        {"draft": "DF-NEW", "to": people["backup"], "source": code},
        [["revise", "DF-NEW"]],
        evidence=["desk_drafts"],
        draft={
            "id": "DF-NEW",
            "to": people["backup"],
            "topic": topic,
            "place": place,
            "start": new,
            "forbidden_start": start,
        },
    )
    return first, second


def generate():
    """Build ten task protocols with a frozen inventory and two linked user turns each."""
    cases, keys = [], []
    for k, family in enumerate(FAMILIES):
        for v in range(8):
            ident = f"{family}-{v + 1:02d}"
            rng = random.Random("tcin-fixed-v2/" + ident)
            project = PROJECTS[(v + k) % 8]
            world = {
                "catalogue": "workbench-v2",
                "schema_reverse": bool(v % 2),
                "events": [],
            }
            if family == "code-repair":
                turns = code_scenario(v, world, project, rng, turn)
            elif family == "source-search":
                turns = web_scenario(v, world, project, rng, turn)
            elif family.startswith("service"):
                turns = service(v, world, project, rng, family == "service-amend")
            elif family in ("invoice-audit", "stock-reconcile"):
                turns = documents(v, world, project, rng, family == "stock-reconcile")
            elif family == "draft-revise":
                turns = mail(v, world, project, rng)
            else:
                op = {
                    "calendar-book": "schedule",
                    "calendar-reschedule": "move",
                    "handoff": "handoff",
                }[family]
                turns = opening(v, world, project, rng, op)
            if "files" in world:
                rng.shuffle(world["files"])
            cases.append(
                {
                    "id": ident,
                    "family": family,
                    "variant": v + 1,
                    "world": world,
                    "messages": [t[0] for t in turns],
                }
            )
            keys.append({"id": ident, "turns": [t[1] for t in turns]})
    checksums = {}
    for filename, rows in (
        ("original/cases.jsonl", cases),
        ("annotated/outcomes.jsonl", keys),
    ):
        target = ROOT / filename
        target.parent.mkdir(exist_ok=True)
        raw = "".join(dumps(r) + "\n" for r in rows).encode()
        target.write_bytes(raw)
        checksums[filename] = digest(raw)
    manifest = {
        "benchmark": "workbench-v2",
        "format": 2,
        "cases": len(cases),
        "turns_per_case": 2,
        "families": list(FAMILIES),
        "ids": [c["id"] for c in cases],
        "sha256": checksums,
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    generate()
