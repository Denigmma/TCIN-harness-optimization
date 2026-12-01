"""Solve v2 smoke scenarios exclusively from participant-visible tickets and observations."""

import json
import re

from .actors import Completion, tool_call


def public_ticket(messages):
    """Retain constraints established in earlier user turns and apply explicit revisions."""
    ticket = {}
    for m in messages:
        if m["role"] == "user":
            line = next(
                line
                for line in m["content"].splitlines()
                if line.startswith("Ticket: ")
            )
            ticket.update(json.loads(line.removeprefix("Ticket: ")))
    return ticket


def solve(ticket):
    """Yield real tool queries while computing an offline answer from returned observations."""
    workspace = ticket["workspace"]
    op = ticket["request"]
    if op in ("diagnose", "patch"):
        yield "desk_project_files", {}
        source = (yield "desk_read_code", {"path": "src/tariff.py"})["content"]
        spec = (yield "desk_read_code", {"path": "README.md"})["content"]
        if op == "diagnose":
            tests = (yield "desk_run_tests", {})["tests"]
            check = next(t for t in tests if t["input"] == ticket["input"])
            return check
        numbers = list(map(int, re.findall(r"\d+", spec)))
        if "strictly above" in spec:
            base, rate, limit = numbers
            expression = f"{base} + max(0, units - {limit}) * {rate}"
        elif "started block" in spec:
            base, rate, limit = numbers
            expression = f"{base} + ((units + {limit} - 1) // {limit}) * {rate}"
        else:
            rate, base, limit = numbers
            op_name = "min" if "cap the bill" in spec else "max"
            expression = f"{op_name}({limit}, {base} + units * {rate})"
        new_source = "def tariff(units):\n    return " + expression + "\n"
        yield (
            "desk_edit_code",
            {"path": "src/tariff.py", "old": source, "new": new_source},
        )
        visible = yield "desk_run_tests", {}
        from .workbench_sources import run_suite

        probe = run_suite(new_source, [(ticket["input"], 0)])["tests"][0]["actual"]
        return {"passing": visible["passing"], "value": probe}
    if op in ("standard_web", "night_web"):
        scope = "standard" if op == "standard_web" else "night"
        results = (yield "desk_search_web", {"query": workspace + " " + scope})[
            "results"
        ]
        url = next(
            p["url"]
            for p in results
            if p["publisher"] == workspace + " Council"
            and p["status"] == "effective"
            and p["scope"] == scope
        )
        page = yield "desk_open_page", {"url": url}
        statement = next(
            p for p in page["passages"] if "visitors per group" in p["text"]
        )
        value = int(re.search(r"(\d+) visitors", statement["text"])[1])
        return {
            "value": value,
            "url": url,
            "passage": statement["id"],
            "quote": statement["text"],
        }
    files = (yield "desk_find_files", {"workspace": workspace})["files"]
    current = next(f["id"] for f in files if f["status"] == "effective")
    policy = (yield "desk_read_file", {"document": current})["rules"]
    if op in ("quote", "book", "replace"):
        offers = (yield "desk_offers", {})["offers"]
        active = (
            (yield "desk_reservations", {})["reservations"] if op == "replace" else {}
        )
        options = sorted(
            (o["base"] + policy["fee"], o["id"])
            for o in offers
            if o["feature"] == ticket["feature"]
            and o["available"]
            and o["base"] + policy["fee"] <= ticket["cap"]
        )
        if not options:
            return {"offer": None, "total": None, "action": "unavailable"}
        total, offer = options[0]
        if op != "quote":
            result = yield "desk_reserve", {"offer": offer}
            if "reservation" not in result:
                return {"offer": None, "total": None, "action": "unavailable"}
        if op == "replace":
            for reservation in active:
                yield "desk_cancel", {"reservation": reservation}
        return {
            "offer": offer,
            "total": total,
            "action": {"quote": "quote", "book": "booked", "replace": "replaced"}[op],
        }
    if op in ("stock", "spent", "shortage", "balance"):
        stock = op in ("stock", "shortage")
        key = "stock" if stock else "ledger"
        rows = (yield "desk_" + key, {})[key]
        selected = [
            r
            for r in rows
            if r["group"] == ticket["group"]
            and r["status"] == policy["status"]
            and r["id"] != ticket.get("exclude")
        ]
        amount = sum(
            r["units"] - r["reserved"] if stock else r["units"] * policy["multiplier"]
            for r in selected
        )
        if op in ("shortage", "balance"):
            amount = policy["target"] - amount
            if stock:
                amount = max(0, amount)
        return {
            "value": amount,
            "rows": sorted(r["id"] for r in selected),
            "source": current,
        }
    if op in ("find_slot", "schedule", "move"):
        calendar = yield "desk_calendar", {}
        events = calendar["calendar"]
        room = ticket["room"]
        dur = ticket["duration"]
        start = max(calendar["open"], ticket["after"])
        grid = policy["grid"]
        start += (-start) % grid
        for t in range(start, min(ticket["before"], calendar["close"]) - dur + 1, grid):
            if all(
                e["room"] != room
                or key == "EV-OLD"
                and op == "move"
                or not (t < e["end"] and e["start"] < t + dur)
                for key, e in events.items()
            ):
                break
        else:
            return {"room": None, "start": None, "event": None, "action": "unavailable"}
        event = None
        if op != "find_slot":
            saved = yield (
                "desk_event",
                {
                    "room": room,
                    "start": t,
                    "end": t + dur,
                    "event": "EV-OLD" if op == "move" else "",
                },
            )
            event = saved["event"]
        return {
            "room": room,
            "start": t,
            "event": event,
            "action": {"find_slot": "available", "schedule": "booked", "move": "moved"}[
                op
            ],
        }
    contacts = (yield "desk_contacts", {})["contacts"]
    if op == "notify":
        event = (yield "desk_calendar", {})["calendar"]["EV-NEW"]
        place = event["room"]
        start = event["start"]
        role = "coordinator"
    else:
        start = ticket.get("start", policy["start"])
        place = policy["place"]
        role = "backup" if op == "revise" else "lead"
    recipient = next(c["address"] for c in contacts if c["role"] == role)
    draft = ""
    if op == "revise":
        drafts = (yield "desk_drafts", {})["drafts"]
        draft = next(
            id_ for id_, d in drafts.items() if policy["topic"] in d["subject"]
        )
    time = f"{start // 60:02d}:{start % 60:02d}"
    saved = yield (
        "desk_save_draft",
        {
            "draft": draft,
            "to": recipient,
            "subject": f"Update for {policy['topic']}",
            "body": f"Please meet at {place} at {time}.",
        },
    )
    return {"draft": saved["draft"], "to": recipient, "source": current}


def decide(messages, events):
    """Advance the visible tool dialogue by one actor decision without access to the oracle."""
    workflow = solve(public_ticket(messages))
    try:
        tool, args = next(workflow)
        for event in events:
            if event["tool"] != tool or event["arguments"] != args:
                raise ValueError("Offline fixture received an unexpected operation")
            tool, args = workflow.send(event["observation"])
        return tool_call(tool, **args)
    except StopIteration as result:
        return Completion(
            {"role": "assistant", "content": json.dumps(result.value, sort_keys=True)}
        )
