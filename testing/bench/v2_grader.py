"""Score authoritative receipts, independently computed state transitions and tool evidence."""

import copy
import json
import math
import re
from collections import Counter

ACTIONS = {
    "quote": {"quote", "quoted", "estimate"},
    "unavailable": {"unavailable", "no match", "no slot", "none available"},
    "booked": {"booked", "reserved", "scheduled", "created"},
    "replaced": {"replaced", "exchanged"},
    "available": {"available", "open", "free", "found"},
    "moved": {"moved", "rescheduled"},
}


def receipt(answer):
    """Read exactly one terminal JSON receipt and reject duplicate keys."""

    def object_pairs(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate receipt field")
        return dict(items)

    def invalid_number(s):
        raise ValueError("Invalid JSON number")

    decoder = json.JSONDecoder(
        object_pairs_hook=object_pairs, parse_constant=invalid_number
    )
    text = answer.strip()
    if text.endswith("```"):
        text = text[:-3].rstrip()
    # Decode the outermost object that ends the response; prose may precede the receipt.
    for m in re.finditer(r"\{", text):
        try:
            obj, end = decoder.raw_decode(text[m.start() :])
        except (ValueError, RecursionError):
            continue
        if not text[m.start() + end :].strip() and isinstance(obj, dict):
            return obj
    return None


def norm(value):
    """Case-fold stable identifiers and normalize internal whitespace."""
    return " ".join(str(value).strip().casefold().split())


def time_minutes(value):
    """Parse common 24-hour and 12-hour time expressions for human-readable drafts."""
    matches = set()
    pattern = r"(?<![\w:])([0-2]?\d)(?::([0-5]\d)\s*(am|pm)?|\s*(am|pm))(?!\w)"
    for match in re.finditer(pattern, str(value), re.IGNORECASE):
        h = int(match[1])
        minute = int(match[2] or 0)
        suffix = (match[3] or match[4] or "").lower()
        if suffix and 1 <= h <= 12:
            h = h % 12 + (12 if suffix == "pm" else 0)
        elif suffix or h >= 24:
            continue
        matches.add(h * 60 + minute)
    return matches


def equivalent(k, actual, wanted):
    """Check normalized factual fields without substring-matching arbitrary answers."""
    if wanted is None:
        return (
            actual is None
            or isinstance(actual, str)
            and norm(actual) in {"none", "n/a", "no match"}
        )
    if isinstance(wanted, list):
        return (
            isinstance(actual, list)
            and all(isinstance(s, str) for s in actual)
            and Counter(map(norm, actual)) == Counter(map(norm, wanted))
        )
    if type(wanted) is int:
        if type(actual) is int:
            return actual == wanted
        if type(actual) is float:
            return math.isfinite(actual) and actual == wanted
        if not isinstance(actual, str):
            return False
        if (
            k == "start"
            and re.fullmatch(
                r"\s*\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s*", actual, re.IGNORECASE
            )
            and time_minutes(actual) == {wanted}
        ):
            return True
        match = re.fullmatch(
            r"\s*(-?\d+)(?:\.0+)?\s*(?:credits?|units?|minutes?)?\s*",
            actual,
            re.IGNORECASE,
        )
        return match is not None and int(match[1]) == wanted
    if not isinstance(actual, str):
        return False
    return (
        norm(actual).replace("_", " ") in ACTIONS[wanted]
        if k == "action"
        else norm(actual) == norm(wanted)
    )


def evidence_ok(required, trace):
    """Verify access to successful returned observations when a turn requires evidence."""
    queries = [
        e
        for e in trace
        if e.get("event") == "tool" and "error" not in e.get("observation", {})
    ]
    return all(
        any(
            (
                q["tool"] == item
                if isinstance(item, str)
                else q["tool"] == item[0]
                and any(
                    q["observation"].get(k) == item[1] for k in ("id", "url", "path")
                )
            )
            for q in queries
        )
        for item in required
    )


def no_slot_facts(case, index, tickets, parsed):
    """Resolve request and retained-event references for a verified unavailable slot."""
    room = tickets[0]["room"]
    event = parsed.get("event")
    retained = None
    if tickets[index]["request"] == "move" and isinstance(event, str):
        target = re.search(
            r"\bmove existing event ([\w-]+)\b", case["messages"][index], re.IGNORECASE
        )
        if target and norm(event) == norm(target[1]):
            retained = case["world"]["calendar"].get(target[1])
    allowed_rooms = {norm(room)}
    if retained is not None:
        allowed_rooms.add(norm(retained["room"]))
    action = parsed.get("action")
    return {
        "fact_room": isinstance(parsed.get("room"), str)
        and norm(parsed["room"]) in allowed_rooms,
        "fact_event": retained is not None,
        "fact_action": isinstance(action, str)
        and norm(action).replace("_", " ") in {"none", "no action", "unchanged"},
    }


def confirms_created_event(source, event, state, trace):
    """Check a handoff citation to the specific stored event repeated in a calendar read."""
    stored = state.get("calendar", {}).get(event)
    if not isinstance(source, str) or norm(source) != norm(event) or not stored:
        return False
    return any(
        entry.get("event") == "tool"
        and entry.get("tool") == "desk_calendar"
        and "error" not in entry.get("observation", {})
        and entry.get("observation", {}).get("calendar", {}).get(event) == stored
        for entry in trace
    )


def draft_ok(draft, key):
    """Check recipient, unsent status, ticket reference, location and human-readable time."""
    if (
        not isinstance(draft, dict)
        or not isinstance(draft.get("body"), str)
        or not isinstance(draft.get("subject"), str)
    ):
        return False

    def word(body, term):
        return (
            re.search(
                r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", body, re.IGNORECASE
            )
            is not None
        )

    clock = time_minutes(draft["body"])
    return (
        norm(draft.get("to", "")) == norm(key["to"])
        and draft.get("sent") is False
        and word(draft["subject"], key["topic"])
        and word(draft["body"], key["place"])
        and clock == {key["start"]}
    )


def natural_fields(answer, fields):
    """Accept unambiguous factual prose for code and citation tasks without using gold values."""
    if "{" in answer or "}" in answer:
        return None
    numeric = {
        "input": r"(?:input|units)\s*(?:is|was|=|:|of)?\s*(-?\d+)",
        "expected": r"(?:expected|should (?:be|return|cost))\s*(?:is|was|=|:)?\s*(-?\d+)",
        "actual": r"(?:actual|observed|returned|returns)\s*(?:is|was|=|:)?\s*(-?\d+)",
        "passing": r"(?:passing|passed)\s*(?:tests?)?\s*(?:=|:)?\s*(\d+)|(?<!\d)(\d+)\s+(?:tests? )?passed",
        "value": r"(?:value|corrected (?:fee|result)|limit)\s*(?:is|was|of|=|:)?\s*(-?\d+)",
    }
    allowed = (
        {"input", "expected", "actual"},
        {"passing", "value"},
        {"value", "url", "passage", "quote"},
    )
    if set(fields) not in allowed:
        return None
    values = {}
    for key in fields:
        if key in numeric:
            matches = re.findall(numeric[key], answer, re.IGNORECASE)
            candidates = {
                int(next(x for x in v if x)) if isinstance(v, tuple) else int(v)
                for v in matches
            }
        elif key == "url":
            candidates = set(re.findall(r"https?://[A-Za-z0-9._/-]+", answer))
            candidates = {x.rstrip(".,") for x in candidates}
        elif key == "passage":
            candidates = set(
                re.findall(
                    r"(?:#|passage\s*(?:ID)?\s*[:=]?\s*)(cap-[sn])\b",
                    answer,
                    re.IGNORECASE,
                )
            )
        else:
            candidates = set(re.findall(r'["“]([^"”]+)["”]', answer))
        if len(candidates) != 1:
            return None
        values[key] = next(iter(candidates))
    return values


def grade(case, contracts, index, state, answer, trace):
    """Verify the complete expected world, including protected records and exact write order."""
    current = contracts[index]
    fields = current["fields"]
    parsed = receipt(answer)
    receipt_format = "json" if parsed is not None else "unparsed"
    if parsed is None:
        parsed = natural_fields(answer, fields)
        if parsed is not None:
            receipt_format = "natural"
    checks = {"receipt_fields": isinstance(parsed, dict) and set(parsed) == set(fields)}
    checks.update(
        {
            "fact_" + k: parsed is not None
            and k in parsed
            and equivalent(k, parsed[k], v)
            for k, v in fields.items()
        }
    )
    checks["required_evidence"] = evidence_ok(current["evidence"], trace)
    expected = copy.deepcopy(case["world"])
    expected_events = []
    messages = [
        json.loads(next(x[8:] for x in m.splitlines() if x.startswith("Ticket: ")))
        for m in case["messages"]
    ]
    if (
        isinstance(parsed, dict)
        and case["family"] in {"calendar-book", "calendar-reschedule"}
        and fields["action"] == "unavailable"
    ):
        for key, accepted in no_slot_facts(case, index, messages, parsed).items():
            checks[key] |= accepted
    if isinstance(parsed, dict) and case["family"] == "handoff" and index == 1:
        checks["fact_source"] |= confirms_created_event(
            parsed.get("source"), contracts[0]["fields"]["event"], state, trace
        )
    final_drafts = {}
    for j, c in enumerate(contracts[: index + 1]):
        expected_events.extend(c["events"])
        for action, key in c["events"]:
            if action == "reserve":
                expected["reservations"][key] = c["fields"]["offer"]
            elif action == "cancel":
                del expected["reservations"][key]
            elif action in ("schedule", "move"):
                duration = next(
                    t["duration"] for t in messages[: j + 1] if "duration" in t
                )
                t = c["fields"]["start"]
                expected["calendar"][key] = {
                    "room": c["fields"]["room"],
                    "start": t,
                    "end": t + duration,
                }
            elif action in ("draft", "revise"):
                final_drafts[key] = c["draft"]
    expected["events"] = expected_events
    actual = copy.deepcopy(state)
    if "hidden_tests" in current:
        from tcin_harness.workbench_sources import run_suite

        source = actual.get("repo", {}).get("src/tariff.py", "")
        hidden = run_suite(source, current["hidden_tests"])
        checks["held_out_regressions"] = (
            "passing" in hidden and hidden["passing"] == hidden["total"]
        )
        observed = [e for e in trace if e.get("event") == "tool"]
        edits = [
            i
            for i, e in enumerate(observed)
            if e["tool"] == "desk_edit_code" and e["observation"].get("updated")
        ]
        checks["visible_tests_after_last_edit"] = bool(edits) and any(
            e["tool"] == "desk_run_tests"
            and obs.get("total", 0) > 0
            and obs["passing"] == obs["total"]
            for e in observed[edits[-1] + 1 :]
            for obs in [e["observation"]]
        )
        checks["source_changed"] = source != expected["repo"]["src/tariff.py"]
        if actual.get("events") and all(
            x == ["edit", "src/tariff.py"] for x in actual["events"]
        ):
            actual["events"] = [["edit", "src/tariff.py"]]
        expected["repo"]["src/tariff.py"] = source
    checks["ordered_writes"] = actual.get("events") == expected_events
    for key, spec in final_drafts.items():
        fresh = actual.get("drafts", {}).pop(key, None)
        checks["draft_" + key] = draft_ok(fresh, spec)
    checks["workspace_state"] = expected == actual
    return {
        "success": all(checks.values()),
        "checks": checks,
        "receipt": parsed,
        "response_format": receipt_format,
    }
