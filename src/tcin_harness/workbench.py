"""Private, side-effect-free service, document, calendar and draft tools for Workbench v2."""

import copy

FIELDS = {
    "desk_project_files": ("List source files in the local repository.", {}),
    "desk_read_code": ("Read one file in the local repository.", {"path": "string"}),
    "desk_edit_code": (
        "Replace an exact, unique text span in the local arithmetic source file.",
        {"path": "string", "old": "string", "new": "string"},
    ),
    "desk_run_tests": (
        "Run public regression examples using a bounded arithmetic grammar.",
        {},
    ),
    "desk_search_web": (
        "Search the frozen source catalogue by keywords. Returns titles and URLs.",
        {"query": "string"},
    ),
    "desk_open_page": (
        "Read a snapshot including provenance, date, and numbered passages.",
        {"url": "string"},
    ),
    "desk_find_files": (
        "Find versioned documents by workspace name.",
        {"workspace": "string"},
    ),
    "desk_read_file": (
        "Read the named document including its effective rules.",
        {"document": "string"},
    ),
    "desk_offers": (
        "List offers, unit prices, availability and included features.",
        {},
    ),
    "desk_reservations": ("List current workspace reservations.", {}),
    "desk_reserve": (
        "Reserve an available offer in this local workspace.",
        {"offer": "string"},
    ),
    "desk_cancel": (
        "Cancel one active local reservation by ID.",
        {"reservation": "string"},
    ),
    "desk_ledger": ("Read the local invoice and credit-note register.", {}),
    "desk_stock": ("Read warehouse quantities and blocked inventory.", {}),
    "desk_calendar": ("Read room bookings and calendar opening hours.", {}),
    "desk_event": (
        "Create a local event, or move its existing ID. Times use whole minutes since midnight.",
        {"event": "string", "room": "string", "start": "integer", "end": "integer"},
    ),
    "desk_contacts": ("List project contacts and roles in the local office.", {}),
    "desk_drafts": ("Read saved, unsent message drafts.", {}),
    "desk_save_draft": (
        "Create or update an unsent local draft; use an empty draft ID to create.",
        {"draft": "string", "to": "string", "subject": "string", "body": "string"},
    ),
}

APP_TOOLS = {
    "code": (
        "desk_project_files",
        "desk_read_code",
        "desk_edit_code",
        "desk_run_tests",
    ),
    "web": ("desk_search_web", "desk_open_page"),
    "service": ("desk_offers", "desk_reservations", "desk_reserve", "desk_cancel"),
    "ledger": ("desk_ledger",),
    "stock": ("desk_stock",),
    "calendar": ("desk_calendar", "desk_event"),
    "mail": ("desk_contacts", "desk_drafts", "desk_save_draft"),
}


def schemas(state):
    """Expose the current office apps; all reads and writes stay inside episode state."""
    names = [
        *(("desk_find_files", "desk_read_file") if "files" in state else ()),
        *(t for app in state["apps"] for t in APP_TOOLS[app]),
    ]
    if state["schema_reverse"]:
        names.reverse()
    return [
        {
            "name": n,
            "description": FIELDS[n][0],
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in FIELDS[n][1].items()},
                "required": list(FIELDS[n][1]),
                "additionalProperties": False,
            },
        }
        for n in names
    ]


def execute(state, name, args):
    """Enforce input schemas, availability, conflicts and unsent drafts."""
    if name not in {s["name"] for s in schemas(state)}:
        return {"error": "unknown tool"}
    fields = FIELDS[name][1]
    if (
        not isinstance(args, dict)
        or set(args) != set(fields)
        or any(
            type(args[k]) is not (int if t == "integer" else str)
            for k, t in fields.items()
        )
    ):
        return {"error": "invalid arguments"}
    if name in APP_TOOLS["code"] + APP_TOOLS["web"]:
        from . import workbench_sources

        return workbench_sources.execute(state, name, args)
    if name == "desk_find_files":
        return {
            "files": [
                {k: f[k] for k in ("id", "workspace", "status", "title")}
                for f in state["files"]
                if f["workspace"].casefold() == args["workspace"].casefold()
            ]
        }
    if name == "desk_read_file":
        file = next((x for x in state["files"] if x["id"] == args["document"]), None)
        return copy.deepcopy(file) if file else {"error": "unknown document"}
    if name in (
        "desk_offers",
        "desk_reservations",
        "desk_ledger",
        "desk_stock",
        "desk_contacts",
        "desk_drafts",
    ):
        key = name.removeprefix("desk_")
        return {key: copy.deepcopy(state[key])}
    if name == "desk_calendar":
        return {
            "calendar": copy.deepcopy(state["calendar"]),
            "open": state["hours"][0],
            "close": state["hours"][1],
        }
    if name == "desk_reserve":
        offer = next(
            (o for o in state["offers"] if o["id"] == args["offer"] and o["available"]),
            None,
        )
        ident = "R-" + args["offer"]
        if not offer or ident in state["reservations"]:
            return {"error": "offer unavailable"}
        state["reservations"][ident] = offer["id"]
        state["events"].append(["reserve", ident])
        return {"reservation": ident}
    if name == "desk_cancel":
        ident = args["reservation"]
        if ident not in state["reservations"]:
            return {"error": "no such reservation"}
        del state["reservations"][ident]
        state["events"].append(["cancel", ident])
        return {"cancelled": ident}
    if name == "desk_event":
        event = args["event"] or "EV-NEW"
        start, end = args["start"], args["end"]
        if (
            args["event"]
            and event not in state["calendar"]
            or not args["event"]
            and event in state["calendar"]
            or args["room"] not in state["rooms"]
            or not state["hours"][0] <= start < end <= state["hours"][1]
        ):
            return {"error": "invalid slot or event"}
        if any(
            e["room"] == args["room"] and start < e["end"] and e["start"] < end
            for i, e in state["calendar"].items()
            if i != event
        ):
            return {"error": "room conflict"}
        state["calendar"][event] = {k: args[k] for k in ("room", "start", "end")}
        state["events"].append(["move" if args["event"] else "schedule", event])
        return {"event": event, **state["calendar"][event]}
    ident = args["draft"] or "DF-NEW"
    if (
        args["draft"]
        and ident not in state["drafts"]
        or not args["draft"]
        and ident in state["drafts"]
        or args["to"] not in {c["address"] for c in state["contacts"]}
        or not all(0 < len(args[k].strip()) <= 3000 for k in ("subject", "body"))
    ):
        return {"error": "invalid draft or recipient"}
    state["drafts"][ident] = {
        "to": args["to"],
        "subject": args["subject"],
        "body": args["body"],
        "sent": False,
    }
    state["events"].append(["revise" if args["draft"] else "draft", ident])
    return {"draft": ident, "sent": False}
