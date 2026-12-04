"""Run a narrowly scoped qualification through the existing financial ledger.

Only the named two-turn synthetic episodes use the candidate before activation.
Their costs and unresolved exposure stay in both the shared qualification and
ordinary totals. No success here changes the ordinary route.
"""

import hashlib
import json
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from . import paid_route_change as change
from . import paid_transport as pt

HARNESSES = ("codex-cli", "native", "langgraph")
PREFIX = "provider-check-"
GRANT = "provider_trial_v1:"
SEAL = "provider_trial_pass_v1:"
_ACTIVE = set()


@contextmanager
def permit(db_path, tag, harness):
    """Open one synthetic episode in this dispatcher, including its local bridge thread."""
    identity = (Path(db_path).resolve(), episode(tag, harness))
    if _ACTIVE:
        raise pt.PaidError("A technical qualification is already active")
    _ACTIVE.add(identity)
    try:
        yield
    finally:
        _ACTIVE.remove(identity)


def case(tag):
    change.target(tag)
    return PREFIX + tag.replace("/", "-")


def episode(tag, harness):
    return (
        f"variant-a-v1/qualification/{change.ACTOR}/{harness}/qualification/{case(tag)}"
    )


def receipt_path(study, tag, harness):
    return Path(study) / "qualification" / "providers" / case(tag) / (harness + ".json")


def document(tag):
    route = change.target(tag)
    return {
        "purpose": "technical-only",
        "actor": change.ACTOR,
        "route": tag,
        "input_cap": route.input_rate,
        "output_cap": route.output_rate,
        "harnesses": list(HARNESSES),
        "case": case(tag),
        "max_turns": 2,
        "qualification_usd": 1,
        "ordinary_including_qualification_usd": 36,
        "hard_usd": 40,
    }


def _read(con, name):
    row = con.execute("SELECT value FROM paid_metadata WHERE key=?", (name,)).fetchone()
    copies = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id IS NULL AND event=?",
        (name,),
    ).fetchall()
    if not row and not copies:
        return None
    if not row or len(copies) != 1 or copies[0][0] != row[0]:
        raise pt.PaidError("Missing or conflicting provider trial evidence")
    return json.loads(row[0])


def _save(con, name, value):
    con.execute("INSERT INTO paid_metadata VALUES (?,?)", (name, pt._json(value)))
    pt._audit(con, None, name, value)


def check_runtime(identity):
    """Require an explicit registered revision and a complete software fingerprint."""
    if (
        not isinstance(identity, dict)
        or set(identity) != {"revision", "software_sha256"}
        or type(identity["revision"]) is not int
        or identity["revision"] < 0
        or not re.fullmatch("[0-9a-f]{64}", identity["software_sha256"])
    ):
        raise pt.PaidError("Missing registered candidate runtime")
    return identity


def start(db_path, approval, *, runtime):
    check_runtime(runtime)
    tag = approval.get("route") if isinstance(approval, dict) else None
    if pt._json(approval) != pt._json(document(tag)):
        raise pt.PaidError("A reviewed provider qualification document is required")
    with pt._exclusive(db_path), pt._conn(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        if (
            change.epoch(con)
            or pt.price_refusal.hold(con, change.ACTOR)
            or time.time() < pt._deadline(con)
        ):
            raise pt.PaidError(
                "Resolve the active route, ambiguity or cooldown before qualification"
            )
        prior = _read(con, GRANT + tag)
        if prior:
            if prior.get("runtime") != runtime:
                raise pt.PaidError("Candidate qualification runtime changed")
            return
        if any(
            receipt_path(Path(db_path).parent, tag, h).exists()
            or con.execute(
                "SELECT 1 FROM paid_requests WHERE episode_id=? LIMIT 1",
                (episode(tag, h),),
            ).fetchone()
            for h in HARNESSES
        ):
            raise pt.PaidError(
                "Candidate evidence exists without its original runtime grant"
            )
        if not pt.tariff._registration(con):
            raise pt.PaidError("No existing approved financial ceiling")
        quote = change.catalogue(tag)
        at = time.time()
        change.verify_quote(quote, change.target(tag), at=at)
        last = con.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
        _save(
            con,
            GRANT + tag,
            {
                "approval": approval,
                "through": last,
                "quote": quote,
                "utc": at,
                "runtime": runtime,
            },
        )


def verify_codex_restart(db_path, tag, previous):
    """Do not regenerate a time-sensitive CLI context on another UTC date.

    The technical exercise has no persistent EpisodeClock. Same-day warm-up
    still requires exact canonical and historical wire hashes on every ordinal.
    """
    with sqlite3.connect(
        Path(db_path).resolve().as_uri() + "?mode=ro", uri=True
    ) as con:
        con.execute("BEGIN")
        grant = _read(con, GRANT + tag)
        sent = con.execute(
            "SELECT created_utc,status FROM paid_requests WHERE episode_id=?",
            (episode(tag, "codex-cli"),),
        ).fetchall()
    if not sent and not previous:
        return
    if (
        not previous
        or previous.get("status") != "ready"
        or not sent
        or any(status != "settled" for _, status in sent)
    ):
        raise pt.PaidError("No verified ready Codex qualification checkpoint")
    today = datetime.fromtimestamp(time.time(), UTC).date()
    if any(
        datetime.fromtimestamp(at, UTC).date() != today
        for at in [grant["utc"], *(r[0] for r in sent)]
    ):
        raise pt.PaidError(
            "Codex qualification crossed the UTC date boundary. Stop without replay or activation."
        )


def selection(con, scope, *, row_id=None, ordinal=None, api=None):
    """Resolve either a new send or its historical tariff from a frozen scope."""
    ident, turn, harness, condition, actor, phase = scope
    name = ident.rsplit("/", 1)[-1]
    if not name.startswith(PREFIX):
        return None
    tags = [t for t in change.OPTIONS if case(t) == name]
    if len(tags) != 1:
        raise pt.PaidError("Unknown candidate trial")
    tag = tags[0]
    grant = _read(con, GRANT + tag)
    if (
        not grant
        or grant["approval"] != document(tag)
        or actor != change.ACTOR
        or phase != condition
        or phase != "qualification"
        or harness not in HARNESSES
        or ident != episode(tag, harness)
        or turn not in (1, 2)
        or not ordinal
        or not 1 <= ordinal <= 12
        or api != ("responses" if harness == "codex-cli" else "chat/completions")
        or row_id is not None
        and row_id <= grant["through"]
    ):
        raise pt.PaidError("Unapproved candidate qualification scope")
    route = change.target(tag)
    change.verify_quote(grant["quote"], route, at=grant["utc"])
    if row_id is None:
        path = Path(con.execute("PRAGMA database_list").fetchone()[2]).resolve()
        if (path, ident) not in _ACTIVE:
            raise pt.PaidError("No active technical qualification for this scope")
        if _read(con, SEAL + tag) or change.epoch(con):
            raise pt.PaidError("Provider trial closed")
        # Do not reissue a failed ordinal or skip an earlier failed decision.
        prior = con.execute(
            "SELECT turn,ordinal,status FROM paid_requests WHERE episode_id=? ORDER BY id",
            (ident,),
        ).fetchall()
        if (
            any(r[2] != "settled" for r in prior)
            or [r[1] for r in prior if r[0] == turn] != list(range(1, ordinal))
            or (turn == 2 and sum(r[0] == 1 for r in prior) < 2)
            or (turn == 1 and any(r[0] > 1 for r in prior))
        ):
            raise pt.PaidError(
                "Provider trial cannot issue a replacement or skip a decision"
            )
    return route, change.digest(grant)


def historical(con, row):
    return selection(
        con,
        tuple(row[k] for k in pt.SCOPE_FIELDS),
        row_id=row["id"],
        ordinal=row["ordinal"],
        api=row["endpoint"],
    )


def passed(receipt):
    turns = receipt.get("turns", [])
    return bool(
        receipt.get("passed") is True
        and receipt.get("answers_match") is True
        and receipt.get("status") == "completed"
        and len(turns) == 2
        and all(
            t.get("status") == "completed"
            and re.search(r"(?<![\w-])CEDAR-7049(?![\w-])", t.get("answer") or "")
            and t["metrics"]["model_calls"] >= 2
            and any(
                e.get("event") == "tool"
                and e.get("tool") == "desk_stock"
                and e.get("advisor", {}).get("feedback")
                and e.get("observation", {}).get("stock")
                == [{"label": "CEDAR-7049", "quantity": 37}]
                for e in t["trace"]
            )
            for t in turns
        )
        and re.search(r"\b37\b", turns[1]["answer"])
    )


def _proof(study, con, tag):
    """Bind all six turns and every confirmed physical send to the candidate route."""
    route = change.target(tag)
    receipts = {}
    for harness in HARNESSES:
        path = receipt_path(study, tag, harness)
        if not path.is_file():
            raise pt.PaidError("Incomplete provider qualification")
        raw = path.read_bytes()
        receipt = json.loads(raw)
        if (
            receipt.get("id") != case(tag)
            or receipt.get("actor") != change.ACTOR
            or receipt.get("harness") != harness
            or not passed(receipt)
        ):
            raise pt.PaidError("Provider qualification did not pass all checks")
        cursor = con.cursor()
        cursor.row_factory = sqlite3.Row
        rows = cursor.execute(
            "SELECT * FROM paid_requests WHERE episode_id=? ORDER BY id",
            (episode(tag, harness),),
        ).fetchall()
        expected = [
            (i, j)
            for i, t in enumerate(receipt["turns"], 1)
            for j in range(1, t["metrics"]["model_calls"] + 1)
        ]
        if [(r["turn"], r["ordinal"]) for r in rows] != expected:
            raise pt.PaidError("Qualification is missing exact settled decisions")
        witnesses = []
        for row in rows:
            actual, wire = pt.tariff.historical(con, row)
            if (
                row["status"] != "settled"
                or not row["generation_id"]
                or row["cost_pico"] is None
                or actual != route
                or (row["actual_provider"] or "").casefold()
                != route.provider.casefold()
                or not pt.tariff.verify_charge(
                    con,
                    row["id"],
                    row["input_tokens"],
                    row["output_tokens"],
                    row["cost_pico"],
                )
            ):
                raise pt.PaidError("Incomplete provider qualification billing")
            witnesses.append(
                [
                    row["id"],
                    row["generation_id"],
                    row["cost_pico"],
                    row["payload_sha256"],
                    wire,
                ]
            )
        receipts[harness] = {
            "receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "billing_sha256": change.digest(witnesses),
            "settled": len(rows),
        }
    grant = _read(con, GRANT + tag)
    return {
        "tag": tag,
        "receipts": receipts,
        "runtime": check_runtime(grant.get("runtime")),
    }


def seal(study, tag):
    path = Path(study) / "billing.sqlite3"
    with pt._exclusive(path), pt._conn(path) as con:
        con.execute("BEGIN IMMEDIATE")
        proof = _proof(study, con, tag)
        prior = _read(con, SEAL + tag)
        if prior is None:
            _save(con, SEAL + tag, proof)
        elif prior != proof:
            raise pt.PaidError("Changed provider trial receipts")
        return proof


def require(study, con, tag):
    proof = _read(con, SEAL + tag)
    if not proof or proof != _proof(study, con, tag):
        raise pt.PaidError("All three candidate harnesses must pass before migration")
    return proof
