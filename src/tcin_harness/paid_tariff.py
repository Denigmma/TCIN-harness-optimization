"""Baidu tariff amendment, historical wire identity and one price-refusal replacement."""

import hashlib
import json
import sqlite3
import time
from dataclasses import replace
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from pathlib import Path

from . import paid_price_refusal as price
from . import paid_route_change as change
from . import paid_undelivered as finance

SOURCE = 956
EVENT = "price_recovery_authorized"
RETRY = "retry_price_refusal"


def approval_document():
    """The sole admissible higher ceiling is bound to the original refusal and study limits."""
    return {
        "request_id": SOURCE,
        "payload_sha256": price.LEGACY_PAYLOAD,
        "actor_id": price.ACTOR,
        "route_tag": price.TAG,
        "input_usd_per_million": "0.30",
        "output_usd_per_million": "1.20",
        "ordinary_usd": 36,
        "hard_usd": 40,
        "user_approved": True,
    }


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _rates(approval):
    from . import paid_transport as pt

    base = pt.ROUTES[price.ACTOR]
    if approval is None:
        return base, None
    if pt._json(approval) != pt._json(approval_document()) or (
        pt.ORDINARY,
        pt.HARD,
    ) != (36 * pt.SCALE, 40 * pt.SCALE):
        raise pt.PaidError("Price amendment differs from the approved scope or limits")
    inp, out = approval["input_usd_per_million"], approval["output_usd_per_million"]
    return replace(
        base, input_rate=inp, output_rate=out, max_input_rate=inp, max_output_rate=out
    ), _hash(pt._json(approval).encode())


def _check_quote(quote, route, *, fresh):
    """Validate exact endpoint, availability, and all known billable components."""
    from . import paid_transport as pt

    try:
        if not (
            quote
            and quote["actor_id"] == price.ACTOR
            and quote["registered_tag"] == price.TAG
            and quote["source_url"] == pt.BASE + "/models/" + price.ACTOR + "/endpoints"
            and quote.get("endpoint_status") == 0
            and type(quote["endpoint_status"]) is int
            and (not fresh or 0 <= time.time() - quote["checked_at"] <= 60)
        ):
            raise ValueError
        rates = quote["pricing_per_token"]
        if not isinstance(rates, dict) or not {"prompt", "completion"} <= rates.keys():
            raise ValueError
        for field, value in rates.items():
            amount = Decimal(str(value))
            if field == "discount":
                # The published token prices already include this fractional discount.
                if not amount.is_finite() or not 0 <= amount <= 1:
                    raise ValueError
                continue
            per_million = amount * 1_000_000
            bound = (
                Decimal(route.input_rate)
                if field in {"prompt", "input_cache_read", "input_cache_write"}
                else Decimal(route.output_rate)
                if field in {"completion", "internal_reasoning"}
                else Decimal(0)
            )
            if not per_million.is_finite() or not 0 <= per_million <= bound:
                raise ValueError
        if any(
            Decimal(quote[name + "_usd_per_million"])
            != Decimal(str(rates[field])) * 1_000_000
            for name, field in (("input", "prompt"), ("output", "completion"))
        ):
            raise ValueError
    except (ValueError, KeyError, TypeError, InvalidOperation):
        raise pt.PaidError(
            "The exact Baidu endpoint, fees or price ceiling cannot be verified"
        ) from None


def _registration(con):
    """Load the same durable grant from its state marker and its original audit record."""
    from . import paid_transport as pt

    marker = con.execute(
        "SELECT value FROM paid_metadata WHERE key=?", (EVENT,)
    ).fetchone()
    events = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id=? AND event=?",
        (SOURCE, EVENT),
    ).fetchall()
    if not marker and not events:
        if con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='paid_request_tariffs'"
        ).fetchone():
            raise pt.PaidError("Historical tariff grant is missing")
        return None
    if not marker or len(events) != 1 or events[0][0] != marker[0]:
        raise pt.PaidError("Missing or conflicting tariff authorization")
    grant = json.loads(marker[0])
    route, approval_hash = _rates(grant["approval"])
    fields = {k: v for k, v in grant.items() if k != "rate_sha256"}
    if (
        grant["request_id"] != SOURCE
        or grant["approval_sha256"] != approval_hash
        or grant["input_rate"] != route.input_rate
        or grant["output_rate"] != route.output_rate
        or grant["rate_sha256"] != _hash(pt._json(fields).encode())
    ):
        raise pt.PaidError("Invalid tariff amendment identity")
    _check_quote(grant["quote"], route, fresh=False)
    return grant


def active_route(con, actor_id):
    """Return the active ceilings for forecasting. Historical receipts keep their own basis."""
    from . import paid_transport as pt

    if actor_id != price.ACTOR:
        return pt.ROUTES[actor_id]
    grant = _registration(con)
    override = change.selection(con)
    if override:
        return override[0]
    return _rates(grant["approval"])[0] if grant else pt.ROUTES[actor_id]


def projected_cost_pico(con, row, *, route=None):
    """Reprice known Baidu token counts without assuming cache discounts. Holds stay separate."""
    from . import paid_transport as pt

    paid = row["cost_pico"] or 0
    if row["actor_id"] != price.ACTOR:
        return paid
    route = route or active_route(con, price.ACTOR)
    base = pt.ROUTES[price.ACTOR]
    if route == base:
        return paid
    if pt._integer(row["input_tokens"]) and pt._integer(row["output_tokens"]):
        modeled = pt._money(
            (
                Decimal(route.max_input_rate) * row["input_tokens"]
                + Decimal(route.max_output_rate) * row["output_tokens"]
            )
            / 1_000_000
        )
    else:
        factor = max(
            Decimal(route.max_input_rate) / Decimal(base.max_input_rate),
            Decimal(route.max_output_rate) / Decimal(base.max_output_rate),
        )
        modeled = int((paid * factor).to_integral_value(rounding=ROUND_CEILING))
    return max(paid, modeled)


def _source(con):
    from . import paid_transport as pt

    row = con.execute("SELECT * FROM paid_requests WHERE id=?", (SOURCE,)).fetchone()
    if not (
        row and price.isolated(con, row) and price.incident(con, row)["historical_956"]
    ):
        raise pt.PaidError("The pinned original refusal lacks its financial evidence")
    return row


def authorize(db_path, *, request_id=SOURCE, approval=None, api_key=None):
    """Open only the pinned route after explicit registration and fresh read-only checks."""
    from . import paid_transport as pt

    if type(request_id) is not int or request_id != SOURCE:
        raise pt.PaidError("Unregistered price-refusal source")
    route, approval_hash = _rates(approval)
    key = pt._key(api_key)
    with pt._exclusive(db_path), pt._conn(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        baseline = json.loads(
            con.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()[0]
        )
        if baseline["binding"] != pt._binding(key):
            raise pt.PaidError("Wrong bound study key")
        source = _source(con)
        prior = _registration(con)
        if prior:
            if prior["approval_sha256"] != approval_hash:
                raise pt.PaidError(
                    "Changing a registered price amendment requires a new review"
                )
            return prior
        held = price.hold(con, price.ACTOR)
        if (
            not held
            or held["source_request_id"] != SOURCE
            or time.time() < finance.deadline(con, source, policy=price)
        ):
            raise pt.PaidError("Price recovery is not yet available for this source")
        if con.execute("""SELECT 1 FROM paid_requests WHERE status NOT IN
            ('settled','rejected','quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') LIMIT 1""").fetchone():
            raise pt.PaidError(
                "Resolve outstanding charges before registering a new tariff"
            )
        quote = price.public_endpoint()
        _check_quote(quote, route, fresh=True)
        finance.revalidate_before_send(
            con, key, source, policy=price, event="price_refusal_activation_check"
        )
        cutoff = con.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
        grant = {
            "status": EVENT,
            "request_id": SOURCE,
            "approval": approval,
            "approval_sha256": approval_hash,
            "input_rate": route.input_rate,
            "output_rate": route.output_rate,
            "through_request_id": cutoff,
            "quote": quote,
            "original_price_hold": held,
            "registered_utc": time.time(),
        }
        grant["rate_sha256"] = _hash(pt._json(grant).encode())
        con.execute(
            "CREATE INDEX IF NOT EXISTS paid_request_audits ON paid_audits(request_id,event)"
        )
        con.execute("""CREATE TABLE paid_request_tariffs(
          request_id INTEGER PRIMARY KEY REFERENCES paid_requests(id),
          canonical_sha256 TEXT NOT NULL, wire_sha256 TEXT NOT NULL, rate_sha256 TEXT NOT NULL,
          input_rate TEXT NOT NULL, output_rate TEXT NOT NULL)""")
        con.execute(
            "INSERT INTO paid_metadata(key,value) VALUES(?,?)", (EVENT, pt._json(grant))
        )
        pt._audit(con, SOURCE, EVENT, grant)
        return grant


def opened(con, source_id):
    """A later refusal cannot inherit the initial authorization."""
    if source_id != SOURCE or not _registration(con):
        return False
    _source(con)
    return not con.execute(
        "SELECT 1 FROM paid_requests WHERE actor_id=? AND id>? AND status=? LIMIT 1",
        (price.ACTOR, SOURCE, price.STATUS),
    ).fetchone()


def can_retry(con, row, chain=None):
    from . import paid_transport as pt

    if (
        not row
        or row["id"] != SOURCE
        or row["status"] != price.STATUS
        or not opened(con, SOURCE)
    ):
        return False
    if chain is None:
        chain = pt._decision_rows(
            con,
            tuple(row[k] for k in pt.SCOPE_FIELDS),
            pt.logical_ordinal(row["ordinal"]),
        )
    return len(chain) == 1 and chain[0]["id"] == SOURCE


def wire_payload(canonical, route):
    """Derive the outbound wire by changing exactly the two registered monetary fields."""
    from . import paid_transport as pt

    body = json.loads(canonical)
    original = pt.ROUTES[price.ACTOR]
    provider = body.get("provider", {})
    caps = provider.get("max_price")
    if (
        body.get("model") != price.ACTOR
        or provider.get("only") != [price.TAG]
        or provider.get("allow_fallbacks") is not False
        or provider.get("require_parameters") is not True
        or caps
        != {
            "prompt": float(original.input_rate),
            "completion": float(original.output_rate),
            "request": 0,
        }
        or pt._json(body).encode() != canonical
    ):
        raise pt.PaidError("Unrecognized canonical Baidu wire")
    provider["only"] = [route.tag]
    caps.update(prompt=float(route.input_rate), completion=float(route.output_rate))
    result = pt._json(body).encode()
    if len(result) > pt.MAX_BODY:
        raise pt.PaidError("Amended payload exceeds byte ceiling")
    return result


def prepare(con, actor_id, canonical, *, candidate=None):
    """Derive a wire and the immutable rate basis under the global dispatch lock."""
    from . import paid_transport as pt

    grant = _registration(con) if actor_id == price.ACTOR else None
    if not grant:
        if candidate:
            raise pt.PaidError("Candidate needs registered financial ceilings")
        return canonical, pt.ROUTES[actor_id], None
    route, rate_hash = (
        candidate
        or change.selection(con)
        or (
            _rates(grant["approval"])[0],
            grant["rate_sha256"],
        )
    )
    wire = wire_payload(canonical, route)
    return (
        wire,
        route,
        {
            "canonical_sha256": _hash(canonical),
            "wire_sha256": _hash(wire),
            "rate_sha256": rate_hash,
            "input_rate": route.input_rate,
            "output_rate": route.output_rate,
        },
    )


def record(con, rid, tariff):
    con.execute(
        """INSERT INTO paid_request_tariffs(request_id,canonical_sha256,wire_sha256,rate_sha256,input_rate,output_rate)
       VALUES(:request_id,:canonical_sha256,:wire_sha256,:rate_sha256,:input_rate,:output_rate)""",
        {"request_id": rid, **tariff},
    )


def historical(con, row):
    """Verify both durable wire records and recover the per-send financial ceiling."""
    from . import paid_transport as pt

    actor = row["actor_id"]
    if actor == "z-ai/glm-5.3-flash" and row["route_tag"] == "siliconflow/fp8":
        return pt.Route(
            "siliconflow/fp8",
            "SiliconFlow",
            "z-ai/glm-5.3-flash-20260826",
            "0.1",
            "0.4",
            "0.1",
            "0.4",
            1048576,
        ), row["payload_sha256"]
    if actor == "z-ai/glm-5.3-flash" and row["route_tag"] == "near-ai/fp8":
        # Preserve the exact original ceiling when inspecting the first scenario.
        return pt.Route(
            "near-ai/fp8",
            "Near AI",
            "z-ai/glm-5.3-flash-20260826",
            "0.08",
            "0.5",
            "0.08",
            "0.5",
            1048576,
        ), row["payload_sha256"]
    grant = _registration(con) if actor == price.ACTOR else None
    if not grant or row["id"] <= grant["through_request_id"]:
        return pt.ROUTES[actor], row["payload_sha256"]
    saved = con.execute(
        "SELECT canonical_sha256,wire_sha256,rate_sha256,input_rate,output_rate FROM paid_request_tariffs WHERE request_id=?",
        (row["id"],),
    ).fetchone()
    audits = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id=? AND event='reserve'",
        (row["id"],),
    ).fetchall()
    if not saved or len(audits) != 1:
        raise pt.PaidError("Missing historical tariff evidence")
    trial = pt.trial.historical(con, row) if row["phase"] == "qualification" else None
    route, rate_hash = (
        trial
        or change.selection(con, row["id"])
        or (
            _rates(grant["approval"])[0],
            grant["rate_sha256"],
        )
    )
    if row["route_tag"] != route.tag:
        raise pt.PaidError("Physical route conflicts with its provider epoch")
    info = json.loads(audits[0][0]).get("tariff")
    expected = {
        "canonical_sha256": row["payload_sha256"],
        "wire_sha256": saved[1],
        "rate_sha256": rate_hash,
        "input_rate": route.input_rate,
        "output_rate": route.output_rate,
    }
    if info != expected or tuple(saved) != tuple(expected.values()):
        raise pt.PaidError("Inconsistent historical tariff evidence")
    return route, saved[1]


def verify_charge(con, request_id, inputs, outputs, charged):
    """Check settled or reconciled charges against the rate attached to this physical send."""
    from . import paid_transport as pt

    row = con.execute(
        "SELECT * FROM paid_requests WHERE id=?", (request_id,)
    ).fetchone()
    route, _ = historical(con, row)
    grant = _registration(con)
    if not grant or request_id <= grant["through_request_id"]:
        return True
    allowed = pt._money(
        (
            Decimal(route.max_input_rate) * inputs
            + Decimal(route.max_output_rate) * outputs
        )
        / 1_000_000
    )
    return charged <= allowed


def verify_row(con, row, canonical):
    from . import paid_transport as pt

    route, digest = historical(con, row)
    wire = (
        wire_payload(canonical, route) if row["actor_id"] == price.ACTOR else canonical
    )
    if (
        _hash(canonical) != row["payload_sha256"]
        or _hash(wire) != digest
        or len(wire) != row["request_bytes"]
    ):
        raise pt.PaidError("Canonical or financial wire changed since reservation")
    return True


def verify_replay_payload(db_or_con, request_id, raw):
    """Check saved canonical and actual hashes when replay bypasses the live client."""
    from . import paid_transport as pt

    if not isinstance(db_or_con, sqlite3.Connection):
        with sqlite3.connect(
            Path(db_or_con).resolve().as_uri() + "?mode=ro", uri=True
        ) as con:
            con.row_factory = sqlite3.Row
            con.execute("BEGIN")
            return verify_replay_payload(con, request_id, raw)
    cursor = db_or_con.cursor()
    cursor.row_factory = sqlite3.Row
    row = cursor.execute(
        "SELECT * FROM paid_requests WHERE id=?", (request_id,)
    ).fetchone()
    if not row or row["status"] != "settled":
        raise pt.PaidError("Replay requires a settled source")
    if row["route_tag"] in change.OPTIONS and row["actor_id"] == price.ACTOR:
        chain = pt._decision_rows(
            db_or_con,
            tuple(row[k] for k in pt.SCOPE_FIELDS),
            pt.logical_ordinal(row["ordinal"]),
        )
        if chain[-1]["id"] != row["id"]:
            raise pt.PaidError("Invalid migrated replay source")
    return verify_row(db_or_con, row, raw)


def verify_price_link(con, old, new):
    from . import paid_transport as pt

    grant = _registration(con)
    if not grant or old["id"] != SOURCE or _source(con)["id"] != SOURCE:
        raise pt.PaidError("Unregistered price replacement")
    historical(con, new)
    checks = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE request_id=? AND event='price_refusal_pre_dispatch'",
        (SOURCE,),
    ).fetchall()
    if len(checks) != 1:
        raise pt.PaidError("Missing final price replacement evidence")
    quote = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE request_id=? AND event='price_refusal_quote' AND created_utc<=? ORDER BY id DESC LIMIT 1",
        (SOURCE, checks[0][1]),
    ).fetchone()
    if not quote:
        raise pt.PaidError("Missing final price quote")
    _check_quote(json.loads(quote[0]), historical(con, new)[0], fresh=False)
    if not 0 <= new["created_utc"] - quote[1] <= 60:
        raise pt.PaidError("Stale final price quote")
    proof = json.loads(checks[0][0])
    info = price.incident(con, old)
    if not (
        all(proof.get(k) == v for k, v in info.items())
        and proof.get("generation_http") == proof.get("content_http") == 404
        and max(
            grant["registered_utc"], info["provider_deadline"], info["error_utc"] + 900
        )
        <= checks[0][1]
        <= new["created_utc"]
    ):
        raise pt.PaidError("Invalid final price replacement evidence")


def check_market(con, row):
    """Immediately before a replacement, require a current quote within the registered ceiling."""
    from . import paid_transport as pt

    quote = price.public_endpoint()
    _check_quote(quote, active_route(con, price.ACTOR), fresh=True)
    pt._audit(con, row["id"], "price_refusal_quote", quote)
    return quote
