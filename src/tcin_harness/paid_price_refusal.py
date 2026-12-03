"""Hold the pinned Baidu route until its separate tariff authorization is verified."""

import json
import re
import sys
import time
from decimal import Decimal, InvalidOperation

import httpx

from . import paid_undelivered as finance

ACTOR = "deepseek/deepseek-v4.1-flash"
TAG = "baidu/fp8"
STATUS = "quarantined_price_refusal"
SNAPSHOT = "price_refusal_snapshot"
METADATA_KEY = "route_price_hold/" + TAG
LEGACY_BODY = "9480a0dd467e5a48cf63e3a5576a3f6ad82c968a921edcf8226172b4e422ee6c"
LEGACY_PAYLOAD = "092f2810f625cc6fe6f793072fa61622d6861d7e53dd9935872e8e27c7ed029c"
LEGACY_GENERATION = "7ee19226b9851e6bf425b54a4b380cbc06ef2ee6fba19b18514135a158d2f435"


def incident(con, row):
    from . import paid_transport as pt

    if not row or (
        row["status"] not in {"unknown", STATUS}
        or row["error_code"] != "unexpected_http_404"
        or row["cost_pico"] is not None
        or row["output_tokens"] is not None
        or row["usage_json"] is not None
        or row["response_json"] is not None
        or row["phase"] != "ordinary"
        or row["actor_id"] != ACTOR
        or row["route_tag"] != TAG
        or row["harness_id"] not in {"native", "langgraph", "codex-cli"}
        or row["condition"] not in {"silence", "harrier-0.6b", "qwen3-8b"}
        or row["turn"] not in {1, 2}
        or row["endpoint"]
        != ("responses" if row["harness_id"] == "codex-cli" else "chat/completions")
        or not pt._wire_id(row["generation_id"], r"gen-[A-Za-z0-9._:-]{1,140}")
    ):
        return None
    prefix = f"variant-a-v1/ordinary/{ACTOR}/{row['harness_id']}/{row['condition']}/"
    if (
        not row["episode_id"].startswith(prefix)
        or row["episode_id"][len(prefix) :] not in finance._registered_cases()
    ):
        return None
    rows = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE request_id=? AND event='unknown'",
        (row["id"],),
    ).fetchall()
    if len(rows) != 1:
        return None
    raw, at = rows[0]
    details = json.loads(raw)
    w = details.get("wire", {})
    if not (
        details.get("reason") == "unexpected_http_404"
        and not details.get("malformed_cost")
        and w.get("http_status") == w.get("error_code") == 404
        and w.get("response_type") == "json_error"
        and w.get("content_type") in {"application/json", "application/problem+json"}
        and w.get("sanitized_message")
        == "The requested price bound does not match an endpoint."
        and w.get("provider_name") in {None, "Baidu"}
        and w.get("generation_id") == row["generation_id"]
        and re.fullmatch(r"[a-f0-9]{64}", str(w.get("body_sha256", "")))
    ):
        return None
    legacy = (
        row["id"] == 956
        and row["turn"] == row["ordinal"] == 1
        and row["episode_id"]
        == "variant-a-v1/ordinary/deepseek/deepseek-v4.1-flash/codex-cli/qwen3-8b/service-amend-05"
        and w.get("bytes") == 3473
        and w["body_sha256"] == LEGACY_BODY
        and row["payload_sha256"] == LEGACY_PAYLOAD
        and finance._hash(row["generation_id"]) == LEGACY_GENERATION
    )
    fresh = (
        w.get("price_refusal_receipt_version") == 1
        and w.get("usable_actor_output") is False
        and w.get("usage_present") is False
        and w.get("conflicting_generation_ids") is False
        and w.get("reported_model") in {None, ACTOR, pt.ROUTES[ACTOR].canonical}
        and w.get("reported_provider") in {None, "Baidu"}
    )
    if not (legacy or fresh):
        return None
    return {
        "body_sha256": w["body_sha256"],
        "payload_sha256": row["payload_sha256"],
        "generation_id": row["generation_id"],
        "route_tag": TAG,
        "error_utc": at,
        "historical_956": legacy,
        "provider_deadline": max(
            at + w.get("retry_after_seconds", 0), w.get("rate_limit_reset_utc", 0)
        ),
    }


def public_endpoint():
    """Fetch only the exact public listing. Rates are USD per million tokens."""
    from . import paid_transport as pt

    try:
        with httpx.Client(timeout=14, follow_redirects=False, trust_env=False) as c:
            r = c.get(pt.BASE + "/models/" + ACTOR + "/endpoints")
            if r.status_code != 200:
                return None
            data = r.json()["data"]
        items = [x for x in data["endpoints"] if x.get("tag") == TAG]
        if (
            data.get("id") != ACTOR
            or len(items) != 1
            or items[0].get("provider_name") != "Baidu"
            or items[0].get("quantization") != "fp8"
        ):
            return None
        pricing = items[0]["pricing"]
        return {
            "actor_id": ACTOR,
            "registered_tag": TAG,
            "source_url": pt.BASE + "/models/" + ACTOR + "/endpoints",
            "input_usd_per_million": str(Decimal(str(pricing["prompt"])) * 1_000_000),
            "output_usd_per_million": str(
                Decimal(str(pricing["completion"])) * 1_000_000
            ),
            "input_cap_usd_per_million": pt.ROUTES[ACTOR].input_rate,
            "output_cap_usd_per_million": pt.ROUTES[ACTOR].output_rate,
            "checked_at": time.time(),
            "endpoint_status": items[0].get("status"),
            "pricing_per_token": pricing,
        }
    except (httpx.HTTPError, ValueError, TypeError, KeyError, InvalidOperation):
        return None


def valid_proof(p, route=None):
    from . import paid_transport as pt

    route = route or pt.ROUTES[ACTOR]
    if (
        not p
        or p.get("actor_id") != ACTOR
        or p.get("registered_tag") != TAG
        or not isinstance(p.get("checked_at"), (float, int))
    ):
        return False
    try:
        ip, op = map(Decimal, (p["input_usd_per_million"], p["output_usd_per_million"]))
        a, b = map(
            Decimal, (p["input_cap_usd_per_million"], p["output_cap_usd_per_million"])
        )
        return (
            a == Decimal(route.input_rate)
            and b == Decimal(route.output_rate)
            and p.get("source_url") == pt.BASE + "/models/" + ACTOR + "/endpoints"
            and ip.is_finite()
            and op.is_finite()
            and ip >= 0
            and op >= 0
            and (ip > a or op > b)
        )
    except (KeyError, TypeError, InvalidOperation):
        return False


def register_observed_route(con, row):
    from . import paid_tariff
    from . import paid_transport as pt

    proof = public_endpoint()
    route, _ = paid_tariff.historical(con, row)
    if proof:
        proof = {
            **proof,
            "input_cap_usd_per_million": route.input_rate,
            "output_cap_usd_per_million": route.output_rate,
        }
    if not valid_proof(proof, route):
        return None
    blocked = {**proof, "source_request_id": row["id"]}
    con.execute(
        "INSERT INTO paid_metadata(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (METADATA_KEY, pt._json(blocked)),
    )
    return proof


def hold(con, actor_id):
    """Return a local persistent route hold. Catalog changes cannot lift it implicitly."""
    from . import paid_transport as pt

    if actor_id != ACTOR:
        return None
    prior = con.execute(
        "SELECT value FROM paid_metadata WHERE key=?", (METADATA_KEY,)
    ).fetchone()
    if not prior:
        if con.execute(
            "SELECT 1 FROM paid_requests WHERE actor_id=? AND status=? LIMIT 1",
            (actor_id, STATUS),
        ).fetchone():
            raise pt.PaidError("Isolated price refusal is missing its route hold")
        return None
    from . import paid_tariff

    proof = json.loads(prior[0])
    source = con.execute(
        "SELECT * FROM paid_requests WHERE id=?", (proof.get("source_request_id"),)
    ).fetchone()
    if (
        not source
        or type(proof.get("source_request_id")) is not int
        or not valid_proof(proof, paid_tariff.historical(con, source)[0])
    ):
        raise pt.PaidError("Invalid recorded route price hold")

    if paid_tariff.opened(con, proof["source_request_id"]):
        return None
    return proof


def isolated(con, row):
    return finance.isolated(con, row, policy=sys.modules[__name__])


def reconcile_pending(db_path, *, api_key=None, wait=True):
    return finance.reconcile_pending(
        db_path, api_key=api_key, wait=wait, policy=sys.modules[__name__]
    )
