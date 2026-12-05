"""Preserve failed Responses envelopes privately and isolate strictly witnessed failures."""

import hashlib
import json
import re

from . import paid_undelivered as finance

STATUS = "quarantined_undelivered_responses"
SNAPSHOT = "undelivered_responses_snapshot"
RETRY = "retry_undelivered_responses"
HOLD = "bounded_responses_hold"
LEGACY_BODY = "b57d74024b859fadd1c1c85392779d1c1553b17707ca9562aeb769875653937b"
LEGACY_PAYLOAD = "c37f45d1a7547e9a3da388ea495d5e17c8efebe6b453a9e795445ea0832873d1"
LEGACY_GENERATION = "3fdff1c167f82c2f73256754fd8a0de01bd10d262cd15c235a9594e4749d9d7d"
SERVER_CODES = {
    "server_error",
    "internal_server_error",
    "provider_error",
    "service_unavailable",
    "gateway_timeout",
    "timeout",
}
SECRET = re.compile(
    r"sk-(?:or-|proj-|ant-)|bearer\s+\S+|(?:authorization|api[_-]?key|access[_-]?token|password|client[_-]?secret|cookie)\s*[\"']?\s*[:=]",
    re.IGNORECASE,
)


def _unique(items):
    obj = dict(items)
    if len(items) != len(obj):
        raise ValueError("Duplicate JSON keys")
    return obj


def _fields(body):
    """Retain allowlisted diagnostics in the ordinary journal, even for ineligible failures."""
    err = body.get("error")
    err = err if isinstance(err, dict) else {}
    failed = body.get("status")

    def code(value):
        return value if isinstance(value, str) and value in SERVER_CODES else "other"

    return {
        "responses_receipt_version": 1,
        "response_status": failed
        if failed in ("failed", "incomplete", "cancelled", "completed")
        else "other",
        "response_error_code": code(err.get("code")),
        "response_error_type": code(err.get("type"))
        if err.get("type") is not None
        else None,
        "usage_present": body.get("usage") is not None,
        "output_present": any(
            body.get(k)
            for k in (
                "output",
                "output_text",
                "choices",
                "tool_calls",
                "message",
                "content",
                "reasoning_content",
            )
        ),
    }


def capture(key, headers, raw, body, wire):
    """Keep exact failed JSON bytes outside public diagnostics and exclude echoed credentials."""
    wire.update(_fields(body))
    ids = [
        headers.get("x-openrouter-generation-id"),
        headers.get("x-generation-id"),
        body.get("generation_id"),
        body.get("id"),
    ]
    # A Responses object ID may coexist with the router's independent generation ID.
    if isinstance(ids[-1], str) and re.fullmatch(
        r"resp[-_][A-Za-z0-9._:-]{1,140}", ids[-1]
    ):
        ids.pop()
    wire["response_id_consistent"] = bool(wire.get("generation_id")) and all(
        i is None or i == wire["generation_id"] for i in ids
    )
    wire["private_envelope"] = False
    try:
        parsed = json.loads(raw, object_pairs_hook=_unique)
        text = json.dumps(parsed, ensure_ascii=False)
        if (
            parsed != body
            or key in text
            or SECRET.search(text)
            or SECRET.search(raw.decode())
        ):
            return None
    except (ValueError, UnicodeError, RecursionError):
        return None
    wire["private_envelope"] = True
    return bytes(raw)


def persist(con, rid, raw):
    """Write the private envelope atomically with its failure receipt, never into a report."""
    con.execute("""CREATE TABLE IF NOT EXISTS paid_response_errors(
        request_id INTEGER PRIMARY KEY REFERENCES paid_requests(id),
        body_sha256 TEXT NOT NULL, body BLOB NOT NULL)""")
    con.execute(
        "INSERT INTO paid_response_errors VALUES(?,?,?)",
        (rid, hashlib.sha256(raw).hexdigest(), raw),
    )


def _fresh(con, row, wire, route):
    if not (
        wire.get("private_envelope") is True
        and wire.get("response_id_consistent") is True
        and wire.get("response_status") == "failed"
        and wire.get("response_error_code") in SERVER_CODES
        and wire.get("usage_present") is False
        and wire.get("output_present") is False
        and wire.get("explicit_wait_header_present") is False
    ):
        return False
    saved = con.execute(
        "SELECT body_sha256,body FROM paid_response_errors WHERE request_id=?",
        (row["id"],),
    ).fetchone()
    if not saved:
        return False
    digest, raw = saved
    if (
        hashlib.sha256(raw).hexdigest() != digest
        or digest != wire.get("body_sha256")
        or len(raw) != wire.get("bytes")
    ):
        return False
    body = json.loads(raw, object_pairs_hook=_unique)
    if any(wire.get(k) != v for k, v in _fields(body).items()):
        return False
    err = body.get("error") or {}
    metadata = err.get("metadata") or {}
    # OpenRouter can time out before attributing the model. Such a receipt
    # never establishes zero cost. Require a registered scope and the exact
    # empty timeout envelope, then keep the entire reserve through reconciliation.
    unattributed_timeout = (
        body.get("model") == "unknown"
        and body.get("error_type") == "timeout"
        and err == {"code": "server_error", "message": "The operation was aborted"}
        and body.get("metadata") == {}
        and body.get("store") is False
        and body.get("provider") is None
        and finance.extension_case(con, row)
    )
    # Only an explicit provider-side failure without any result or billing information qualifies.
    if not (
        isinstance(metadata, dict)
        and set(metadata) <= {"provider_name", "error_type"}
        and set(err) <= {"code", "type", "message", "metadata", "param"}
        and not err.get("param")
        and not body.get("incomplete_details")
        and body.get("object") == "response"
        and body.get("output") == []
        and (
            body.get("model") in (row["actor_id"], route.canonical)
            or unattributed_timeout
        )
        and body.get("provider") in (None, route.provider)
        and metadata.get("provider_name") in (None, route.provider)
        and isinstance(err.get("message"), str)
        and all(
            x is None or isinstance(x, str) and x in SERVER_CODES
            for x in (err.get("type"), metadata.get("error_type"))
        )
    ):
        return False
    # Block novel nonempty fields until their delivery and billing semantics are known.
    allowed = {
        "id",
        "generation_id",
        "object",
        "model",
        "provider",
        "status",
        "error",
        "output",
        "created_at",
        "completed_at",
        "instructions",
        "max_output_tokens",
        "max_tool_calls",
        "parallel_tool_calls",
        "storage",
        "store",
        "temperature",
        "text",
        "tool_choice",
        "tools",
        "top_logprobs",
        "top_p",
        "truncation",
        "background",
        "service_tier",
        "presence_penalty",
        "frequency_penalty",
        "prompt_cache_retention",
    }
    if unattributed_timeout:
        allowed.add("error_type")
    return all(k in allowed or v is None or v == {} for k, v in body.items())


def incident(con, row):
    """Pin the single legacy error by its full identity; require immutable wire proof thereafter."""
    from . import paid_transport as pt

    if (
        not row
        or row["status"] not in ("unknown", STATUS)
        or row["error_code"] != "unexpected_http_200"
    ):
        return None
    extended = finance.extension_case(con, row)
    route = pt.tariff.historical(con, row)[0] if row["actor_id"] in pt.ROUTES else None
    if not (
        route
        and row["route_tag"] == route.tag
        and row["phase"] == "ordinary"
        and row["endpoint"] == "responses"
        and row["harness_id"] == "codex-cli"
        and (
            row["condition"] in ("silence", "harrier-0.6b", "qwen3-8b")
            or extended
            and row["condition"] == "qwen3-4b"
        )
        and row["turn"] in (1, 2)
        and pt._wire_id(row["generation_id"], r"gen-[A-Za-z0-9._:-]{1,140}")
        and all(
            row[k] is None
            for k in (
                "response_json",
                "usage_json",
                "input_tokens",
                "output_tokens",
                "cost_pico",
            )
        )
    ):
        return None
    prefix = f"variant-a-v1/ordinary/{row['actor_id']}/codex-cli/{row['condition']}/"
    if not row["episode_id"].startswith(prefix) or (
        not extended
        and row["episode_id"][len(prefix) :] not in finance._registered_cases()
    ):
        return None
    audits = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE request_id=? AND event='unknown'",
        (row["id"],),
    ).fetchall()
    if len(audits) != 1:
        return None
    raw, at = audits[0]
    detail = json.loads(raw)
    wire = detail.get("wire", {})
    if not (
        detail.get("reason") == "unexpected_http_200"
        and not detail.get("malformed_cost")
        and wire.get("http_status") == 200
        and wire.get("response_type") == "json_error"
        and wire.get("content_type") == "application/json"
        and wire.get("generation_id") == row["generation_id"]
        and wire.get("provider_name") in (None, route.provider)
    ):
        return None
    legacy = (
        row["id"] == 2145
        and row["actor_id"] == "qwen/qwen3-14b"
        and row["episode_id"] == prefix + "service-amend-05"
        and row["condition"] == "qwen3-8b"
        and row["turn"] == 2
        and row["ordinal"] == -2
        and row["output_bound"] == 1536
        and row["payload_sha256"] == LEGACY_PAYLOAD
        and wire.get("body_sha256") == LEGACY_BODY
        and set(wire)
        == {
            "body_sha256",
            "bytes",
            "content_type",
            "generation_id",
            "http_status",
            "response_type",
            "sanitized_message",
        }
        and wire.get("bytes") == 5758
        and finance._hash(row["generation_id"]) == LEGACY_GENERATION
    )
    if not legacy and not _fresh(con, row, wire, route):
        return None
    return {
        "body_sha256": wire["body_sha256"],
        "payload_sha256": row["payload_sha256"],
        "generation_id": row["generation_id"],
        "route_tag": row["route_tag"],
        "error_utc": at,
        "provider_deadline": max(
            at + wire.get("retry_after_seconds", 0), wire.get("rate_limit_reset_utc", 0)
        ),
        "historical_2145": legacy,
        "response_status": wire.get("response_status"),
        "response_error_code": wire.get("response_error_code"),
        "provider_output_unknown": True,
    }


def valid_prefix(con, chain):
    """One replacement after a single witnessed failure, optionally preceded by a verified 429."""
    from . import paid_transport as pt

    row = chain[-1]
    if len(chain) == 1:
        return row["ordinal"] > 0
    if len(chain) != 2 or row["id"] == 2145 and chain[0]["id"] != 2144:
        return False
    prior = chain[0]
    return (
        prior["generation_id"] != row["generation_id"]
        and prior["status"] == "quarantined_429"
        and pt._strong_negative(con, prior)
    )


def verified_recheck(con, old, new):
    """A replacement must have its own last-minute negative evidence before sending."""
    records = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE request_id=? AND event='undelivered_responses_pre_dispatch'",
        (old["id"],),
    ).fetchall()
    if len(records) != 1:
        return False
    raw, observed = records[0]
    check = json.loads(raw)
    info = incident(con, old)
    return bool(
        info
        and all(check.get(k) == v for k, v in info.items())
        and check.get("generation_http") == check.get("content_http") == 404
        and max(info["error_utc"] + 900, info["provider_deadline"])
        <= observed
        <= new["created_utc"]
    )


def can_retry(con, row, chain=None):
    from . import paid_transport as pt

    if (
        not row
        or row["status"] != STATUS
        or not pt.isolated_undelivered_responses(con, row)
    ):
        return False
    if chain is None:
        chain = pt._decision_rows(
            con,
            tuple(row[k] for k in pt.SCOPE_FIELDS),
            pt.logical_ordinal(row["ordinal"]),
        )
    return bool(chain and chain[-1]["id"] == row["id"] and valid_prefix(con, chain))
