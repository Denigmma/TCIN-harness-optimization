"""Shared financial isolation for witnessed Workbench failures and price refusals."""

import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import httpx

# Keep the original ledger codes for replay compatibility. The evidence records
# the actual HTTP status separately for upstream failures.
STATUS = "quarantined_undelivered_504"
SNAPSHOT = "undelivered_504_snapshot"
RETRY = "retry_undelivered_504"
HOLD = "bounded_504_hold"
LEGACY_BODY = "a9cdd35909b78d4418c102dffee94e49e28246db7439a1dae9acce4fb56f5a22"
LEGACY_PAYLOAD = "5a5cf824b61846521aac6b26939619af4333ff34fd4a0a233806299150eec5cd"
LEGACY_GENERATION = "34dd10f8b6b3df0a655ee515da9865ba854cedf30e344ca359bf7222f8bb35a9"


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


@lru_cache(maxsize=1)
def _registered_cases():
    """Only deterministic local Workbench episodes may use this replacement policy."""
    raw = (
        Path(__file__).resolve().parents[2]
        / "testing/bench/manifests/variant-a-v1.json"
    ).read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "006d9ac8d95cd4d727210bb87c400547b93eeb1611413f39610eb774070e4704"
    ):
        raise ValueError("Unregistered Workbench design for timeout recovery")
    return frozenset(case for block in json.loads(raw)["blocks"] for case in block)


def extension_case(con, row):
    """Recognize a frozen local case only inside its exact registered billing scope."""
    if not row or "/extend-" not in row["episode_id"] or row["id"] <= 22930:
        return False
    if not con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='extension_scope_guard'"
    ).fetchone():
        return False
    prefix = f"variant-a-v1/ordinary/{row['actor_id']}/{row['harness_id']}/{row['condition']}/extend-"
    episode = row["episode_id"]
    if (
        not episode.startswith(prefix)
        or episode[len(prefix) :] not in _registered_cases()
    ):
        return False
    return bool(
        con.execute(
            "SELECT 1 FROM extension_scopes WHERE episode=? AND actor=? AND harness=? AND arm=? AND phase='ordinary' AND route=?",
            (
                episode,
                row["actor_id"],
                row["harness_id"],
                row["condition"],
                row["route_tag"],
            ),
        ).fetchone()
    )


def _upstream_failure(con, row, wire):
    """Recognize a signed-off historical error or a fully typed new error.

    A 503 or 520 is never delivered by PaidClient. The original receipt predates
    output and cooldown flags for this HTTP status. Bind that exception to
    the exact witnessed record. Missing flags are unknown, never false.
    """
    status = wire["http_status"]
    allowed = {
        520: ("mistralai/ministral-14b-2512", "mistral/zdr", "Mistral"),
        503: ("z-ai/glm-5.3-flash", "siliconflow/fp8", "SiliconFlow"),
    }
    provider = wire.get("provider_name")
    if (
        (row["actor_id"], row["route_tag"], provider) != allowed.get(status)
        or row["input_tokens"] is not None
        or wire.get("sanitized_message")
        != "The upstream provider rejected the request."
        or con.execute(
            "SELECT count(*) FROM paid_requests WHERE generation_id=?",
            (row["generation_id"],),
        ).fetchone()[0]
        != 1
    ):
        return None
    historical = (
        (
            row["id"] == 46170
            and row["episode_id"]
            == "variant-a-v1/ordinary/mistralai/ministral-14b-2512/langgraph/qwen3-4b/extend-calendar-book-03"
            and row["turn"] == 1
            and row["ordinal"] == 3
            and row["payload_sha256"]
            == "937f7f5b28edfa2c4cfb1973a651c2ebe04cebdb12c65b71a3ac6fccf4bc98d8"
            and _hash(row["generation_id"])
            == "4635c68d7868f35b0befd32c1ccd912ddd8139943fbad4942e3f0fab692afd22"
            and wire["body_sha256"]
            == "d0f84c7f82ba11a01495aeb61f95b26a91f6d07a640200270e24d6d91422710e"
            and wire.get("bytes") == 479
        )
        or (
            row["id"] == 54259
            and row["episode_id"]
            == "variant-a-v1/ordinary/z-ai/glm-5.3-flash/native/qwen3-8b/extend-stock-reconcile-05"
            and row["turn"] == 1
            and row["ordinal"] == 3
            and row["payload_sha256"]
            == "8bf73f9d307ad3c9d416791b657a43fb57f63c7dfa8a8a714a9643ad680230bd"
            and _hash(row["generation_id"])
            == "7cc97d94dfc1177d882c23dcd127794ad9ee66a83a5e5d9d1c1ea2a061c0fdd5"
            and wire["body_sha256"]
            == "b69b2773d547bea34badacd150eacce27b8acfba62e3d351d6d7908c82e53775"
            and wire.get("bytes") == 552
        )
        and set(wire)
        == {
            "http_status",
            "error_code",
            "response_type",
            "content_type",
            "provider_name",
            "sanitized_message",
            "generation_id",
            "body_sha256",
            "bytes",
        }
    )
    if not historical and not (
        wire.get(f"upstream_{status}_receipt_version") == 1
        and wire.get("has_output") is False
        and wire.get("usable_actor_output") is False
        and wire.get("usage_present") is False
        and wire.get("conflicting_generation_ids") is False
        and wire.get("reported_model") in {None, row["actor_id"]}
        and wire.get("reported_provider") in {None, provider}
        and "reported_error_type" not in wire
        and (
            wire.get("explicit_wait_header_present") is False
            or "retry_after_seconds" in wire
            or "rate_limit_reset_utc" in wire
        )
    ):
        return None
    return {
        "incident": f"{provider.lower()}_upstream_http_{status}",
        ("historical_46170" if status == 520 else "historical_54259"): historical,
        "wire_output_observed": None if historical else False,
        "wire_cooldown_recorded": not historical,
        "returned_to_harness": False,
    }


def incident(con, row):
    """Match either the explicitly registered historical receipt or the new wire evidence."""
    from . import paid_transport as pt

    if not row or row["error_code"] not in {
        "unexpected_http_200",
        "unexpected_http_520",
        "unexpected_http_503",
    }:
        return None
    status = int(row["error_code"].rsplit("_", 1)[1])
    upstream = status != 200
    extended = extension_case(con, row)
    if (
        row["status"] not in {"unknown", STATUS}
        or (upstream and not extended)
        or row["response_json"] is not None
        or row["cost_pico"] is not None
        or row["usage_json"] is not None
        or row["output_tokens"] is not None
        or row["phase"] != "ordinary"
        or row["endpoint"] != "chat/completions"
        or (
            row["harness_id"] not in {"native", "langgraph"}
            and not (extended and row["harness_id"] == "claude-agent-sdk")
        )
        or row["actor_id"] not in pt.ROUTES
        or row["route_tag"] != pt.tariff.historical(con, row)[0].tag
        or (
            row["condition"] not in {"silence", "harrier-0.6b", "qwen3-8b"}
            and not (extended and row["condition"] == "qwen3-4b")
        )
        or not pt._wire_id(row["generation_id"], r"gen-[A-Za-z0-9._:-]{1,140}")
    ):
        return None
    prefix = f"variant-a-v1/ordinary/{row['actor_id']}/{row['harness_id']}/{row['condition']}/"
    if not row["episode_id"].startswith(prefix) or not re.fullmatch(
        r"[a-z][a-z-]+-\d\d", row["episode_id"][len(prefix) :]
    ):
        return None
    if (
        not extended and row["episode_id"][len(prefix) :] not in _registered_cases()
    ) or row["turn"] not in (1, 2):
        return None
    entries = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE request_id=? AND event='unknown'",
        (row["id"],),
    ).fetchall()
    if len(entries) != 1:
        return None
    raw, at = entries[0]
    detail = json.loads(raw)
    wire = detail.get("wire", {})
    if not (
        detail.get("reason") == row["error_code"]
        and not detail.get("malformed_cost")
        and wire.get("http_status") == status
        and wire.get("error_code") == (status if upstream else 504)
        and wire.get("response_type") == "json_error"
        and wire.get("generation_id") == row["generation_id"]
        and wire.get("content_type") in {"application/json", "application/problem+json"}
        and wire.get("provider_name")
        in {None, pt.tariff.historical(con, row)[0].provider}
        and re.fullmatch(r"[0-9a-f]{64}", str(wire.get("body_sha256", "")))
    ):
        return None
    evidence = _upstream_failure(con, row, wire) if upstream else {}
    if evidence is None:
        return None
    legacy = (
        row["id"] == 954
        and row["actor_id"] == "qwen/qwen3-14b"
        and row["turn"] == 2
        and row["ordinal"] == 1
        and row["episode_id"]
        == "variant-a-v1/ordinary/qwen/qwen3-14b/native/silence/service-amend-05"
        and row["payload_sha256"] == LEGACY_PAYLOAD
        and wire["body_sha256"] == LEGACY_BODY
        and wire.get("bytes") == 598
        and _hash(row["generation_id"]) == LEGACY_GENERATION
    )
    fresh = (
        wire.get("timeout_receipt_version") == 1
        and wire.get("usable_actor_output") is False
        and wire.get("usage_present") is False
        and wire.get("conflicting_generation_ids") is False
    )
    if fresh and (
        wire.get("reported_model")
        not in {None, row["actor_id"], pt.ROUTES[row["actor_id"]].canonical}
        or wire.get("reported_provider")
        not in {None, pt.tariff.historical(con, row)[0].provider}
        or wire.get("reported_error_type") not in {None, "timeout"}
    ):
        return None
    if not (legacy or fresh or upstream):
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
        "historical_954": legacy,
        **evidence,
    }


def _exact_pair(key, generation_id):
    """Read both fixed endpoints. Keep only scalar metadata and content availability."""
    from . import paid_transport as pt

    proof = {}
    try:
        with httpx.Client(
            timeout=14, follow_redirects=False, trust_env=False
        ) as client:
            for endpoint in ("generation", "generation/content"):
                with client.stream(
                    "GET",
                    pt.BASE + "/" + endpoint,
                    headers={"Authorization": "Bearer " + key},
                    params={"id": generation_id},
                ) as r:
                    status = r.status_code
                    if endpoint == "generation/content":
                        proof["content_http"] = status
                        # HTTP 200 alone stops replacement. The body may contain private text.
                        continue
                    proof["generation_http"] = status
                    if status == 200:
                        record = bytearray()
                        for chunk in r.iter_bytes():
                            record.extend(chunk)
                            if len(record) > 250000:
                                raise pt.PaidError(
                                    "Exact generation metadata exceeded allowance"
                                )
                        source = json.loads(record)["data"]
                        if source.get("id") != generation_id:
                            raise pt.PaidError(
                                "Exact timeout metadata did not match generation"
                            )
                        proof["metadata"] = {
                            k: source[k]
                            for k in (
                                "native_tokens_prompt",
                                "native_tokens_completion",
                                "total_cost",
                                "cancelled",
                            )
                            if type(source.get(k)) in (int, float, bool)
                        }
                        for f, known in (
                            (
                                "model",
                                {
                                    name
                                    for item in pt.ROUTES.items()
                                    for name in (item[0], item[1].canonical)
                                },
                            ),
                            (
                                "provider_name",
                                {r.provider for r in pt.ROUTES.values()}
                                | {v[0] for v in pt.change.OPTIONS.values()},
                            ),
                            (
                                "finish_reason",
                                {
                                    "error",
                                    "stop",
                                    "tool_calls",
                                    "length",
                                    "cancelled",
                                    "timeout",
                                    "content_filter",
                                },
                            ),
                        ):
                            if source.get(f) is not None:
                                proof["metadata"][f] = (
                                    source[f] if source[f] in known else "other"
                                )
                    elif status != 404:
                        break
    except (httpx.HTTPError, TypeError, KeyError, ValueError, pt.PaidError):
        # A positive response survives a malformed body or failed second GET.
        if proof.get("generation_http") == 200 or proof.get("content_http") == 200:
            proof["incomplete_exact_evidence"] = True
            return proof
        raise pt.PaidError("Exact generation lookup unavailable") from None
    return proof


def isolated(con, row, *, policy=None):
    """Verify durable non-delivery evidence independently of subsequent physical replacements."""
    from . import paid_transport as pt

    kind = policy.STATUS if policy else STATUS
    snapshot_event = policy.SNAPSHOT if policy else SNAPSHOT
    info = policy.incident(con, row) if policy else incident(con, row)
    if not info or row["status"] != kind:
        return False
    latest = con.execute(
        "SELECT details_json FROM paid_audits WHERE event=? AND request_id=?",
        (kind, row["id"]),
    ).fetchall()
    probes = con.execute(
        "SELECT details_json,created_utc FROM paid_audits WHERE event=? AND request_id=? ORDER BY id DESC LIMIT 2",
        (snapshot_event, row["id"]),
    ).fetchall()
    if len(latest) != 1 or len(probes) != 2 or probes[0][1] - probes[1][1] < 60:
        return False
    seal = json.loads(latest[0][0])
    checks = [json.loads(r[0]) for r in probes]
    if kind == "quarantined_price_refusal" and not all(
        policy.valid_proof(c.get("route_price"), pt.tariff.historical(con, row)[0])
        for c in checks
    ):
        return False
    return (
        all(
            c.get("generation_http") == c.get("content_http") == 404
            and c.get("generation_id") == info["generation_id"]
            and c.get("dispatch_sha256") == seal.get("dispatch_sha256")
            for c in checks
        )
        and all(seal.get(k) == v for k, v in info.items())
        and row["reserved_pico"] >= pt._record_ceiling(con, row)
        and seal.get("full_context_reserve_pico") == row["reserved_pico"]
        and seal.get("receipted_cost_pico") is None
    )


def can_retry(con, row, chain=None):
    """Only the first physical attempt of this witnessed failure can have one replacement."""
    from . import paid_transport as pt

    if not row or row["ordinal"] <= 0 or not isolated(con, row):
        return False
    if chain is None:
        chain = pt._decision_rows(
            con, tuple(row[k] for k in pt.SCOPE_FIELDS), row["ordinal"]
        )
    return len(chain) == 1 and chain[0]["id"] == row["id"]


def deadline(con, row, *, policy=None):
    from . import paid_transport as pt

    source = policy.incident(con, row) if policy else incident(con, row)
    if not source:
        raise pt.PaidError("Unregistered undelivered response")
    return max(
        pt._deadline(con), source["error_utc"] + 900, source["provider_deadline"]
    )


def _existing_record(con, row, info, exact, event="undelivered_504_exact_record"):
    from . import paid_transport as pt

    pt._audit(con, row["id"], event, {**info, **exact})
    meta = exact.get("metadata", {})
    route = pt.tariff.historical(con, row)[0]
    charge = None
    if (
        meta.get("provider_name") == route.provider
        and meta.get("model") in {row["actor_id"], route.canonical}
        and meta.get("total_cost") is not None
    ):
        try:
            charge = pt._money(meta["total_cost"])
        except pt.PaidError:
            charge = None
    con.execute(
        "UPDATE paid_requests SET status='audit_hold',cost_pico=? WHERE id=?",
        (charge, row["id"]),
    )


def revalidate_before_send(con, key, row, *, policy=None, event=None):
    """Late publication supersedes provisional 404s; never resend an available generation."""
    from . import paid_transport as pt

    info = policy.incident(con, row) if policy else incident(con, row)
    prefix = (policy.STATUS if policy else STATUS).removeprefix("quarantined_")
    exact = _exact_pair(key, row["generation_id"])
    if exact.get("generation_http") == 200 or exact.get("content_http") == 200:
        _existing_record(con, row, info, exact, prefix + "_exact_record")
        con.commit()
        raise pt.PaidError("Original generation became available; replacement held")
    if (exact.get("generation_http"), exact.get("content_http")) != (404, 404):
        pt._audit(con, row["id"], prefix + "_unavailable", exact)
        con.commit()
        raise pt.PaidError("Cannot verify absence of the original result")
    pt._audit(con, row["id"], event or prefix + "_pre_dispatch", {**info, **exact})


def _observe(db_path, key, *, policy=None):
    from . import paid_transport as pt

    kind = policy.STATUS if policy else STATUS
    snapshot_event = policy.SNAPSHOT if policy else SNAPSHOT
    prefix = kind.removeprefix("quarantined_")
    record_event = prefix + "_exact_record"
    unavailable = prefix + "_unavailable"
    with pt._exclusive(db_path), pt._conn(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        baseline = json.loads(
            con.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()[0]
        )
        if baseline["binding"] != pt._binding(key):
            raise pt.PaidError("Wrong bound study key")
        rows = con.execute("""SELECT * FROM paid_requests WHERE status NOT IN
            ('settled','rejected','quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') ORDER BY id LIMIT 2""").fetchall()
        if not rows:
            return {"status": "no_blocking_request"}
        classify = policy.incident if policy else incident
        info = classify(con, rows[0]) if len(rows) == 1 else None
        if not info:
            return {"status": "ineligible_blocking_request"}
        row = rows[0]
        rid = row["id"]
        full = max(
            row["reserved_pico"],
            pt._record_ceiling(con, row),
        )
        con.execute(
            "UPDATE paid_requests SET reserved_pico=? WHERE id=? AND reserved_pico<?",
            (full, rid, full),
        )
        # Previously observed positive evidence can never be erased by later 404s.
        if con.execute(
            "SELECT 1 FROM paid_audits WHERE event=? AND request_id=?",
            (record_event, rid),
        ).fetchone():
            return {"status": "exact_record_requires_review", "request_id": rid}
        read_deadline = max(pt._deadline(con), info["provider_deadline"])
        if time.time() < read_deadline:
            return {
                "status": "awaiting_provider_deadline",
                "not_before_utc": read_deadline,
                "request_id": rid,
            }
        prior = con.execute(
            "SELECT details_json,created_utc FROM paid_audits WHERE event=? AND request_id=? ORDER BY id DESC LIMIT 1",
            (snapshot_event, rid),
        ).fetchone()
        if prior and time.time() < prior[1] + 60:
            return {
                "status": "awaiting_second_snapshot",
                "after_seconds": prior[1] + 60 - time.time(),
                "request_id": rid,
            }
        exact = _exact_pair(key, info["generation_id"])
        if exact.get("generation_http") == 200 or exact.get("content_http") == 200:
            _existing_record(con, row, info, exact, record_event)
            return {"status": "exact_record_requires_review", "request_id": rid}
        if (exact.get("generation_http"), exact.get("content_http")) != (404, 404):
            pt._audit(con, rid, unavailable, exact)
            return {"status": "generation_unavailable", "request_id": rid}
        if kind == "quarantined_price_refusal":
            proof = policy.register_observed_route(con, row)
            if not proof:
                return {"status": "route_price_unverified", "request_id": rid}
            exact["route_price"] = proof
        dispatch = hashlib.sha256()
        for v in con.execute(
            "SELECT id,payload_sha256,endpoint,status,cost_pico FROM paid_requests ORDER BY id"
        ):
            dispatch.update((pt._json(list(v)) + "\n").encode())
        sig = dispatch.hexdigest()
        pt._audit(
            con,
            rid,
            snapshot_event,
            {**exact, "generation_id": info["generation_id"], "dispatch_sha256": sig},
        )
        if not prior or json.loads(prior[0])["dispatch_sha256"] != sig:
            return {
                "status": "awaiting_second_snapshot",
                "after_seconds": 60,
                "request_id": rid,
            }
        key_status = pt.read_key_status(key)
        credit = pt.read_credit_status(key)
        if (
            not credit.get("available")
            or credit.get("remaining") is None
            or (
                (
                    baseline["key_remaining"] is not None
                    or key_status.get("limit") is not None
                )
                and key_status.get("limit_remaining") is None
            )
        ):
            return {"status": "capacity_unverified", "request_id": rid}
        funds = [pt._money(max(0, credit["remaining"]))]
        if key_status.get("limit_remaining") is not None:
            funds.append(pt._money(max(0, key_status["limit_remaining"])))
        full = max(
            row["reserved_pico"],
            pt._record_ceiling(con, row),
        )
        con.execute("UPDATE paid_requests SET reserved_pico=? WHERE id=?", (full, rid))
        known, held = con.execute(
            """SELECT coalesce(sum(cost_pico),0),coalesce(sum(CASE WHEN status IN
            ('quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') THEN reserved_pico ELSE 0 END),0) FROM paid_requests WHERE id<>?""",
            (rid,),
        ).fetchone()
        limit = known + min(funds)
        con.execute(
            """INSERT INTO paid_metadata(key,value) VALUES ('429_dispatch_limit_pico',?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
            (str(limit),),
        )
        past, _ = pt.study_offsets(con)
        if known + held + full > min(pt.HARD + past, pt.ORDINARY + past, limit):
            return {"status": "insufficient_headroom", "request_id": rid}
        con.execute("UPDATE paid_requests SET status=? WHERE id=?", (kind, rid))
        pt._audit(
            con,
            rid,
            kind,
            {
                **info,
                "first_attempt_infrastructure_failure": row["ordinal"] > 0,
                "full_context_reserve_pico": full,
                "receipted_cost_pico": None,
                "dispatch_sha256": sig,
                "known_spend_pico": known,
                "account_headroom_pico": min(funds),
                "usable_delivery": False,
            },
        )
        if kind == "quarantined_undelivered_responses":
            chain = pt._decision_rows(
                con,
                tuple(row[k] for k in pt.SCOPE_FIELDS),
                pt.logical_ordinal(row["ordinal"]),
            )
            if chain[-1]["id"] != rid or not policy.valid_prefix(con, chain):
                pt._audit(
                    con,
                    rid,
                    policy.HOLD,
                    {
                        "reason": "No further replacement permitted for this Responses decision",
                        "logical_ordinal": pt.logical_ordinal(row["ordinal"]),
                    },
                )
        elif not policy and row["ordinal"] < 0:
            pt._audit(
                con,
                rid,
                HOLD,
                {
                    "reason": "Undelivered provider timeout on a physical replacement",
                    "logical_ordinal": pt.logical_ordinal(row["ordinal"]),
                },
            )
        return {"status": kind, "request_id": rid, "reserve_usd": full / pt.SCALE}


def reconcile_pending(db_path, *, api_key=None, wait=True, policy=None):
    """An authenticated observation-only operation. No inference and no automatic send."""
    from . import paid_transport as pt

    key = pt._key(api_key)
    result = _observe(db_path, key, policy=policy)
    while wait and result["status"] == "awaiting_provider_deadline":
        while time.time() < result["not_before_utc"]:
            time.sleep(min(30, max(0, result["not_before_utc"] - time.time())))
        result = _observe(db_path, key, policy=policy)
    if wait and result["status"] == "awaiting_second_snapshot":
        time.sleep(max(0, min(60, result["after_seconds"])) + 0.05)
        result = _observe(db_path, key, policy=policy)
    return result
