"""Validate the unchanged first user turn before reopening the price-held Baidu arm."""

import json
import sqlite3

from tcin_harness import paid_transport as billing
from tcin_harness.runtime import SYSTEM
from testing.bench import journal
from testing.bench.variant_a_gate import SCOPE_FIELDS
from testing.bench.variant_a_responses import _archive

ACTOR = "deepseek/deepseek-v4.1-flash"


def allow_quote_recheck(receipt, last):
    """Allow one fresh admission after a pre-send hold on the repriced opening.

    The ledger records every physical send before network I/O. If its latest
    row is still the same verified refusal, a failed admission spent no attempt.
    The normal opening, tariff, generation and balance checks still run.
    """
    history = receipt.get("recovery", [])
    if len(history) < 2 or len(receipt.get("turns", [])) != 1:
        return False
    prior = history[-1]
    return (
        last["status"] == "quarantined_429"
        and last["route_tag"] == billing.price_refusal.TAG
        and prior.get("retry_policy") == "retry_rejected_429"
        and prior.get("last_request_id") == last["id"]
        and prior.get("last_ordinal") == prior.get("turn") == 1
        and prior.get("payload_sha256") == last["payload_sha256"]
        and all(e.get("last_request_id") != last["id"] for e in history[:-1])
        and any(
            e.get("retry_policy") == "retry_price_refusal"
            and e.get("last_request_id") == billing.tariff.SOURCE
            for e in history[:-1]
        )
    )


def route_denial(study, scope, receipt, rows):
    """Prove an unissued route hold from the billing log and retain its original SHA."""
    path = study / "billing.sqlite3"
    if scope["actor_id"] != ACTOR or billing.price_hold(path, ACTOR):
        return None
    failed = receipt["turns"][-1]
    ordinal = len(rows) + 1
    if (
        failed.get("error_class") != "RoutePriceHold"
        or failed["status"] != "infrastructure_error"
        or failed["metrics"]["model_calls"] != ordinal - 1
        or any(r["status"] != "settled" for r in rows)
    ):
        return None
    key = journal.digest([*(scope[k] for k in SCOPE_FIELDS), ordinal])
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        event = db.execute(
            """SELECT id,details_json FROM paid_audits
               WHERE request_id IS NULL AND event='scope_price_no_send'
               AND json_extract(details_json,'$.scope_key')=? ORDER BY id DESC LIMIT 1""",
            (key,),
        ).fetchone()
        if not event:
            return None
        data = json.loads(event["details_json"])
        if (
            any(data.get(k) != v for k, v in scope.items())
            or data.get("ordinal") != ordinal
        ):
            return None
        original = db.execute(
            "SELECT * FROM paid_requests WHERE id=?", (data["source_request_id"],)
        ).fetchone()
        if not original or not billing.isolated_price_refusal(db, original):
            return None
        return {
            "ordinal": ordinal,
            "endpoint": data["endpoint"],
            "digest_kind": data["endpoint"],
            "payload_sha256": data["payload_sha256"],
            "source_audit_id": event["id"],
        }


def _denied_digest(db, scope, proof):
    row = db.execute(
        """SELECT details_json FROM paid_audits WHERE id=? AND request_id IS NULL
           AND event IN ('scope_no_send','scope_price_no_send')""",
        (proof["source_audit_id"],),
    ).fetchone()
    if row is None:
        raise ValueError("Missing original Baidu no-send evidence")
    data = json.loads(row[0])
    if (
        tuple(data[k] for k in SCOPE_FIELDS) != scope
        or data["scope_key"] != journal.digest([*scope, 1])
        or data["ordinal"] != 1
        or any(data[k] != proof[k] for k in ("ordinal", "endpoint", "payload_sha256"))
    ):
        raise ValueError("Baidu no-send scope or digest changed")
    return data["payload_sha256"]


def verify_opening(client, folder, recovery, prompt, world):
    """Recheck the original empty prefix, including earlier billing denials.

    The historical price refusal and its unissued same-route sibling both stopped
    before the first actor observation. A later 429 can repeat that same boundary.
    """
    if client.actor_id != ACTOR or client.scope[1] != 1 or not recovery:
        return
    event = recovery[-1]
    proof = event.get("no_send", {})
    price_retry = any(e.get("retry_policy") == "retry_price_refusal" for e in recovery)
    if not (price_retry or proof.get("ordinal") == 1):
        return
    if (proof.get("ordinal") or event.get("last_ordinal")) != 1:
        if event.get("retry_policy") == "retry_price_refusal":
            raise ValueError("Only the original opening price refusal is eligible")
        return
    history = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
    ]
    ident = client.scope[0].rsplit("/", 1)[-1]
    expected = set()
    with sqlite3.connect(
        client.db_path.resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        for index, entry in enumerate(recovery):
            original = _archive(folder, entry)
            if (
                original["id"] != ident
                or original.get("recovery", []) != recovery[:index]
                or entry["turn"] != 1
                or len(original["turns"]) != 1
            ):
                raise ValueError("Changed Baidu first-turn archive")
            failed = original["turns"][0]
            if (
                failed["status"] != "infrastructure_error"
                or failed["error_class"] != entry["problem"]
                or failed["answer"] is not None
                or any(
                    failed["metrics"][k] != 0
                    for k in ("model_calls", "tool_calls", "advisor_calls")
                )
                or failed["history"] != history
                or failed["state"] != world
                or any(e["event"] != "codex_transport" for e in failed["trace"])
            ):
                raise ValueError("Baidu opening history or world changed")
            if client.scope[2] == "codex-cli":
                frames = [r for e in failed["trace"] for r in e["requests"]]
                if (
                    len(frames) != 1
                    or frames[0].get("actor_model") != ACTOR
                    or {"response_id", "generation_id", "usage"} & frames[0].keys()
                ):
                    raise ValueError("Expected a single unfulfilled Baidu frame")
            if entry.get("no_send"):
                expected.add(_denied_digest(db, client.scope, entry["no_send"]))
            if entry.get("last_request_id") is not None:
                row = db.execute(
                    """SELECT payload_sha256 FROM paid_requests
                    WHERE id=? AND (episode_id,turn,harness_id,condition,actor_id,phase)=(?,?,?,?,?,?)""",
                    (entry["last_request_id"], *client.scope),
                ).fetchone()
                if (
                    not row
                    or row[0] != entry["payload_sha256"]
                    or entry["last_ordinal"] != 1
                ):
                    raise ValueError("Wrong earlier Baidu billing decision")
                expected.add(row[0])
    # The bound transport compares this same logical digest before reserving.
    if len(expected) != 1:
        raise ValueError("The original Baidu opening decisions disagree")
