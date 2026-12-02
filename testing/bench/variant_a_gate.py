"""Attest unissued sibling requests without reopening an unknown provider reservation."""

import hashlib
import json
import sqlite3
from pathlib import Path

from tcin_harness import paid_transport as billing
from tcin_harness.codex_wire import sha as codex_sha
from testing.bench import journal

INCIDENT = Path(__file__).with_name("manifests") / "variant-a-gate65-siblings.json"


def request_hash(body, api, limit):
    """Match the actual prepared POST or the Codex frame recorded before billing."""
    if api == "codex-frame":
        return codex_sha(body)
    actor = body["model"]
    raw, *_ = billing._prepared(body, actor, billing.ROUTES[actor], api, limit)
    return hashlib.sha256(raw).hexdigest()


class GuardedClient:
    """Verify the unissued decision before the original bound client can reserve it."""

    def __init__(self, client, proof):
        self.client = client
        self.proof = proof
        self.max_output_tokens = client.max_output_tokens
        self.ordinal = 0

    def _check(self, body, endpoint):
        self.ordinal += 1
        if self.ordinal != self.proof["ordinal"]:
            return
        kind = self.proof["digest_kind"]
        if (
            endpoint != self.proof["endpoint"]
            or request_hash(body, kind, self.max_output_tokens)
            != self.proof["payload_sha256"]
        ):
            raise ValueError(
                "The unissued request does not match its saved transport boundary"
            )

    def post_chat(self, body):
        self._check(body, "chat/completions")
        return self.client.post_chat(body)

    def post_responses(self, body):
        self._check(body, "responses")
        return self.client.post_responses(body)


SCOPE_FIELDS = ("episode_id", "turn", "harness_id", "condition", "actor_id", "phase")


def _retry_source(db, scope, rows, ordinal, receipt, event, audit_id):
    """Prove the only eligible send is a physical replacement of this rejected decision."""
    if len(rows) != ordinal or not rows or rows[-1]["ordinal"] != ordinal:
        return None
    physical = db.execute(
        """SELECT * FROM paid_requests WHERE
        (episode_id,turn,harness_id,condition,actor_id,phase)=(?,?,?,?,?,?) ORDER BY id""",
        tuple(scope[k] for k in SCOPE_FIELDS),
    ).fetchall()
    effective = {abs(r["ordinal"]): r for r in physical}
    if set(effective) != set(range(1, ordinal + 1)):
        return None
    columns = ("id", "ordinal", "endpoint", "payload_sha256", "status")
    if any(
        any(saved[k] != effective[i][k] for k in columns)
        for i, saved in enumerate(rows, 1)
    ):
        return None
    source = effective[ordinal]
    if (
        source["ordinal"] != ordinal
        or not billing._retryable(db, source)
        or any(effective[i]["status"] != "settled" for i in range(1, ordinal))
        or source["payload_sha256"] != event["payload_sha256"]
        or source["endpoint"] != event["endpoint"]
        or set(event["blocking_request_ids"]).intersection(r["id"] for r in physical)
    ):
        return None
    prior = receipt.get("recovery", [])
    if not prior:
        return None
    last = prior[-1]
    if not (
        last.get("turn") == scope["turn"]
        and last.get("problem") in {"PaidError", "AwaitingOtherBilling"}
        and last.get("last_request_id") == source["id"]
        and last.get("last_ordinal") == ordinal
        and last.get("payload_sha256") == source["payload_sha256"]
    ):
        return None
    established = db.execute(
        "SELECT id FROM paid_audits WHERE request_id=? AND event=? AND id<? LIMIT 1",
        (source["id"], source["status"], audit_id),
    ).fetchone()
    if not established:
        return None
    # The named blockers must really have been open at the denial boundary. A financial
    # source is distinct from these blockers and has already become retry-eligible.
    for blocker in event["blocking_request_ids"]:
        later = db.execute(
            """SELECT 1 FROM paid_audits WHERE request_id=? AND id>?
            AND event IN ('settled','rejected','quarantined_429') LIMIT 1""",
            (blocker, audit_id),
        ).fetchone()
        earlier = db.execute(
            """SELECT 1 FROM paid_audits WHERE request_id=? AND id<?
            AND event='reserve' LIMIT 1""",
            (blocker, audit_id),
        ).fetchone()
        if not (later and earlier):
            return None
    return source["id"]


def no_send_proof(study, scope, receipt, rows):
    """Accept a typed durable denial or a fingerprinted receipt from the original incident."""
    turns = receipt["turns"]
    if not turns or turns[-1]["status"] != "infrastructure_error":
        return None
    failed = turns[-1]
    ordinal = failed.get("metrics", {}).get("model_calls", -1) + 1
    new_ordinal = ordinal == len(rows) + 1 and all(
        r["status"] == "settled" for r in rows
    )
    retry_candidate = (
        failed.get("error_class") == "AwaitingOtherBilling"
        and ordinal == len(rows)
        and ordinal > 0
    )
    if not (new_ordinal or retry_candidate):
        return None
    dbpath = Path(study) / "billing.sqlite3"
    with sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        if failed.get("error_class") == "AwaitingOtherBilling":
            selected = db.execute(
                """SELECT id,details_json FROM paid_audits WHERE event='scope_no_send'
                AND json_extract(details_json,'$.episode_id')=? AND json_extract(details_json,'$.turn')=?
                AND json_extract(details_json,'$.ordinal')=? AND request_id IS NULL ORDER BY id DESC LIMIT 1""",
                (scope["episode_id"], scope["turn"], ordinal),
            ).fetchone()
            if not selected:
                return None
            event = json.loads(selected["details_json"])
            if not all(event.get(k) == v for k, v in scope.items()) or not event.get(
                "blocking_request_ids"
            ):
                return None
            blockers = event["blocking_request_ids"]
            if (
                not isinstance(blockers, list)
                or any(type(i) is not int or i <= 0 for i in blockers)
                or len(set(blockers)) != len(blockers)
                or event.get("scope_key")
                != journal.digest([*(scope[k] for k in SCOPE_FIELDS), ordinal])
            ):
                return None
            states = [
                r[0]
                for r in db.execute(
                    f"SELECT status FROM paid_requests WHERE id IN ({','.join('?' for _ in blockers)})",
                    blockers,
                )
            ]
            if len(states) != len(blockers) or any(
                state not in {"settled", "rejected", "quarantined_429"}
                for state in states
            ):
                return None
            retry_source = None
            if retry_candidate:
                retry_source = _retry_source(
                    db, scope, rows, ordinal, receipt, event, selected["id"]
                )
                if retry_source is None:
                    return None
            return {
                "ordinal": ordinal,
                "payload_sha256": event["payload_sha256"],
                "endpoint": event["endpoint"],
                "digest_kind": event["endpoint"],
                "source_audit_id": selected["id"],
                **(
                    {"retry_source_request_id": retry_source}
                    if retry_source is not None
                    else {}
                ),
            }
        if failed.get("error_class") != "PaidError" or not INCIDENT.exists():
            return None
        manifest = journal.read_json(INCIDENT)
        item = manifest["receipts"].get(journal.digest(receipt))
        if not item or item["scope"] != scope or item["ordinal"] != ordinal:
            return None
        if item["paid_prefix"] != [[r["id"], r["payload_sha256"]] for r in rows]:
            return None
        barrier = manifest["blocker"]
        incidents = db.execute(
            """SELECT a.created_utc, r.episode_id,r.payload_sha256,r.status
            FROM paid_audits a JOIN paid_requests r ON r.id=a.request_id
            WHERE r.id=? AND a.event='unknown' AND json_extract(a.details_json,'$.reason')='unexpected_http_429'""",
            (barrier["id"],),
        ).fetchall()
        if not any(
            r["status"] in {"settled", "rejected", "quarantined_429"}
            and r["episode_id"] == barrier["episode_id"]
            and r["payload_sha256"] == barrier["payload_sha256"]
            and r["created_utc"] == barrier["unknown_utc"]
            for r in incidents
        ):
            return None
        return {
            k: item[k] for k in ("ordinal", "endpoint", "digest_kind", "payload_sha256")
        } | {"legacy_blocker_id": barrier["id"]}
