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


def no_send_proof(study, scope, receipt, rows):
    """Accept a typed durable denial or a fingerprinted receipt from the original incident."""
    turns = receipt["turns"]
    if not turns or turns[-1]["status"] != "infrastructure_error":
        return None
    failed = turns[-1]
    ordinal = failed.get("metrics", {}).get("model_calls", -1) + 1
    if ordinal != len(rows) + 1 or any(r["status"] != "settled" for r in rows):
        return None
    dbpath = Path(study) / "billing.sqlite3"
    with sqlite3.connect(dbpath.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        if failed.get("error_class") == "AwaitingOtherBilling":
            selected = db.execute(
                """SELECT id,details_json FROM paid_audits WHERE event='scope_no_send'
                AND json_extract(details_json,'$.episode_id')=? AND json_extract(details_json,'$.turn')=?
                AND json_extract(details_json,'$.ordinal')=? ORDER BY id DESC LIMIT 1""",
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
            return {
                "ordinal": ordinal,
                "payload_sha256": event["payload_sha256"],
                "endpoint": event["endpoint"],
                "digest_kind": event["endpoint"],
                "source_audit_id": selected["id"],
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
