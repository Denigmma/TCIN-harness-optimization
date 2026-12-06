"""Attest unissued sibling requests without reopening an unknown provider reservation."""

import hashlib
import json
import re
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


# Before typed diagnostics, this single verified cold-replay incident recorded ValueError.
LEGACY_CODEX_FRAME = "6f7a1a39633ceb6f3ea869c0f505fe34bb7249c95a3d780591dff933636c05a0"


class UnissuedCodexFrameMismatch(ValueError):
    """The saved Responses ordinal failed its hash check before entering billing."""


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
        if endpoint != self.proof["endpoint"]:
            raise ValueError("The unissued request changed endpoint")
        if (
            request_hash(body, kind, self.max_output_tokens)
            != self.proof["payload_sha256"]
        ):
            if endpoint == kind == "responses":
                raise UnissuedCodexFrameMismatch(
                    "Codex changed the sealed Responses request before send"
                )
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


def _unissued_frame(turn, ordinal, scope):
    traces = [e for e in turn["trace"] if e["event"] == "codex_transport"]
    if len(traces) != 1:
        return None
    frames = traces[0].get("requests", [])
    if (
        len(frames) != ordinal
        or any(f.get("actor_model") != scope["actor_id"] for f in frames)
        or not all(f.get("response_id") for f in frames[:-1])
        or {"response_id", "usage", "generation_id"} & frames[-1].keys()
    ):
        return None
    return frames[-1].get("provider_body_sha256")


def is_cold_frame_receipt(receipt):
    """Recognize the typed no-send boundary and the single archived pre-diagnostic incident."""
    problem = receipt.get("problem")
    return problem == "UnissuedCodexFrameMismatch" or (
        problem == "ValueError" and journal.digest(receipt) == LEGACY_CODEX_FRAME
    )


def sealed_codex_proof(study, scope, receipt, rows, archive):
    """Authorize one fresh CLI reconstruction of an already sealed and still unissued ordinal."""
    problem = receipt.get("problem")
    if (
        scope["harness_id"] != "codex-cli"
        or scope["phase"] != "ordinary"
        or not is_cold_frame_receipt(receipt)
    ):
        return None
    recovery = receipt.get("recovery", [])
    prior = recovery[-1] if recovery else {}
    proof = prior.get("no_send") or {}
    ordinal = proof.get("ordinal")
    if (
        prior.get("problem") != "AwaitingOtherBilling"
        or prior.get("turn") != scope["turn"]
        or proof.get("endpoint") != "responses"
        or proof.get("digest_kind") != "responses"
        or not rows
        or ordinal != len(rows) + 1
        or any(r["status"] != "settled" for r in rows)
        or prior.get("last_request_id") != rows[-1]["id"]
        or prior.get("payload_sha256") != rows[-1]["payload_sha256"]
        or any(
            r.get("cold_restart_target")
            == [scope["turn"], ordinal, proof["payload_sha256"]]
            for r in recovery
        )
    ):
        return None
    digest = prior.get("archive_sha256", "")
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        return None
    previous = journal.read_json(archive / (digest + ".json"))
    if (
        journal.digest(previous) != digest
        or previous.get("problem") != "AwaitingOtherBilling"
        or previous["turns"][:-1] != receipt["turns"][:-1]
        or no_send_proof(study, scope, previous, rows) != proof
    ):
        return None
    first, current = previous["turns"][-1], receipt["turns"][-1]
    if (
        current.get("status") != "infrastructure_error"
        or current.get("error_class") != problem
        or current["metrics"].get("model_calls") != ordinal - 1
        or any(first.get(k) != current.get(k) for k in ("history", "state"))
        or [e for e in first["trace"] if e["event"] == "tool"]
        != [e for e in current["trace"] if e["event"] == "tool"]
    ):
        return None
    a = _unissued_frame(first, ordinal, scope)
    b = _unissued_frame(current, ordinal, scope)
    if not (a and b and a != b):
        return None
    return proof


def scoped_requests(db, scope, *, bodies=False):
    """Project immutable physical attempts and authenticate every replacement link."""
    columns = (
        "id,ordinal,endpoint,route_tag,payload_sha256,status,error_code,cost_pico,"
        "reserved_pico,created_utc"
    )
    if bodies:
        columns += ",response_json"
    physical = [
        dict(row)
        for row in db.execute(
            f"""SELECT {columns} FROM paid_requests WHERE
            (episode_id,turn,harness_id,condition,actor_id,phase)=(?,?,?,?,?,?) ORDER BY id""",
            scope,
        )
    ]
    # Cross-provider retry checks need the identities already fixed by the SQL
    # predicate. Keep the historical projection unchanged for receipt comparisons.
    identity = dict(zip(SCOPE_FIELDS, scope, strict=True))
    effective = billing.effective_rows([{**row, **identity} for row in physical])
    for row in effective.values():
        for field in identity:
            row.pop(field)
    # The actor received a terminal reply. Only its charge remains unresolved.
    # Project the delivered decision for local replay without changing the ledger.
    for item in effective.values():
        if item["status"] == billing.INCOMPLETE:
            original = db.execute(
                "SELECT * FROM paid_requests WHERE id=?", (item["id"],)
            ).fetchone()
            if not billing.incomplete_proof(db, original):
                raise ValueError("Missing terminal response evidence")
            item["status"] = "settled"
    if sorted(effective) != list(range(1, len(effective) + 1)):
        raise ValueError("Noncontiguous logical billing ordinals")
    for ordinal in {
        billing.logical_ordinal(row["ordinal"])
        for row in physical
        if row["ordinal"] < 0
    }:
        try:
            chain = billing._decision_rows(db, scope, ordinal)
        except billing.PaidError as error:
            raise ValueError(
                "Invalid source audit for a physical billing attempt"
            ) from error
        if not chain or chain[-1]["id"] != effective[ordinal]["id"]:
            raise ValueError(
                "Physical billing projection differs from its source audit"
            )
    return effective


def _retry_source(db, scope, rows, ordinal, receipt, event, audit_id):
    """Prove that the no-send applies to the latest physical attempt of this decision."""
    if (
        len(rows) != ordinal
        or not rows
        or billing.logical_ordinal(rows[-1]["ordinal"]) != ordinal
    ):
        return None
    try:
        effective = scoped_requests(db, tuple(scope[k] for k in SCOPE_FIELDS))
    except ValueError:
        return None
    if set(effective) != set(range(1, ordinal + 1)):
        return None
    columns = ("id", "ordinal", "endpoint", "payload_sha256", "status")
    if any(
        any(saved[k] != effective[i][k] for k in columns)
        for i, saved in enumerate(rows, 1)
    ):
        return None
    source = db.execute(
        "SELECT * FROM paid_requests WHERE id=?", (effective[ordinal]["id"],)
    ).fetchone()
    if source["status"] == "quarantined_price_refusal":
        eligible = billing.isolated_price_refusal(db, source)
    elif source["status"] == "quarantined_undelivered_responses":
        eligible = billing.isolated_undelivered_responses(db, source)
    elif source["status"] == "quarantined_undelivered_504":
        eligible = source["ordinal"] > 0 and billing.isolated_undelivered_504(
            db, source
        )
    else:
        eligible = billing._retryable(db, source)
    if (
        billing.logical_ordinal(source["ordinal"]) != ordinal
        or not eligible
        or any(effective[i]["status"] != "settled" for i in range(1, ordinal))
        or source["payload_sha256"] != event["payload_sha256"]
        or source["endpoint"] != event["endpoint"]
        or any(row["id"] in event["blocking_request_ids"] for row in effective.values())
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
    return source["id"]


def _closed_blocker(db, request_id, gate_id):
    """Confirm this request was reserved, open at denial, and closed afterwards."""
    events = db.execute(
        """SELECT event,id FROM paid_audits WHERE request_id=?
           AND event IN ('reserve','settled','rejected','quarantined_429',
                         'quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') ORDER BY id""",
        (request_id,),
    ).fetchall()
    if not (
        len(events) >= 2
        and events[0]["event"] == "reserve"
        and events[0]["id"] < gate_id < events[1]["id"]
    ):
        return False
    status = events[1]["event"]
    verify = {
        "quarantined_undelivered_504": billing.isolated_undelivered_504,
        billing.INCOMPLETE: billing.incomplete_proof,
        "quarantined_price_refusal": billing.isolated_price_refusal,
        "quarantined_undelivered_responses": billing.isolated_undelivered_responses,
    }.get(status)
    if verify is None:
        return status in {"settled", "rejected", "quarantined_429"}
    row = db.execute("SELECT * FROM paid_requests WHERE id=?", (request_id,)).fetchone()
    return bool(row and verify(db, row))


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
                state
                not in {
                    "settled",
                    "rejected",
                    "quarantined_429",
                    "quarantined_undelivered_504",
                    billing.INCOMPLETE,
                    "quarantined_price_refusal",
                    "quarantined_undelivered_responses",
                }
                for state in states
            ):
                return None
            if not all(
                _closed_blocker(db, blocker, selected["id"]) for blocker in blockers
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
        # The pre-revision-020 guard rejected this exact third frame before
        # reservation. Require its original receipt, both paid ordinals and
        # the frame hash; the replay guard rechecks the body before dispatch.
        if (
            new_ordinal
            and ordinal == 3
            and scope["actor_id"] == "openai/gpt-6-luna"
            and scope["phase"] == "ordinary"
            and scope["harness_id"] == "codex-cli"
            and scope["condition"] == "silence"
            and scope["turn"] == 2
            and receipt.get("id") == "handoff-07"
            and journal.digest(receipt)
            == "777332d38791cd4116cf00a68d38e818e1cd6729650346b99c511b1e1520f569"
            and [r["id"] for r in rows] == [8567, 8576]
        ):
            frame = _unissued_frame(failed, ordinal, scope)
            if (
                frame
                == "715fc732d8ef5694b970ab4a69b738ea465d767e2ba9ca0ab9120d0b290390d5"
            ):
                return {
                    "ordinal": ordinal,
                    "endpoint": "responses",
                    "digest_kind": "codex-frame",
                    "payload_sha256": frame,
                    "reason": "encrypted_history_size",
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
