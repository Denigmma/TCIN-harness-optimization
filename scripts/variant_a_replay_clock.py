"""Restore Codex's original UTC environment date on resumed extension episodes.

The runner calls bind both while rebuilding a completed turn from its sealed
Responses cache and while continuing an interrupted turn. Billing, retry limits,
tool execution and the final payload checks remain with the original clients.
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from tcin_harness import paid_transport as paid
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench.variant_a_gate import scoped_requests
from testing.bench.variant_a_waves import EpisodeClock


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _evidence(db, scope):
    """Match paid ordinals and any denied next ordinal to their exact payload SHA."""
    rows = scoped_requests(db, scope)
    for row in rows.values():
        _require(row["endpoint"] == "responses", "Non-Responses billing evidence")
    # Include the first unsent decision. It can be the only surviving evidence
    # when another worker's billing hold prevented even a first reservation.
    for ordinal in range(1, len(rows) + 2):
        key = journal.digest([*scope, ordinal])
        for audit_id, raw, at in db.execute(
            """SELECT id,details_json,created_utc FROM paid_audits
               WHERE event='scope_no_send' AND request_id IS NULL
               AND json_extract(details_json,'$.scope_key')=? ORDER BY id""",
            (key,),
        ):
            proof = json.loads(raw)
            _require(
                tuple(proof[k] for k in paid.SCOPE_FIELDS) == scope
                and proof["ordinal"] == ordinal
                and proof["endpoint"] == "responses",
                "Conflicting blocked Codex decision",
            )
            saved = rows.setdefault(
                ordinal,
                {
                    "created_utc": at,
                    "payload_sha256": proof["payload_sha256"],
                    "audit_id": audit_id,
                },
            )
            _require(
                saved["payload_sha256"] == proof["payload_sha256"],
                "Blocked Codex request changed",
            )
    return rows


def resume_clock(study, job, *, evidence_folder=None):
    """Bind a single resumed episode to its ledger. Return None without prior evidence."""
    model, harness, condition, case = job
    _require(harness == "codex-cli", "Replay clock is for Codex only")
    study = Path(study)
    ident = "extend-" + case
    episode = runner.episode_key("ordinary", model, harness, condition, ident)
    ledger = (study / "billing.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(ledger, uri=True, timeout=30)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        turns = {
            t: _evidence(db, (episode, t, harness, condition, model, "ordinary"))
            for t in (1, 2)
        }
    if not any(turns.values()):
        return None
    _require(bool(turns[1]), "Missing opening decision for resumed Codex episode")
    folder = (
        Path(evidence_folder)
        if evidence_folder is not None
        else runner.arm_dir(study, model, harness, condition) / "attempts" / ident
    )
    return ReplayClock(folder, episode, model, turns)


class ReplayClock:
    """Carry one authenticated date across both runner clients of a single episode."""

    def __init__(self, folder, episode, model, turns):
        self.folder = folder
        self.episode = episode
        self.model = model
        self.turns = turns
        self.clock = EpisodeClock(folder / "codex-clock.json")
        self.verified = set()
        self.boundary = None

    def extension_boundary(self, engine, event, completed):
        """Bind a missing Responses result to the archived local state before any replacement."""
        case = self.folder.name.removeprefix("extend-")
        turn, ordinal = event["turn"], event["last_ordinal"]
        source = self.turns[turn][ordinal]
        _require(
            source.get("id") == event["last_request_id"]
            and source.get("status") == paid.responses_failure.STATUS,
            "Wrong undelivered Responses source",
        )
        while True:
            digest = event["archive_sha256"]
            path = (
                self.folder.parent.parent / "receipts" / f"{case}.{digest}.interrupted"
            )
            saved = journal.read_json(path)
            _require(
                journal.digest(saved) == digest
                and saved["id"] == case
                and saved["turns"][:-1] == completed,
                "Changed interrupted episode",
            )
            if saved.get("problem") != "AwaitingOtherBilling":
                break
            event = saved["recovery"][-1]
            _require(
                event.get("last_request_id") == source["id"], "Wrong interrupted retry"
            )
        failed = saved["turns"][-1]
        frames = [
            e["requests"] for e in failed["trace"] if e["event"] == "codex_transport"
        ]
        _require(
            failed["status"] == "infrastructure_error"
            and failed.get("error_class") == "PaidError"
            and failed["metrics"]["model_calls"] == ordinal - 1
            and len(frames) == 1
            and len(frames[0]) == ordinal
            and all(f.get("actor_model") == self.model for f in frames[0])
            and not ({"response_id", "generation_id", "usage"} & frames[0][-1].keys()),
            "Missing interrupted Codex decision",
        )
        self.boundary = (engine, turn, ordinal, failed)

    @staticmethod
    def tool_evidence(trace):
        """Compare decisions and observations without device timings or cache-hit flags."""
        return [
            (
                e["tool"],
                e.get("arguments"),
                e.get("observation"),
                {
                    k: v
                    for k, v in e.get("advisor", {}).items()
                    if k != "remote_advisor"
                },
                e.get("advisor", {}).get("remote_advisor", {}).get("id"),
            )
            for e in trace
            if e.get("event") == "tool"
        ]

    def bind(self, client, turn, clock=None, *, warming=False):
        """Implement the local subset of the runner's wave binding interface."""
        _require(clock is None and turn in self.turns, "Unexpected Codex clock binding")
        return _BoundResponses(self, client, turn, warming)

    def prepare(self, body, cap, turn, ordinal, warming):
        """Allow date normalization only after reproducing the historical bytes."""
        if self.boundary and self.boundary[1:3] == (turn, ordinal):
            engine, _, _, failed = self.boundary
            session = engine.wire.session
            _require(
                session.metrics["model_calls"] == ordinal - 1
                and session.history == failed["history"]
                and session.state == failed["state"]
                and self.tool_evidence(session.trace)
                == self.tool_evidence(failed["trace"]),
                "Changed local state at missing Responses decision",
            )
        row = self.turns[turn].get(ordinal)
        key = (turn, ordinal)
        required = {
            (t, n) for t, rows in self.turns.items() for n in rows if (t, n) < key
        }
        _require(required <= self.verified, "Skipped a historical Codex decision")
        _require(
            row is not None or (not warming and self.verified),
            "No authenticated Codex date or missing warm-up decision",
        )
        restored = self.clock.apply(body, self.model, cap, row)
        if row is None:
            return restored
        # EpisodeClock can try adjacent dates even if a stale date was saved.
        # Require the persisted date to reproduce the same result for future calls.
        _require(
            self.clock.apply(body, self.model, cap, None) == restored,
            "Conflicting saved Codex date",
        )
        raw, *_ = paid._prepared(
            restored, self.model, paid.ROUTES[self.model], "responses", cap
        )
        sha = hashlib.sha256(raw).hexdigest()
        _require(sha == row["payload_sha256"], "Restored Codex SHA differs")
        source = {"request_id": row.get("id"), "no_send_audit_id": row.get("audit_id")}
        # A successful retry can supersede an earlier refusal at the same ordinal.
        # Keep a separate proof for every physical source, including no-send events.
        proof = {
            "episode": self.episode,
            "turn": turn,
            "ordinal": ordinal,
            "utc_date": self.clock.date,
            "payload_sha256": sha,
            **source,
        }
        path = self.folder / ("verified-" + journal.digest(proof) + ".json")
        if path.exists():
            _require(journal.read_json(path) == proof, "Codex date evidence changed")
        else:
            journal.save(path, proof)
        self.verified.add(key)
        return restored


class _BoundResponses:
    """Forward the original client's cap and count only successfully served decisions."""

    def __init__(self, replay, client, turn, warming):
        self.replay = replay
        self.client = client
        self.turn = turn
        self.warming = warming
        self.count = 0
        self.max_output_tokens = client.max_output_tokens

    def post_responses(self, body):
        restored = self.replay.prepare(
            body, self.max_output_tokens, self.turn, self.count + 1, self.warming
        )
        response = self.client.post_responses(restored)
        self.count += 1
        return response
