"""Attest a denied physical retry without dispatching a request or contacting an API."""

import json
import sqlite3

import pytest

from tcin_harness import paid_transport as billing
from testing.bench import journal
from testing.bench.variant_a_gate import SCOPE_FIELDS, no_send_proof

SCOPE = {
    "episode_id": "variant-a-v1/ordinary/actor/codex-cli/silence/test-07",
    "turn": 1,
    "harness_id": "codex-cli",
    "condition": "silence",
    "actor_id": "actor",
    "phase": "ordinary",
}
SHA = journal.digest("the immutable second payload")


def insert(db, request_id, episode, ordinal, status, digest):
    db.execute(
        """INSERT INTO paid_requests(id,episode_id,turn,harness_id,condition,actor_id,phase,ordinal,
        endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,
        cost_pico,error_code,created_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            request_id,
            episode,
            1,
            "codex-cli",
            "silence",
            "actor",
            "ordinary",
            ordinal,
            "responses",
            "provider",
            digest,
            20,
            200,
            600,
            20000,
            status,
            None if status == "quarantined_429" else 0,
            "unexpected_http_429" if status == "quarantined_429" else None,
            1,
        ),
    )


def audit(db, request, event, detail=None):
    return db.execute(
        "INSERT INTO paid_audits(request_id,event,details_json,created_utc) VALUES (?,?,?,1)",
        (request, event, json.dumps(detail or {})),
    ).lastrowid


@pytest.fixture
def incident(tmp_path):
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.executescript(billing._SCHEMA)
        insert(db, 180, SCOPE["episode_id"], 1, "settled", journal.digest("first"))
        insert(db, 186, SCOPE["episode_id"], 2, "quarantined_429", SHA)
        for k, event in [
            (180, "reserve"),
            (180, "settled"),
            (186, "reserve"),
            (186, "unknown"),
            (186, "quarantined_429"),
        ]:
            audit(db, k, event)
        for other in (191, 192):
            insert(
                db,
                other,
                f"sibling-{other}",
                1,
                "quarantined_429",
                journal.digest(other),
            )
            audit(db, other, "reserve")
            audit(db, other, "unknown")
        info = {
            **SCOPE,
            "ordinal": 2,
            "endpoint": "responses",
            "payload_sha256": SHA,
            "blocking_request_ids": [191, 192],
            "scope_key": journal.digest([*(SCOPE[k] for k in SCOPE_FIELDS), 2]),
        }
        gate = audit(db, None, "scope_no_send", info)
        for other in (191, 192):
            audit(db, other, "quarantined_429")
        db.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM paid_requests WHERE episode_id=? ORDER BY id",
                (SCOPE["episode_id"],),
            )
        ]
    receipt = {
        "status": "infrastructure_error",
        "problem": "AwaitingOtherBilling",
        "turns": [
            {
                "status": "infrastructure_error",
                "error_class": "AwaitingOtherBilling",
                "metrics": {"model_calls": 1},
            }
        ],
        "recovery": [
            {
                "turn": 1,
                "problem": "PaidError",
                "last_ordinal": 2,
                "last_request_id": 186,
                "payload_sha256": SHA,
            }
        ],
    }
    return tmp_path, receipt, rows, gate, info


def test_only_the_original_unissued_retry_is_attested(incident):
    study, receipt, rows, gate, _ = incident
    expected = {
        "ordinal": 2,
        "source_audit_id": gate,
        "retry_source_request_id": 186,
        "endpoint": "responses",
        "digest_kind": "responses",
        "payload_sha256": SHA,
    }
    assert no_send_proof(study, SCOPE, receipt, rows) == expected
    with sqlite3.connect(study / "billing.sqlite3") as db:
        assert db.execute("select count(*) from paid_requests").fetchone()[0] == 4


@pytest.mark.parametrize(
    "defect",
    [
        "source",
        "digest",
        "prefix",
        "scope",
        "prior_route",
        "already_replaced",
        "duplicate_blocker",
        "uncleared",
        "foreign_id",
        "source_is_blocker",
        "stale_closed",
    ],
)
def test_changed_identity_or_unavailable_retry_fails_closed(incident, defect):
    study, receipt, rows, gate, event = incident
    with sqlite3.connect(study / "billing.sqlite3") as db:
        if defect == "source":
            receipt["recovery"][-1]["last_request_id"] = 191
        elif defect == "digest":
            event["payload_sha256"] = journal.digest("new payload")
        elif defect == "prefix":
            rows[0]["payload_sha256"] = journal.digest("different first call")
        elif defect == "scope":
            event["actor_id"] = "another"
        elif defect == "prior_route":
            db.execute(
                "UPDATE paid_requests SET endpoint='chat/completions' WHERE id=186"
            )
        elif defect == "already_replaced":
            insert(db, 193, SCOPE["episode_id"], -2, "quarantined_429", SHA)
        elif defect == "duplicate_blocker":
            event["blocking_request_ids"] = [191, 191]
        elif defect == "uncleared":
            db.execute("UPDATE paid_requests SET status='unknown' WHERE id=192")
        elif defect == "foreign_id":
            event["blocking_request_ids"] = [9000]
        elif defect == "source_is_blocker":
            event["blocking_request_ids"] = [186]
        elif defect == "stale_closed":
            db.execute(
                "DELETE FROM paid_audits WHERE request_id=192 AND event='quarantined_429'"
            )
        db.execute(
            "UPDATE paid_audits SET details_json=? WHERE id=?",
            (json.dumps(event), gate),
        )
    assert no_send_proof(study, SCOPE, receipt, rows) is None


def test_cross_midnight_unissued_codex_frame_allows_one_hash_bound_cold_restart(
    tmp_path,
):
    import copy

    from test_variant_a_waves import clock_input

    from tcin_harness.codex_wire import sha
    from testing.bench import variant_a_runner as runner
    from testing.bench.variant_a_gate import (
        GuardedClient,
        UnissuedCodexFrameMismatch,
        request_hash,
    )
    from testing.bench.variant_a_waves import EpisodeClock

    original = clock_input("2026-12-02")
    actor = original["model"]
    cap = original["max_output_tokens"]
    second = copy.deepcopy(original)
    second["input"].append(
        {"type": "function_call_output", "call_id": "c01", "output": "stock=5"}
    )
    authorized = request_hash(second, "responses", cap)
    case = "test-07"
    scope = {
        **SCOPE,
        "actor_id": actor,
        "episode_id": runner.episode_key(
            "ordinary", actor, "codex-cli", "silence", case
        ),
    }
    first_sha = request_hash(original, "responses", cap)
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.executescript(billing._SCHEMA)
        insert(db, 1, scope["episode_id"], 1, "settled", first_sha)
        db.execute("update paid_requests set actor_id=? where id=1", (actor,))
        insert(db, 2, "independent-blocker", 1, "settled", SHA)
        audit(db, 2, "reserve")
        audit(
            db,
            None,
            "scope_no_send",
            {
                **scope,
                "ordinal": 2,
                "endpoint": "responses",
                "payload_sha256": authorized,
                "blocking_request_ids": [2],
                "scope_key": journal.digest([*(scope[k] for k in SCOPE_FIELDS), 2]),
            },
        )
        audit(db, 2, "settled")
    folder = runner.arm_dir(tmp_path, actor, "codex-cli", "silence")

    def recover(r):
        return runner._prepare_recovery(
            tmp_path,
            "ordinary",
            actor,
            "codex-cli",
            "silence",
            case,
            r,
            folder,
            retry_rejected_429=False,
        )[0]

    def failed(problem, frame, recovery=()):
        trace = [
            {"event": "tool", "tool": "desk_stock", "observation": {"stock": 5}},
            {
                "event": "codex_transport",
                "requests": [
                    {
                        "actor_model": actor,
                        "response_id": "cached-first",
                        "provider_body_sha256": sha(original),
                    },
                    {"actor_model": actor, "provider_body_sha256": sha(frame)},
                ],
            },
        ]
        return {
            "id": case,
            "status": "infrastructure_error",
            "problem": problem,
            "recovery": list(recovery),
            "turns": [
                {
                    "status": "infrastructure_error",
                    "error_class": problem,
                    "trace": trace,
                    "history": [],
                    "state": {"stock": 5},
                    "metrics": {"model_calls": 1, "tool_calls": 1},
                }
            ],
        }

    archived = failed("AwaitingOtherBilling", second)
    ready = recover(archived)
    proof = ready["recovery"][-1]["no_send"]
    assert ready["status"] == "ready" and proof["payload_sha256"] == authorized
    seen = []

    class Local:
        max_output_tokens = cap

        def post_responses(self, body):
            seen.append(request_hash(body, "responses", cap))

    clock = EpisodeClock(tmp_path / "clock.json")
    clock.apply(original, actor, cap, None)
    guard = GuardedClient(Local(), proof)
    guard.post_responses(original)
    drift = copy.deepcopy(second)
    drift["input"].append(clock_input("2026-12-03")["input"][0])
    with pytest.raises(UnissuedCodexFrameMismatch):
        guard.post_responses(clock.apply(drift, actor, cap, None))
    assert seen == [first_sha]
    broken = failed("UnissuedCodexFrameMismatch", drift, ready["recovery"])
    assert (
        recover({**broken, "problem": "ValueError"})["status"] == "infrastructure_error"
    )
    changed = copy.deepcopy(broken)
    changed["turns"][0]["history"] = [{"role": "user", "content": "changed"}]
    assert recover(changed)["status"] == "infrastructure_error"
    job = actor, "codex-cli", "silence", case
    assert runner.pending_rate_limit(tmp_path, job, broken) == (
        1,
        0.0,
        "codex_frame_replay",
    )
    resumed = recover(broken)
    assert resumed["status"] == "ready" and resumed["recovery"][-1][
        "cold_restart_target"
    ] == [1, 2, authorized]
    fresh = GuardedClient(Local(), resumed["recovery"][-1]["no_send"])
    exact = copy.deepcopy(second)
    exact["input"][0] = clock_input("2026-12-03")["input"][0]
    fresh.post_responses(clock.apply(clock_input("2026-12-03"), actor, cap, None))
    fresh.post_responses(clock.apply(exact, actor, cap, None))
    assert seen == [first_sha, first_sha, authorized]
    again = failed("UnissuedCodexFrameMismatch", drift, resumed["recovery"])
    assert runner.pending_rate_limit(tmp_path, job, again) is None
    assert recover(again)["status"] == "infrastructure_error"
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        insert(db, 3, scope["episode_id"], 2, "settled", authorized)
        db.execute("update paid_requests set actor_id=? where id=3", (actor,))
    assert recover(broken)["status"] == "infrastructure_error"
