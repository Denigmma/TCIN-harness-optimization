"""Run a registered Workbench arm with local billing and a remote CUDA advisor."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from tcin_harness import paid_transport as billing
from tcin_harness.actors import Completion
from tcin_harness.context import DEFAULT_MODE
from testing.bench import journal
from testing.bench.run_v2 import execute, metrics
from testing.bench.variant_a_price_resume import allow_quote_recheck


class ChatActor:
    """Share the budgeted Chat Completions path across supported harnesses."""

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def body(self, messages, schemas):
        """Expose the exact pre-routing body for protocol receipts."""
        return {
            "model": self.model,
            "messages": messages,
            "tools": [{"type": "function", "function": tool} for tool in schemas],
            "tool_choice": "auto",
            "max_tokens": self.client.max_output_tokens,
        }

    def decide(self, messages, schemas):
        """Return the normal Workbench completion including the provider's cost."""
        data = self.client.post_chat(self.body(messages, schemas))
        choice = data["choices"][0]
        message = choice["message"]
        reason = choice["finish_reason"]
        msg = {
            k: v
            for k, v in message.items()
            if v is not None
            and k
            in {
                "role",
                "content",
                "tool_calls",
                "reasoning_details",
                "reasoning_content",
            }
        }
        if message.get("refusal") and not msg.get("content"):
            msg["content"] = message["refusal"]
            reason = "refusal"
        # Cached provider JSON is canonicalized on disk. Keep the same observable
        # rendering of a function call on its first appearance and on replay.
        msg = json.loads(json.dumps(msg, sort_keys=True))
        usage = data["usage"]
        return Completion(
            msg,
            usage["prompt_tokens"],
            usage["completion_tokens"],
            float(usage["cost"]),
            True,
            reason,
        )


def arm_dir(study, actor, harness, condition):
    """Use unambiguous arm directories and human-readable frozen scenario filenames."""
    return Path(study) / "arms" / actor.replace("/", "--") / harness / condition


def episode_key(phase, model, harness, condition, case_id):
    """Derive a stable billing key which is independent of task order and local paths."""
    return f"variant-a-v1/{phase}/{model}/{harness}/{condition}/{case_id}"


def _requests(study, phase, model, harness, condition, ident, turn, *, bodies=False):
    """Read the effective physical row for every logical ordinal of this exact turn."""
    path = Path(study) / "billing.sqlite3"
    scope = (
        episode_key(phase, model, harness, condition, ident),
        turn,
        harness,
        condition,
        model,
        phase,
    )
    from testing.bench.variant_a_gate import scoped_requests

    with sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
    ) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        effective = scoped_requests(db, scope, bodies=bodies)
    return [effective[i] for i in sorted(effective)]


class _SealedResponses:
    """Return original Responses only after byte verification; this object has no sender."""

    def __init__(self, rows, model, cap, db_path):
        self.db_path = db_path
        self.rows = rows
        self.model = model
        self.max_output_tokens = cap
        self.count = 0

    def post_responses(self, body):
        from tcin_harness import paid_transport as billing

        raw, *_ = billing._prepared(
            body,
            self.model,
            billing.ROUTES[self.model],
            "responses",
            self.max_output_tokens,
        )
        if self.count >= len(self.rows):
            raise ValueError("Completed Codex turn requested an unrecorded decision")
        row = self.rows[self.count]
        if (
            row["status"] != "settled"
            or row["endpoint"] != "responses"
            or hashlib.sha256(raw).hexdigest() != row["payload_sha256"]
        ):
            raise ValueError("Completed Codex turn differs from its settled ordinal")
        billing.verify_replay_payload(self.db_path, row["id"], raw)
        self.count += 1
        return json.loads(row["response_json"])


def _warm_codex(
    engine,
    scope,
    model,
    condition,
    saved,
    prompts,
    state,
    seed,
    cap,
    wave=None,
    clock=None,
    verify_states=False,
):
    """Restore private reasoning and the original CLI transcript without billing or GPU."""
    from tcin_harness.runtime import run_turn

    history = []
    for i, original in enumerate(saved):
        cache = _SealedResponses(
            _requests(*scope, i + 1, bodies=True),
            model,
            cap,
            Path(scope[0]) / "billing.sqlite3",
        )
        reader = wave.bind(cache, i + 1, clock, warming=True) if wave else cache
        engine.post_responses = reader.post_responses
        feedback = [
            e["advisor"]
            for e in original["trace"]
            if e.get("event") == "tool" and "advisor" in e
        ]
        hints = iter(feedback)

        def earlier_hint(record, saved_hints=hints):
            hint = next(saved_hints)
            if verify_states:
                from tcin_harness.remote_advisor import request

                identify = request
                if condition == "qwen3-4b":
                    from local_inference.extension import job as identify
                if identify(condition, record)["id"] != hint["remote_advisor"]["id"]:
                    raise ValueError(
                        "Completed-turn advisor context changed during replay"
                    )
            return hint

        result = run_turn(
            message=prompts[i],
            history=history,
            state=state,
            actor_id=model,
            harness_id="codex-cli",
            advisor=None if condition == "silence" else earlier_hint,
            seed=seed,
            context_mode=DEFAULT_MODE,
            codex_engine=engine,
        )
        if (
            cache.count != len(cache.rows)
            or next(hints, None) is not None
            or result["status"] != "completed"
            or any(result[k] != original[k] for k in ("history", "state", "answer"))
        ):
            raise ValueError("Codex cache replay differs from the completed user turn")
        history, state = original["history"], original["state"]


def _prefix(receipt):
    """Accept completed user turns followed by at most one failed turn."""
    turns = receipt["turns"]
    end = next(
        (i for i, t in enumerate(turns) if t["status"] != "completed"), len(turns)
    )
    if len(turns) - end > 1:
        raise ValueError("Invalid completed-turn boundary")
    return turns[:end]


def _gpu_ready(study, request_id):
    """Resume only when the exact stalled state is cached or a live worker is connected."""
    folder = Path(study) / "advisor"
    if request_id and (folder / "remote.sqlite3").is_file():
        with sqlite3.connect(
            (folder / "remote.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        ) as db:
            row = db.execute(
                "SELECT result,error FROM jobs WHERE id=?", (request_id,)
            ).fetchone()
        if row and row[1]:
            return False
        if row and row[0]:
            return True
    heartbeat = folder / "current.json"
    if not heartbeat.exists():
        return False
    record = journal.read_json(heartbeat)
    return (
        record.get("phase") == "connected"
        and 0 <= time.time() - record.get("last_seen", 0) <= 120
    )


def _reconciled_decision(study, receipt, row):
    """Match the failed decision to an independently settled generation exactly once."""
    if row["status"] != "settled" or not receipt["turns"]:
        return False
    failed = receipt["turns"][-1]
    ordinal = billing.logical_ordinal(row["ordinal"])
    if (
        failed.get("error_class") != "PaidError"
        or failed.get("status") != "infrastructure_error"
        or failed.get("metrics", {}).get("model_calls") != ordinal - 1
        or any(
            e.get("reconciled_request_id") == row["id"]
            for e in receipt.get("recovery", [])
        )
    ):
        return False
    path = Path(study) / "billing.sqlite3"
    with sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
    ) as db:
        return (
            db.execute(
                """SELECT 1 FROM paid_requests AS r JOIN paid_audits AS a ON a.request_id=r.id
            WHERE r.id=? AND r.status IN ('settled','quarantined_incomplete') AND r.response_json IS NOT NULL
            AND r.generation_id IS NOT NULL AND r.cost_pico IS NOT NULL
            AND a.event='reconciled_received'
            AND json_extract(a.details_json,'$.payload_sha256')=r.payload_sha256
            AND json_extract(a.details_json,'$.generation_id')=r.generation_id
            AND r.payload_sha256=? LIMIT 1""",
                (row["id"], row["payload_sha256"]),
            ).fetchone()
            is not None
        )


def _replacement_policy(
    row, *, allow_429, allow_504, allow_responses=False, allow_price=False
):
    """Choose one explicit financial mechanism for the exact latest physical source."""
    if allow_price and row["status"] == "quarantined_price_refusal":
        return "retry_price_refusal"
    if allow_responses and row["status"] == "quarantined_undelivered_responses":
        return "retry_undelivered_responses"
    if allow_504 and row["status"] == "quarantined_undelivered_504":
        return "retry_undelivered_504"
    if allow_429 and row["status"] in {"rejected", "quarantined_429"}:
        return "retry_rejected_429"
    return None


def route_price_parking(study, job, receipt=None):
    """Describe a financially isolated route without opening a CLI or a provider client."""
    if job[0] != "deepseek/deepseek-v4.1-flash":
        return None
    hold = billing.price_hold(Path(study) / "billing.sqlite3", job[0])
    if not hold:
        return None
    if receipt is None:
        path = arm_dir(study, *job[:3]) / "receipts" / (job[3] + ".json")
        receipt = journal.read_json(path) if path.is_file() else {}
    if receipt.get("status") in {"completed", "actor_failure"}:
        return None
    state_id = None
    if receipt.get("status") == "awaiting_gpu":
        from testing.bench.variant_a_waves import payment_prefix

        cp = receipt["wave_checkpoint"]
        if (
            cp["job"] != list(job)
            or cp["turn"] != len(receipt["turns"])
            or (
                cp["prefix"]
                != payment_prefix(_requests(study, "ordinary", *job, cp["turn"]))
            )
        ):
            raise ValueError("A price-held GPU state differs from its funded prefix")
        state_id = cp["request_id"]
    return {
        "source_request_id": hold["source_request_id"],
        "receipt_status": receipt.get("status", "unstarted"),
        "gpu_state_id": state_id,
    }


def _clean_504_boundary(receipt, rows, harness):
    """Resume this undelivered actor decision only when no tool needs re-execution."""
    if len(rows) != 1 or billing.logical_ordinal(rows[0]["ordinal"]) != 1:
        return False
    failures = receipt.get("turns", [])
    if not failures:
        return False
    current = failures[-1]
    if (
        current.get("status") != "infrastructure_error"
        or current.get("metrics", {}).get("model_calls") != 0
        or current.get("metrics", {}).get("tool_calls") != 0
        or any(e.get("event") == "tool" for e in current.get("trace", []))
    ):
        return False
    # Codex reconstructs closed turns inside a fresh app-server. A past tool
    # call needs a sealed observation reader before it can enter this policy.
    return harness != "codex-cli" or all(
        t.get("metrics", {}).get("tool_calls") == 0
        and not any(e.get("event") == "tool" for e in t.get("trace", []))
        for t in failures[:-1]
    )


def pending_rate_limit(
    study,
    job,
    receipt,
    *,
    allow_429=True,
    allow_504=False,
    allow_responses=False,
    allow_price=False,
):
    """Return the latest eligible source and its deadline without mutating any receipt."""
    if (
        not receipt
        or receipt["status"] != "infrastructure_error"
        or not receipt["turns"]
    ):
        return None
    failed = receipt["turns"][-1]
    from testing.bench.variant_a_gate import is_cold_frame_receipt, sealed_codex_proof

    cold = is_cold_frame_receipt(receipt)
    if not cold and failed.get("error_class") not in {
        "PaidError",
        "AwaitingOtherBilling",
    }:
        return None
    model, harness, condition, ident = job
    turn = len(_prefix(receipt)) + 1
    rows = _requests(study, "ordinary", model, harness, condition, ident, turn)
    if cold:
        scope = {
            "episode_id": episode_key("ordinary", *job),
            "turn": turn,
            "harness_id": harness,
            "condition": condition,
            "actor_id": model,
            "phase": "ordinary",
        }
        archive = arm_dir(study, *job[:3]) / "attempts" / ident
        if sealed_codex_proof(study, scope, receipt, rows, archive):
            return rows[-1]["id"], 0.0, "codex_frame_replay"
        return None
    if (
        not rows
        or failed.get("metrics", {}).get("model_calls") != len(rows) - 1
        or any(row["status"] != "settled" for row in rows[:-1])
    ):
        return None
    policy = _replacement_policy(
        rows[-1],
        allow_429=allow_429,
        allow_504=allow_504,
        allow_responses=allow_responses and harness == "codex-cli",
        allow_price=allow_price,
    )
    if (
        not policy
        or policy == "retry_undelivered_504"
        and not _clean_504_boundary(receipt, rows, harness)
    ):
        return None
    source = rows[-1]["id"]
    history = receipt.get("recovery", [])
    if (
        failed["error_class"] == "PaidError"
        and history
        and history[-1].get("last_request_id") == source
        and not (allow_price and allow_quote_recheck(receipt, rows[-1]))
    ):
        # Repeated pre-send failures must not create an unbounded planner loop.
        return None
    if failed["error_class"] == "AwaitingOtherBilling":
        from testing.bench.variant_a_gate import SCOPE_FIELDS, no_send_proof

        scope = dict(
            zip(
                SCOPE_FIELDS,
                (
                    episode_key("ordinary", model, harness, condition, ident),
                    turn,
                    harness,
                    condition,
                    model,
                    "ordinary",
                ),
                strict=True,
            )
        )
        proof = no_send_proof(study, scope, receipt, rows)
        if not proof or proof.get("retry_source_request_id") != source:
            return None
    db = Path(study) / "billing.sqlite3"
    if policy == "retry_price_refusal":
        deadline = billing.retry_price_refusal_not_before_utc(db, source)
        return (
            (source, deadline, "price_refusal_deferred")
            if deadline is not None
            else None
        )
    if policy == "retry_undelivered_responses":
        deadline = billing.retry_undelivered_responses_not_before_utc(db, source)
        return (
            (source, deadline, "undelivered_responses_deferred")
            if deadline is not None
            else None
        )
    if policy == "retry_undelivered_504":
        deadline = billing.retry_undelivered_504_not_before_utc(db, source)
        return (
            (source, deadline, "undelivered_504_deferred")
            if deadline is not None
            else None
        )
    deadline = billing.retry_not_before_utc(db, source)
    return (source, deadline) if deadline is not None else None


def _prepare_recovery(
    study,
    phase,
    model,
    harness,
    condition,
    ident,
    receipt,
    folder,
    *,
    retry_rejected_429,
    retry_undelivered_504=False,
    retry_undelivered_responses=False,
    retry_price_refusal=False,
):
    """Archive an eligible interruption, leaving all other receipts and reservations intact."""
    if receipt is None or receipt["status"] != "infrastructure_error":
        return receipt, None
    prefix = _prefix(receipt)
    turn = len(prefix) + 1
    problem = receipt.get("problem") or (
        receipt["turns"][-1].get("error_class") if receipt["turns"] else None
    )
    from testing.bench.variant_a_gate import (
        is_cold_frame_receipt,
        no_send_proof,
        sealed_codex_proof,
    )

    cold = is_cold_frame_receipt(receipt)
    if not cold and problem not in {
        "AdvisorTimeout",
        "RoutePriceHold",
        "PaidError",
        "AwaitingOtherBilling",
    }:
        return receipt, None
    rows = _requests(study, phase, model, harness, condition, ident, turn)

    scope = {
        "episode_id": episode_key(phase, model, harness, condition, ident),
        "turn": turn,
        "harness_id": harness,
        "condition": condition,
        "actor_id": model,
        "phase": phase,
    }
    proof = (
        no_send_proof(study, scope, receipt, rows)
        if problem in {"PaidError", "AwaitingOtherBilling"}
        else None
    )
    if problem == "RoutePriceHold":
        if phase != "ordinary" or not retry_price_refusal:
            return receipt, None
        from testing.bench.variant_a_price_resume import route_denial

        proof = route_denial(Path(study), scope, receipt, rows)
        if not proof:
            return receipt, None
    if cold:
        proof = sealed_codex_proof(
            study, scope, receipt, rows, folder / "attempts" / ident
        )
        if not proof:
            return receipt, None
    if (not rows and not proof) or any(r["status"] != "settled" for r in rows[:-1]):
        return receipt, None
    last = rows[-1] if rows else None
    retry_turn = None
    reconciled = False
    policy = (
        _replacement_policy(
            last,
            allow_429=retry_rejected_429,
            allow_504=phase == "ordinary" and retry_undelivered_504,
            allow_price=phase == "ordinary" and retry_price_refusal,
            allow_responses=phase == "ordinary"
            and harness == "codex-cli"
            and retry_undelivered_responses,
        )
        if last
        else None
    )
    if proof:
        # A proven earlier refusal can have its next physical attempt denied before send.
        if proof.get("retry_source_request_id") is not None:
            if not policy:
                return receipt, None
            retry_turn = turn
    elif problem == "AwaitingOtherBilling":
        return receipt, None
    elif problem == "AdvisorTimeout":
        if (
            phase != "ordinary"
            or last["status"] != "settled"
            or not _gpu_ready(study, receipt.get("advisor_request_id"))
        ):
            return receipt, None
    elif last["status"] == "settled":
        reconciled = _reconciled_decision(study, receipt, last)
        if not reconciled:
            return receipt, None
    else:
        if not policy:
            return receipt, None
        # For a third or fourth physical send the receipt must identify the
        # rejection of the latest attempt, immediately after its settled prefix.
        if (
            policy
            in {
                "retry_undelivered_504",
                "retry_undelivered_responses",
                "retry_price_refusal",
            }
            or billing.attempt_number(last["ordinal"]) >= 2
        ) and (
            not receipt["turns"]
            or receipt.get("recovery")
            and receipt["recovery"][-1].get("last_request_id") == last["id"]
            and not (retry_price_refusal and allow_quote_recheck(receipt, last))
            or receipt["turns"][-1].get("metrics", {}).get("model_calls")
            != len(rows) - 1
        ):
            return receipt, None
        retry_turn = turn
    if retry_turn:
        if policy == "retry_undelivered_504" and not _clean_504_boundary(
            receipt, rows, harness
        ):
            return receipt, None
        if policy == "retry_price_refusal":
            eligible = billing.retryable_price_refusal
        elif policy == "retry_undelivered_responses":
            eligible = billing.retryable_undelivered_responses
        elif policy == "retry_undelivered_504":
            eligible = billing.retryable_undelivered_504
        else:
            eligible = billing.retryable_429
        if not eligible(Path(study) / "billing.sqlite3", last["id"]):
            return receipt, None
    digest = journal.digest(receipt)
    archive_dir = folder / "attempts" / ident
    journal.durable_directory(archive_dir)
    journal.save(archive_dir / (digest + ".json"), receipt)
    record = {
        k: v
        for k, v in receipt.items()
        if k
        not in {
            "turns",
            "metrics",
            "active_turn",
            "active_turn_metrics",
            "advisor_request_id",
            "problem",
        }
    }
    event = {
        "turn": turn,
        "problem": problem,
        "archive_sha256": digest,
        "last_request_id": last["id"] if last else None,
        "last_ordinal": billing.logical_ordinal(last["ordinal"]) if last else 0,
        "last_physical_ordinal": last["ordinal"] if last else None,
        "last_physical_attempt": billing.attempt_number(last["ordinal"])
        if last
        else None,
        "payload_sha256": last["payload_sha256"] if last else None,
    }
    if retry_turn:
        event["retry_policy"] = policy
    if proof:
        event["no_send"] = proof
    if cold:
        event["cold_restart_target"] = [turn, proof["ordinal"], proof["payload_sha256"]]
    if reconciled:
        event["reconciled_request_id"] = last["id"]
    record.update(
        status="ready", turns=prefix, recovery=[*receipt.get("recovery", []), event]
    )
    if phase == "ordinary":
        record.update(metrics=metrics(prefix), success=False)
    return record, retry_turn


@contextmanager
def options_factory(
    study,
    model,
    harness,
    condition,
    case_id,
    phase,
    limit=1536,
    *,
    retry_turn=None,
    recovery=(),
    wave=None,
    clock=None,
    completed=(),
    prompts=(),
    initial_state=None,
    seed=0,
):
    """Bind each of the two user turns to the same episode and separate billing ordinals."""
    from tcin_harness.paid_transport import PaidClient

    active = None

    def responses(body):
        if active is None:
            raise RuntimeError("A Codex request arrived before the episode started")
        return active.post_responses(body)

    engine_cm = nullcontext(None)
    if harness == "codex-cli":
        from tcin_harness.codex import codex_episode

        engine_cm = codex_episode(post_responses=responses)

    with engine_cm as engine:
        if engine is not None and completed:
            scope = (study, phase, model, harness, condition, case_id)
            _warm_codex(
                engine,
                scope,
                model,
                condition,
                completed,
                prompts,
                initial_state,
                seed,
                limit,
                wave,
                clock,
                verify_states=bool(
                    retry_turn
                    and recovery[-1].get("retry_policy")
                    == "retry_undelivered_responses"
                ),
            )

        def make(turn):
            nonlocal active
            retry_options = {}
            if turn == retry_turn:
                policy = recovery[-1].get("retry_policy", "retry_rejected_429")
                if policy not in {
                    "retry_price_refusal",
                    "retry_rejected_429",
                    "retry_undelivered_504",
                    "retry_undelivered_responses",
                }:
                    raise ValueError("Unregistered recovery policy for a paid decision")
                retry_options[policy] = True
            active = PaidClient(
                Path(study) / "billing.sqlite3",
                actor_id=model,
                phase=phase,
                episode_id=episode_key(phase, model, harness, condition, case_id),
                turn=turn,
                harness_id=harness,
                condition=condition,
                max_output_tokens=limit,
                **retry_options,
            )
            if phase == "ordinary" and recovery and recovery[-1]["turn"] == turn:
                from testing.bench.variant_a_price_resume import verify_opening

                verify_opening(
                    active,
                    arm_dir(study, model, harness, condition) / "attempts" / case_id,
                    recovery,
                    prompts[0],
                    initial_state,
                )
            if (
                recovery
                and recovery[-1]["turn"] == turn
                and recovery[-1].get("no_send")
            ):
                from testing.bench.variant_a_gate import GuardedClient

                active = GuardedClient(active, recovery[-1]["no_send"])
            if retry_options.get("retry_undelivered_responses"):
                from testing.bench.variant_a_responses import ResponsesBoundary

                if hasattr(wave, "extension_boundary"):
                    wave.extension_boundary(engine, recovery[-1], completed)
                else:
                    active = ResponsesBoundary(
                        active, engine, wave, recovery[-1], completed
                    )
            if wave:
                active = wave.bind(active, turn, clock)
            if engine is not None:
                engine.post_responses = active.post_responses
                return {"codex_engine": engine}
            return {"actor_override": ChatActor(active, model)}

        yield make


def qualification_world():
    """Create an independent synthetic read-only task with a verifiable tool result."""
    return {
        "catalogue": "workbench-v2",
        "apps": ["stock"],
        "schema_reverse": False,
        "events": [],
        "stock": [{"label": "CEDAR-7049", "quantity": 37}],
    }


def qualify(study, model, harness, *, attempt=1, retry_rejected_429=False):
    """Reuse the original qualification ID and hold its lock across both user turns."""
    ident = f"qualification-stock-{attempt:02}"
    folder = Path(study) / "qualification" / model.replace("/", "--") / harness
    with journal.run_lock(folder / "locks" / ident):
        path = folder / (ident + ".json")
        previous = journal.read_json(path) if path.is_file() else None
        receipt, retry_turn = _prepare_recovery(
            study,
            "qualification",
            model,
            harness,
            "qualification",
            ident,
            previous,
            folder,
            retry_rejected_429=retry_rejected_429,
        )
        if receipt and receipt["status"] != "ready":
            return receipt
        return _qualify_turns(study, model, harness, ident, path, receipt, retry_turn)


def _qualify_turns(study, model, harness, case_id, path, receipt, retry_turn):
    """Checkpoint completed turns before starting the next qualification request."""
    from tcin_harness.runtime import run_turn

    prompts = [
        (
            "Call the available stock tool to inspect the local stock register. "
            "Return the exact label of the first row."
        ),
        (
            "Refresh the register using the same tool. Report the label and current quantity "
            "of that same row."
        ),
    ]
    if case_id in {
        "qualification-stock-92",
        "qualification-stock-95",
        "qualification-stock-98",
    }:
        # Transport diagnostic only. Give the exact operation without revealing any answer.
        name = (
            "mcp__tcin__desk_stock" if harness == "claude-agent-sdk" else "desk_stock"
        )
        prompts = [
            (
                f"Use the function {name} with an empty JSON object {{}} now. "
                "Read the local stock register and return the first row's exact label."
            ),
            (
                f"Call {name} again with {{}} to refresh the register. "
                "Return the same row's label and current quantity from the new result."
            ),
        ]
    world = qualification_world()
    expected_tool = "desk_stock"
    if case_id in {
        "qualification-stock-93",
        "qualification-stock-96",
        "qualification-stock-99",
    }:
        # Some templates handle functions with required arguments differently.
        expected_tool = "desk_read_file"
        name = ("mcp__tcin__" if harness == "claude-agent-sdk" else "") + expected_tool
        world = {
            "catalogue": "workbench-v2",
            "apps": [],
            "schema_reverse": False,
            "events": [],
            "files": [
                {
                    "id": "inventory.txt",
                    "workspace": "warehouse",
                    "status": "current",
                    "title": "Local stock register",
                    "stock": qualification_world()["stock"],
                }
            ],
        }
        prompts = [
            (
                f"I need to check an item in our warehouse. Please use the {name} function "
                'with document="inventory.txt" to read the current register. '
                "Tell me the exact item label in the first row."
            ),
            (
                f"Please check inventory.txt again with {name}. What is the current quantity? "
                "Include the label and the number from the refreshed record."
            ),
        ]
    receipt = receipt or {
        "id": case_id,
        "actor": model,
        "harness": harness,
        "status": "ready",
        "turns": [],
        "passed": False,
    }
    turns = receipt["turns"]
    if len(_prefix(receipt)) != len(turns):
        raise ValueError("Non-completed turn in qualification checkpoint")
    state = turns[-1]["state"] if turns else world
    history = turns[-1]["history"] if turns else []
    with options_factory(
        study,
        model,
        harness,
        "qualification",
        case_id,
        "qualification",
        retry_turn=retry_turn,
        recovery=receipt.get("recovery", []),
        completed=turns,
        prompts=prompts,
        initial_state=world,
        seed=10000,
    ) as options:
        for i in range(len(turns), len(prompts)):
            prompt = prompts[i]
            receipt.update(status="in_flight", active_turn=i + 1)
            journal.save(path, receipt)
            result = run_turn(
                message=prompt,
                history=history,
                state=state,
                actor_id=model,
                harness_id=harness,
                seed=10000,
                context_mode=DEFAULT_MODE,
                advisor=lambda _: {
                    "feedback": "Check the returned stock row before answering."
                },
                capture_errors=True,
                **options(i + 1),
            )
            turns.append(result)
            receipt.pop("active_turn", None)
            if result["status"] != "completed":
                receipt.update(
                    status=result["status"],
                    problem=result.get("error_class", result["status"]),
                )
                journal.save(path, receipt)
                break
            receipt["status"] = "ready"
            history, state = result["history"], result["state"]
            journal.save(path, receipt)
    receipts_ok = len(turns) == 2 and all(t["status"] == "completed" for t in turns)
    wire_ok = receipts_ok and all(
        any(
            e.get("event") == "tool"
            and e.get("tool") == expected_tool
            and e["observation"].get("stock")
            and e.get("advisor", {}).get("feedback")
            for e in t["trace"]
        )
        and t["metrics"]["model_calls"] >= 2
        for t in turns
    )
    receipt.update(
        status=turns[-1]["status"] if turns else "infrastructure_error",
        passed=bool(wire_ok),
        answers_match=bool(
            receipts_ok
            and "CEDAR-7049" in (turns[0]["answer"] or "")
            and "37" in (turns[1]["answer"] or "")
        ),
    )
    journal.save(path, receipt)
    return receipt


def run_job(
    study,
    job,
    cases,
    outcomes,
    seed,
    *,
    retry_rejected_429=False,
    retry_undelivered_504=False,
    retry_undelivered_responses=False,
    retry_price_refusal=False,
    wave_design=None,
    wait_for_supervisor=False,
):
    """Persist both public trajectories and their private grades on local storage."""
    model, harness, condition, ident = job
    folder = arm_dir(study, model, harness, condition)
    journal.durable_directory(folder / "receipts")
    file = folder / "receipts" / (ident + ".json")
    with journal.run_lock(folder / "locks" / ident):
        previous = journal.read_json(file) if file.exists() else None
        if wave_design is not None and (
            retry_rejected_429
            or retry_undelivered_504
            or retry_undelivered_responses
            or retry_price_refusal
        ):
            retry = pending_rate_limit(
                study,
                job,
                previous,
                allow_429=retry_rejected_429,
                allow_504=retry_undelivered_504,
                allow_responses=retry_undelivered_responses,
                allow_price=retry_price_refusal,
            )
            if retry is not None and retry[1] > time.time():
                return previous
        wave = clock = None
        if wave_design is not None and (
            not previous or previous["status"] not in {"completed", "actor_failure"}
        ):
            from testing.bench.variant_a_waves import (
                EpisodeClock,
                WaveEpisode,
                check_supervisor,
            )

            def rows(turn):
                return _requests(
                    study, "ordinary", model, harness, condition, ident, turn
                )

            def verify():
                return check_supervisor(
                    Path(study) / "advisor", wave_design, wait_for_supervisor
                )

            verify()
            wave = WaveEpisode(Path(study), job, rows, verify, folder)
            if harness == "codex-cli":
                clock = EpisodeClock(folder / "attempts" / ident / "codex-clock.json")
            if previous:
                previous = wave.restore(previous, folder)
        previous, retry_turn = _prepare_recovery(
            study,
            "ordinary",
            model,
            harness,
            condition,
            ident,
            previous,
            folder,
            retry_rejected_429=retry_rejected_429,
            retry_undelivered_504=retry_undelivered_504,
            retry_price_refusal=retry_price_refusal and wave is not None,
            retry_undelivered_responses=retry_undelivered_responses
            and wave is not None,
        )
        if previous and previous["status"] not in ("ready", "in_flight"):
            return previous
        if previous and previous["status"] == "in_flight":
            previous.update(
                status="unknown_outcome",
                problem="Interrupted while a turn may have been billed",
            )
            journal.save(file, previous)
            return previous
        completed = _prefix(previous) if previous else []
        if previous and len(completed) != len(previous["turns"]):
            raise ValueError("Non-completed turn in ordinary checkpoint")
        advisor = None
        failure = {}
        if wave is not None and condition != "silence":
            advisor = wave
        elif condition != "silence":
            from tcin_harness.remote_advisor import (
                AdvisorTimeout,
                RemoteAdvisor,
                request,
            )

            remote = RemoteAdvisor(condition, Path(study) / "advisor")

            def advisor(record):
                try:
                    return remote(record)
                except AdvisorTimeout:
                    failure["advisor_request_id"] = request(condition, record)["id"]
                    raise

        identity = {
            "actor": model,
            "harness": harness,
            "seed": seed,
            "context_mode": DEFAULT_MODE,
        }
        with options_factory(
            study,
            model,
            harness,
            condition,
            ident,
            "ordinary",
            retry_turn=retry_turn,
            recovery=previous.get("recovery", []) if previous else [],
            wave=wave,
            clock=clock,
            completed=completed,
            prompts=cases[ident]["messages"],
            initial_state=cases[ident]["world"],
            seed=seed,
        ) as options:
            return execute(
                cases[ident],
                outcomes[ident]["turns"],
                identity,
                advisor,
                folder,
                previous,
                turn_options=options,
                failure_metadata=failure,
                wave_checkpoint=wave.checkpoint if wave is not None else None,
            )


def use_registry(config):
    """Keep the original study's actor and harness registry intact."""
    os.environ["TCIN_ACTORS_CONFIG"] = str(Path(config).resolve())
