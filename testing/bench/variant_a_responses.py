"""Reconstruct a sealed, undelivered Responses decision in an isolated Workbench copy."""

import json
import re

from testing.bench import journal
from testing.bench.variant_a_gate import request_hash
from testing.bench.variant_a_waves import payment_prefix


def _tools(trace):
    return [
        (
            event["tool"],
            event["arguments"],
            event["observation"],
            (event.get("advisor") or {}).get("feedback", ""),
        )
        for event in trace
        if event["event"] == "tool"
    ]


def _evidence(wave, turn):
    states = []
    for event in turn["trace"]:
        if event["event"] != "tool":
            continue
        if wave.tier == "silence":
            if "advisor" in event:
                raise ValueError("Unexpected feedback in the control")
            continue
        advisor = event["advisor"]
        info = advisor["remote_advisor"]
        key = info["id"]
        proof = wave.verified(key)
        if not proof or info.get("wave_provenance") != proof:
            raise ValueError(
                "Original advisor evidence differs from the authenticated result"
            )
        raw, error = wave.remote.queue.read([key])[key]
        if error or json.loads(raw)["value"] != {
            k: v for k, v in advisor.items() if k != "remote_advisor"
        }:
            raise ValueError("Saved advice differs from the recorded GPU result")
        states.append([key, proof["result_sha256"]])
    return states


def _archive(folder, event):
    digest = event["archive_sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Invalid archived decision reference")
    receipt = journal.read_json(folder / (digest + ".json"))
    if journal.digest(receipt) != digest:
        raise ValueError("Changed archived Responses receipt")
    return receipt


class ResponsesBoundary:
    """Keep the original funding, context and tool evidence attached to one exact replacement."""

    def __init__(self, client, engine, wave, event, completed):
        if wave is None or engine is None:
            raise ValueError(
                "An authenticated Codex wave is required for a Responses replacement"
            )
        self.client, self.engine, self.wave = client, engine, wave
        self.max_output_tokens = client.max_output_tokens
        self.index = 0
        self.rows = wave.rows(event["turn"])
        source = self.rows[-1]
        self.target = event["last_ordinal"]
        if (
            len(self.rows) != self.target
            or event["turn"] != len(completed) + 1
            or source["id"] != event["last_request_id"]
            or source["endpoint"] != "responses"
            or source["payload_sha256"] != event["payload_sha256"]
            or source["status"] != "quarantined_undelivered_responses"
        ):
            raise ValueError("Replacement no longer identifies its physical source")
        if self.target > 1:
            payment_prefix(self.rows[:-1])
        folder = wave.boundary_path.parent
        original = _archive(folder, event)
        # Another billing hold may have interrupted this same replacement before send.
        while original.get("problem") == "AwaitingOtherBilling":
            prior = original["recovery"][-1]
            if (
                prior.get("last_request_id") != source["id"]
                or prior.get("retry_policy") != "retry_undelivered_responses"
            ):
                raise ValueError("A blocked Responses retry lost its original receipt")
            original = _archive(folder, prior)
        self.failed = original["turns"][-1]
        frames = [
            e["requests"]
            for e in self.failed["trace"]
            if e["event"] == "codex_transport"
        ]
        if (
            original.get("problem") != "PaidError"
            or original["id"] != wave.job[-1]
            or original["turns"][:-1] != completed
            or self.failed["status"] != "infrastructure_error"
            or self.failed.get("error_class") != "PaidError"
            or self.failed["metrics"]["model_calls"] != self.target - 1
            or len(frames) != 1
            or len(frames[0]) != self.target
            or any(f.get("actor_model") != wave.job[0] for f in frames[0])
            or any(not f.get("response_id") for f in frames[0][:-1])
            or {"response_id", "generation_id", "usage"} & frames[0][-1].keys()
            or any(
                t["state"].get("catalogue") != "workbench-v2" for t in original["turns"]
            )
        ):
            raise ValueError("Missing a sealed, undelivered Workbench decision")
        for turn in completed:
            _evidence(wave, turn)
        self.states = _evidence(wave, self.failed)
        if wave.expected or wave.sealed:
            raise ValueError(
                "A replacement cannot cross an unrelated pending advisor boundary"
            )
        if self.states:
            wave.sealed = payment_prefix(self.rows[:-1])
        wave.expected.extend(self.states)

    def post_responses(self, body):
        if self.index < self.target:
            row = self.rows[self.index]
            if (
                row["endpoint"] != "responses"
                or request_hash(body, "responses", self.max_output_tokens)
                != row["payload_sha256"]
            ):
                raise ValueError("Changed Responses decision on sealed replay")
            if self.index == self.target - 1:
                session = self.engine.wire.session
                if (
                    self.wave.expected
                    or self.wave.seen != self.states
                    or session.metrics["model_calls"] != self.target - 1
                    or session.history != self.failed["history"]
                    or session.state != self.failed["state"]
                    or _tools(session.trace) != _tools(self.failed["trace"])
                ):
                    raise ValueError(
                        "Responses replay differs from the original history, world or advisor states"
                    )
        result = self.client.post_responses(body)
        self.index += 1
        return result
