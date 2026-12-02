"""Rehearse the frozen first block using only observable wire input and local fixtures."""

import gzip
import json
import os
import statistics
import subprocess
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import UTC, datetime
from importlib.metadata import version
from unittest.mock import patch

from tcin_harness import paid_transport as billing
from tcin_harness import remote_advisor, workbench
from tcin_harness.actors import FixtureActor
from tcin_harness.codex_wire import output_text
from testing.bench import journal
from testing.bench.run_v2 import DATA, ROOT, corpus
from testing.bench.variant_a_design import CONFIG, FROZEN
from testing.bench.variant_a_runner import arm_dir, run_job

BASE = ROOT / "runs/variant-a-rehearsal"
HINT = "Use the returned evidence to check the next step."


def responses_history(items):
    """Parse only participant messages and model-visible function records from the wire."""
    messages = []
    for item in items:
        if item["type"] == "function_call_output":
            messages.append(
                {
                    "role": "tool",
                    "content": output_text(item["output"]),
                    "tool_call_id": item["call_id"],
                }
            )
        elif item["type"] == "function_call":
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": item["call_id"],
                            "type": "function",
                            "function": {
                                "name": item["name"],
                                "arguments": item["arguments"],
                            },
                        }
                    ],
                }
            )
        elif item["type"] == "message" and item["role"] in {"user", "assistant"}:
            text = "".join(p.get("text", "") for p in item["content"])
            if item["role"] == "user" and text.startswith("<environment_context>"):
                continue
            messages.append({"role": item["role"], "content": text})
    return messages


class BoundFixture:
    """Expose the paid client's two method signatures with no credential or HTTP sender."""

    def __init__(
        self,
        _db,
        *,
        actor_id,
        harness_id,
        condition,
        episode_id,
        turn,
        max_output_tokens,
        phase,
        writer,
        summaries,
    ):
        self.model = actor_id
        self.harness = harness_id
        self.condition = condition
        self.ident = episode_id.rsplit("/", 1)[-1]
        self.turn = turn
        self.count = 0
        self.max_output_tokens = max_output_tokens
        self.actor = FixtureActor()
        self.writer = writer
        self.summaries = summaries
        assert phase == "ordinary"

    def decision(self, body, api):
        route = billing.ROUTES[self.model]
        raw, bound, cap, _ = billing._prepared(
            body, self.model, route, api, self.max_output_tokens
        )
        if api == "responses":
            schemas = [
                {k: t[k] for k in ("name", "description", "parameters")}
                for t in body["tools"]
            ]
            messages = responses_history(body["input"])
        else:
            schemas = [t["function"] for t in body["tools"]]
            messages = body["messages"]
        decision = self.actor.decide(messages, schemas).message
        users = [m["content"] for m in messages if m["role"] == "user"]
        observations = [
            json.loads(m["content"]) for m in messages if m["role"] == "tool"
        ]
        self.count += 1
        data = {
            "case": self.ident,
            "actor": self.model,
            "condition": self.condition,
            "harness": self.harness,
            "turn": self.turn,
            "ordinal": self.count,
            "api": api,
            "bytes": len(raw),
            "sha256": journal.digest(json.loads(raw)),
            "schema_sha256": journal.digest(schemas),
            "user_hashes": [journal.digest(x) for x in users],
            "tools_seen": len(observations),
            "hints_seen": sum(bool(v.get("advisor")) for v in observations),
            "input_token_upper_bound": bound,
            "output_token_cap": cap,
        }
        self.summaries[self.harness, self.ident, self.condition].append(data)
        self.writer.write(
            json.dumps({**data, "body": json.loads(raw)}, ensure_ascii=False) + "\n"
        )
        return decision

    def post_chat(self, body):
        message = self.decision(body, "chat/completions")
        return {
            "choices": [
                {
                    "message": message,
                    "finish_reason": "tool_calls"
                    if message.get("tool_calls")
                    else "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0},
        }

    def post_responses(self, body):
        message = self.decision(body, "responses")
        uid = f"rehearsal_{self.turn}_{self.count}"
        outputs = [
            {
                "id": f"fc_{uid}_{i}",
                "call_id": c["id"],
                "type": "function_call",
                "status": "completed",
                **c["function"],
            }
            for i, c in enumerate(message.get("tool_calls", []))
        ]
        if message.get("content"):
            outputs.append(
                {
                    "id": "msg_" + uid,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": message["content"],
                            "annotations": [],
                        }
                    ],
                }
            )
        return {
            "object": "response",
            "model": self.model,
            "id": "resp_" + uid,
            "generation_id": "gen-" + uid,
            "provider": "offline-fixture",
            "status": "completed",
            "output": outputs,
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "cost": 0,
            },
        }


def rehearse():
    """Run all three conditions for one registered actor per case and all three harnesses."""
    manifest, cases, outcomes = corpus(DATA)
    plan = journal.read_json(FROZEN)
    cfg = plan["config"]
    models = [r["id"] for r in cfg["actors"]]
    harnesses = [h["id"] for h in cfg["harnesses"]]
    conditions = cfg["conditions"]
    cases_ = plan["blocks"][0]
    jobs = [
        (models[i % len(models)], h, c, ident)
        for i, ident in enumerate(cases_)
        for h in harnesses
        for c in conditions
    ]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = BASE / stamp
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    journal.save(
        folder / "plan.json",
        {
            "cases": cases_,
            "jobs": jobs,
            "design_sha256": journal.digest(plan),
            "corpus_sha256": manifest["sha256"],
        },
    )
    summaries = defaultdict(list)
    evidence = []

    def fail_http(*_args, **_kwargs):
        raise AssertionError("This rehearsal has no external transport")

    worked = Counter()
    statuses = Counter()
    with ExitStack() as stack:
        wire = stack.enter_context(
            gzip.open(folder / "wire.jsonl.gz", "wt", encoding="utf-8")
        )
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "TCIN_ENABLE_LIVE": "0",
                    "OPENROUTER_API_KEY": "",
                    "TCIN_ACTORS_CONFIG": str(CONFIG),
                    "LANGSMITH_TRACING": "false",
                    "LANGCHAIN_TRACING_V2": "false",
                },
            )
        )
        for name in (
            "_http_post",
            "_generation",
            "read_key_status",
            "read_credit_status",
        ):
            stack.enter_context(patch.object(billing, name, fail_http))
        stack.enter_context(patch("httpx.Client.request", fail_http))
        stack.enter_context(
            patch.object(
                billing,
                "PaidClient",
                lambda *a, **kw: BoundFixture(
                    *a, **kw, writer=wire, summaries=summaries
                ),
            )
        )

        def build_advisor(tier, _folder):
            text = "" if tier == "harrier-0.6b" else HINT
            return lambda _r: {"feedback": text, "intervene": bool(text)}

        stack.enter_context(
            patch.object(remote_advisor, "RemoteAdvisor", build_advisor)
        )
        for model, h, c, ident in jobs:
            job = (model, h, c, ident)
            result = run_job(folder, job, cases, outcomes, cfg["seed"])
            path = arm_dir(folder, model, h, c) / "receipts" / (ident + ".json")
            assert journal.read_json(path) == result
            n = len(summaries[h, ident, c])
            assert (
                run_job(folder, job, cases, outcomes, cfg["seed"]) == result
                and len(summaries[h, ident, c]) == n
            )
            statuses[result["status"]] += 1
            if result["status"] != "completed" or not result["success"]:
                raise RuntimeError(
                    f"Unexpected rehearsal outcome {job} {result['status']} {result.get('problem')}; {path}"
                )
            case = cases[ident]
            schema_sha = journal.digest(workbench.schemas(case["world"]))
            grouped = summaries[h, ident, c]
            assert all(d["schema_sha256"] == schema_sha for d in grouped)
            for i, t in enumerate(result["turns"], 1):
                expected = [journal.digest(u) for u in case["messages"][:i]]
                calls = [d for d in grouped if d["turn"] == i]
                assert calls and all(d["user_hashes"] == expected for d in calls)
                assert [d["ordinal"] for d in calls] == list(range(1, len(calls) + 1))
                if i == 2:
                    before = result["turns"][0]
                    assert calls[0]["tools_seen"] == before["metrics"]["tool_calls"]
                    assert t["history"][: len(before["history"])] == before["history"]
                assert t["grade"]["success"] and t["grade"]["checks"]
                if h == "codex-cli":
                    frames = t["trace"][-1]
                    assert frames["event"] == "codex_transport" and len(
                        frames["requests"]
                    ) == len(calls)
                    if i == 2:
                        assert (
                            frames["thread_id"]
                            == result["turns"][0]["trace"][-1]["thread_id"]
                        )
                        assert frames["resume_mode"] == "same_thread"
                worked[h, "turns"] += 1
                for k in (
                    "model_calls",
                    "tool_calls",
                    "advisor_calls",
                    "feedback_messages",
                ):
                    worked[h, k] += t["metrics"][k]
            assert (
                all(d["hints_seen"] == 0 for d in grouped)
                if c != "qwen3-8b"
                else any(d["hints_seen"] > 0 for d in grouped)
            )
            evidence.append(
                {
                    "case": ident,
                    "harness": h,
                    "actor": model,
                    "condition": c,
                    "receipt_sha256": journal.digest(result),
                    "state_sha256": journal.digest(result["turns"][-1]["state"]),
                }
            )
    by_h = {}
    for h in harnesses:
        measured = [
            r["bytes"] for (k, _i, _c), v in summaries.items() if k == h for r in v
        ]
        for ident in cases_:
            control, abstain, hints = [summaries[h, ident, c] for c in conditions]
            assert [r["sha256"] for r in control] == [r["sha256"] for r in abstain]
            assert control[0]["sha256"] == hints[0]["sha256"] and any(
                a["sha256"] != b["sha256"] for a, b in zip(control, hints, strict=True)
            )
            same = [
                e["state_sha256"]
                for e in evidence
                if e["case"] == ident and e["harness"] == h
            ]
            assert len(set(same)) == 1
        by_h[h] = {
            k: worked[h, k]
            for k in (
                "turns",
                "model_calls",
                "tool_calls",
                "advisor_calls",
                "feedback_messages",
            )
        }
        by_h[h].update(
            min_bytes=min(measured),
            median_bytes=statistics.median(measured),
            p95_bytes=sorted(measured)[(95 * len(measured) + 99) // 100 - 1],
            max_bytes=max(measured),
        )
    report = {
        "scope": "offline first-block rehearsal",
        "episodes": len(jobs),
        "families": len(cases_),
        "conditions": conditions,
        "catalogue_actors": models,
        "by_harness": by_h,
        "registered_case_ids": cases_,
        "durable_read_and_reentry": len(evidence),
        "status": dict(statuses),
        "max_body_bytes": billing.MAX_BODY,
        "external_requests": 0,
        "codex": subprocess.check_output(["codex", "--version"], text=True).strip(),
        "langgraph": version("langgraph"),
        "synthetic_feedback": {"harrier-0.6b": "always abstain", "qwen3-8b": HINT},
        "source_sha256": journal.digest(plan),
        "corpus_sha256": manifest["sha256"],
    }
    journal.save(folder / "evidence.json", evidence)
    journal.save(folder / "summary.json", report)
    print(folder)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    rehearse()
