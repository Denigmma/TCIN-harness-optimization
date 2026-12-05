"""Exercise the actual extension dispatcher with a synthetic provider in a private copy."""

import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from unittest.mock import patch
from uuid import uuid4

from scripts import variant_a_extend as run
from testing.bench import variant_a_extension as x

FAKE = "sk-or-offline-extension-fixture"
CASE = "stock-reconcile-01"


def synthetic(key, api, raw):
    """Issue one locally simulated stock tool or answer. No network client is involved."""
    x.require(key == FAKE, "Unexpected credential")
    body = json.loads(raw)
    model = body["model"]
    tag = body["provider"]["only"][0]
    provider = "CoreWeave" if tag == "coreweave/fp8" else x.paid.ROUTES[model].provider
    x.require(
        body.get("service_tier") == ("flex" if tag.endswith("/flex") else None),
        "Wrong tier",
    )
    responses = api == "responses"
    tools = body["tools"]
    names = [t["name"] if responses else t["function"]["name"] for t in tools]
    prefix = "mcp__tcin__" if names[0].startswith("mcp__") else ""
    items = body["input" if responses else "messages"]
    end = items[-1]
    got_tool = end.get("role") == "tool" or end.get("type") == "function_call_output"
    uid = uuid4().hex
    generation = "gen-fixture-" + uid
    name = prefix + "desk_stock"
    x.require(name in names, "Unexpected catalogue")
    text = "CEDAR-7049 has 37."
    if len(tools) > 1:
        # Deliberately submit a wrong task receipt. A normal completion must still score zero.
        text = '{"value":0,"rows":[],"source":null}'
    common = {"provider": provider, "model": model}
    if responses:
        output = (
            {
                "type": "message",
                "id": "msg_" + uid,
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
            if got_tool
            else {
                "type": "function_call",
                "id": "fc_" + uid,
                "call_id": "call_" + uid,
                "status": "completed",
                "name": name,
                "arguments": "{}",
            }
        )
        return (
            200,
            {
                **common,
                "id": "resp_" + uid,
                "generation_id": generation,
                "object": "response",
                "status": "completed",
                "output": [output],
                "usage": {"input_tokens": 100, "output_tokens": 20, "cost": 0},
            },
            generation,
        )
    msg = {"role": "assistant", "content": text if got_tool else None}
    if not got_tool:
        msg["tool_calls"] = [
            {
                "id": "call_" + uid,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
        ]
    return (
        200,
        {
            **common,
            "id": generation,
            "choices": [
                {"message": msg, "finish_reason": "stop" if got_tool else "tool_calls"}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0},
        },
        generation,
    )


def forbidden(*args, **kwargs):
    raise RuntimeError("Network billing access disabled in rehearsal")


def rehearse():
    """Use real local SDKs, TCIN and SQLite without touching a production observation."""
    from local_inference.extension import MetalPredictors

    d = x.design()
    home = x.STUDY.parent / f"extension-rehearsal-{time.time_ns()}"
    folder = home / "extension"
    folder.mkdir(parents=True)
    ledger = home / x.history.LEDGER
    x.snapshot(x.STUDY / "extension" / "staged.sqlite3", ledger)
    with closing(sqlite3.connect(ledger)) as db, db:
        baseline = json.loads(
            db.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()[0]
        )
        baseline["binding"] = x.paid._binding(FAKE)
        db.execute(
            "UPDATE paid_metadata SET value=? WHERE key='baseline'",
            (json.dumps(baseline),),
        )
    # The fake key intentionally changes the copied baseline. Bind the private
    # rehearsal to that new prefix before the first simulated purchase.
    with x.history.db(ledger) as db:
        d["amendment"]["financial_prefix"] = x.history.prefix(
            db, d["amendment"]["financial_prefix"]
        )
    x.register(d, ledger)
    _, cases, gold = x.corpus(x.DATA)
    registry = x.STUDY / "extension" / "registry.json"
    with (
        patch.dict(
            os.environ,
            OPENROUTER_API_KEY=FAKE,
            TCIN_ENABLE_LIVE="1",
            TCIN_ACTORS_CONFIG=str(registry),
        ),
        patch.multiple(
            x.paid,
            _http_post=synthetic,
            _generation=forbidden,
            read_key_status=forbidden,
            read_credit_status=forbidden,
        ),
    ):
        for a, h in x.probes(d):
            run.qualify(home, d, a, h)
        engine = MetalPredictors()
        advice = run.LocalAdvice(folder, engine)
        jobs = [
            (a, h, c, CASE) for a, h, c in x.cells(d) if a == "meta-llama/llama-4-scout"
        ]
        jobs.append(("deepseek/deepseek-v4.1-flash", x.CLAUDE, x.FOUR, CASE))

        def one(j):
            return run.one(home, j, cases, gold, advice)

        run.batch(home, jobs, one, 4)
        for j in jobs:
            one(j)
        with x.store._database(home, readonly=True) as db:
            n, correct, completed, advised = db.execute(
                "SELECT count(*),sum(scored_success),sum(status='completed'),sum(advisor_calls) FROM episodes"
            ).fetchone()
        money = x.verify_ledger(ledger, d)
        x.require(
            n == completed == len(jobs) and correct == 0 and advised == 26,
            "Bad offline score or advisor count",
        )
        x.require(
            money["additional_physical"] == 4 * (len(jobs) + len(x.probes(d)))
            and not money["additional_confirmed_pico"],
            "Duplicate or missing mock response",
        )
        summary = {
            "probes": len(x.probes(d)),
            "episodes": n,
            "advice": advised,
            "synthetic_calls": money["additional_physical"],
            "purchased_calls": 0,
        }
        x.journal.save(home / "summary.json", summary)
        print(summary)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    os.umask(0o077)
    rehearse()
