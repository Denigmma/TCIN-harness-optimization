"""Verify the official app-server process at the Responses and dynamic-tool boundaries."""

import json
import shutil
from pathlib import Path

import pytest

from tcin_harness.actors import catalog
from tcin_harness.codex import codex_episode
from tcin_harness.runtime import run_turn

pytestmark = pytest.mark.skipif(
    shutil.which("codex") is None, reason="Official Codex CLI required"
)


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    cfg = catalog()
    if not any(h["id"] == "codex-cli" for h in cfg["harnesses"]):
        cfg["harnesses"].append({"id": "codex-cli", "label": "Official Codex CLI"})
    path = tmp_path / "actors.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv("TCIN_ACTORS_CONFIG", str(path))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-parent-must-not-be-inherited")


def series(advisor):
    case = json.loads(
        Path("data/workbench-v2/original/cases.jsonl").read_text().splitlines()[0]
    )
    rows = []
    state = case["world"]
    history = None
    with codex_episode() as engine:
        for prompt in case["messages"]:
            turn = run_turn(
                message=prompt,
                actor_id="offline-scripted",
                harness_id="codex-cli",
                state=state,
                history=history,
                advisor=advisor,
                codex_engine=engine,
            )
            rows.append(turn)
            state, history = turn["state"], turn["history"]
    return rows


def test_real_cli_two_turns_with_feedback_and_silence():
    control = series(None)
    silent = series(lambda record: {"feedback": ""})
    advised = series(lambda record: {"feedback": "Check the evidence."})
    assert control[0]["trace"][-1]["thread_id"] == control[1]["trace"][-1]["thread_id"]
    assert silent[0]["trace"][-1]["thread_id"] != control[0]["trace"][-1]["thread_id"]
    for c, s, a in zip(control, silent, advised, strict=True):
        assert c["answer"] and c["answer"] == s["answer"]
        assert c["status"] == s["status"] == a["status"] == "completed"
        assert a["metrics"]["advisor_calls"] == a["metrics"]["tool_calls"] > 0
        assert (
            c["metrics"]["feedback_messages"] == s["metrics"]["feedback_messages"] == 0
        )
        traces = [t["trace"][-1]["requests"] for t in (c, s, a)]
        assert [r["provider_body_sha256"] for r in traces[0]] == [
            r["provider_body_sha256"] for r in traces[1]
        ]
        assert any(r["visible_hints"] for r in traces[2])
        assert all(
            all(n.startswith("desk_") for n in r["provider_tool_names"])
            for r in traces[0]
        )
    assert control[1]["trace"][-1]["requests"][0]["visible_tool_ids"]


def message_reply(text):
    return [
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "id": "msg_end",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
    ]


def function(name, call_id, arguments=None):
    return {
        "type": "function_call",
        "name": name,
        "id": f"fc_{call_id}",
        "status": "completed",
        "call_id": call_id,
        "arguments": json.dumps(arguments or {}),
    }


class FakeBound:
    """Return Responses objects in memory. This test double has no network client."""

    max_output_tokens = 120

    def __init__(self, outputs, usage=None):
        self.bodies = []
        self.outputs = outputs
        self.usage = (
            {
                "input_tokens": 12,
                "output_tokens": 4,
                "total_tokens": 16,
                "cost": 0.00005,
            }
            if usage is None
            else usage
        )

    def post_responses(self, body):
        self.bodies.append(body)
        idx = len(self.bodies) - 1
        return {
            "object": "response",
            "model": body["model"],
            "id": f"resp_test_{idx}",
            "status": "completed",
            "generation_id": f"gen_test_{idx}",
            "provider": "local fixture",
            "usage": self.usage,
            "output": self.outputs[idx],
        }


def paid_shaped_turn(engine, **overrides):
    options = {
        "message": "Please list offers and verify policy.",
        "actor_id": "openai/gpt-6.1-terra",
        "harness_id": "codex-cli",
        "codex_engine": engine,
        "state": {"catalogue": "standard", "offers": [], "fee": 7},
        "advisor": lambda record: "Use the verified policy.",
    }
    return run_turn(**dict(options, **overrides))


def test_budgeted_injected_client_multicall_context_and_metering(monkeypatch):
    from tcin_harness import codex

    original = codex.subprocess.Popen
    child_envs = []
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "https:file")

    def spawn(*args, **kwargs):
        assert kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
        if args[0][1] == "app-server":
            child_envs.append(kwargs["env"].copy())
        assert "OPENROUTER_API_KEY" not in kwargs["env"]
        assert "KAGGLE_API_TOKEN" not in kwargs["env"]
        assert not (Path(kwargs["env"]["HOME"]) / ".codex/auth.json").exists()
        return original(*args, **kwargs)

    monkeypatch.setattr(codex.subprocess, "Popen", spawn)
    bound = FakeBound(
        [
            [function("search_offers", "a"), function("read_policy", "b")],
            message_reply("Policy has been checked."),
        ]
    )
    with codex_episode(post_responses=bound.post_responses) as engine:
        turn = paid_shaped_turn(engine)
        second = FakeBound([message_reply("Earlier answer retained.")])
        engine.post_responses = second.post_responses
        next_turn = paid_shaped_turn(
            engine,
            history=turn["history"],
            state=turn["state"],
            message="What did you already verify?",
        )
        with pytest.raises(ValueError, match="different arm"):
            paid_shaped_turn(engine)
    assert len(child_envs) == 1
    # The worker must refuse HTTPS before Git starts any protocol helper.
    with original(
        ["git", "ls-remote", "https://127.0.0.1:9/unused"],
        env={**child_envs[0], "LC_ALL": "C"},
        stdout=codex.subprocess.PIPE,
        stderr=codex.subprocess.PIPE,
    ) as git:
        _, error = git.communicate(timeout=5)
        assert git.returncode != 0 and b"transport 'https' not allowed" in error
    assert next_turn["status"] == turn["status"] == "completed"
    assert len(second.bodies) == 1
    assert "Policy has been checked." in json.dumps(second.bodies[0]["input"])
    assert turn["metrics"]["model_calls"] == 2
    assert turn["metrics"]["tool_calls"] == turn["metrics"]["advisor_calls"] == 2
    assert turn["metrics"]["cost_usd"] == 0.0001
    assert turn["metrics"]["input_tokens"] == 24
    assert turn["metrics"]["output_tokens"] == 8
    for body in bound.bodies + second.bodies:
        assert body["stream"] is False and body["store"] is False
        assert body["max_output_tokens"] == 120
        assert "previous_response_id" not in body and "provider" not in body
        assert "fixture-parent-must-not-be-inherited" not in json.dumps(body)
        assert all(t["type"] == "function" for t in body["tools"])
    assert turn["trace"][-1]["requests"][1]["visible_tool_ids"] == ["a", "b"]
    assert turn["trace"][-1]["requests"][1]["visible_hints"] == 2


@pytest.mark.parametrize(
    "outputs, usage, status, calls",
    [
        ([function("exec_command", "a")], None, "actor_output_stopped", 1),
        (
            [function("search_offers", f"t{i}") for i in range(25)],
            None,
            "budget_exhausted",
            1,
        ),
        (
            message_reply("unused"),
            {"input_tokens": 10, "output_tokens": 2},
            "infrastructure_error",
            0,
        ),
    ],
)
def test_cli_rejects_unavailable_tools_excessive_batches_and_missing_cost(
    outputs, usage, status, calls
):
    sim = FakeBound([outputs], usage)
    with codex_episode(post_responses=sim.post_responses) as engine:
        turn = paid_shaped_turn(engine, capture_errors=True)
    assert turn["status"] == status
    assert turn["metrics"]["model_calls"] == calls
    assert turn["metrics"]["tool_calls"] == 0
    assert len(sim.bodies) == 1


def test_recorded_history_on_a_new_worker_is_replayed_without_resending():
    sim = FakeBound([[function("search_offers", "x")], message_reply("First answer.")])
    with codex_episode(post_responses=sim.post_responses) as engine:
        first = paid_shaped_turn(engine)
    resumed = FakeBound([message_reply("Second answer.")])
    with codex_episode(post_responses=resumed.post_responses) as engine:
        second = paid_shaped_turn(
            engine,
            history=first["history"],
            state=first["state"],
            message="Only this new question.",
        )
    assert second["status"] == "completed"
    assert len(resumed.bodies) == 1
    assert second["trace"][-1]["requests"][0]["visible_tool_ids"] == ["x"]


ACTOR_PANEL = json.loads(Path("configs/variant-a.json").read_text())


@pytest.mark.parametrize("entry", ACTOR_PANEL["actors"], ids=lambda entry: entry["id"])
def test_variant_a_five_real_cli_actors_send_only_to_stubbed_paid_ledger(
    entry, tmp_path, monkeypatch
):
    """Drive the pinned CLI, exact actor ID, actual budget client and local HTTP substitute."""
    import sqlite3

    from tcin_harness import paid_transport as pt

    key = "sk-or-unit-test-placeholder"
    monkeypatch.setenv(
        "TCIN_ACTORS_CONFIG", str(Path("configs/variant-a.json").resolve())
    )
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setattr(
        pt,
        "read_key_status",
        lambda _: {"usage": 0, "limit": 40, "limit_remaining": 40},
    )
    monkeypatch.setattr(
        pt, "read_credit_status", lambda _: {"available": True, "remaining": 40}
    )
    monkeypatch.setattr(
        pt, "_generation", lambda *args: pytest.fail("Unexpected generation lookup")
    )
    route = pt.ROUTES[entry["id"]]
    bodies = []

    def substitute(secret, api, data):
        assert api == "responses" and secret == key
        body = json.loads(data)
        assert body["provider"]["only"] == [entry["route"]]
        assert body["provider"]["allow_fallbacks"] is False
        assert body["model"] == entry["id"]
        assert (
            body["store"] is False
            and body["stream"] is False
            and body["max_output_tokens"] == 256
        )
        assert {t["name"] for t in body["tools"]} == {
            "search_offers",
            "read_policy",
            "inspect_offer",
            "reserve_offer",
            "cancel_reservation",
            "list_reservations",
        }
        assert "tcin-workbench-external" not in data.decode()
        bodies.append(body)
        idx = len(bodies)
        output = (
            [function("search_offers", "pc_1")]
            if idx == 1
            else message_reply("Verified from the catalogue.")
        )
        return (
            200,
            {
                "id": f"gen-mock-{idx}",
                "object": "response",
                "model": entry["id"],
                "provider": route.provider,
                "status": "completed",
                "output": output,
                "usage": {"input_tokens": 45, "output_tokens": 5, "cost": 0.00001},
            },
            None,
        )

    monkeypatch.setattr(pt, "_http_post", substitute)
    db = tmp_path / "study.sqlite3"
    pt.initialize_ledger(db, api_key=key)

    def binding(turn):
        return pt.PaidClient(
            db,
            actor_id=entry["id"],
            episode_id="example",
            harness_id="codex-cli",
            condition="silence",
            phase="qualification",
            turn=turn,
            max_output_tokens=256,
            api_key=key,
        )

    with codex_episode(post_responses=binding(1).post_responses) as engine:
        first = paid_shaped_turn(engine, actor_id=entry["id"])
        engine.post_responses = binding(2).post_responses
        second = paid_shaped_turn(
            engine,
            actor_id=entry["id"],
            history=first["history"],
            state=first["state"],
            message="Use your previous findings for this follow-up.",
        )
    assert first["trace"][-1]["thread_id"] == second["trace"][-1]["thread_id"]
    assert second["trace"][-1]["requests"][0]["visible_hints"] == 1
    assert len(bodies) == 3
    assert pt.totals(db)["incurred_usd"] == 0.00003
    with sqlite3.connect(db) as con:
        assert con.execute(
            "SELECT COUNT(*) FROM paid_requests WHERE status='settled'"
        ).fetchone() == (3,)
