"""Integration tests covering the actual SDKs without credentials or heavy models."""

import copy
import json
from types import SimpleNamespace

import pytest

from tcin_harness import catalog, run_turn
from tcin_harness.actors import OpenRouterActor
from tcin_harness.world import execute, grade, make_case


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
@pytest.mark.parametrize("mode", ["book", "replace", "no_match", "quote"])
def test_paired_world_state_and_numeric_feedback(harness, mode):
    """Check private-state isolation, true environment success and advisor placement."""
    case = make_case("storage", seed=77, mode=mode)
    start = copy.deepcopy(case["world"])
    records = []

    def advise(record):
        records.append(record)
        return {"feedback": "Check current inventory.", "strategies": {"GATHER": 0.8}}

    args = {
        "message": case["message"],
        "state": start,
        "actor_id": "offline-scripted",
        "harness_id": harness,
    }
    left = run_turn(**args)
    right = run_turn(**args, advisor=advise)
    assert start == case["world"]
    assert left["state"] == right["state"]
    assert grade(case, right["state"], right["answer"])["success"]
    assert (
        right["metrics"]["advisor_calls"]
        == right["metrics"]["tool_calls"]
        == len(records)
    )
    assert case["message"] in records[0]["context"]
    assert "search_offers" in records[0]["context"]
    for msg in left["history"]:
        if msg["role"] == "tool":
            assert "advisor" not in json.loads(msg["content"])
    for msg in right["history"]:
        if msg["role"] == "tool":
            assert json.loads(msg["content"])["advisor"] == "Check current inventory."


def test_replay_and_abstention():
    """Resumed chat history stays intact and an abstention adds no prompt text."""
    parent = run_turn(message="Hello", actor_id="offline-scripted", harness_id="native")
    old = copy.deepcopy(parent["history"])
    next_turn = run_turn(
        message="Check again",
        state=parent["state"],
        history=parent["history"],
        actor_id="offline-scripted",
        harness_id="native",
        advisor=lambda record: {"feedback": ""},
    )
    assert next_turn["history"][: len(old)] == old
    assert parent["history"] == old
    assert all(
        "advisor" not in json.loads(m["content"])
        for m in next_turn["history"]
        if m["role"] == "tool"
    )


def test_side_effects_and_grade():
    """Reject unknown calls or an invalid reservation even with the gold answer."""
    case = make_case(mode="quote")
    state = copy.deepcopy(case["world"])
    assert execute(state, "unknown", {}).get("error")
    assert execute(state, "read_policy", {"extra": 3}).get("error")
    answer = run_turn(
        message=case["message"],
        state=state,
        actor_id="offline-scripted",
        harness_id="native",
    )["answer"]
    state["events"].append(["reserve", "bogus"])
    assert not grade(case, state, answer)["success"]


def test_transport_stub(monkeypatch):
    """Validate OpenAI request and provider-cost interpretation without any network."""
    entry = next(e for e in catalog()["actors"] if e["id"] == "openai/gpt-6-luna")
    params = {}

    def create(**kw):
        params.update(kw)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        model_dump=lambda **kwargs: {
                            "role": "assistant",
                            "content": "done",
                        }
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, cost=0.031),
        )

    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake-for-offline-transport")
    monkeypatch.setattr(
        "openai.OpenAI",
        lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    result = OpenRouterActor(entry, "https://openrouter.ai/api/v1", 1).decide([], [])
    assert params["model"] == entry["id"] and "temperature" not in params
    assert result.cost == 0.031 and result.billed


def test_paid_call_disabled(monkeypatch):
    """Do not consume provider credits by accident."""
    monkeypatch.delenv("TCIN_ENABLE_LIVE", raising=False)
    with pytest.raises(RuntimeError, match="TCIN_ENABLE_LIVE"):
        run_turn(message="test", actor_id="openai/gpt-6-luna", harness_id="native")


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
def test_unseen_catalogue(harness):
    """Renamed calls, two additional APIs and reversed positions reach a real grader."""
    case = make_case("library", 802, "replace", catalogue="transfer")
    result = run_turn(
        message=case["message"],
        state=case["world"],
        actor_id="offline-scripted",
        harness_id=harness,
    )
    assert grade(case, result["state"], result["answer"])["success"]
    trace = [x["tool"] for x in result["trace"] if x["event"] == "tool"]
    assert trace[0] == "browse_inventory"
    assert "confirm_item" in trace
    assert execute(result["state"], "reserve_offer", {"offer_id": "x"})["error"]
    assert execute(result["state"], "reservation_count", {})["active"] == 1


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
def test_exhausted_budget_retains_outcome(harness, monkeypatch):
    """Do not silently drop a failed or costly arm from a matched pair."""
    from tcin_harness.actors import FixtureActor, tool_call

    monkeypatch.setattr(
        FixtureActor, "decide", lambda *args: tool_call("search_offers")
    )
    result = run_turn(message="Check", actor_id="offline-scripted", harness_id=harness)
    assert result["status"] == "budget_exhausted"
    assert result["metrics"]["model_calls"] == result["metrics"]["tool_calls"] == 12


def test_reference_interventions():
    """Cheap baselines cannot recommend actions absent from the current catalogue."""
    from tcin_harness.policies import build_policy
    from tcin_harness.world import tool_schemas

    record = {
        "context": "Read service terms and mandatory fees.",
        "tools": tool_schemas("transfer"),
    }
    assert build_policy("schema-retrieval")(record)["tool"] == "fetch_contract_terms"
    assert build_policy("shuffled-tool")(record)["tool"] in {
        s["name"] for s in record["tools"]
    }
    assert build_policy("shuffled-tool")({**record, "tools": []})["feedback"] == ""


def test_recorded_uplift_recomputes_from_shared_seed_arms():
    """Every persisted delta compares like-for-like empty and suggested branches."""
    from testing.bench.collect_branches import collect

    row, trace = collect(make_case("venue", 124, "replace"), stage=2, repetitions=5)
    baseline = trace["arms"][0]
    assert baseline["hint"] is None
    for effect, arm in zip(row["intervention_effects"], trace["arms"][1:], strict=True):
        assert (effect["strategy"], effect["tool"]) == arm["hint"]
        assert effect["delta"] == (arm["successes"] - baseline["successes"]) / 5


@pytest.mark.parametrize("harness", ["native", "langgraph", "openai-agents"])
@pytest.mark.parametrize("mode", ["balance", "total"])
def test_unseen_document_suite(harness, mode):
    """Require evidence across a CSV ledger and a current memo in a disjoint tool family."""
    from tcin_harness.evidence import grade_packet, make_packet

    case = make_packet("project_hours", 452, mode)
    result = run_turn(
        message=case["message"],
        state=case["world"],
        actor_id="offline-scripted",
        harness_id=harness,
    )
    assert grade_packet(case, result["state"], result["answer"])["success"]
    assert {"list_documents", "find_passages", "aggregate_table", "calculate"}.issubset(
        {t["tool"] for t in result["trace"] if t["event"] == "tool"}
    )


def test_document_conversation_persistence():
    """Independent arms retain uploaded documents and admit no filesystem paths."""
    from tcin_harness import documents

    a = run_turn(
        message="Посмотри файл, позиция бюджет",
        actor_id="offline-scripted",
        harness_id="native",
        attachments=[{"name": "notes.txt", "text": "Бюджет 17\nОтчет 22"}],
    )
    assert "Бюджет 17" in a["answer"]
    b = run_turn(
        message="Что говорит документ про бюджет?",
        actor_id="offline-scripted",
        harness_id="native",
        history=a["history"],
        state=a["state"],
    )
    assert b["state"]["documents"] == a["state"]["documents"]
    assert "Бюджет" in b["answer"]
    assert documents.execute(
        b["state"], "calculate", {"operation": "divide", "left": "1", "right": "0"}
    )["error"]
    guide = documents.execute(
        b["state"], "search_local_guide", {"query": "verify availability"}
    )
    assert guide["matches"][0]["document"] == "service"
    assert (
        documents.execute(
            b["state"],
            "aggregate_table",
            {
                "document": "/etc/hosts",
                "operation": "sum",
                "column": "n",
                "filter_column": "",
                "filter_value": "",
            },
        )["error"]
        == "unknown document"
    )


def test_external_critic_costs_are_counted(monkeypatch):
    """The generative comparison includes each extra model call and its real usage."""
    from tcin_harness.actors import Completion
    from tcin_harness.policies import build_policy

    monkeypatch.setattr(OpenRouterActor, "__init__", lambda *args: None)
    monkeypatch.setattr(
        OpenRouterActor,
        "decide",
        lambda self, messages, schemas: Completion(
            {"role": "assistant", "content": "SILENT"},
            input_tokens=4,
            output_tokens=1,
            cost=0.001,
            billed=True,
        ),
    )
    critic = build_policy("llm-critic", critic_actor="openai/gpt-6-luna")
    result = run_turn(
        message="Hello",
        actor_id="offline-scripted",
        harness_id="native",
        advisor=critic,
    )
    usage = result["metrics"]
    assert (
        usage["critic_model_calls"]
        == usage["advisor_calls"]
        == usage["billed_cost_calls"]
    )
    assert usage["cost_usd"] == pytest.approx(0.001 * usage["critic_model_calls"])
    assert usage["output_tokens"] == usage["critic_model_calls"]
