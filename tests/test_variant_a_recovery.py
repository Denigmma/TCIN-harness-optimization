"""Verify lossless episode recovery against the real ledger and an isolated GPU queue."""

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

import pytest

from tcin_harness import paid_transport as billing
from tcin_harness import remote_advisor as remote
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench.run_v2 import DATA, corpus

MODEL = "qwen/qwen3-14b"
TIER = "harrier-0.6b"
IDENT = "stock-reconcile-01"
KEY = "sk-or-offline-recovery-fixture"


class Provider:
    """Hold only synthetic requests and implement two tool-dependent user turns."""

    def __init__(self):
        self.raw = []
        self.failure = {}

    def send(self, key, endpoint, raw):
        assert key == KEY
        self.raw.append(raw)
        i = len(self.raw)
        if i in self.failure:
            return self.failure[i]
        body = json.loads(raw)
        gen = f"gen-recovery-{i}"
        reply = {"id": gen, "model": MODEL, "provider": "DeepInfra"}
        if endpoint == "responses":
            last = body["input"][-1]
            if last["type"] == "function_call_output":
                output = [
                    {
                        "id": f"msg_{i}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "CEDAR-7049 37",
                                "annotations": [],
                            }
                        ],
                    }
                ]
            else:
                output = [
                    {
                        "id": f"fc_{i}",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": f"call_{i}",
                        "arguments": "{}",
                        "name": "desk_stock",
                    }
                ]
            reply.update(
                object="response",
                output=output,
                status="completed",
                usage={"input_tokens": 50, "output_tokens": 12, "cost": 0.00001},
            )
        else:
            assert endpoint == "chat/completions"
            if body["messages"][-1]["role"] == "tool":
                message = {"role": "assistant", "content": "CEDAR-7049 37"}
                finish = "stop"
            else:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": "desk_stock", "arguments": "{}"},
                        }
                    ],
                }
                finish = "tool_calls"
            reply.update(
                choices=[{"message": message, "finish_reason": finish}],
                usage={"prompt_tokens": 50, "completion_tokens": 12, "cost": 0.00001},
            )
        return 200, reply, None


@pytest.fixture
def study(tmp_path, monkeypatch):
    """Replace every network entry point before enabling the isolated transport."""
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setenv(
        "TCIN_ACTORS_CONFIG", str(Path("configs/variant-a.json").resolve())
    )
    monkeypatch.setattr(
        billing,
        "read_key_status",
        lambda _: {"usage": 0, "limit": 40, "limit_remaining": 40},
    )
    monkeypatch.setattr(
        billing, "read_credit_status", lambda _: {"available": True, "remaining": 40}
    )
    monkeypatch.setattr(
        billing, "_generation", lambda *_: pytest.fail("No network in this suite")
    )
    provider = Provider()
    monkeypatch.setattr(billing, "_http_post", provider.send)
    db = tmp_path / "billing.sqlite3"
    billing.initialize_ledger(db, api_key=KEY)
    return tmp_path, db, provider


def table(db):
    with sqlite3.connect(db) as con:
        return con.execute(
            "SELECT id,turn,ordinal,payload_sha256,status,cost_pico FROM paid_requests ORDER BY id"
        ).fetchall()


def ordinary(study, harness="native", condition="silence", *, retry=False):
    _, cases, outcomes = corpus(DATA)
    return runner.run_job(
        study,
        (MODEL, harness, condition, IDENT),
        cases,
        outcomes,
        95,
        retry_rejected_429=retry,
    )


def test_gpu_timeout_waits_then_reuses_only_exact_paid_decision(study, monkeypatch):
    root, db, provider = study
    ordinary_advisor = remote.RemoteAdvisor
    monkeypatch.setattr(
        remote,
        "RemoteAdvisor",
        lambda tier, folder: ordinary_advisor(tier, folder, timeout=0),
    )
    broken = ordinary(root, condition=TIER)
    assert broken["problem"] == "AdvisorTimeout" and len(provider.raw) == 1
    assert ordinary(root, condition=TIER) == broken
    queue = remote.AdvisorQueue(root / "advisor")

    def finish():
        items = queue.claim("fixture", 8)
        queue.finish(
            "fixture",
            [
                {
                    "id": i["id"],
                    "gpu": "fixture",
                    "gpu_seconds": 0.01,
                    "value": {"feedback": "Check the row.", "intervene": True},
                }
                for i in items
            ],
        )
        return items

    assert finish()[0]["id"] == broken["advisor_request_id"]

    # Subsequent simulated inference populates the same real queue before returning feedback.
    def fast(tier, folder):
        advisor = ordinary_advisor(tier, folder, timeout=0)

        def resolve(record):
            queue.submit([remote.request(tier, record)])
            finish()
            return advisor(record)

        return resolve

    monkeypatch.setattr(remote, "RemoteAdvisor", fast)
    final = ordinary(root, condition=TIER)
    assert final["status"] == "completed" and len(final["turns"]) == 2
    assert len(provider.raw) == len(table(db)) == 4
    first_event = next(e for e in final["turns"][0]["trace"] if e["event"] == "tool")
    assert (
        first_event["advisor"]["remote_advisor"]["id"] == broken["advisor_request_id"]
    )
    assert first_event["advisor"]["remote_advisor"]["cache_hit"]
    archive = runner.arm_dir(root, MODEL, "native", TIER) / "attempts" / IDENT
    assert journal.read_json(next(archive.glob("*.json"))) == broken
    assert final["metrics"]["cost_usd"] == billing.totals(db)["incurred_usd"] == 0.00004


class CheckpointCrash(BaseException):
    """Simulate process death after the first complete checkpoint has been published."""


@pytest.mark.parametrize("harness", ["native", "codex-cli"])
def test_restart_after_committed_turn_never_reissues_first_turn(
    study, monkeypatch, harness
):
    if harness == "codex-cli" and not shutil.which("codex"):
        pytest.skip("Official CLI is missing")
    root, db, provider = study
    original = journal.save

    def crash(path, record):
        original(path, record)
        if record.get("status") == "ready" and len(record["turns"]) == 1:
            raise CheckpointCrash()

    with monkeypatch.context() as m:
        m.setattr(journal, "save", crash)
        with pytest.raises(CheckpointCrash):
            ordinary(root, harness)
    rows = table(db)
    assert [r[1] for r in rows] == [1, 1]
    result = ordinary(root, harness)
    assert result["status"] == "completed"
    assert len(provider.raw) == 4
    assert table(db)[:2] == rows
    assert [r[1] for r in table(db)] == [1, 1, 2, 2]
    assert result["metrics"]["cost_usd"] == billing.totals(db)["incurred_usd"]
    if harness == "codex-cli":
        first, second = [t["trace"][-1] for t in result["turns"]]
        assert first["thread_id"] != second["thread_id"]
        assert second["resume_mode"] == "same_thread"


def expire_fake_cooldown(db):
    """Advance the synthetic clock boundary without waiting in the test runtime."""
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_metadata SET value='0' WHERE key='429_not_before'")


@pytest.mark.parametrize(
    "phase,harness",
    [
        ("ordinary", "native"),
        ("ordinary", "langgraph"),
        ("ordinary", "codex-cli"),
        ("qualification", "native"),
        ("qualification", "codex-cli"),
    ],
)
def test_only_verified_429_reuses_original_ordinal_and_first_turn(
    study, phase, harness
):
    if harness == "codex-cli" and not shutil.which("codex"):
        pytest.skip("Official CLI is missing")
    root, db, provider = study
    provider.failure[4] = (429, {"error": {"code": 429}, "usage": {"cost": 0}}, None)

    def run(retry=False):
        if phase == "qualification":
            return runner.qualify(root, MODEL, harness, retry_rejected_429=retry)
        return ordinary(root, harness, retry=retry)

    old = run()
    assert old["status"] == "infrastructure_error"
    assert len(provider.raw) == 4 and [r[2] for r in table(db)] == [1, 2, 1, 2]
    assert run() == old
    expire_fake_cooldown(db)
    result = run(True)
    assert result["status"] == "completed"
    assert len(provider.raw) == 5 and provider.raw[3] == provider.raw[4]
    rows = table(db)
    assert rows[-2][1:2] == rows[-1][1:2] == (2,)
    assert rows[-2][2] == 2 and rows[-1][2] == -2
    assert rows[-2][3] == rows[-1][3] == hashlib.sha256(provider.raw[-1]).hexdigest()
    assert billing.totals(db)["incurred_usd"] == 0.00004
    assert run(True) == result and len(provider.raw) == 5
    if phase == "qualification":
        assert result["passed"] and result["answers_match"]


@pytest.mark.parametrize("kind", ["unknown", "bad_request", "actor_failure", "budget"])
def test_closed_or_unresolved_requests_cannot_reenter(study, kind, monkeypatch):
    root, _db, provider = study
    if kind == "unknown":
        provider.failure[1] = (429, {}, None)
    elif kind == "bad_request":
        provider.failure[1] = (400, {"error": {"code": 400}}, None)
    elif kind == "budget":
        monkeypatch.setattr(billing, "HARD", 1)
    else:
        provider.failure[1] = (
            200,
            {
                "id": "gen-length",
                "model": MODEL,
                "provider": "DeepInfra",
                "usage": {
                    "cost": 0.00001,
                    "prompt_tokens": 50,
                    "completion_tokens": 12,
                },
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Partial"},
                        "finish_reason": "length",
                    }
                ],
            },
            None,
        )
    rec = ordinary(root)
    assert rec["status"] in {"actor_failure", "infrastructure_error"}
    n = len(provider.raw)
    assert ordinary(root, retry=True) == rec and len(provider.raw) == n


def test_changed_input_or_second_rejection_is_never_paid_again(study):
    root, db, provider = study
    _, cases, outcomes = corpus(DATA)
    job = (MODEL, "native", "silence", IDENT)
    refusal = (429, {"error": {"code": 429}, "usage": {"cost": 0}}, None)
    provider.failure[2] = refusal
    original = runner.run_job(root, job, cases, outcomes, 95)
    assert original["problem"] == "PaidError"
    expire_fake_cooldown(db)
    cases[IDENT]["messages"][0] += " changed"
    blocked = runner.run_job(root, job, cases, outcomes, 95, retry_rejected_429=True)
    assert blocked["problem"] == "PaidError" and len(provider.raw) == 2
    cases[IDENT]["messages"][0] = cases[IDENT]["messages"][0].removesuffix(" changed")
    provider.failure[3] = refusal
    second = runner.run_job(root, job, cases, outcomes, 95, retry_rejected_429=True)
    assert second["status"] == "infrastructure_error"
    assert provider.raw[2] == provider.raw[1]
    expire_fake_cooldown(db)
    assert ordinary(root, retry=True) == second
    assert len(provider.raw) == 3 and billing.totals(db)["incurred_usd"] == 0.00001


@pytest.mark.parametrize(
    "phase,harness,interrupted",
    [
        ("qualification", "codex-cli", 1),
        ("ordinary", "native", 4),
    ],
)
def test_received_reply_settled_by_get_resumes_exact_original_ordinal(
    study, monkeypatch, phase, harness, interrupted
):
    """Reconcile a received result using GET and return its original model output once."""
    if harness == "codex-cli" and not shutil.which("codex"):
        pytest.skip("Official CLI is missing")
    root, db, provider = study

    def send(key, endpoint, payload):
        code, result, header = provider.send(key, endpoint, payload)
        if len(provider.raw) == interrupted:
            del result["provider"]
        return code, result, header

    monkeypatch.setattr(billing, "_http_post", send)

    def deferred(*_):
        raise TimeoutError("Generation metadata is not ready")

    monkeypatch.setattr(billing, "_generation", deferred)

    def run():
        if phase == "qualification":
            return runner.qualify(root, MODEL, harness)
        return ordinary(root, harness)

    broken = run()
    assert broken["turns"][-1]["error_class"] == "PaidError"
    assert table(db)[-1][4] == "unknown"
    assert run() == broken and len(provider.raw) == interrupted

    expected_gen = f"gen-recovery-{interrupted}"

    def get(key, gen):
        assert key == KEY and gen == expected_gen
        return {
            "id": gen,
            "model": MODEL,
            "provider_name": "DeepInfra",
            "total_cost": 0.00001,
            "native_tokens_prompt": 50,
            "native_tokens_completion": 12,
        }

    monkeypatch.setattr(billing, "_generation", get)
    billing.reconcile_received(db)
    before = table(db)
    assert before[-1][4] == "settled" and len(provider.raw) == interrupted

    # A tag for the wrong generation cannot unlock a settled model response.
    with sqlite3.connect(db) as con:
        query = "SELECT id,details_json FROM paid_audits WHERE request_id=? AND event='reconciled_received'"
        aid, details = con.execute(query, (before[-1][0],)).fetchone()
        bad = {**json.loads(details), "generation_id": "gen-other"}
        con.execute(
            "UPDATE paid_audits SET details_json=? WHERE id=?", (json.dumps(bad), aid)
        )
    assert run() == broken and len(provider.raw) == interrupted
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_audits SET details_json=? WHERE id=?", (details, aid))

    result = run()
    assert result["status"] == "completed"
    assert result["recovery"][-1]["reconciled_request_id"] == before[-1][0]
    assert (
        result["recovery"][-1]["payload_sha256"]
        == hashlib.sha256(provider.raw[interrupted - 1]).hexdigest()
    )
    assert (
        len(provider.raw) == len(table(db)) == 4 and table(db)[:interrupted] == before
    )
    assert len(set(provider.raw)) == 4
    with sqlite3.connect(db) as con:
        assert (
            con.execute(
                "SELECT COUNT(*) FROM paid_audits WHERE request_id=? AND event='replay'",
                (before[-1][0],),
            ).fetchone()[0]
            == 1
        )
    assert (
        sum(t["metrics"]["cost_usd"] for t in result["turns"])
        == billing.totals(db)["incurred_usd"]
        == 0.00004
    )
    assert result["turns"][0]["answer"] == "CEDAR-7049 37"
    if phase == "qualification":
        assert result["passed"] and result["answers_match"]
    assert run() == result and len(provider.raw) == 4


def test_twelve_episodes_hold_then_resume_eleven_unissued_siblings(study, monkeypatch):
    """Use a real write-ahead ledger; a single held paid answer blocks eleven new sends."""
    from concurrent.futures import ThreadPoolExecutor

    root, db, provider = study
    _, cases, outcomes = corpus(DATA)
    ids = list(cases)[:12]
    jobs = [(MODEL, "native", "silence", c) for c in ids]

    def run(job):
        return runner.run_job(root, job, cases, outcomes, 95)

    def send(key, endpoint, payload):
        code, result, header = provider.send(key, endpoint, payload)
        if len(provider.raw) == 1:
            del result["provider"]
        return code, result, header

    monkeypatch.setattr(billing, "_http_post", send)

    def hold(*_):
        raise TimeoutError("Synthetic reconciliation hold")

    monkeypatch.setattr(billing, "_generation", hold)

    with ThreadPoolExecutor(max_workers=12) as pool:
        broken = list(pool.map(run, jobs))
    assert len(provider.raw) == 1 and len(table(db)) == 1
    assert sum(r["problem"] == "AwaitingOtherBilling" for r in broken) == 11
    assert sum(r["problem"] == "PaidError" for r in broken) == 1
    with sqlite3.connect(db) as con:
        proofs = [
            json.loads(r[0])
            for r in con.execute(
                "SELECT details_json FROM paid_audits WHERE event='scope_no_send'"
            )
        ]
    assert len(proofs) == 11 and all(p["ordinal"] == 1 for p in proofs)
    assert all(p["blocking_request_ids"] == [table(db)[0][0]] for p in proofs)
    assert [run(j) for j in jobs] == broken and len(provider.raw) == 1

    monkeypatch.setattr(
        billing,
        "_generation",
        lambda _key, gen: {
            "id": gen,
            "model": MODEL,
            "provider_name": "DeepInfra",
            "total_cost": 0.00001,
            "native_tokens_prompt": 50,
            "native_tokens_completion": 12,
        },
    )
    billing.reconcile_received(db)
    with ThreadPoolExecutor(max_workers=12) as pool:
        final = list(pool.map(run, jobs))
    assert all(r["status"] == "completed" and len(r["turns"]) == 2 for r in final)
    assert sum("no_send" in r["recovery"][-1] for r in final) == 11
    assert len(provider.raw) == len(table(db)) == 48
    assert all(r[4] == "settled" for r in table(db))
    assert billing.totals(db)["incurred_usd"] == 0.00048
