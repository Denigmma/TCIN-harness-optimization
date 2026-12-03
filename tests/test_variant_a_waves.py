"""Verify repeated GPU parking, payment identities and block-tail scheduling locally."""

import hashlib
import json
import shutil
import sys
import types
from collections import Counter
from datetime import UTC, datetime

import pytest

from tcin_harness import paid_transport as billing
from tcin_harness import remote_advisor
from testing.bench import journal
from testing.bench import variant_a_waves as waves
from testing.bench.rehearse_variant_a import responses_history
from testing.bench.run_v2 import DATA, corpus
from testing.bench.variant_a_runner import arm_dir, run_job

MODEL = "qwen/qwen3-14b"
CHECK = "harrier-0.6b"
ID = "stock-reconcile-01"


def clock_input(date):
    return {
        "model": MODEL,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<environment_context>\n  <cwd>/workbench</cwd>\n"
                        f"  <current_date>{date}</current_date>\n  <timezone>GMT</timezone>\n</environment_context>",
                    }
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "The supplied user date stays 2030-01-19.",
                    }
                ],
            },
        ],
        "max_output_tokens": 400,
        "tools": [
            {"type": "function", "name": "desk_stock", "description": "Look up stock."}
        ],
    }


def test_cross_midnight_restore_accepts_only_original_paid_hash(tmp_path):
    a = clock_input("2026-12-02")
    raw, *_ = billing._prepared(a, MODEL, billing.ROUTES[MODEL], "responses", 400)
    row = {
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
        "created_utc": datetime(2026, 12, 2, 23, 59, tzinfo=UTC).timestamp(),
    }
    clock = waves.EpisodeClock(tmp_path / "clock.json")
    assert clock.apply(clock_input("2026-12-04"), MODEL, 400, row) == a
    assert (
        waves.EpisodeClock(clock.path).apply(
            clock_input("2026-12-05"), MODEL, 400, None
        )
        == a
    )
    mutated = clock_input("2026-12-04")
    mutated["tools"][0]["description"] = "Read different data"
    with pytest.raises(ValueError, match="Historical"):
        clock.apply(mutated, MODEL, 400, row)
    assert journal.read_json(clock.path)["date"] == "2026-12-02"


@pytest.fixture
def local_supervisor(monkeypatch):
    fixture = types.ModuleType("scripts.remote_advisor_supervisor")
    fixture.WaveWaiting = type("WaveWaiting", (RuntimeError,), {})

    def verify(path, ident, tier):
        q = remote_advisor.AdvisorQueue(path)
        got = q.read([ident])
        if not got or got[ident][1] or q.tiers([ident]) != {tier}:
            raise ValueError("Invalid fixture state")
        return (
            {
                "state_id": ident,
                "tier": tier,
                "session": "fixture",
                "result_sha256": hashlib.sha256(got[ident][0].encode()).hexdigest(),
            }
            if got[ident][0]
            else None
        )

    fixture.verify_result = verify
    fixture.verify_supervisor = lambda path, design: {
        "authenticated": True,
        "transport": waves.FILE_TRANSPORT,
    }
    fixture.publish_frontier = lambda *_: None
    fixture.clear_frontier = lambda *_: None
    monkeypatch.setitem(sys.modules, fixture.__name__, fixture)
    return fixture


def answer(key, endpoint, raw):
    assert key == "sk-or-wave-test-placeholder"
    body = json.loads(raw)
    messages = (
        body["messages"]
        if endpoint == "chat/completions"
        else responses_history(body["input"])
    )
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    k = sum(m["role"] == "tool" for m in messages[users[-1] :])
    ident = f"wave_{len(users)}_{k}"
    gen = "gen-wave-" + hashlib.sha256(raw).hexdigest()[:16]
    reply = {"id": gen, "model": MODEL, "provider": "DeepInfra"}
    if endpoint == "responses":
        output = (
            [
                {
                    "type": "function_call",
                    "status": "completed",
                    "id": "fc_" + ident,
                    "call_id": ident,
                    "name": "desk_stock",
                    "arguments": "{}",
                }
            ]
            if k < 2
            else [
                {
                    "type": "message",
                    "status": "completed",
                    "id": "msg_" + ident,
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "Synthetic answer",
                            "annotations": [],
                        }
                    ],
                }
            ]
        )
        return (
            200,
            {
                **reply,
                "object": "response",
                "status": "completed",
                "output": output,
                "usage": {"input_tokens": 50, "output_tokens": 12, "cost": 0.00001},
            },
            None,
        )
    msg = (
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": ident,
                    "type": "function",
                    "function": {"name": "desk_stock", "arguments": "{}"},
                }
            ],
        }
        if k < 2
        else {"role": "assistant", "content": "Synthetic answer"}
    )
    return (
        200,
        {
            **reply,
            "choices": [
                {"message": msg, "finish_reason": "tool_calls" if k < 2 else "stop"}
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 12, "cost": 0.00001},
        },
        None,
    )


def populate(q):
    items = q.claim("fixture", 24)
    q.finish(
        "fixture",
        [
            {
                "id": v["id"],
                "gpu": "fixture-T4",
                "gpu_seconds": 0.01,
                "value": {
                    "feedback": "Check the returned evidence.",
                    "intervene": True,
                },
            }
            for v in items
        ],
    )
    return items


@pytest.mark.parametrize(
    "harness,interrupt,batch",
    [
        ("native", False, False),
        ("langgraph", False, False),
        ("codex-cli", False, False),
        ("native", True, False),
        ("codex-cli", True, False),
        ("native", False, True),
        ("codex-cli", False, True),
    ],
)
def test_four_gpu_parks_keep_exact_both_turns(
    harness, interrupt, batch, tmp_path, monkeypatch, local_supervisor
):
    if harness == "codex-cli" and not shutil.which("codex"):
        pytest.skip("The registered Codex CLI must be installed")
    from testing.bench.variant_a_design import CONFIG

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-wave-test-placeholder")
    monkeypatch.setenv("TCIN_ENABLE_LIVE", "1")
    monkeypatch.setenv("TCIN_ACTORS_CONFIG", str(CONFIG))
    monkeypatch.setattr(billing, "_generation", lambda *_: pytest.fail("No network"))
    monkeypatch.setattr(
        billing,
        "read_key_status",
        lambda _: {"usage": 0, "limit": 40, "limit_remaining": 40},
    )
    monkeypatch.setattr(
        billing, "read_credit_status", lambda _: {"available": True, "remaining": 40}
    )
    sends = []

    def send(key, api, raw):
        sends.append(raw)
        code, result, header = answer(key, api, raw)
        if (
            batch
            and api == "responses"
            and result["output"][0]["type"] == "function_call"
        ):
            first = result["output"][0]
            result["output"].append(
                {**first, "id": first["id"] + "_2", "call_id": first["call_id"] + "_2"}
            )
        elif (
            batch
            and api == "chat/completions"
            and (calls := result["choices"][0]["message"].get("tool_calls"))
        ):
            calls.append({**calls[0], "id": calls[0]["id"] + "_2"})
        return code, result, header

    monkeypatch.setattr(billing, "_http_post", send)
    _, cases, outcomes = corpus(DATA)
    job = (MODEL, harness, CHECK, ID)
    path = tmp_path / "parked"
    path.mkdir()
    billing.initialize_ledger(path / "billing.sqlite3")
    q = remote_advisor.AdvisorQueue(path / "advisor")

    def run():
        return run_job(path, job, cases, outcomes, 95, wave_design={"fixture": True})

    ids = []
    for turn, k in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        if interrupt and k == 1:

            class Interrupted(BaseException):
                pass

            real_save = journal.save

            def stop_after_boundary(file, value, save=real_save):
                save(file, value)
                if file.name == "wave-boundary.json":
                    raise Interrupted

            with monkeypatch.context() as mod:
                mod.setattr(journal, "save", stop_after_boundary)
                with pytest.raises(Interrupted):
                    run()
        row = run()
        assert row["status"] == "awaiting_gpu"
        cp = row["wave_checkpoint"]
        expected = 1 if batch else k
        assert cp["turn"] == turn and len(cp["prefix"]) == expected
        assert cp["request_id"] not in ids
        ids.append(cp["request_id"])
        assert [x[1] for x in cp["prefix"]] == list(range(1, expected + 1))
        assert run() == row
        if k == 1 and turn == 1 and not interrupt:
            receipt_file = arm_dir(path, *job[:3]) / "receipts" / (ID + ".json")
            edited = journal.read_json(receipt_file)
            edited["wave_checkpoint"]["prefix"][-1][-1] = "f" * 64
            journal.save(receipt_file, edited)
            observed_calls = len(sends)
            with pytest.raises(ValueError, match="prefix"):
                run()
            assert len(sends) == observed_calls
            journal.save(receipt_file, row)
        assert [i["id"] for i in populate(q)] == [cp["request_id"]]
    result = run()
    n_sent = 4 if batch else 6
    assert result["status"] == "completed" and len(sends) == len(set(sends)) == n_sent
    assert (
        result["metrics"]["model_calls"] == n_sent
        and result["metrics"]["tool_calls"] == 4
    )
    assert (
        len(result["recovery"]) == 4
        and result["wave_active_seconds"] > 0
        and result["wave_parked_seconds"] > 0
    )
    assert result["wave_resumed_active_seconds"] > 0
    assert result["wave_admission"]["mode"] == "fresh"
    assert result["wave_active_seconds"] >= result["wave_resumed_active_seconds"]
    assert run() == result
    original = sends.copy()
    # Resolve each new fixture state immediately for the same scientific protocol.
    ordinary = tmp_path / "synchronous"
    ordinary.mkdir()
    billing.initialize_ledger(ordinary / "billing.sqlite3")
    original_cls = remote_advisor.RemoteAdvisor

    def ready_advisor(tier, folder):
        a = original_cls(tier, folder, timeout=0)

        def resolve(record):
            a.queue.submit([remote_advisor.request(tier, record)])
            populate(a.queue)
            return a(record)

        return resolve

    monkeypatch.setattr(remote_advisor, "RemoteAdvisor", ready_advisor)
    baseline = run_job(ordinary, job, cases, outcomes, 95)
    assert sends[n_sent:] == original
    assert baseline["status"] == "completed"
    for old, new in zip(baseline["turns"], result["turns"], strict=True):
        assert all(old[k] == new[k] for k in ("history", "state", "answer", "grade"))
    assert (
        billing.totals(path / "billing.sqlite3")["incurred_usd"]
        == billing.totals(ordinary / "billing.sqlite3")["incurred_usd"]
        == round(n_sent * 0.00001, 5)
    )
    assert len(list((arm_dir(path, *job[:3]) / "attempts" / ID).glob("*.json"))) >= 4

    if interrupt and not batch:
        # Migrate an existing ordinary job at a completed user-turn boundary.
        # Its first turn predates the wave marker and is already fully paid.
        migrated = tmp_path / "migrated"
        migrated.mkdir()
        billing.initialize_ledger(migrated / "billing.sqlite3")
        prior_count = len(sends)

        class CutAfterFirstTurn(BaseException):
            pass

        real_save = journal.save

        def stop_on_ready(file, value):
            real_save(file, value)
            if value.get("status") == "ready" and len(value.get("turns", [])) == 1:
                raise CutAfterFirstTurn

        with monkeypatch.context() as mod:
            mod.setattr(journal, "save", stop_on_ready)
            with pytest.raises(CutAfterFirstTurn):
                run_job(migrated, job, cases, outcomes, 95)
        assert len(sends) - prior_count == 3
        monkeypatch.setattr(remote_advisor, "RemoteAdvisor", original_cls)
        q = remote_advisor.AdvisorQueue(migrated / "advisor")

        def resume():
            return run_job(
                migrated, job, cases, outcomes, 95, wave_design={"fixture": True}
            )

        for position in (1, 2):
            parked = resume()
            assert (
                parked["status"] == "awaiting_gpu"
                and parked["wave_checkpoint"]["turn"] == 2
            )
            assert len(parked["wave_checkpoint"]["prefix"]) == position
            populate(q)
        migrated_row = resume()
        assert (
            migrated_row["status"] == "completed"
            and migrated_row["wave_admission"]["mode"] == "continued-existing"
        )
        assert sends[prior_count:] == original

    if harness == "native" and not batch and not interrupt:
        timeout_dir = tmp_path / "old-timeout"
        timeout_dir.mkdir()
        billing.initialize_ledger(timeout_dir / "billing.sqlite3")
        with monkeypatch.context() as mod:
            mod.setattr(
                remote_advisor,
                "RemoteAdvisor",
                lambda tier, folder: original_cls(tier, folder, timeout=0),
            )
            legacy = run_job(timeout_dir, job, cases, outcomes, 95)
        assert legacy["problem"] == "AdvisorTimeout"
        monkeypatch.setattr(remote_advisor, "RemoteAdvisor", original_cls)

        def advance():
            return run_job(
                timeout_dir, job, cases, outcomes, 95, wave_design={"fixture": True}
            )

        prior_count = len(sends)
        q = remote_advisor.AdvisorQueue(timeout_dir / "advisor")
        first = advance()
        assert (
            first["status"] == "awaiting_gpu"
            and first["wave_checkpoint"]["request_id"] == legacy["advisor_request_id"]
        )
        assert len(sends) == prior_count
        for _ in range(4):
            assert len(populate(q)) == 1
            state = advance()
        assert (
            state["status"] == "completed"
            and state["wave_admission"]["mode"] == "continued-existing"
        )
        assert len(sends) == prior_count + 5


def test_scheduler_flushes_true_frontier_only(tmp_path, local_supervisor):
    q = remote_advisor.AdvisorQueue(tmp_path / "advisor")
    jobs = [(MODEL, "native", "silence", str(i)) for i in range(8)]
    counts = Counter()
    called = []

    def run(job):
        i = int(job[-1])
        counts[i] += 1
        if i % 2 == 0 and counts[i] == 1:
            ident = str(i)
            q.submit([{"id": ident, "tier": CHECK}])
            return {"status": "awaiting_gpu", "wave_checkpoint": {"request_id": ident}}
        return {"status": "completed"}

    def tail(path, block, ids):
        assert (
            path == tmp_path / "advisor"
            and block == 1
            and all(counts[i] == 1 for i in range(8))
        )
        called.append(sorted(ids))
        populate(q)

    local_supervisor.publish_frontier = tail
    result = waves.schedule(
        tmp_path,
        {},
        1,
        3,
        jobs,
        run,
        lambda *_: None,
        lambda *_, **__: None,
        poll=0.001,
    )
    assert result == (8, []) and called == [["0", "2", "4", "6"]]


def test_only_temporary_supervisor_holds_can_wait(local_supervisor, tmp_path):
    checks = iter([False, True])

    def finite(_path, _design):
        if not next(checks):
            raise local_supervisor.WaveWaiting("quota reset")
        return {"ready": True, "transport": waves.FILE_TRANSPORT}

    local_supervisor.verify_supervisor = finite
    assert waves.check_supervisor(tmp_path, {}, True, poll=0) == {
        "ready": True,
        "transport": waves.FILE_TRANSPORT,
    }

    def corrupt(_path, _design):
        raise ValueError("Invalid attestation")

    local_supervisor.verify_supervisor = corrupt
    with pytest.raises(ValueError, match="attestation"):
        waves.check_supervisor(tmp_path, {}, True, poll=0)


def test_mature_billing_retries_preempt_new_work_after_interrupted_scan(
    tmp_path, monkeypatch, local_supervisor
):
    """Two active workers drain before restart; recovered retries retain the original admission order."""
    import sqlite3
    import threading
    from types import SimpleNamespace

    from testing.bench.variant_a_runner import episode_key

    q = remote_advisor.AdvisorQueue(tmp_path / "advisor")
    actors = (
        "fresh-a",
        "fresh-b",
        "fresh-c",
        "fresh-d",
        "old-b",
        "fresh-e",
        "old-a",
        "old-later",
    )
    jobs = [(MODEL, "native", "silence", case) for case in actors]
    old = {"old-a": (902, 205.0), "old-b": (1101, 205.0), "old-later": (1190, 215.0)}
    now = [100.0]
    first = [True]
    published = []
    admissions = []
    stamps = []
    sent = Counter()
    threads = threading.Barrier(2)
    lock_seen = threading.Event()
    real_pool = waves.ThreadPoolExecutor

    class MeasuredPool(real_pool):
        def submit(self, fn, job):
            admissions.append((first[0], job[3], now[0]))
            return super().submit(fn, job)

    monkeypatch.setattr(waves, "ThreadPoolExecutor", MeasuredPool)

    def advance(delay):
        now[0] += delay

    monkeypatch.setattr(
        waves, "time", SimpleNamespace(time=lambda: now[0], sleep=advance)
    )
    ledger = tmp_path / "billing.sqlite3"
    with sqlite3.connect(ledger) as db:
        db.execute("CREATE TABLE paid_requests(episode_id TEXT,phase TEXT,status TEXT)")
        for job in reversed(jobs):
            case = job[3]
            if case not in old:
                continue
            db.execute(
                "INSERT INTO paid_requests VALUES (?,'ordinary','quarantined_429')",
                (episode_key("ordinary", *job),),
            )
            p = arm_dir(tmp_path, *job[:3]) / "receipts" / (case + ".json")
            journal.durable_directory(p.parent)
            journal.save(
                p,
                {
                    "status": "infrastructure_error",
                    "problem": "PaidError",
                    "source": old[case][0],
                },
            )

    def billing_delay(job, receipt):
        source, deadline = old[job[3]]
        assert receipt["source"] == source
        return source, deadline

    def execute(job):
        case = job[3]
        if first[0]:
            assert case in {"fresh-a", "fresh-b"}
            threads.wait(timeout=5)
            if case == "fresh-a":
                with (
                    pytest.raises(ValueError, match="Another process"),
                    journal.run_lock(tmp_path / "dispatcher"),
                ):
                    pytest.fail("A duplicate dispatcher acquired the original lock")
                lock_seen.set()
            else:
                assert lock_seen.wait(timeout=5)
            return {"status": "infrastructure_error", "problem": "AwaitingOtherBilling"}
        if case in {"fresh-a", "fresh-b"}:
            threads.wait(timeout=5)
            now[0] = 205.0
        if case in old:
            source, deadline = old[case]
            if now[0] < deadline:
                return {
                    "status": "infrastructure_error",
                    "problem": "PaidError",
                    "source": source,
                }
            sent[case] += 1
        return {"status": "completed"}

    def run():
        with journal.run_lock(tmp_path / "dispatcher"):
            return waves.schedule(
                tmp_path,
                {},
                1,
                2,
                jobs,
                execute,
                lambda _, j, r: published.append((first[0], j[-1], r["status"])),
                lambda _, event, **r: stamps.append((event, r)),
                billing_delay=billing_delay,
                poll=1,
                monitor_gpu=False,
            )

    assert len(run()[1]) == 2
    assert {
        case for f, case, status in published if f and status == "infrastructure_error"
    } == {"fresh-a", "fresh-b"}
    assert not sent and not q.read(["unrelated"])
    first[0] = False
    now[0] = 200.0
    assert run() == (len(jobs), [])
    submitted = [x for f, x, _ in admissions if not f]
    assert submitted[:4] == ["fresh-a", "fresh-b", "old-b", "old-a"]
    assert submitted[-1] == "old-later" and sent == {
        "old-a": 1,
        "old-b": 1,
        "old-later": 1,
    }
    tags = [
        (r["source_request_id"], r["registered_position"])
        for e, r in stamps
        if e == "billing_retry_admitted"
    ]
    assert tags == [(1101, 5), (902, 7), (1190, 8)]


def test_only_new_admissions_require_the_authenticated_file_transport(
    local_supervisor, tmp_path
):
    """Historical advice remains eligible while active exchanges require file provenance."""
    historical = {"version": 2, "session": "previous", "worker_public": "original"}
    state = {"last_attestation": historical}
    local_supervisor.verify_supervisor = lambda *_: state.copy()
    for marker in (None, "legacy"):
        if marker:
            state["transport"] = marker
        with pytest.raises(ValueError, match="private Kaggle file"):
            waves.check_supervisor(tmp_path, {}, wait=True, poll=0)
    state["transport"] = "kaggle-private-files-v1"
    proof = waves.check_supervisor(tmp_path, {})
    assert proof["last_attestation"] == historical
