"""Verify cross-date replay without constructing a paid sender or reading an API key."""

import copy
import hashlib
import os
import sqlite3
from datetime import UTC, datetime

import pytest

from scripts.variant_a_replay_clock import resume_clock
from tcin_harness import paid_transport as paid
from testing.bench import journal
from testing.bench import variant_a_runner as runner

ACTOR = "qwen/qwen3-14b"
JOB = ACTOR, "codex-cli", "silence", "sample-01"
EPISODE = runner.episode_key("ordinary", *JOB[:3], "extend-" + JOB[3])
AT = datetime(2026, 12, 5, 21, tzinfo=UTC).timestamp()


class Recorder:
    max_output_tokens = 400

    def __init__(self):
        self.seen = []

    def post_responses(self, body):
        self.seen.append(body)
        return "ok"


def frame(date):
    return {
        "model": ACTOR,
        "max_output_tokens": 400,
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<environment_context>\n<cwd>/workbench</cwd>\n"
                        f"<current_date>{date}</current_date>\n<timezone>GMT</timezone>\n</environment_context>",
                    }
                ],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Keep 2026-12-07."}],
            },
        ],
    }


def digest(body):
    raw, *_ = paid._prepared(body, ACTOR, paid.ROUTES[ACTOR], "responses", 400)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.setattr(paid, "_key", lambda *a, **k: pytest.fail("No key access"))
    with sqlite3.connect(tmp_path / "billing.sqlite3") as db:
        db.executescript(paid._SCHEMA)
    return tmp_path


def record(study, turn=1, ordinal=1, date="2026-12-05"):
    with sqlite3.connect(study / "billing.sqlite3") as db:
        db.execute(
            """INSERT INTO paid_requests
          (episode_id,turn,harness_id,condition,actor_id,phase,ordinal,endpoint,
           route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,
           status,created_utc,cost_pico)
          VALUES(?,?,'codex-cli','silence',?,'ordinary',?,'responses',?,?,512,1000,400,
           100,'settled',?,0)""",
            (
                EPISODE,
                turn,
                ACTOR,
                ordinal,
                paid.ROUTES[ACTOR].tag,
                digest(frame(date)),
                AT,
            ),
        )


def blocked(study, ordinal, sha):
    scope = (EPISODE, 1, "codex-cli", "silence", ACTOR, "ordinary")
    proof = {
        **dict(zip(paid.SCOPE_FIELDS, scope, strict=True)),
        "scope_key": journal.digest([*scope, ordinal]),
        "endpoint": "responses",
        "ordinal": ordinal,
        "payload_sha256": sha,
        "blocking_request_ids": [42],
    }
    with sqlite3.connect(study / "billing.sqlite3") as db:
        db.execute(
            "INSERT INTO paid_audits(request_id,event,details_json,created_utc) VALUES(NULL,'scope_no_send',?,?)",
            (paid._json(proof), AT),
        )


def test_both_turns_then_new_request(study):
    record(study)
    record(study, 2)
    later = frame("2026-12-07")
    original = frame("2026-12-05")
    for _ in range(2):
        replay = resume_clock(study, JOB)
        client = Recorder()
        assert replay.bind(client, 1, None, warming=True).post_responses(later) == "ok"
        bound = replay.bind(client, 2, None)
        bound.post_responses(later)
        bound.post_responses(later)
        assert client.seen == [original] * 3 and later == frame("2026-12-07")
        assert len(list(replay.folder.glob("verified-*.json"))) == 2


def test_no_send_alone_can_prove_date(study):
    blocked(study, 1, digest(frame("2026-12-05")))
    client = Recorder()
    resume_clock(study, JOB).bind(client, 1).post_responses(frame("2026-12-09"))
    assert client.seen == [frame("2026-12-05")]


def test_no_send_after_settled_rejects_mutation(study):
    record(study)
    blocked(study, 2, digest(frame("2026-12-05")))
    client = Recorder()
    bound = resume_clock(study, JOB).bind(client, 1)
    bound.post_responses(frame("2026-12-06"))
    changed = frame("2026-12-06")
    changed["input"][1]["content"][0]["text"] = "different user input"
    with pytest.raises(ValueError, match="Historical"):
        bound.post_responses(changed)
    assert len(client.seen) == 1


def test_missing_evidence_or_wrong_harness(study):
    assert resume_clock(study, JOB) is None
    with pytest.raises(ValueError, match="Codex only"):
        resume_clock(study, (ACTOR, "native", *JOB[2:]))
    record(study, 2)
    with pytest.raises(ValueError, match="Missing opening"):
        resume_clock(study, JOB)


def test_skipped_ordinal_and_unsealed_warmup(study):
    record(study)
    client = Recorder()
    replay = resume_clock(study, JOB)
    with pytest.raises(ValueError, match="Skipped"):
        replay.bind(client, 2).post_responses(frame("2026-12-06"))
    reader = replay.bind(client, 1, warming=True)
    reader.post_responses(frame("2026-12-06"))
    with pytest.raises(ValueError, match="warm-up"):
        reader.post_responses(frame("2026-12-06"))
    assert len(client.seen) == 1


def test_stale_date_cannot_override_paid_sha(study):
    record(study)
    replay = resume_clock(study, JOB)
    replay.folder.mkdir(parents=True)
    journal.save(replay.folder / "codex-clock.json", {"date": "2026-12-04"})
    with pytest.raises(ValueError, match="Conflicting saved"):
        resume_clock(study, JOB).bind(Recorder(), 1).post_responses(frame("2026-12-06"))


def test_inconsistent_no_send(study):
    record(study)
    blocked(study, 1, "incorrect")
    with pytest.raises(ValueError, match="Blocked Codex"):
        resume_clock(study, JOB)


@pytest.mark.skipif(
    os.environ.get("TCIN_CHECK_SAVED_CODEX") != "1",
    reason="Requires private receipts and the pinned loopback-only Codex CLI",
)
@pytest.mark.parametrize("tier", ["silence", "harrier-0.6b", "qwen3-4b", "qwen3-8b"])
def test_real_near_prefix(tmp_path, monkeypatch, tier):
    """Replay only saved replies and stop before the withheld decision, even if now settled."""
    from scripts import variant_a_glm_transition as glm
    from tcin_harness.codex import codex_episode
    from tcin_harness.runtime import run_turn
    from testing.bench import variant_a_extension as x
    from testing.bench.run_v2 import DATA, corpus

    def forbidden(*a, **kw):
        pytest.fail("No credentials or external HTTP in offline replay")

    for name in ("_key", "_http_post", "PaidClient"):
        monkeypatch.setattr(paid, name, forbidden)
    monkeypatch.setattr(paid.httpx, "Client", forbidden)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("TCIN_ENABLE_LIVE", raising=False)
    study = x.STUDY
    actor = glm.ACTOR
    job = actor, "codex-cli", tier, glm.FIRST
    reg = study / "extension/registry.json"
    monkeypatch.setenv("TCIN_ACTORS_CONFIG", str(reg))
    model = next(a for a in journal.read_json(reg)["actors"] if a["id"] == actor)
    monkeypatch.setitem(paid.ROUTES, actor, x.route(model))
    case = corpus(DATA)[1][glm.FIRST]
    receipt = study / x.store._path(job)
    paths = [receipt, *receipt.parent.glob(receipt.stem + ".*.interrupted")]
    # Bind the original stoppage even if a later run supersedes the receipt.
    targets = {
        "silence": (2, 3),
        "harrier-0.6b": (2, 1),
        "qwen3-4b": (1, 2),
        "qwen3-8b": (2, 3),
    }
    turn, ordinal = targets[tier]
    saved = next(
        item
        for p in paths
        if (item := journal.read_json(p))["status"] == "infrastructure_error"
        and len(item["turns"]) == turn
        and item["turns"][-1]["metrics"]["model_calls"] == ordinal - 1
    )
    scope = (study, "ordinary", actor, "codex-cli", tier, "extend-" + glm.FIRST)
    wave = resume_clock(study, job, evidence_folder=tmp_path / "proofs")
    rows = runner._requests(*scope, turn, bodies=True)
    reached = []

    class Boundary:
        max_output_tokens = 1536

        def __init__(self):
            self.cache = runner._SealedResponses(
                rows[: ordinal - 1], actor, 1536, study / "billing.sqlite3"
            )

        def post_responses(self, body):
            if self.cache.count < ordinal - 1:
                return self.cache.post_responses(body)
            reached.append(wave.verified.copy())
            raise ValueError("Intentional offline boundary")

    # Simulate a later UTC day even if the test runs before the first midnight.
    from tcin_harness import codex_wire

    normalize = codex_wire.normalized_items

    def future_day(items, cwd):
        from testing.bench.variant_a_waves import DATE

        result = copy.deepcopy(normalize(items, cwd))
        for item in result:
            if item.get("type") != "message":
                continue
            for part in item["content"]:
                text = part.get("text", "")
                if (
                    text.startswith("<environment_context>")
                    and "<cwd>/workbench</cwd>" in text
                ):
                    part["text"] = DATE.sub(lambda m: m[1] + "2030-01-01" + m[3], text)
        return result

    monkeypatch.setattr(codex_wire, "normalized_items", future_day)
    with codex_episode(post_responses=forbidden) as engine:
        history, state = [], case["world"]
        if turn > 1:
            previous = saved["turns"][0]
            runner._warm_codex(
                engine,
                scope,
                actor,
                tier,
                [previous],
                case["messages"],
                state,
                10000,
                1536,
                wave=wave,
            )
            state, history = previous["state"], previous["history"]
        hints = iter(
            e["advisor"]
            for e in saved["turns"][-1]["trace"]
            if e.get("event") == "tool" and "advisor" in e
        )
        engine.post_responses = wave.bind(Boundary(), turn).post_responses
        result = run_turn(
            message=case["messages"][turn - 1],
            history=history,
            state=state,
            actor_id=actor,
            harness_id="codex-cli",
            seed=10000,
            advisor=None if tier == "silence" else lambda _: next(hints),
            codex_engine=engine,
            capture_errors=True,
        )
        assert reached and (turn, ordinal) in reached[-1], result.get("error_class")
        assert wave.clock.date == "2026-12-05"
        assert len(list(wave.folder.glob("verified-*.json"))) == len(wave.verified)
