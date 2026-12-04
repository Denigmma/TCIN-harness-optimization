"""Replay an isolated opening refusal and its unissued peer across a tariff change."""

import copy
import hashlib
import json
import shutil
import sqlite3

import pytest
import test_paid_price_refusal as prices
import test_paid_transport as t
import test_variant_a_waves as gpu

from tcin_harness import paid_price_refusal as price
from tcin_harness import paid_tariff as tariff
from tcin_harness import paid_transport as billing
from tcin_harness import paid_undelivered as finance
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench.run_v2 import DATA, corpus
from testing.bench.variant_a_design import CONFIG

ledger = t.ledger
timed_ledger = t.timed_ledger
local_supervisor = gpu.local_supervisor
CASE = "service-amend-05"
PRIMARY = price.ACTOR, "codex-cli", "qwen3-8b", CASE
PEER = price.ACTOR, "langgraph", "silence", CASE


def _failure(raw, patch):
    """Pin a synthetic 3473-byte refusal instead of distributing private study evidence."""
    body = {
        "id": "gen-test-price",
        "error": {
            "code": 404,
            "message": "No endpoints match the requested price bound.",
        },
    }
    encoded = json.dumps(body).encode().ljust(3473)
    wire = billing._wire_evidence(
        {"content-type": "application/json"}, encoded, body, 404
    )
    patch.setattr(price, "LEGACY_PAYLOAD", hashlib.sha256(raw).hexdigest())
    patch.setattr(price, "LEGACY_BODY", hashlib.sha256(encoded).hexdigest())
    patch.setattr(price, "LEGACY_GENERATION", finance._hash(body["id"]))
    return 404, body, wire


def _output(api, number):
    """Produce ordinary terminal decisions for both wire formats without any network."""
    if api == "chat/completions":
        return t.reply(
            f"gen-chat-{number}",
            model=price.ACTOR,
            provider="Baidu",
            choices=[
                {
                    "message": {"role": "assistant", "content": "Fixture"},
                    "finish_reason": "stop",
                }
            ],
        )
    return (
        200,
        {
            "id": f"gen-price-{number}",
            "model": price.ACTOR,
            "provider": "Baidu",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": f"msg_{number}",
                    "status": "completed",
                    "content": [
                        {"type": "output_text", "text": "Fixture", "annotations": []}
                    ],
                }
            ],
            "usage": {"input_tokens": 40, "output_tokens": 5, "cost": 0.00001},
        },
        None,
    )


@pytest.mark.parametrize("rate_limited", [False, True])
@pytest.mark.skipif(not shutil.which("codex"), reason="Requires the official Codex CLI")
def test_reprice_exact_opening_and_unissued_peer_without_changing_the_scientific_input(
    timed_ledger, local_supervisor, monkeypatch, rate_limited
):
    old, clock = timed_ledger
    path = old.parent
    db = old.rename(path / "billing.sqlite3")
    monkeypatch.setenv("OPENROUTER_API_KEY", t.KEY)
    monkeypatch.setenv("TCIN_ACTORS_CONFIG", str(CONFIG))
    monkeypatch.setattr(
        finance, "_exact_pair", lambda *_: {"generation_http": 404, "content_http": 404}
    )
    monkeypatch.setattr(
        price,
        "public_endpoint",
        lambda: {
            **prices.quote(clock[0]),
            "endpoint_status": 0,
            "pricing_per_token": {
                "prompt": "0.00000030",
                "completion": "0.00000120",
                "request": "0",
            },
        },
    )
    # Assign the last unrelated fixture the preceding ID in the temporary ledger.
    monkeypatch.setattr(billing, "_http_post", lambda *_: t.reply("gen-neighbor"))
    t.client(db).post_chat(t.BODY)
    with sqlite3.connect(db) as con:
        con.execute("UPDATE paid_requests SET id=955 WHERE id=1")
        con.execute("UPDATE paid_audits SET request_id=955 WHERE request_id=1")

    sent = []

    def post(key, api, raw):
        assert key == t.KEY
        sent.append(raw)
        if len(sent) == 1:
            return _failure(raw, monkeypatch)
        if rate_limited and len(sent) == 2:
            body = {
                "id": "gen-baidu-limit",
                "error": {
                    "code": 429,
                    "message": "Too many requests",
                    "metadata": {
                        "provider_name": "Baidu",
                        "limit_source": "upstream_provider_shared_pool",
                    },
                },
            }
            return (
                429,
                body,
                billing._wire_evidence({}, json.dumps(body).encode(), body, 429),
            )
        return _output(api, len(sent))

    monkeypatch.setattr(billing, "_http_post", post)
    _, cases, targets = corpus(DATA)

    def run(job, *, price_retry=False):
        return runner.run_job(
            path,
            job,
            cases,
            targets,
            95,
            wave_design={},
            retry_rejected_429=True,
            retry_price_refusal=price_retry,
        )

    failed = run(PRIMARY)
    assert failed["problem"] == "PaidError"
    peer = run(PEER)
    assert peer["problem"] == "AwaitingOtherBilling"

    def isolate():
        return billing.reconcile_pending_price_refusal(db, api_key=t.KEY, wait=False)[
            "status"
        ]

    assert isolate() == "awaiting_second_snapshot"
    clock[0] += 61
    assert isolate() == price.STATUS
    clock[0] += 1000
    assert run(PRIMARY, price_retry=True) == failed
    assert runner.route_price_parking(path, PRIMARY)["source_request_id"] == 956
    tariff.authorize(db, approval=tariff.approval_document(), api_key=t.KEY)
    assert runner.route_price_parking(path, PRIMARY) is None
    assert run(PRIMARY) == failed
    assert runner.pending_rate_limit(path, PRIMARY, failed, allow_price=True)[0] == 956
    for job, original in [(PRIMARY, failed), (PEER, peer)]:
        file = runner.arm_dir(path, *job[:3]) / "receipts" / (CASE + ".json")
        for field in ("history", "state"):
            changed = copy.deepcopy(original)
            if field == "history":
                changed["turns"][0][field].pop()
            else:
                changed["turns"][0][field]["extra"] = True
            journal.save(file, changed)
            try:
                blocked = run(job, price_retry=True)
            except ValueError:
                pass
            else:
                assert blocked["problem"] == "ValueError"
            assert len(sent) == 1
        journal.save(file, original)
    if rate_limited:
        hold = run(PRIMARY, price_retry=True)
        assert hold["problem"] == "PaidError" and len(sent) == 2
        monkeypatch.setattr(
            billing, "_exact_generation_status", lambda *_: {"http_status": 404}
        )
        clock[0] += 65
        assert (
            billing.reconcile_429(db, 957, api_key=t.KEY)["status"]
            == "awaiting_second_snapshot"
        )
        clock[0] += 61
        assert (
            billing.reconcile_429(db, 957, api_key=t.KEY)["status"] == "quarantined_429"
        )
        assert run(PRIMARY, price_retry=True) == hold
        deadline = billing.retry_not_before_utc(db, 957)
        assert deadline > clock[0]
        clock[0] = deadline + 1
        # Reproduce a failed price check before reservation, then a valid discount.
        quote = price.public_endpoint()
        monkeypatch.setattr(price, "public_endpoint", lambda: quote)
        quote["pricing_per_token"]["request"] = "0.01"
        held = run(PRIMARY, price_retry=True)
        assert held["problem"] == "PaidError" and len(sent) == 2
        assert runner.pending_rate_limit(path, PRIMARY, held) is None
        assert runner.pending_rate_limit(path, PRIMARY, held, allow_price=True)[0] == 957
        last = runner._requests(path, "ordinary", *PRIMARY, 1)[-1]
        repeated = copy.deepcopy(held)
        repeated["recovery"].append(held["recovery"][-1])
        assert not runner.allow_quote_recheck(repeated, last)
        quote["pricing_per_token"].update(request="0", discount=0.832)
    for job in (PRIMARY, PEER):
        result = run(job, price_retry=True)
        assert result["status"] == "completed"
        assert run(job, price_retry=True) == result
    assert len(sent) == 5 + int(rate_limited)
    if rate_limited:
        assert sent[1] == sent[2]
    previous = json.loads(sent[0])
    for data in sent[1:]:
        assert json.loads(data)["provider"]["max_price"] == {
            "prompt": 0.30,
            "completion": 1.20,
            "request": 0,
        }
    updated = json.loads(sent[1])
    updated["provider"]["max_price"] = previous["provider"]["max_price"]
    assert updated == previous
    rows = runner._requests(path, "ordinary", *PRIMARY, 1, bodies=True)
    with sqlite3.connect(db) as con:
        retried = (
            [(-1, "quarantined_429"), (-1000001, "settled")]
            if rate_limited
            else [(-1, "settled")]
        )
        assert con.execute(
            "SELECT ordinal,status FROM paid_requests WHERE harness_id='codex-cli' ORDER BY id"
        ).fetchall() == [(1, price.STATUS), *retried, (1, "settled")]
        hashes = con.execute(
            "SELECT request_id,canonical_sha256,wire_sha256 FROM paid_request_tariffs ORDER BY request_id"
        ).fetchall()
        assert [v[2] for v in hashes] == [
            hashlib.sha256(v).hexdigest() for v in sent[1:]
        ]
        assert hashes[0][1] == hashlib.sha256(sent[0]).hexdigest()
        con.execute(
            "UPDATE paid_request_tariffs SET wire_sha256='broken' WHERE request_id=?",
            (hashes[int(rate_limited)][0],),
        )
    with pytest.raises(ValueError):
        runner._requests(path, "ordinary", *PRIMARY, 1, bodies=True)
    reader = runner._SealedResponses(rows, price.ACTOR, 1536, db)
    with pytest.raises(billing.PaidError):
        reader.post_responses(previous)
    assert len(sent) == 5 + int(rate_limited)


def test_prior_parking_closes_only_after_the_route_guard_reopens(tmp_path):
    """Preserve historical coverage while removing a stale waiting indicator."""
    from testing.bench.variant_a_waves import PriceParking

    path = tmp_path / "price-parking.json"
    old = {
        "protocol": "variant-a-route-parking-v1",
        "block": 1,
        "phase": "dispatcher_stopped",
        "held": [{"job": list(PRIMARY)}, {"job": list(PEER)}],
    }
    journal.save(path, old)
    events = []

    def record(_, kind, **data):
        events.append((kind, data))

    PriceParking(tmp_path, 1, lambda *_: {"source_request_id": 956}, record)
    assert journal.read_json(path) == old and not events
    for _ in range(2):
        PriceParking(tmp_path, 1, lambda *_: None, record)
    value = journal.read_json(path)
    assert value["phase"] == "released" and value["held"] == []
    assert len(events) == 1 and events[0][1]["released"] == 2
    assert value["previous_sha256"] == journal.digest(old)
    assert (
        journal.read_json(tmp_path / f"price-parking-before-{journal.digest(old)}.json")
        == old
    )
