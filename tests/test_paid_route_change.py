"""Offline prospective route amendments, verification, finance and historical replay."""

import json
import sqlite3

import pytest
import test_paid_price_recovery as base

from tcin_harness import paid_route_change as change
from tcin_harness import paid_transport as p

ledger = base.ledger
timed_ledger = base.timed_ledger
isolated = base.isolated
KEY = base.t.KEY
CASE = "stock-reconcile-03"
NEW = "coreweave/fp8"
SIM = {"revision": 0, "software_sha256": "a" * 64}


def set_software(root, design, monkeypatch, *, mock_trial=False):
    from testing.bench import variant_a_study as study

    identity = {
        "design": study.journal.digest(design),
        "cli": "fixture-1",
        "sources": {"variant_a_study": "old"},
    }
    study.journal.save(root / "protocol/main.json", identity)
    return install_software(root, design, monkeypatch, identity, mock_trial=mock_trial)


def install_software(root, design, monkeypatch, identity, *, mock_trial=False):
    from testing.bench import variant_a_study as study

    study.journal.save(
        root / "preflight.json",
        {
            "design": study.journal.digest(design),
            "test_sources": {},
            "software": identity,
        },
    )
    monkeypatch.setattr(study, "fingerprint", lambda _: identity)
    if mock_trial:
        monkeypatch.setattr(
            p.trial,
            "require",
            lambda *_: {"runtime": study.provider_runtimes(root, design)[0]},
        )
    return identity


def quote(tag, clock):
    route = change.target(tag)
    return {
        "url": change.URL,
        "utc": clock[0],
        "entry": {
            "model_id": change.ACTOR,
            "name": f"{route.provider} | {route.canonical}",
            "tag": tag,
            "provider_name": route.provider,
            "quantization": "fp8",
            "service_tier": None,
            "status": 0,
            "context_length": 1048576,
            "max_completion_tokens": 32000,
            "supported_parameters": ["tools", "tool_choice", "max_tokens"],
            "supports_tool_choice": {"auto": True},
            "pricing": {
                "prompt": "0.00000013",
                "completion": "0.00000041",
                "input_cache_read": "0.000000002",
                "discount": 0.3,
            },
        },
    }


@pytest.fixture
def setup(isolated, monkeypatch):
    # Isolate migration-only tests. The full cross-layer trial uses real qualification evidence separately.
    monkeypatch.setattr(p.trial, "require", lambda *_: {"runtime": SIM})
    db, clock, _ = isolated
    monkeypatch.setattr(
        p.httpx, "Client", lambda *_args, **_kwargs: pytest.fail("No network")
    )
    monkeypatch.setattr(p.time, "sleep", lambda x: clock.__setitem__(0, clock[0] + x))
    monkeypatch.setattr(change, "catalogue", lambda tag: quote(tag, clock))
    monkeypatch.setattr(p, "_exact_generation_status", lambda *_: {"http_status": 404})
    base.approve(db, p.price_approval_document())
    monkeypatch.setattr(p, "_http_post", lambda *_: base.ok("gen-price"))
    base.client(db, retry=True).post_responses(base.BODY)
    return db, clock


def refused(monkeypatch, setup, gen, *, provider="Baidu", rate=False):
    db, clock = setup

    def reject(_, api, wire):
        assert json.loads(wire)["provider"]["only"] == [
            change.ORIGINAL if provider == "Baidu" else NEW
        ]
        data = {
            "id": gen,
            "error": {
                "code": 429,
                "metadata": {
                    "provider_name": provider,
                    "limit_source": "upstream_provider_shared_pool",
                },
            },
        }
        return (
            429,
            data,
            p._wire_evidence(
                {"content-type": "application/json"},
                json.dumps(data).encode(),
                data,
                429,
            ),
        )

    monkeypatch.setattr(p, "_http_post", reject)
    with pytest.raises(p.PaidError, match="Ambiguous"):
        base.client(db, CASE, rate=rate).post_responses(base.BODY)
    assert p.reconcile_pending_429(db, api_key=KEY)["status"] == "quarantined_429"
    clock[0] += 30
    with sqlite3.connect(db) as c:
        return c.execute("SELECT max(id) FROM paid_requests").fetchone()[0]


def register(monkeypatch, setup, n=1, tag=NEW):
    db, _ = setup
    for i in range(n):
        rid = refused(monkeypatch, setup, f"gen-old-{i}", rate=i > 0)
    if n == 4:
        assert not p.retryable_429(db, rid)
    doc = change.document(tag, rid)
    grant = change.authorize(db, approval=doc, runtime=SIM)
    assert grant == change.authorize(db, approval=doc, runtime=SIM)
    assert p.retryable_429(db, rid)
    return rid


def success(monkeypatch, provider="CoreWeave"):
    sent = []

    def send(_, api, wire):
        sent.append(wire)
        status, body, extra = base.ok(f"gen-new-{provider}-{len(sent)}")
        body["provider"] = provider
        return status, body, extra

    monkeypatch.setattr(p, "_http_post", send)
    return sent


@pytest.mark.parametrize(("n", "tag"), [(1, NEW), (4, NEW), (4, "deepinfra/fp8")])
def test_amend_once_at_boundary_preserving_prior_replay_and_full_reserves(
    setup, monkeypatch, n, tag
):
    db, clock = setup
    rid = register(monkeypatch, setup, n, tag)
    start = clock[0]
    old = p.totals(db)
    deadline = p.retry_not_before_utc(db, rid)
    if n == 4:
        assert deadline > start + 3400
    sent = success(monkeypatch, change.target(tag).provider)
    assert (
        base.client(db, "calendar-book-07").post_responses(base.BODY)["id"]
        == "gen-historical"
    )
    assert base.client(db).post_responses(base.BODY)["id"] == "gen-price"
    with pytest.raises(p.PaidError):
        base.client(db, CASE, rate=True).post_responses(
            {**base.BODY, "input": "changed"}
        )
    assert not sent
    reply = base.client(db, CASE, rate=True).post_responses(base.BODY)
    assert clock[0] >= deadline and len(sent) == 1
    assert base.client(db, CASE).post_responses(base.BODY) == reply and len(sent) == 1
    assert p.totals(db)["reserved_usd"] == old["reserved_usd"]
    assert not p.retryable_429(db, rid)
    # A genuinely new logical decision uses the fixed new endpoint too.
    base.client(db, "calendar-book-03").post_responses(base.BODY)
    assert len(sent) == 2
    canonical = p._prepared(
        base.BODY, change.ACTOR, p.ROUTES[change.ACTOR], "responses", 1536
    )[0]
    assert p.verify_replay_payload(db, rid + 1, canonical)
    altered = json.loads(canonical)
    route = change.target(tag)
    altered["provider"].update(
        only=[tag],
        max_price={
            "prompt": float(route.input_rate),
            "completion": float(route.output_rate),
            "request": 0,
        },
    )
    assert sent == [p._json(altered).encode()] * 2
    with sqlite3.connect(db) as con:
        con.row_factory = sqlite3.Row
        assert p.active_route(con, change.ACTOR) == route
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (rid + 1,)
        ).fetchone()
        assert row["ordinal"] == p.physical_ordinal(1, n + 1)
        assert row["route_tag"] == tag and row["actual_provider"] == route.provider
        assert row["reserved_pico"] == p._route_ceiling(route, 1536)
        from testing.bench.variant_a_gate import scoped_requests

        assert (
            scoped_requests(con, tuple(row[k] for k in p.SCOPE_FIELDS))[1]["id"]
            == rid + 1
        )
        labels = change.strata(con)
        assert labels[row["episode_id"]]["label"] == "mixed"
        assert labels[row["episode_id"]]["settled"] == [tag]
        pure = next(v for v in labels.values() if v["label"] == "alternate")
        historic = next(v for v in labels.values() if v["label"] == "original")
        assert change.pair_stratum(historic, pure) == "mixed"
        assert change.pair_stratum(pure, pure) == "alternate"
        assert change.pair_stratum(historic, historic) == "original"
        con.execute("DELETE FROM paid_audits WHERE event='provider_transfer'")
    with pytest.raises(p.PaidError):
        p.verify_replay_payload(db, rid + 1, canonical)
    with pytest.raises(p.PaidError):
        base.client(db, CASE).post_responses(base.BODY)
    assert len(sent) == 2


def test_fifth_refusal_never_reopens_or_becomes_zero_cost(setup, monkeypatch):
    db, _ = setup
    rid = register(monkeypatch, setup, 4)
    last = refused(monkeypatch, setup, "gen-final", provider="CoreWeave", rate=True)
    assert last == rid + 1 and not p.retryable_429(db, last)
    assert p.totals(db)["quarantined_429"] == 5
    with pytest.raises(p.PaidError, match="terminal"):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    with sqlite3.connect(db) as con:
        assert (
            con.execute(
                "SELECT count(*) FROM paid_requests WHERE status='quarantined_429' AND cost_pico IS NULL"
            ).fetchone()[0]
            == 5
        )


@pytest.mark.parametrize("field", ["generation_http", "content_http"])
def test_positive_late_record_stops_even_after_restart(setup, monkeypatch, field):
    db, _ = setup
    rid = register(monkeypatch, setup)
    monkeypatch.setattr(
        p.undelivered,
        "_exact_pair",
        lambda *_: {"generation_http": 404, "content_http": 404, field: 200},
    )
    sent = success(monkeypatch)
    with pytest.raises(p.PaidError, match="Late"):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    assert not sent and not p.retryable_429(db, rid)


@pytest.mark.parametrize(
    "mutation",
    [
        {"status": -2},
        {"quantization": "int4"},
        {"context_length": 20000},
        {"supported_parameters": ["max_tokens"]},
        {"provider_name": "unknown"},
        {"name": "different revision"},
        {"pricing": {"prompt": 0, "completion": 0, "request": 0.001}},
        {"pricing": {"prompt": 0.00001, "completion": 0}},
    ],
)
def test_cannot_authorize_nonmatching_endpoint(setup, monkeypatch, mutation):
    db, clock = setup
    rid = refused(monkeypatch, setup, "gen-source")
    bad = quote(NEW, clock)
    bad["entry"].update(mutation)
    monkeypatch.setattr(change, "catalogue", lambda *_: bad)
    with pytest.raises(p.PaidError):
        change.authorize(db, approval=change.document(NEW, rid))


def test_unexpected_provider_is_a_financial_hold(setup, monkeypatch):
    db, _ = setup
    register(monkeypatch, setup)
    success(monkeypatch, "Baidu")
    with pytest.raises(p.PaidError):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    assert p.totals(db)["blocking_uncertain"] == 1


def test_registered_prefix_sensitivity_keeps_cross_route_pairs_separate():
    from testing.bench.variant_a_report import provider_sensitivity

    actor = change.ACTOR
    cases = ["alpha-01", "alpha-02", "beta-01", "beta-02", "gamma-01"]
    charges = {}
    verdicts = {}
    for arm in ("silence", "advised"):
        cell = (actor, "native", arm)
        charges[cell] = []
        for i, case in enumerate(cases):
            verdicts[*cell, case] = arm != "silence"
            if i == 4:
                continue
            tags = [change.ORIGINAL] if i == 0 or i == 2 and arm == "silence" else [NEW]
            if i == 3:
                tags = [change.ORIGINAL, NEW]
            for j, tag in enumerate(tags):
                charges[cell].append(
                    {
                        "episode_id": "/".join(
                            ("variant-a-v1", "ordinary", *cell, case)
                        ),
                        "route_tag": tag,
                        "actual_provider": "Baidu"
                        if tag == change.ORIGINAL
                        else "CoreWeave",
                        "status": "settled"
                        if j == len(tags) - 1
                        else "quarantined_429",
                    }
                )
    summary = provider_sensitivity(cases, actor, "native", "advised", verdicts, charges)
    assert summary["registered_pairs"] == 5
    assert summary["original_only"]["paired"] == 1
    assert summary["alternate_only"]["alternate:" + NEW]["paired"] == 1
    assert summary["mixed_excluded"] == 2 and summary["unclassified_excluded"] == 1


def test_reserve_and_quote_failure_prevent_any_transfer(setup, monkeypatch):
    db, clock = setup
    register(monkeypatch, setup)
    sent = success(monkeypatch)
    monkeypatch.setattr(
        p, "read_credit_status", lambda *_: {"available": True, "remaining": 0.01}
    )
    with pytest.raises(p.PaidError):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    assert not sent
    monkeypatch.setattr(
        p, "read_credit_status", lambda *_: {"available": True, "remaining": 110}
    )
    bad = quote(NEW, clock)
    bad["entry"]["status"] = -2
    monkeypatch.setattr(change, "catalogue", lambda *_: bad)
    with pytest.raises(p.PaidError):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    assert not sent


def test_no_reauthorization_or_mutated_market_start(setup, monkeypatch):
    db, _ = setup
    rid = register(monkeypatch, setup)
    with pytest.raises(p.PaidError):
        change.authorize(db, approval=change.document("deepinfra/fp8", rid))
    with pytest.raises(p.PaidError):
        change.authorize(db, approval={**change.document(NEW, rid), "hard_usd": 60})
    with sqlite3.connect(db) as c:
        c.execute("DELETE FROM paid_metadata WHERE key=?", (change.EVENT,))
    sent = success(monkeypatch)
    with pytest.raises(p.PaidError):
        base.client(db, "calendar-book-03").post_responses(base.BODY)
    assert not sent


def test_revision_015_discount_and_closed_price_then_429_replay(isolated, monkeypatch):
    """Exercise the historical mixed chain without starting any live agent or service."""
    monkeypatch.setattr(p.trial, "require", lambda *_: {"runtime": SIM})
    db, clock, _ = isolated
    monkeypatch.setattr(
        p.httpx, "Client", lambda *_args, **_kwargs: pytest.fail("No network")
    )
    monkeypatch.setattr(p.time, "sleep", lambda x: clock.__setitem__(0, clock[0] + x))
    monkeypatch.setattr(change, "catalogue", lambda tag: quote(tag, clock))
    monkeypatch.setattr(p, "_exact_generation_status", lambda *_: {"http_status": 404})
    base.approve(db, p.price_approval_document())
    with sqlite3.connect(db) as c:
        c.execute(
            "INSERT INTO paid_requests(id,episode_id,turn,harness_id,condition,actor_id,phase,ordinal,endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,cost_pico,created_utc) SELECT 2154,'synthetic-other',turn,harness_id,condition,actor_id,phase,ordinal,endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,cost_pico,created_utc FROM paid_requests WHERE id=955"
        )
    data = {
        "id": "gen-price-rate",
        "error": {
            "code": 429,
            "metadata": {
                "provider_name": "Baidu",
                "limit_source": "upstream_provider_shared_pool",
            },
        },
    }
    monkeypatch.setattr(
        p,
        "_http_post",
        lambda *_: (
            429,
            data,
            p._wire_evidence(
                {"content-type": "application/json"},
                json.dumps(data).encode(),
                data,
                429,
            ),
        ),
    )
    with pytest.raises(p.PaidError, match="Ambiguous"):
        base.client(db, retry=True).post_responses(base.BODY)
    assert p.reconcile_pending_429(db, api_key=KEY)["status"] == "quarantined_429"
    deadline = p.retry_not_before_utc(db, 2155)
    clock[0] = deadline + 1
    market = base.market(clock)
    market["pricing_per_token"].update(request=".01", discount=0.832)
    monkeypatch.setattr(p.price_refusal, "public_endpoint", lambda: market)
    with pytest.raises(p.PaidError):
        base.client(db, rate=True).post_responses(base.BODY)
    market["pricing_per_token"]["request"] = "0"
    sent = success(monkeypatch, "Baidu")
    before = base.client(db, rate=True).post_responses(base.BODY)
    assert len(sent) == 1
    reserve = p.totals(db)["reserved_usd"]
    register(monkeypatch, (db, clock))
    monkeypatch.setattr(
        p, "_http_post", lambda *_: pytest.fail("Old decision billed twice")
    )
    assert base.client(db).post_responses(base.BODY) == before
    assert p.totals(db)["reserved_usd"] == pytest.approx(reserve + 0.316416)
    with sqlite3.connect(db) as c:
        c.row_factory = sqlite3.Row
        actor = "qwen/qwen3-14b"
        assert p.active_route(c, actor) == p.ROUTES[actor]
        assert p.active_route(c, change.ACTOR).tag == NEW
        assert c.execute(
            "SELECT id,route_tag,status FROM paid_requests WHERE id IN (956,2155,2156) ORDER BY id"
        ).fetchall()
        rows = c.execute(
            "SELECT * FROM paid_requests WHERE id IN (956,2155,2156) ORDER BY id"
        ).fetchall()
        assert [r["status"] for r in rows] == [
            p.price_refusal.STATUS,
            "quarantined_429",
            "settled",
        ]
        assert all(p.tariff.historical(c, r)[0].tag == change.ORIGINAL for r in rows)
        assert p.projected_cost_pico(c, rows[-1]) == p._money(
            (0.13 * 50 + 0.59 * 12) / 1000000
        )


@pytest.mark.parametrize("discount", [-0.01, 1.01, "NaN", "Infinity"])
def test_fractional_discount_only_without_double_reduction(discount):
    data = quote(NEW, [100])
    data["entry"]["pricing"]["discount"] = discount
    with pytest.raises(p.PaidError):
        change.verify_quote(data, change.target(NEW), at=100)


def test_cli_registration_requires_receipted_boundary_and_matching_private_record(
    setup, monkeypatch
):
    from testing.bench import variant_a_study as study

    old, clock = setup
    rid = refused(monkeypatch, setup, "gen-witness")
    root = old.parent
    old.rename(root / "billing.sqlite3")
    design = {"config": {"limits": {"ordinary_usd": 36, "absolute_usd": 40}}}
    profile = root / "protocol"
    profile.mkdir()
    set_software(root, design, monkeypatch, mock_trial=True)
    approval = root / "provider-approval.json"
    study.journal.save(approval, change.document(NEW, rid))
    snapshots = []
    monkeypatch.setattr(study, "snapshot", lambda _root, tag: snapshots.append(tag))
    monkeypatch.setattr(study, "announce", lambda *_args, **_kwargs: None)
    study.authorize_provider(root, design, approval)
    study.verify_provider_record(root, design)
    marker = profile / "provider-amendment.json"
    record = study.journal.read_json(marker)
    assert record["decision"]["through_request_id"] == rid
    marker.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        study.verify_provider_record(root, design)
    clock[0] += 10
    study.authorize_provider(root, design, approval)
    assert study.journal.read_json(marker) == record
    assert len(snapshots) == 2 and snapshots[0] == snapshots[1]


def test_retry_after_handoff_pins_new_bytes_and_cannot_reopen_fourth(
    setup, monkeypatch
):
    db, _ = setup
    register(monkeypatch, setup)
    for i in range(2, 5):
        last = refused(
            monkeypatch, setup, f"gen-alt-{i}", provider="CoreWeave", rate=True
        )
        assert p.retryable_429(db, last) == (i < 4)
    with sqlite3.connect(db) as con:
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='provider_transfer'"
            ).fetchone()[0]
            == 1
        )
        assert (
            con.execute(
                "SELECT count(DISTINCT wire_sha256) FROM paid_request_tariffs WHERE request_id>958"
            ).fetchone()[0]
            == 1
        )
    with pytest.raises(p.PaidError, match="terminal"):
        base.client(db, CASE, rate=True).post_responses(base.BODY)


def test_ordinary_limit_counts_all_prior_reservations_and_qualification(
    setup, monkeypatch
):
    db, _ = setup
    register(monkeypatch, setup, 4)
    before = p.totals(db)
    assert before["reserved_usd"] > 4 * 0.3164
    # Synthetic prior spend leaves the combined upper amount below 36, but with
    # less room than one complete additional CoreWeave reservation.
    with sqlite3.connect(db) as con:
        con.execute(
            "UPDATE paid_requests SET phase='qualification',cost_pico=? WHERE id=955",
            (p._money(0.9),),
        )
        con.execute(
            "UPDATE paid_requests SET cost_pico=? WHERE id=957",
            (p._money(35.95 - before["reserved_usd"] - 0.9),),
        )
    sent = success(monkeypatch)
    with pytest.raises(p.PaidError, match="Insufficient"):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    after = p.totals(db)
    assert not sent and after["reserved_usd"] == before["reserved_usd"]
    assert after["incurred_usd"] + after["reserved_usd"] < 36


def test_structural_tampering_fails_before_transfer(setup, monkeypatch):
    db, _ = setup
    rid = register(monkeypatch, setup, 4)
    with sqlite3.connect(db) as con:
        con.execute(
            "DELETE FROM paid_audits WHERE request_id=? AND event='429_generation_get'",
            (rid - 2,),
        )
    assert not p.retryable_429(db, rid)
    sent = success(monkeypatch)
    with pytest.raises(p.PaidError):
        base.client(db, CASE, rate=True).post_responses(base.BODY)
    assert not sent


def test_clean_boundary_from_resolved_incident_checks_archive_and_excludes_later_work(
    setup, monkeypatch
):
    from testing.bench import variant_a_store as store
    from testing.bench import variant_a_study as study

    db, _ = setup
    rid = refused(monkeypatch, setup, "gen-block-one")
    success(monkeypatch, "Baidu")
    prior = base.client(db, CASE, rate=True).post_responses(base.BODY)
    root = db.parent
    db = db.rename(root / "billing.sqlite3")
    first = ["calendar-book-07", "service-amend-05", CASE]
    design = {
        "config": {"limits": {"ordinary_usd": 36, "absolute_usd": 40}},
        "blocks": [first, ["calendar-book-03"]],
    }
    jobs = [(change.ACTOR, "codex-cli", "qwen3-8b", case) for case in first]
    monkeypatch.setattr(study, "ordered_jobs", lambda *_: jobs)
    monkeypatch.setattr(store, "check", lambda *_: {"ok": True})
    (root / "protocol").mkdir()
    set_software(root, design, monkeypatch, mock_trial=True)
    for job in jobs:
        path = study.arm_dir(root, *job[:3]) / "receipts" / (job[3] + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        study.journal.save(path, {"id": job[3], "status": "completed"})
    study.snapshot(root, "block-01")
    approval = root / "review.json"
    doc = change.document(NEW, rid, after_block=1)
    study.journal.save(approval, doc)
    with pytest.raises(p.PaidError):
        change.authorize(db, approval=doc, runtime=SIM)
    with pytest.raises(p.PaidError):
        change.authorize(db, approval=change.document(NEW, rid))
    study.journal.save(path, {"id": CASE, "status": "actor_failure"})
    with pytest.raises(ValueError, match="differs from block snapshot"):
        study.authorize_provider(root, design, approval)
    study.journal.save(path, {"id": CASE, "status": "completed"})
    events = root / "events.jsonl"
    events.write_text(
        json.dumps({"event": "block_start", "block": 2, "cases": design["blocks"][1]})
        + "\n"
    )
    with pytest.raises(ValueError, match="later block"):
        study.authorize_provider(root, design, approval)
    events.write_text("")
    study.authorize_provider(root, design, approval)
    marker = study.journal.read_json(root / "protocol/provider-amendment.json")
    assert marker["decision"]["boundary"]["episodes"] == 3
    sent = success(monkeypatch)
    assert base.client(db, CASE).post_responses(base.BODY) == prior
    assert not sent
    base.client(db, "calendar-book-03").post_responses(base.BODY)
    assert json.loads(sent[0])["provider"]["only"] == [NEW]
    with sqlite3.connect(db) as con:
        assert (
            con.execute(
                "SELECT count(*) FROM paid_audits WHERE event='provider_transfer'"
            ).fetchone()[0]
            == 0
        )
        assert {v["label"] for v in change.strata(con).values()} == {
            "original",
            "alternate",
        }


def test_stop_after_sealed_first_block_never_admits_second(tmp_path, monkeypatch):
    from testing.bench import variant_a_store as store
    from testing.bench import variant_a_study as study

    seen = []
    design = {"blocks": [["a"], ["b"]]}
    monkeypatch.setattr(study, "consented_cells", lambda *_: [])
    monkeypatch.setattr(study, "register_runtime", lambda *_: None)
    monkeypatch.setattr(study, "fingerprint", lambda *_: {})
    monkeypatch.setattr(store, "rebuild", lambda *_: None)
    monkeypatch.setattr(study, "ordered_jobs", lambda _, i: seen.append(i) or [])
    monkeypatch.setattr(study, "snapshot", lambda _, tag: seen.append(tag))
    monkeypatch.setattr(
        study, "announce", lambda _, event, **info: seen.append((event, info))
    )
    study.run_blocks(tmp_path, design, 1, stop_after_block=1)
    assert seen == [1, "block-01", ("planned_boundary_stop", {"after_block": 1})]
