"""Offline tests for the paired audit. No private study files are needed."""

import csv
import json

import pytest

from scripts import variant_a_extension_report as audit


def outcome(success, paid=0, held=0, provider="known"):
    return {
        "metrics": dict.fromkeys(audit.METRICS, success),
        "money": {"paid_pico": paid * audit.PICO, "held_pico": held * audit.PICO},
        "provider": provider,
    }


def test_matched_denominators_and_partial_coverage():
    jobs = [
        (a, "h", c, k)
        for a in ("a", "b")
        for c in ("silence", "tcin")
        for k in ("f-1", "g-1")
    ]
    data = {
        ("a", "h", "silence", "f-1"): outcome(False),
        ("a", "h", "tcin", "f-1"): outcome(True),
        ("b", "h", "silence", "f-1"): outcome(True),
        ("b", "h", "tcin", "f-1"): outcome(False),
        ("a", "h", "silence", "g-1"): outcome(True),
        ("b", "h", "tcin", "g-1"): outcome(True),
    }
    result = audit.comparisons(jobs, data)
    pooled = result["pooled"]["tcin"]
    assert pooled["eligible"] == 4 and pooled["paired"] == 2
    assert pooled["rescued"] == pooled["harmed"] == pooled["distinct_cases"] == 1
    assert pooled["delta_pp"] == 0 and pooled["family_ci95"] is None
    assert result["family"]["g | tcin"]["delta"] is None
    assert result["actor"]["a | tcin"]["delta_pp"] == 100
    assert result["actor"]["b | tcin"]["delta_pp"] == -100
    assert audit.prefix([["g-1"], ["f-1"]], jobs, data) == (0, [])
    assert audit.prefix([["f-1"], ["g-1"]], jobs, data)[0] == 1


def test_shared_families_and_expense_bounds():
    pairs = [
        ("family-one-1", outcome(False, 1, 2), outcome(True, 2, 3)),
        ("family-one-1", outcome(False, 1, 2), outcome(True, 2, 3, None)),
        ("family-two-1", outcome(True, 1, 2), outcome(True, 2, 3, "other")),
    ]
    row = audit.paired(pairs)
    assert row["family_ci95"] == [0, 1] and row["resampled_task_families"] == 2
    assert row["same_delivered_route"]["paired"] == 1
    assert row["incremental_usd_per_pair_bounds"] == [-1, 4]
    assert row["delta_pp"] == pytest.approx(66.666667)
    assert audit.paired([])["incremental_usd_per_pair_bounds"] is None


def attempt(number, turn=1, **kwargs):
    row = {
        "id": number,
        "turn": turn,
        "ordinal": 1,
        "status": "settled",
        "cost_pico": 20,
        "reserved_pico": 100,
        "input_tokens": 30,
        "output_tokens": 7,
        "route_tag": "r",
        "actual_provider": "P",
    }
    return {**row, **kwargs}


def test_retry_is_one_decision_and_two_charges():
    calls = [
        attempt(
            1,
            status="quarantined_429",
            cost_pico=None,
            input_tokens=None,
            output_tokens=None,
        ),
        attempt(2, ordinal=-1),
    ]
    receipt = {"turns": [{"metrics": {"model_calls": 1}}]}
    assert audit.reconcile_calls(calls, receipt) == ("r", "P")
    amounts = audit.amounts(calls)
    assert (amounts["paid_pico"], amounts["held_pico"], amounts["physical"]) == (
        20,
        100,
        2,
    )
    assert amounts["input_tokens_observations"] == 1
    with pytest.raises(ValueError, match="logical"):
        audit.reconcile_calls(calls[:1], receipt)
    with pytest.raises(ValueError, match="extra"):
        audit.reconcile_calls(calls + [attempt(3, 2)], receipt)


def test_regrade_terminal_and_repeat_identity():
    case = {
        "family": "sample",
        "id": "sample-01",
        "world": {"events": []},
        "messages": ["Ticket: {}"] * 2,
    }
    contracts = [{"fields": {"quantity": 1}, "events": [], "evidence": []}] * 2
    turns = []
    for i in range(2):
        t = {
            "status": "completed",
            "state": case["world"],
            "trace": [],
            "answer": '{"quantity":1}',
        }
        t["grade"] = audit.grade(
            case, contracts, i, t["state"], t["answer"], t["trace"]
        )
        turns.append(t)
    record = {
        "id": case["id"],
        "family": case["family"],
        "status": "completed",
        "success": True,
        "turns": turns,
    }
    assert audit.regrade(record, case, contracts)["strict"]
    record["id"] = "retry1-" + case["id"]
    with pytest.raises(ValueError, match="identity"):
        audit.regrade(record, case, contracts)
    record.update(status="actor_failure", success=False)
    turns[-1]["status"] = "actor_output_limited"
    assert not audit.regrade(record, case, contracts, repeat=True)["strict"]
    turns[-1]["answer"] = '{"quantity":2}'
    with pytest.raises(ValueError, match="grade"):
        audit.regrade(record, case, contracts, repeat=True)


def test_failed_probe_then_explicit_diagnostic_counts_once(tmp_path, monkeypatch):
    monkeypatch.setattr(audit.x, "probes", lambda _: [("a", "h")])
    folder = tmp_path / "qualification/a/h"
    folder.mkdir(parents=True)
    scopes = {}
    for number in (91, 92):
        ident = f"qualification-stock-{number}"
        record = {
            "id": ident,
            "actor": "a",
            "harness": "h",
            "status": "completed",
            "passed": number == 92,
            "answers_match": True,
            "turns": [{"metrics": {"model_calls": 1}}] * 2,
        }
        (folder / (ident + ".json")).write_text(json.dumps(record))
        scope = audit.x.runner.episode_key(
            "qualification", "a", "h", "qualification", ident
        )
        scopes[scope] = [attempt(1), attempt(2, 2)]
    result = audit.qualifications(
        tmp_path, {"amendment": {"qualification_attempt": 91}}, scopes
    )
    assert result["expected"] == result["passed"] == 1
    assert sum(r["money"]["paid_pico"] for r in result["attempts"]) == 80


def test_csv_rejects_duplicate_missing_and_changed_scores(tmp_path):
    job = ("a", "h", "tcin", "case-01")
    planned = {job: (1, "group", "bill", None, None)}
    data = {
        job: {
            "metrics": dict.fromkeys(audit.METRICS, False),
            "money": audit.amounts([attempt(1)]),
        }
    }
    rows = {
        job: {
            **dict(zip(audit.x.KEYS, job, strict=True)),
            "status": "actor_failure",
            "episode_id": "id",
            "family": "case",
            "scored_success": 0,
            "receipt_path": "r",
            "receipt_sha256": "sha",
            "turn_count": 1,
            "model_calls": 1,
            "input_tokens": 30,
            "output_tokens": 7,
            "feedback_messages": 0,
            "tool_calls": 0,
            "elapsed_seconds": 1.0,
            "advisor_seconds": None,
        }
    }
    expected = {
        **rows[job],
        "block": 1,
        "coverage_group": "group",
        "billing_id": "bill",
        "retry_receipt": None,
        "retry_billing_id": None,
        "requests": 1,
        "paid_usd": audit.dollars(20),
        "held_usd": "0",
        "routes": "r",
        "delivered_routes": "r",
        **dict.fromkeys(audit.METRICS, 0),
    }

    def write(lines):
        with (tmp_path / "combined-panel.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=expected)
            writer.writeheader()
            writer.writerows(lines)

    write([expected])
    assert len(audit.verify_csv(tmp_path, planned, rows, data)) == 64
    for invalid in (
        [],
        [expected, expected],
        [{**expected, "strict": 1}],
        [{**expected, "paid_usd": "0"}],
    ):
        write(invalid)
        with pytest.raises(ValueError):
            audit.verify_csv(tmp_path, planned, rows, data)


def test_closure_needs_all_probes_no_open_scopes_and_verified_export(
    tmp_path, monkeypatch
):
    conditions = ["silence", "harrier", "8b", "4b"]
    design = {
        "blocks": [["f-1"]],
        "config": {
            "conditions": conditions,
            "primary": {"actor": "a", "harness": "h", "condition": "harrier"},
        },
    }
    jobs = [("a", "h", arm, "f-1") for arm in conditions]
    planned = {
        j: (1, "original" if j[-2] != "4b" else "old_4b", "id", None, None)
        for j in jobs
    }
    data = {j: outcome(j[-2] == "4b") for j in jobs}
    for job in jobs:
        path = tmp_path / audit.x.store._path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    probes = {"passed": 0, "expected": 1, "attempts": [{"money": {"physical": 2}}]}
    billing = {
        "activated": True,
        "open_scopes": 1,
        "unresolved_requests": 0,
        "disjoint_groups": {"extension_qualification": {"physical": 2}},
    }
    monkeypatch.setattr(audit.x, "design", lambda: design)
    monkeypatch.setattr(audit, "inventory", lambda *_: (jobs[:3], planned, {}, {}))
    monkeypatch.setattr(audit, "financial_snapshot", lambda *_: ({}, billing))
    monkeypatch.setattr(audit, "qualifications", lambda *_: probes)
    monkeypatch.setattr(audit, "observe", lambda *_: (data, {}))
    monkeypatch.setattr(audit.x, "verify_ledger", lambda *_: None)
    monkeypatch.setattr(audit, "verify_csv", lambda *_: "verified")
    assert not audit.build(tmp_path)["closed"]
    probes["passed"] = 1
    assert not audit.build(tmp_path)["closed"]
    billing["open_scopes"] = 0
    report = audit.build(tmp_path)
    assert report["closed"] and report["audit"]["combined_csv_sha256"] == "verified"
    assert report["registered"]["result"]["delta_pp"] == 0
    assert report["four_arm_direct_exploratory"]["4b vs 8b"]["delta_pp"] == 100
    data.pop(jobs[-1])
    report = audit.build(tmp_path)
    assert not report["closed"] and report["remaining"] == 1
    assert report["expanded_common_blocks"] == 0
    assert report["four_arm_direct_exploratory"]["4b vs 8b"]["delta_pp"] is None


def test_attempted_and_delivered_routes_do_not_conflate_rejections():
    rows = [
        attempt(1, route_tag="old", status="quarantined_429", cost_pico=None),
        attempt(2, route_tag="new", ordinal=-1),
    ]
    payments = audit.amounts(rows)
    assert payments["routes"] == {"old": 1, "new": 1}
    assert payments["delivered_routes"] == {"new": 1}
    rows = [attempt(2, route_tag="new")]
    assert audit.reconcile_calls(
        rows, {"turns": [{"metrics": {"model_calls": 1}}]}
    ) == ("new", "P")
    rows.append(attempt(3, turn=2, route_tag="old"))
    assert (
        audit.reconcile_calls(rows, {"turns": [{"metrics": {"model_calls": 1}}] * 2})
        is None
    )
