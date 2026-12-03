"""Exercise the supplemental gate with a real grader and an isolated synthetic payment ledger."""

import json
import sqlite3

import pytest
import test_paid_price_refusal as transport

from scripts import report_variant_a_coverage as panel
from testing.bench import journal
from testing.bench.run_v2 import execute
from testing.bench.variant_a_design import FROZEN

ledger = transport.ledger
timed_ledger = transport.timed_ledger


def charge(db, job, case_timeout=False):
    common = (
        panel.episode_key("ordinary", *job),
        1,
        job[1],
        job[2],
        job[0],
        "ordinary",
    )
    entries = [(1, "settled", 1_000_000_000)]
    if case_timeout:
        entries = [
            (1, "quarantined_undelivered_504", None),
            (-1, "settled", 1_000_000_000),
        ]
    for ordinal, status, cost in entries:
        db.execute(
            """INSERT INTO paid_requests(episode_id,turn,harness_id,condition,actor_id,phase,
                      ordinal,endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,
                      reserved_pico,status,cost_pico,created_utc)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                *common,
                ordinal,
                "responses",
                "synthetic",
                journal.digest(job),
                20,
                20,
                100,
                2_000_000_000,
                status,
                cost,
                1,
            ),
        )


@pytest.fixture
def synthetic(timed_ledger, monkeypatch):
    old, clock = timed_ledger
    study = old.parent
    db = study / "billing.sqlite3"
    old.rename(db)
    transport.refusal(monkeypatch, db)
    monkeypatch.setattr(
        transport.finance,
        "_exact_pair",
        lambda *_: {"generation_http": 404, "content_http": 404},
    )
    monkeypatch.setattr(
        transport.price, "public_endpoint", lambda: transport.quote(clock[0])
    )
    observe = transport.billing.reconcile_pending_price_refusal
    assert (
        observe(db, api_key=transport.t.KEY, wait=False)["status"]
        == "awaiting_second_snapshot"
    )
    clock[0] += 61
    assert (
        observe(db, api_key=transport.t.KEY, wait=False)["status"] == panel.price.STATUS
    )
    design = journal.read_json(FROZEN)
    monkeypatch.setattr(panel, "plan", lambda: design)
    (study / "protocol").mkdir()
    journal.save(study / "protocol/main.json", {"design": journal.digest(design)})
    cases = design["blocks"][0]
    included = [j for j in panel.ordered_jobs(design, 1) if j[0] != panel.price.ACTOR]
    actor, harness = min({j[:2] for j in included})
    treatment = min({j[2] for j in included if j[2] != "silence"})
    win = (actor, harness, treatment, cases[0])
    lost = (actor, harness, "silence", cases[1])
    _, worlds, contracts = panel.corpus(panel.DATA)
    identity = {
        "actor": "offline-scripted",
        "harness": "native",
        "seed": 7,
        "context_mode": "goal-window-memo",
    }
    sandbox = study / "fixture"
    (sandbox / "receipts").mkdir(parents=True)
    with sqlite3.connect(db) as con:
        for job in included:
            case = job[-1]
            file = panel._receipt(study, job)
            file.parent.mkdir(parents=True, exist_ok=True)
            if job in {win, lost}:
                record = execute(
                    worlds[case],
                    contracts[case]["turns"],
                    identity,
                    None,
                    sandbox,
                    None,
                )
                assert record["success"]
            else:
                record = {
                    "id": case,
                    "family": case.rsplit("-", 1)[0],
                    "status": "actor_failure",
                    "turns": [{"status": "actor_output_limited"}],
                    "success": False,
                }
            file.write_text(json.dumps(record))
            charge(con, job, job == win)
    return study, win


def test_one_missing_episode_suppresses_all_quality_even_for_complete_cells(
    synthetic, monkeypatch
):
    study, win = synthetic
    panel._receipt(study, win).unlink()

    def forbidden(*a, **kw):
        pytest.fail("Quality calculation before the common panel is complete")

    monkeypatch.setattr(panel.report, "contrast", forbidden)
    monkeypatch.setattr(panel, "grade", forbidden)
    result = panel.build(study)
    assert result["coverage"]["supplementary"] == {
        "known": 359,
        "expected": 360,
        "pending": {"missing": 1},
    }
    assert result["arms"] == result["contrasts"] == []
    assert "actor_failure" not in json.dumps(result)
    rendered = panel.render(result)
    assert (
        "withheld" in rendered
        and "Passed / 10" not in rendered
        and "Rescue / harm" not in rendered
    )
    assert not (study / "independent-report.json").exists()


def test_exact_four_actor_common_cases_pair_timeout_and_charge_bounds(synthetic):
    study, win = synthetic
    result = panel.build(study)
    assert result["quality_status"] == "supplementary_descriptive_only"
    assert result["coverage"]["full_registered_known"] == 360
    assert result["coverage"]["excluded"]["expected"] == 90
    assert (
        len(result["arms"]) == 36
        and sum(r["condition"] == "silence" for r in result["arms"]) == 12
    )
    assert len(result["contrasts"]) == 24
    assert all(
        r["paired"] == 10 and r["resampled_task_families"] == 10
        for r in result["contrasts"]
    )
    selected = next(
        r
        for r in result["contrasts"]
        if (r["actor"], r["harness"], r["condition"]) == win[:3]
    )
    assert (selected["rescued"], selected["harmed"], selected["tied"]) == (1, 1, 8)
    assert (
        selected["timeout_sensitivity"]["delta_counting_undelivered_as_failed"] == -0.1
    )
    assert selected["timeout_sensitivity"]["unknown_first_answer_delta_bounds"] == [
        -0.1,
        0.0,
    ]
    assert selected["actor_cost"]["incremental_usd_per_case_bounds"] == [0, 0.0002]
    assert result["api_cost"]["supplementary"]["physical_requests"] == 361
    assert result["api_cost"]["supplementary"]["cost_usd_bounds"] == [0.36, 0.362]
    assert result["api_cost"]["excluded"]["physical_requests"] == 1
    text = panel.render(result)
    assert "Supplementary" in text and "360 / 360" in text and "450 episodes" in text
    assert "gen-pinned-price" not in json.dumps(result) and "tool_call_id" not in text


def test_discrepant_grade_and_unverified_price_are_rejected(synthetic):
    study, win = synthetic
    path = panel._receipt(study, win)
    receipt = journal.read_json(path)
    receipt["turns"][0]["grade"]["checks"]["workspace_state"] = False
    journal.save(path, receipt)
    with pytest.raises(ValueError, match="frozen grader"):
        panel.build(study)
    with sqlite3.connect(study / "billing.sqlite3") as db:
        db.execute("DELETE FROM paid_audits WHERE event=?", (panel.price.STATUS,))
    with pytest.raises(ValueError, match="price-refusal"):
        panel.build(study)
