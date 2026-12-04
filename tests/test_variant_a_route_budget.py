"""Build the entire registered panel from synthetic metadata. No model or live file is needed."""

import hashlib
import itertools
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from scripts import variant_a_route_budget as budget


@pytest.fixture
def snapshot(tmp_path):
    """Populate only the columns needed by this read-only analysis."""
    plan = json.loads(budget.PLAN.read_bytes())
    (tmp_path / "protocol").mkdir()
    (tmp_path / "protocol/main.json").write_text(
        json.dumps({"design": budget.digest(plan)})
    )
    config = plan["config"]
    jobs = itertools.product(
        [a["id"] for a in config["actors"]],
        [h["id"] for h in config["harnesses"]],
        config["conditions"],
        plan["blocks"][0],
    )
    with (
        sqlite3.connect(tmp_path / "outcomes.sqlite3") as outcomes,
        sqlite3.connect(tmp_path / "billing.sqlite3") as db,
    ):
        outcomes.execute(
            "CREATE TABLE episodes(actor,harness,condition,case_id,status,receipt_path,receipt_sha256)"
        )
        db.execute(
            "CREATE TABLE paid_requests(id INTEGER PRIMARY KEY,episode_id,actor_id,harness_id,condition,phase,status,route_tag,error_code,cost_pico,reserved_pico,input_tokens,output_tokens,usage_json)"
        )

        def add(
            i, job, status="settled", paid=0.001, hold=0.1, phase="ordinary", tag=None
        ):
            actor, harness, arm, _case = job
            usage = {
                "input_tokens_details"
                if harness == "codex-cli"
                else "prompt_tokens_details": {"cached_tokens": 1000}
            }
            bind = f"variant-a-v1/{phase}/" + "/".join(job)
            db.execute(
                "INSERT INTO paid_requests VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    i,
                    bind,
                    actor,
                    harness,
                    arm,
                    phase,
                    status,
                    tag or (budget.OLD if actor == budget.ACTOR else "other"),
                    None,
                    None if paid is None else round(paid * budget.PICO),
                    round(hold * budget.PICO),
                    2000,
                    100,
                    json.dumps(usage),
                ),
            )

        deep = []
        for i, job in enumerate(jobs):
            actor, harness, arm, case = job
            path = Path(
                "arms",
                actor.replace("/", "--"),
                harness,
                arm,
                "receipts",
                case + ".json",
            )
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            # Deliberately opaque. Parsing a grade or response would break the test.
            raw = b"PRIVATE_RECEIPT_NEVER_PRINT"
            (tmp_path / path).write_bytes(raw)
            outcomes.execute(
                "INSERT INTO episodes VALUES(?,?,?,?,?,?,?)",
                (
                    *job,
                    "actor_failure" if i % 11 == 0 else "completed",
                    path.as_posix(),
                    hashlib.sha256(raw).hexdigest(),
                ),
            )
            if actor == budget.ACTOR:
                deep.append(job)
                add(2262 + len(deep), job)
            else:
                add(i + 100, job)
                other = job
        add(2200, deep[0], "quarantined_429", None, 0.316416)
        add(2500, deep[-1], "quarantined_429", None, 0.316416)
        add(956, deep[0], "quarantined_price_refusal", None, 0.01)
        add(2510, other, "quarantined_undelivered_504", 0.001, 0.201)
        add(
            8,
            (budget.ACTOR, "native", "qualification", "qualification-stock-01"),
            paid=0.02,
            phase="qualification",
        )
        add(
            9,
            (other[0], "native", "qualification", "qualification-stock-01"),
            "quarantined_429",
            None,
            0.03,
            "qualification",
        )
    return tmp_path


def projection(result, route, cache="repeat_observed", load=1):
    return next(
        x
        for x in result["projections"]
        if (x["route"], x["cache"], x["load_multiplier"]) == (route, cache, load)
    )


def test_complete_snapshot_costs_holds_load_cache_and_threshold(snapshot):
    result = budget.build(snapshot)
    assert result["verified_final_receipts"] == 450
    assert len(result["projections"]) == 8
    paid = 0.45 + 0.001 + 0.02
    held = 2 * 0.316416 + 0.01 + 0.2 + 0.03
    assert result["confirmed_usd"] == pytest.approx(paid)
    assert result["held_usd"] == pytest.approx(held)
    assert result["remaining_qualification_usd"] == pytest.approx(0.95)
    windows = result["deepseek_rate_windows"]
    assert windows["ordinary_deepseek"]["refusal_fraction"] == 2 / 93
    assert windows["after_2263"]["refusal_fraction"] == 1 / 90
    assert windows["from_2263"]["refusal_fraction"] == 1 / 91
    old = projection(result, budget.OLD)
    new = projection(result, budget.NEW)
    token_cost = (1000 * 0.13 + 1000 * 0.002 + 100 * 0.59) / 1e6
    assert old["additional_probe_estimate_usd"] == 0
    assert new["additional_probe_estimate_usd"] == pytest.approx(token_cost)
    assert new["future_other_holds_usd"] == pytest.approx(7 * 0.2)
    assert new["future_deepseek_non429_holds_usd"] == pytest.approx(7 * 0.01)
    assert new["future_deepseek_settled_estimate_usd"] == pytest.approx(
        7 * 90 * token_cost
    )
    fixed = paid + held + token_cost + 7 * (0.361 + 0.2 + 0.01 + 90 * token_cost)
    scenario = next(s for s in new["scenarios"] if s["rate_source"] == "fixed_3pct")
    assert scenario["total_expected_occupancy_usd"] == pytest.approx(
        fixed + 630 * 0.03 / 0.97 * 0.13722112
    )
    p = new["critical_refusal_fraction"]
    assert fixed + 630 * p / (1 - p) * 0.13722112 == pytest.approx(36)
    assert projection(result, budget.NEW, "none")[
        "future_deepseek_settled_estimate_usd"
    ] == pytest.approx(630 * (2000 * 0.13 + 100 * 0.59) / 1e6)
    heavier = projection(result, budget.NEW, load=1.2)
    assert heavier["projected_settled_deepseek"] == pytest.approx(756)
    assert (
        heavier["additional_probe_estimate_usd"] == new["additional_probe_estimate_usd"]
    )
    assert heavier["future_other_holds_usd"] == pytest.approx(1.2 * 7 * 0.2)


def test_probe_already_counted_and_cache_gaps(snapshot):
    with sqlite3.connect(snapshot / "billing.sqlite3") as db:
        db.execute(
            """INSERT INTO paid_requests SELECT 3000,'provider-check-coreweave-fp8',actor_id,harness_id,condition,phase,
            status,?,error_code,cost_pico,reserved_pico,input_tokens,output_tokens,usage_json FROM paid_requests WHERE id=8""",
            (budget.NEW,),
        )
        db.execute("UPDATE paid_requests SET usage_json='{}' WHERE phase='ordinary'")
    result = budget.build(snapshot)
    assert result["candidate_observed_in_ledger"]
    assert result["confirmed_usd"] == pytest.approx(0.491)
    assert result["actual"]["ordinary_deepseek"]["missing_cache"] == 90
    assert projection(result, budget.NEW)["additional_probe_estimate_usd"] == 0
    assert (
        projection(result, budget.OLD)["critical_refusal_fraction"]
        == projection(result, budget.OLD, "none")["critical_refusal_fraction"]
    )


@pytest.mark.parametrize(
    "damage",
    ["pending", "missing", "edited", "later", "unbounded", "wal", "tokens", "design"],
)
def test_reject_nonboundary_or_inconsistent_snapshot_without_leaking(
    snapshot, damage, monkeypatch, capsys
):
    with (
        sqlite3.connect(snapshot / "outcomes.sqlite3") as outcomes,
        sqlite3.connect(snapshot / "billing.sqlite3") as db,
    ):
        if damage == "pending":
            outcomes.execute("UPDATE episodes SET status='awaiting_gpu' WHERE rowid=1")
        elif damage == "missing":
            outcomes.execute("DELETE FROM episodes WHERE rowid=1")
        elif damage == "edited":
            next((snapshot / "arms").rglob("*.json")).write_bytes(b"PRIVATE_EDIT")
        elif damage == "later":
            db.execute(
                "UPDATE paid_requests SET episode_id='PRIVATE_LATER' WHERE id=2500"
            )
        elif damage == "unbounded":
            db.execute("UPDATE paid_requests SET status='unknown' WHERE id=2500")
        elif damage == "tokens":
            db.execute("UPDATE paid_requests SET input_tokens=NULL WHERE id=2263")
        elif damage == "design":
            (snapshot / "protocol/main.json").write_text('{"design":"PRIVATE_DESIGN"}')
    if damage == "wal":
        (snapshot / "billing.sqlite3-wal").write_bytes(b"PRIVATE_UNCHECKPOINTED")
    monkeypatch.setattr(sys, "argv", ["budget", "--study", str(snapshot)])
    with pytest.raises(SystemExit) as error:
        budget.main()
    assert error.value.code == 2
    output = capsys.readouterr()
    assert (
        not output.out
        and "PRIVATE" not in output.err
        and "error" in json.loads(output.err)
    )


def test_safe_cli_creates_no_sidecars_and_ignores_quality(
    snapshot, monkeypatch, capsys
):
    def inventory():
        return {
            p: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in snapshot.rglob("*")
            if p.is_file()
        }

    prior = inventory()
    monkeypatch.setattr(sys, "argv", ["budget", "--study", str(snapshot)])
    budget.main()
    output = capsys.readouterr()
    assert "PRIVATE" not in output.out and not output.err
    assert json.loads(output.out)["advisory_only"]
    assert prior == inventory()
