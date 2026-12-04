"""Regression tests for device attribution across a resumed ordinary study."""

import hashlib
import json
import sqlite3
import sys
from types import ModuleType

import pytest

from scripts import remote_advisor_supervisor as supervisor
from scripts import variant_a_progress as progress
from testing.bench import journal
from testing.bench import variant_a_report as report
from testing.bench import variant_a_wave_report as waves


@pytest.fixture
def panel(tmp_path, monkeypatch):
    """Use two device histories, one cache hit and identical synthetic grading rules."""
    design = {
        "config": {
            "name": "toy",
            "actors": [{"id": "qwen/demo"}],
            "harnesses": [{"id": "native"}],
            "conditions": ["silence", "small"],
            "primary": {
                "actor": "qwen/demo",
                "harness": "native",
                "condition": "small",
            },
        },
        "blocks": [["a-01", "b-01", "c-01", "d-01", "e-01"]],
    }
    home = tmp_path / "advisor"
    home.mkdir()
    cuda = "a" * 32
    folder = home / "sessions" / cuda
    folder.mkdir(parents=True)
    journal.save(folder / "verified-smoke.json", {})
    monkeypatch.setattr(supervisor, "checked_proof", lambda *args: {"version": 1})
    proofs = {}
    local_checks = []
    stub = ModuleType("local_inference.evidence")

    def verify_local(path, ident, tier):
        assert (path, ident, tier) == (home, "m", "small")
        local_checks.append(ident)
        return proofs[ident]

    stub.verify_local = verify_local
    monkeypatch.setitem(sys.modules, "local_inference.evidence", stub)
    with sqlite3.connect(home / "remote.sqlite3") as db:
        db.execute(
            "CREATE TABLE jobs (id, payload, result, owner, created, claimed_at)"
        )
        db.execute("CREATE TABLE wave_completion_clock (id, owner, finished_at)")
        for key, owner, seconds in [("c", cuda, 0.2), ("m", "metal-fixture", 0.9)]:
            raw = json.dumps({"id": key, "gpu_seconds": seconds})
            db.execute(
                "INSERT INTO jobs VALUES(?,?,?,?,100,110)",
                (key, '{"tier":"small"}', raw, owner),
            )
            db.execute(
                "INSERT INTO wave_completion_clock VALUES(?,?,115)", (key, owner)
            )
            proofs[key] = {
                "session": owner,
                "version": 1,
                "state_id": key,
                "tier": "small",
                "result_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                "gpu_seconds": seconds,
                "enqueued_at": 100,
                "claimed_at": 110,
                "completed_at": 115,
                "queue_seconds": 10,
                "observed_to_completion_seconds": 15,
            }
        proofs["m"].update(
            transport=waves.LOCAL_TRANSPORT,
            prewarm_receipt_sha256="f" * 64,
            value_sha256=journal.digest({}),
        )
    history = [("c",), ("m",), ("c", "m"), (), ("missing",)]
    for case, keys in zip(design["blocks"][0], history, strict=True):
        for arm in ["silence", "small"]:
            success = case in (
                ["b-01", "c-01"] if arm == "silence" else ["a-01", "c-01"]
            )
            turns = [
                {
                    "status": "completed",
                    "grade": {"success": success},
                    "trace": [],
                    "metrics": {"advisor_calls": 0},
                }
                for _ in range(2)
            ]
            for i, key in enumerate(keys if arm == "small" else ()):
                turns[i]["metrics"]["advisor_calls"] = 1
                if key == "missing":
                    continue
                turns[i]["trace"].append(
                    {
                        "advisor": {
                            "remote_advisor": {
                                "id": key,
                                "tier": "small",
                                "cache_hit": True,
                                "origin_gpu_seconds": proofs[key]["gpu_seconds"],
                                "wave_provenance": proofs[key],
                            }
                        }
                    }
                )
            path = (
                report.arm_path(tmp_path, "qwen/demo", "native", arm) / f"{case}.json"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            journal.save(
                path,
                {
                    "id": case,
                    "family": case.split("-")[0],
                    "status": "completed",
                    "turns": turns,
                    "success": success,
                },
            )
    return design, proofs, local_checks


def test_verified_origins_and_retained_pairs(tmp_path, panel):
    design, _, local_checks = panel
    data = report.build(tmp_path, design)
    assert local_checks == ["m"]
    schedule = data["ordinary_observed"]["scheduling"]
    assert schedule["unique_state_predictor_seconds_sum"] == pytest.approx(1.1)
    assert schedule["gpu_worker_versions_when_attested"] == {"1": 1}
    origins = schedule["state_origins_by_platform"]
    assert origins["cuda"]["predictor_seconds"]["p50"] == 0.2
    assert origins["mps"]["states"] == 1
    assert origins["mps"]["worker_versions"] == {"1": 1}
    assert origins["mps"]["enqueue_to_visible_seconds"]["p50"] == 15
    assert schedule["terminal_episodes_by_platform"] == {
        "cuda": 1,
        "mps": 1,
        "mixed": 1,
        "no_advisor": 6,
        "unknown": 1,
    }
    contrast = data["contrasts"][0]
    assert (contrast["paired"], contrast["delta"]) == (5, 0)
    analysis = contrast["inference_sensitivity"]
    assert analysis["registered_pairs"] == 5
    assert analysis == data["exploratory_pooled_contrasts"][0]["inference_sensitivity"]
    assert {
        k: v["paired"] for k, v in analysis["by_platform"].items()
    } == dict.fromkeys(waves.STRATA, 1)
    assert analysis["by_platform"]["cuda"]["rescued"] == 1
    assert analysis["by_platform"]["mps"]["harmed"] == 1
    assert analysis["by_platform"]["mixed"]["tied"] == 1
    assert analysis["without_mps_or_unknown"]["paired"] == 2
    assert analysis["without_mps_or_unknown"]["delta"] == 0.5
    assert analysis["without_mps_or_unknown"]["family_ci95"] == [0, 1]
    assert "Apple MPS" in report.render(data)
    assert "metal-fixture" not in json.dumps(data)


def test_incomplete_prefix_suppresses_sensitivity(tmp_path, panel):
    design, _, _ = panel
    (report.arm_path(tmp_path, "qwen/demo", "native", "silence") / "a-01.json").unlink()
    data = report.build(tmp_path, design)
    assert data["contrasts"][0]["inference_sensitivity"]["registered_pairs"] == 0
    assert "Sensitivity to the inference transition" not in report.render(data)


@pytest.mark.parametrize(
    "change",
    ["missing_db", "missing_row", "clock", "proof", "transport", "unknown_owner"],
)
def test_mps_claim_requires_matching_durable_proof(tmp_path, panel, change):
    design, proofs, _ = panel
    path = tmp_path / "advisor/remote.sqlite3"
    if change == "missing_db":
        path.unlink()
    elif change == "proof":
        proofs["m"]["prewarm_receipt_sha256"] = "0" * 64
    elif change == "transport":
        proofs["m"]["transport"] = "other"
    else:
        with sqlite3.connect(path) as db:
            if change == "missing_row":
                db.execute("DELETE FROM jobs WHERE id='m'")
            if change == "clock":
                db.execute(
                    "UPDATE wave_completion_clock SET finished_at=117 WHERE id='m'"
                )
            if change == "unknown_owner":
                db.execute("UPDATE jobs SET owner='foreign' WHERE id='m'")
    with pytest.raises(ValueError):
        report.build(tmp_path, design)


def test_ready_parked_state_has_cost_before_it_is_consumed(tmp_path, panel):
    _, _, local_checks = panel
    queued = {"turns": [], "wave": {"state_ids": ["m"]}}
    states = waves.origins(tmp_path, {("actor", "native", "small", "a"): queued})
    assert local_checks == ["m"] and states["m"]["platform"] == "mps"
    assert waves.exposure_platform(queued, states) == "no_advisor"


def test_progress_uses_local_heartbeat_and_suppresses_archived_quota(tmp_path):
    from tcin_harness.remote_advisor_crypto import sign_packet

    journal.save(tmp_path / "current.json", {"version": 15, "phase": "submitted"})
    journal.save(
        tmp_path / "wave-supervisor.json",
        {
            "state": {
                "status": "queued",
                "heartbeat": 100,
                "quota": {"reported_unreserved_seconds": 3600},
            }
        },
    )

    def display(now):
        return "\n".join(progress.inference_status(tmp_path, now, 10, 0, 3, 0))

    assert "1.00 ч." in display(105)
    assert "1.00 ч." not in "\n".join(
        progress.inference_status(tmp_path, 105, 10, 0, 3, 0, migrated=True)
    )
    local = tmp_path / "local"
    local.mkdir()
    journal.save(local / "activation.json", {"transport": waves.LOCAL_TRANSPORT})
    assert "подтверждения" in display(105)
    journal.save(
        local / "heartbeat.json",
        sign_packet(
            {
                "activation_sha256": journal.digest(
                    journal.read_json(local / "activation.json")
                ),
                "transport": waves.LOCAL_TRANSPORT,
                "session": "metal-example",
                "version": 1,
                "status": "busy",
                "processed": 2,
                "updated_at": 100,
            }
        ),
    )
    assert "идёт расчёт" in display(105)
    assert "подтверждения" in display(161)
    assert all(
        "Kaggle" not in display(t) and "1.00 ч." not in display(t) for t in (105, 161)
    )
    journal.save(
        local / "heartbeat.json",
        dict(journal.read_json(local / "heartbeat.json"), status="ready"),
    )
    assert "подтверждения" in display(105)


def test_changed_advice_rejected_even_when_state_and_timer_match(tmp_path, panel):
    design, _, _ = panel
    path = report.arm_path(tmp_path, "qwen/demo", "native", "small") / "b-01.json"
    receipt = journal.read_json(path)
    receipt["turns"][0]["trace"][0]["advisor"]["feedback"] = "changed after publication"
    journal.save(path, receipt)
    with pytest.raises(ValueError, match="Recorded advice"):
        report.build(tmp_path, design)


def test_migration_cut_excludes_probes_and_binds_original_receipts_and_billing(
    tmp_path,
):
    import uuid

    from testing.bench.variant_a_store import NAMESPACE

    home = tmp_path / "advisor"
    (home / "local").mkdir(parents=True)
    design = {"name": "fixture"}
    job = ("qwen/demo", "native", "small", "a-01")
    key = str(uuid.uuid5(NAMESPACE, json.dumps(job, separators=(",", ":"))))
    receipt = {"status": "completed", "receipt_sha256": "a" * 64}
    cache = {job: receipt}
    before = {"billing_id": 12, "episode_id": "variant-a-v1/ordinary/" + "/".join(job)}
    marker = {
        "transport": waves.LOCAL_TRANSPORT,
        "through_billing_id": 12,
        "design_sha256": journal.digest(design),
        "retained_outcomes": {key: receipt["receipt_sha256"]},
        "transferred": [{"probe": True}, {"probe": False}],
        "precision": {"heads": "fp32"},
    }
    with sqlite3.connect(home / "remote.sqlite3") as db:
        db.execute("CREATE TABLE local_transition(id, document)")
        db.execute("INSERT INTO local_transition VALUES(1,?)", (json.dumps(marker),))
    path = home / "local/activation.json"
    with pytest.raises(ValueError, match="activation differs"):
        waves.local_transition(tmp_path, design, cache, [before])
    journal.save(path, marker)
    summary = waves.local_transition(
        tmp_path, design, cache, [before, {"billing_id": 13, "episode_id": "different"}]
    )
    assert summary["transferred_ordinary_states"] == summary["retained_outcomes"] == 1
    with pytest.raises(ValueError, match="New billing"):
        waves.local_transition(
            tmp_path, design, cache, [before, dict(before, billing_id=13)]
        )
    with pytest.raises(ValueError, match="missing"):
        waves.local_transition(tmp_path, design, {}, [before])
    with pytest.raises(ValueError, match="billing boundary"):
        waves.local_transition(tmp_path, design, cache, [])
    receipt["receipt_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="outcome changed"):
        waves.local_transition(tmp_path, design, cache, [before])
    journal.save(path, dict(marker, through_billing_id=13))
    with pytest.raises(ValueError, match="activation differs"):
        waves.local_transition(tmp_path, design, cache, [before])
