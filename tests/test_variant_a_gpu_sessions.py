"""Public session counts exclude probes, incomplete versions and unattributed quota."""

import json

import pytest

from scripts import report_variant_a_gpu_sessions as report
from tcin_harness.remote_advisor import TIERS


def call(key, tier, duration):
    return {
        "id": key,
        "tier": tier,
        "gpu_seconds": duration,
        "gpu": "T4",
        "intervene": True,
    }


def test_pooled_timings_and_hint_denominators_exclude_all_synthetic_probes():
    h, q = TIERS
    records = [
        call("probe-h", h, 1000),
        call("probe-q", q, 2000),
        call("ordinary-h-1", h, 1),
        call("ordinary-h-2", h, 3),
        call("ordinary-q", q, 2),
    ]
    probes = {"probe-h", "probe-q"}
    data = report.classify(records, probes, 5)
    assert (
        data["verified_native_forwards"],
        data["verified_probe_forwards"],
        data["ordinary_unique_model_states"],
    ) == (5, 2, 3)
    assert data["ordinary_by_tier"][h]["hints_emitted"] == 2
    assert data["ordinary_by_tier"][q]["unique_states"] == 1
    timing = data["ordinary_by_tier"][h]["predictor_seconds"]
    assert (timing["n"], timing["median"], timing["p95_nearest_rank"]) == (2, 2, 3)
    with pytest.raises(ValueError, match="Duplicate"):
        report.classify(records + [records[2]], probes)
    with pytest.raises(ValueError, match="Terminal"):
        report.classify(records, probes, 9)
    with pytest.raises(ValueError, match="Terminal"):
        report.classify(records[1:], probes, 4)


def test_quota_bracketing_rejects_overlaps_reset_and_stale_observations():
    pre = {
        "observed_at": 98,
        "reset": "week-A",
        "allowed_seconds": 2000,
        "reserved_seconds": 0,
        "pay_to_scale": False,
        "used_seconds": 200,
        "reported_unreserved_seconds": 1800,
    }
    post = {
        **pre,
        "observed_at": 406,
        "used_seconds": 500,
        "reported_unreserved_seconds": 1500,
    }
    c = {"session": "a", "submitted_at": 100, "completed_at": 400}
    row = report.bracket_quota(pre, [post], c, [c])
    assert row["observed_decrease_seconds"] == 300
    assert row["session_attributable_quota_seconds"] is None
    other = {"session": "b", "submitted_at": 110}
    assert "observed_decrease_seconds" not in report.bracket_quota(
        pre, [post], c, [c, other]
    )
    for change in ({"reset": "week-B"}, {"observed_at": 1000}, {"reserved_seconds": 1}):
        assert "observed_decrease_seconds" not in report.bracket_quota(
            pre, [{**post, **change}], c, []
        )


def test_export_marks_missing_and_incomplete_without_adding_them_to_terminal_totals(
    tmp_path, monkeypatch
):
    home = tmp_path / "advisor"
    for version in (1, 3, 4):
        folder = home / "sessions" / str(version)
        folder.mkdir(parents=True)
        (folder / "controller.json").write_text(json.dumps({"version": version}))

    def session(_home, _folder, c, _samples, _controls):
        v = c["version"]
        if v == 4:
            return {
                "version": v,
                "status": "running_partial_verified",
                "ordinary_unique_model_states": 17,
            }, []
        if v == 1:
            return {"version": v, "status": "failed_before_verified_prewarm"}, []
        return {
            "version": v,
            "status": "complete_verified",
            "verified_native_forwards": 5,
            "verified_probe_forwards": 4,
            "worker_wall_seconds": 7,
        }, [call("done", TIERS[0], 0.3)]

    monkeypatch.setattr(report, "summarize_session", session)
    d = report.export([home, tmp_path / "absent"])
    assert [s["status"] for s in d["sessions"]] == [
        "failed_before_verified_prewarm",
        "private_archive_unavailable",
        "complete_verified",
        "running_partial_verified",
    ]
    totals = d["terminal_totals"]
    assert (
        totals["verified_versions"],
        totals["ordinary_unique_model_states"],
        totals["verified_probe_forwards"],
        totals["verified_native_forwards"],
    ) == (1, 1, 4, 5)
    assert d["archives"]["absent"] == "private_archive_unavailable"


def test_admission_requires_matching_ids_even_when_initial_count_is_correct(tmp_path):
    start = {
        "event": "wave_start",
        "kind": "tail",
        "utc": 42,
        "natural_pending": 1,
        "pending_sha256": report.digest(["a"]),
    }
    (tmp_path / "wave-events.jsonl").write_text(json.dumps(start) + "\n")
    data = [{"id": "a", "enqueued_at": 40}, {"id": "b", "enqueued_at": 50}]
    valid = report.check_admission(tmp_path, 43, data)
    assert valid["status"] == "exact_initial_set_verified"
    assert (valid["initial_unique_states"], valid["new_arrivals_scored"]) == (1, 1)
    data[0]["id"] = "c"
    assert (
        report.check_admission(tmp_path, 43, data)["status"] == "initial_set_unverified"
    )
