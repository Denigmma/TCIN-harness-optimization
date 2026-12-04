"""Offline archive checks and independent margins for the DeepSeek cross-tabulation."""

import hashlib
import json
import zipfile
from collections import defaultdict

import pytest

from scripts import report_variant_a_strata as joint
from testing.bench import variant_a_report as report

BAIDU = "baidu/fp8"
CORE = "coreweave/fp8"


def attempt(tag, status="settled"):
    return {"route_tag": tag, "status": status, "actual_provider": joint.PROVIDERS[tag]}


def receipt(*ids):
    trace = [{"advisor": {"remote_advisor": {"id": i, "cache_hit": True}}} for i in ids]
    return {"turns": [{"metrics": {"advisor_calls": len(ids)}, "trace": trace}]}


def fixture():
    """Exercise both routes, a failed physical predecessor, ties and missing evidence."""
    actor = joint.routes.ACTOR
    harness = "native"
    arm = "harrier-0.6b"
    samples = [
        ([attempt(BAIDU)], [attempt(BAIDU)], ("a",), False, True),
        ([attempt(CORE)], [attempt(CORE)], ("b",), True, False),
        (
            [attempt(CORE)],
            [attempt(BAIDU, "quarantined_429"), attempt(CORE)],
            ("a", "b"),
            True,
            True,
        ),
        ([], [attempt(CORE)], ("missing",), False, False),
        ([attempt(BAIDU)], [attempt(BAIDU)], (), True, True),
    ]
    states = {"a": {"platform": "cuda"}, "b": {"platform": "mps"}}
    receipts = {}
    charges = defaultdict(list)
    outcomes = {}
    cases = []
    data = []
    for i, (left, right, ids, a, b) in enumerate(samples):
        case = f"private-test-case-{i}"
        cases.append(case)
        for cond, bills, result, used in (
            ("silence", left, a, ()),
            (arm, right, b, ids),
        ):
            cell = actor, harness, cond
            key = (*cell, case)
            outcomes[key] = result
            receipts[key] = receipt(*used)
            for row in bills:
                charges[cell].append(
                    {**row, "episode_id": joint.episode_key("ordinary", *key)}
                )
        data.append(
            (joint.pair_route(left, right), joint.device(receipt(*ids), states), a, b)
        )
    reference = {
        **report.paired_counts([(a, b) for *_, a, b in samples]),
        "provider_sensitivity": report.provider_sensitivity(
            cases, actor, harness, arm, outcomes, charges
        ),
        "inference_sensitivity": report.inference_sensitivity(
            cases, [(actor, harness, arm)], receipts, outcomes, states
        ),
    }
    return data, reference


def test_joint_margins_and_output_privacy():
    data, ref = fixture()
    table = joint.table(data, ref)
    rows = {(r["route"], r["platform"]): r for r in table["strata"]}
    assert rows[BAIDU, "cuda"]["rescued"] == 1
    assert rows[CORE, "mps"]["harmed"] == 1
    assert rows["mixed", "mixed"]["both_passed"] == 1
    assert rows["unclassified", "unknown"]["both_failed"] == 1
    assert rows[BAIDU, "no_advisor"]["tied"] == 1
    assert rows[CORE, "cuda"]["delta"] is None
    assert sum(r["paired"] for r in rows.values()) == 5
    published = {
        "complete_prefix_blocks": 1,
        "paired_cases_per_contrast": 5,
        "comparisons": [{"harness": "native", "condition": "harrier-0.6b", **table}],
    }
    rendered = joint.render(published)
    assert "Не подтверждён" in rendered and "CUDA и Metal" in rendered
    for forbidden in (
        "private-test-case",
        "episode_id",
        "wave_provenance",
        "actual_provider",
        "request_id",
    ):
        assert forbidden not in json.dumps(published) + rendered


def test_missing_or_contradictory_evidence_is_unknown():
    original = attempt(BAIDU)
    assert (
        joint.pair_route([original], [{**original, "actual_provider": "other"}])
        == "unclassified"
    )
    assert joint.pair_route([original], [attempt(BAIDU, "rejected")]) == "unclassified"
    assert joint.pair_route([original], [attempt(CORE)]) == "mixed"
    incomplete = receipt()
    incomplete["turns"][0]["metrics"] = {}
    assert joint.device(incomplete, {}) == "unknown"


@pytest.mark.parametrize("field", ["overall", "device", "route", "excluded"])
def test_marginal_mismatch_fails_closed(field):
    data, ref = fixture()
    if field == "overall":
        ref["both_passed"] += 1
    elif field == "device":
        ref["inference_sensitivity"]["by_platform"]["cuda"]["rescued"] -= 1
    elif field == "route":
        ref["provider_sensitivity"]["alternate_only"]["alternate:" + CORE][
            "harmed"
        ] -= 1
    else:
        ref["provider_sensitivity"]["mixed_excluded"] -= 1
    with pytest.raises(ValueError):
        joint.table(data, ref)


def test_only_checked_sealed_archives(tmp_path):
    archive = tmp_path / "block-01.zip"
    sidecar = archive.with_suffix(".sha256")
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("advisor/receipt.json", "{}")
    sidecar.write_text("0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        joint.unpack(archive, tmp_path / "bad")
    sidecar.write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
    assert joint.unpack(archive, tmp_path / "copy") == 1
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../outside", "bad")
    sidecar.write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="entry"):
        joint.unpack(archive, tmp_path / "unsafe")
    assert not (tmp_path / "outside").exists()


def test_partial_or_unacknowledged_prefix_rejected():
    block = {"expected": 450, "complete": True, "logged_complete": True}
    summary = {
        "complete_prefix_blocks": 1,
        "ledger_present": True,
        "known_episodes": 450,
        "recorded_episodes": 450,
        "blocks": [block],
    }
    joint.closed(summary, 1)
    with pytest.raises(ValueError):
        joint.closed({**summary, "recorded_episodes": 451}, 1)
    block["logged_complete"] = False
    with pytest.raises(ValueError):
        joint.closed(summary, 1)
