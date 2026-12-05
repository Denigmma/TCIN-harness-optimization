"""Offline regression tests for the three-tier continuation loader."""

import json
from types import SimpleNamespace

import pytest

from local_inference import extension as ext
from tcin_harness.remote_advisor import TIERS as ORIGINAL_TIERS
from tcin_harness.remote_advisor import request
from tcin_harness.workbench import schemas
from testing.bench.run_v2 import DATA


@pytest.fixture
def state():
    """Build a public synthetic input with a registered goal and catalogue."""
    case = json.loads((DATA / "original/cases.jsonl").read_text().splitlines()[0])
    return {
        "context": "Goal: " + case["messages"][0] + "\nCurrent result: {}",
        "tools": schemas(case["world"]),
    }


def test_legacy_ids_and_new_identity(state):
    for tier in ORIGINAL_TIERS:
        assert ext.job(tier, state) == request(tier, state)
    added = ext.job(ext.ADDED, state)
    assert len({ext.job(t, state)["id"] for t in ext.TIERS}) == 3
    assert ext.job(ext.ADDED, dict(state, ignored="irrelevant")) == added
    assert ext.job(ext.ADDED, dict(state, context=state["context"] + "x")) != added
    with pytest.raises(ValueError):
        request(ext.ADDED, state)
    with pytest.raises(ValueError):
        ext.job("other", state)
    with pytest.raises(ValueError):
        ext.job(ext.ADDED, dict(state, context="unknown task"))


def test_inventory_rejects_links_partials_and_mutation(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    backbone = tmp_path / "backbone"
    checkpoint.mkdir()
    backbone.mkdir()
    metadata = {"format": 1, "encoder": {"revision": "fixture"}}
    ext.save(checkpoint / "model.json", metadata)
    shard = backbone / "weights"
    shard.write_bytes(b"expected")
    bundle = {
        "files": ext.inventory(checkpoint),
        "backbone": ext.inventory(backbone),
        "encoder": metadata["encoder"],
    }
    ext.save(tmp_path / "verified.json", bundle)
    with pytest.raises(ValueError, match="Unregistered"):
        ext.verify_bundle(ext.ADDED, tmp_path)
    monkeypatch.setitem(ext.INVENTORY, ext.ADDED, ext.digest(bundle))
    monkeypatch.setitem(ext.MODEL_HASH, ext.ADDED, bundle["files"]["model.json"])
    assert ext.verify_bundle(ext.ADDED, tmp_path) == metadata
    link = backbone / "other"
    link.symlink_to(shard)
    with pytest.raises(ValueError, match="symbolic"):
        ext.verify_bundle(ext.ADDED, tmp_path)
    link.unlink()
    partial = backbone / "x.kaggle-partial"
    partial.write_bytes(b"")
    with pytest.raises(ValueError, match="Incomplete"):
        ext.verify_bundle(ext.ADDED, tmp_path)
    partial.unlink()
    shard.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        ext.verify_bundle(ext.ADDED, tmp_path)


@pytest.mark.parametrize("tiers", [(), ("other",), (ext.ADDED, ext.ADDED)])
def test_invalid_tiers_fail_before_loading(tiers):
    with pytest.raises(ValueError, match="distinct"):
        ext.MetalPredictors(tiers)


def test_predict_rejects_mixed_job_before_gpu_access(state):
    item = dict(ext.job(ext.ADDED, state), tier="qwen3-8b")
    engine = SimpleNamespace(models={"qwen3-8b": None})
    with pytest.raises(ValueError, match="Invalid local job"):
        ext.MetalPredictors.predict(engine, item)


def test_frozen_predictor_sources():
    assert ext.digest(ext.evidence.sources()) == ext.SOURCE_DIGEST
