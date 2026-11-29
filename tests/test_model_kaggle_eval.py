"""Check two-source checkpoint identification before compute quota is spent."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from tcin_model.kaggle_eval import TIERS, data_mount, find_checkpoints


def make_bundle(parent, tier, spec, hashes):
    """Write tiny inert files with the run layout used by actual training notebooks."""
    run = parent / ("tcin-" + tier.replace(".", "-")) / "output" / tier / "full"
    root = run / "checkpoint"
    (root / "adapter").mkdir(parents=True)
    for path in (
        "heads.safetensors",
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
    ):
        (root / path).write_text("fixture")
    (root / "model.json").write_text(json.dumps({"encoder": spec, "format": 1}))
    (run / "selection.json").write_text('{"epoch": 2}')
    (run / "test.json").write_text("{}")
    (run / "run.json").write_text(
        json.dumps(
            {
                "variant": "full",
                "encoder": spec,
                "budget": {"limit": 0},
                "seed": 1,
                "gpu": "fixture",
                "files_sha256": hashes,
                "split_counts": {},
            }
        )
    )
    return root


def test_exact_kernel_and_checkpoint_identity(tmp_path):
    """Ignore an attached ablation and reject an encoder-revision mismatch."""
    cfg = {
        tier: {"model_id": tier + "-hf", "revision": tier + "-sha"} for tier in TIERS
    }
    hashes = {"service-world/annotated/records.jsonl": "1"}
    states = {}
    for tier in TIERS:
        states[tier] = make_bundle(
            tmp_path, tier, {**cfg[tier], "variant": "full"}, hashes
        )
    make_bundle(
        tmp_path,
        "harrier-270m-parallel",
        {**cfg[TIERS[0]], "variant": "parallel"},
        hashes,
    )
    results = find_checkpoints(
        tmp_path, cfg, {"kaggle/input/mount/" + p: v for p, v in hashes.items()}
    )
    assert set(results) == set(TIERS)
    assert all(meta["selected_epoch"] == 2 for _, meta in results.values())
    manifest = states[TIERS[0]] / "model.json"
    spec = json.loads(manifest.read_text())
    spec["encoder"]["revision"] = "other"
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="exactly one"):
        find_checkpoints(tmp_path, cfg, hashes)


def test_source_zip_shapes(tmp_path):
    """Handle Kaggle archives both with and without a top-level source directory."""
    input_root = tmp_path / "kaggle/input"
    input_root.mkdir(parents=True)
    with ZipFile(input_root / "service-world.zip", "w") as archive:
        archive.writestr("service-world/original/branch-runs.jsonl", "{}")
    with ZipFile(input_root / "tau-retail.zip", "w") as archive:
        archive.writestr("annotated/records.jsonl", "{}")
    root = data_mount(input_root, tmp_path / "extracted")
    assert data_mount(root, Path("unused")) == root
