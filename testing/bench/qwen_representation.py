"""Measure geometry of the original and context-adapted Qwen 8B with frozen tool vectors."""

import json
from pathlib import Path

import numpy as np

from testing.bench.qwen_capacity import (
    checksum,
    constraints,
    external,
    held_indices,
    metrics,
    read,
)

TIER = "qwen3-8b"
VIEWS = ("short", "middle", "middle_1024")
METHODS = ("original", "adapted")


def panel(project):
    """Reuse the frozen call-only slice and the requested three placements without resampling."""
    return [r for r in external(project) if r["gold"]] + [
        r for r in constraints() if r["view"] in VIEWS
    ]


def normalize(x):
    """Normalize after upcasting for stable small-distance and independent CPU calculations."""
    value = np.asarray(x, dtype=np.float64)
    return value / np.linalg.norm(value, axis=-1, keepdims=True)


def scores(vectors, index):
    """Reconstruct ranks, scores and direct opposing-intent contrasts from stored vectors."""
    x = {name: normalize(vectors[name]) for name in METHODS}
    tools = normalize(vectors["schemas"])
    results = []
    pairs = {}
    for i, r in enumerate(index):
        result = {
            k: r[k] for k in ("id", "source", "group", "gold", "view", "visible_sha256")
        }
        for name in METHODS:
            values = tools[r["schema_indices"]] @ x[name][i]
            mapping = dict(zip(r["names"], values.tolist(), strict=True))
            result[name] = {"scores": mapping, **metrics(mapping, r["gold"])}
        results.append(result)
        if r["view"]:
            pairs.setdefault((r["group"], r["view"]), []).append(i)
    contrast = []
    for (group, view), (a, b) in pairs.items():
        labels = [index[i]["gold"][0] for i in (a, b)]
        record = {
            "group": group,
            "view": view,
            "targets": labels,
            "states": [index[a]["id"], index[b]["id"]],
        }
        for name in METHODS:
            diff = x[name][a] - x[name][b]
            dist = float(np.dot(diff, diff) / 2)
            margins = [
                results[i][name]["scores"][own] - results[i][name]["scores"][other]
                for i, own, other in ((a, *labels), (b, *labels[::-1]))
            ]
            # Each pairing uses its two specified tools, and exact ties receive half credit.
            assignment = sum(margins)
            record[name] = {
                "cosine_distance": dist,
                "pair_margin": assignment,
                "correct_pair_assignment": float(assignment > 0)
                + 0.5 * (assignment == 0),
                "both_two_choice_correct": bool(min(margins) > 0),
                "single_two_choice_credit": sum(
                    float(v > 0) + 0.5 * (v == 0) for v in margins
                )
                / 2,
                "target_distractor_margins": margins,
            }
        contrast.append(record)
    return results, contrast


def run(project, output):
    """Persist individual 8B representations on Kaggle GPU, with two context passes per batch."""
    import torch

    from tcin_model.data import describe_tools
    from tcin_model.encoder import QUERY
    from tcin_model.predict import Predictor

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("The frozen 8B probe requires Kaggle GPU")
    plan = read(project / "testing/bench/manifests/qwen-capacity-v1.json")
    inputs = panel(project)
    candidates = [
        p.parent
        for p in Path("/kaggle/input").rglob("checkpoint/model.json")
        if "tcin-qwen3-8b" in p.parts and read(p)["encoder"]["variant"] == "full"
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one released full 8B checkpoint: {candidates}")
    ckpt = candidates[0]
    for k, h in plan["weights_sha256"][TIER].items():
        if checksum((ckpt / k).read_bytes()) != h:
            raise ValueError("Frozen weights differ from pinned v1 study")
    model = Predictor.from_checkpoint(ckpt, device="cuda:0").model
    index = []
    schemas = {}
    for r in inputs:
        names, texts = describe_tools(r)
        indices = [schemas.setdefault(t, len(schemas)) for t in texts]
        limit = 1024 if r.get("view") == "middle_1024" else 384
        ids = model.tokenizer(QUERY + r["context"], verbose=False)["input_ids"]
        index.append(
            {
                **{k: r[k] for k in ("id", "source", "group", "gold")},
                "view": r.get("view"),
                "limit": limit,
                "visible_sha256": checksum(json.dumps(held_indices(ids, limit))),
                "names": names[:-1],
                "schema_indices": indices,
            }
        )
    vec = {}
    print(
        f"Encoding {len(schemas)} frozen schemas and {len(index)} paired context representations",
        flush=True,
    )
    with torch.inference_mode():
        vec["schemas"] = model.tool_vectors(list(schemas)).float().cpu().numpy()
        for name in METHODS:
            items = []
            for row, meta in zip(inputs, index, strict=True):
                text = [QUERY + row["context"]]
                if name == "original":
                    with model.backbone.disable_adapter():
                        y = model.embed(text, meta["limit"])
                else:
                    y = model.embed(text, meta["limit"])
                items.append(y.squeeze(0).float().cpu().numpy())
            vec[name] = np.stack(items)
            print(f"Finished {name}: {vec[name].shape}", flush=True)
    np.savez_compressed(output / "vectors.npz", **vec)
    (output / "index.json").write_text(json.dumps(index, indent=2))
    predictions, pairs = scores(vec, index)
    (output / "ranks.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in predictions)
    )
    (output / "pairs.json").write_text(json.dumps(pairs, indent=2))
    run = {
        "tier": TIER,
        "checkpoint_sha256": plan["weights_sha256"][TIER],
        "gpu": torch.cuda.get_device_name(0),
        "contexts": len(inputs),
        "schemas": len(schemas),
        "context_representation_width": vec["adapted"].shape[1],
        "schema_sha256": [checksum(s) for s in schemas],
    }
    (output / "run.json").write_text(json.dumps(run, indent=2))
    return predictions, pairs
