"""Measure learned ranking when a held-out catalogue grows with explicitly disjoint APIs."""

import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from tcin_model.data import NO_TOOL, describe_tools, load_records
from tcin_model.kaggle_eval import data_mount, find_checkpoints, normalize_hashes
from tcin_model.report import descending
from testing.bench.cpu_inference import hardware, percentile, write_json

TIER = "harrier-270m"
SIZES = ("base", 16, 32, 64)
SEEDS = (41, 127)
SCOPES = ("museum_archive", "training_sandbox", "finance_lab", "demo_portal")
NEAR = {
    "inspect_offer": (
        "Read feature and price details for a historical offer",
        "offer_ref",
    ),
    "lookup_profile": (
        "Find a historical profile by internal identifier",
        "profile_ref",
    ),
    "get_order_details": ("Read a specimen order and its status", "order_ref"),
    "list_reservations": (
        "List archived bookings associated with a specimen account",
        "account_ref",
    ),
    "cancel_reservation": ("Cancel a simulated reservation", "booking_ref"),
    "get_exchange_policy": (
        "Read past exchange terms for an internal programme",
        "programme_ref",
    ),
    "lookup_payment": ("Look up a demonstration payment method", "payment_ref"),
    "search_inventory": (
        "Search availability records in a historical inventory",
        "inventory_ref",
    ),
}
FAR = {
    "calibrate_sensor": (
        "Calculate a calibration coefficient for a sensor",
        "sensor_ref",
    ),
    "measure_humidity": ("Read a humidity measurement from a station", "station_ref"),
    "render_mesh": ("Render an indexed three-dimensional mesh", "mesh_ref"),
    "read_tide_table": ("Read an archived tide forecast for a port", "port_ref"),
    "inspect_audio": ("Read an audio spectrum summary", "recording_ref"),
    "align_image": ("Estimate alignment of a sample image", "image_ref"),
    "find_constellation": ("Retrieve a constellation map", "chart_ref"),
    "convert_palette": ("Convert a stored colour palette", "palette_ref"),
}


def fingerprint(text):
    """Compute a stable string digest for repeatable IDs and schema ordering."""
    return hashlib.sha256(text.encode()).hexdigest()


def pool():
    """Build near and far tools confined to registries which hold no evaluated records."""
    groups = {}
    for kind, operations in [("near", NEAR), ("far", FAR)]:
        groups[kind] = []
        for scope in SCOPES:
            for verb, (action, field) in operations.items():
                groups[kind].append(
                    {
                        "name": f"{scope}_{verb}",
                        "description": f"{action} in the {scope.replace('_', ' ')} registry only. "
                        "This isolated archive has no access to retail accounts or the live service catalogue.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                field: {
                                    "type": "string",
                                    "description": f"Identifier issued by {scope} only.",
                                }
                            },
                            "required": [field],
                            "additionalProperties": False,
                        },
                    }
                )
    return groups


def catalogue(row, size, seed, candidates):
    """Create balanced nested decoys and leave the order of retained schemas invariant across tiers."""
    native = list(row["tools"])
    size = len(native) if size == "base" else size
    groups = [[x for x in candidates[k]] for k in ("near", "far")]
    for i, group in enumerate(groups):
        random.Random(f"catalogue-v1/{row['id']}/{seed}/pool/{i}").shuffle(group)
    ordered = [x for pair in zip(*groups, strict=True) for x in pair]
    if size < len(native) or size > len(native) + len(ordered):
        raise ValueError("Requested tier is outside this catalogue's support")
    names = [t["name"] for t in native + ordered]
    if len(set(names)) != len(names) or NO_TOOL in names:
        raise ValueError("Schema name collision")
    tools = native + ordered[: size - len(native)]
    return sorted(
        tools,
        key=lambda t: fingerprint(f"catalogue-v1/{row['id']}/{seed}/order/{t['name']}"),
    )


def select_panel(groups, pinned):
    """Combine frozen deployment IDs with every held-out no-tool positive case."""
    lookup = {row["id"]: row for row in groups["test"]}
    missing = sorted(
        key
        for key, r in lookup.items()
        if not r["positive_tools"] and key not in pinned["audit_ids"]
    )
    ids = pinned["audit_ids"] + missing
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate held-out ID")
    return [lookup[key] for key in ids]


def item(row, size, seed, tools, prediction, latency_ms):
    """Score multi-positive retrieval conditional on the gold strategy and the deployed top choice."""
    native = {t["name"] for t in row["tools"]}
    gold = set(row["positive_tools"] or [NO_TOOL])
    order = descending(prediction["tools"][row["strategy"]])
    allowed = native | {NO_TOOL}
    task = (
        row["id"].rsplit("-s", 1)[0]
        if row["source"].startswith("service-world/")
        else fingerprint(row["context"].rsplit("\n", 1)[0])[:20]
    )
    return {
        "id": row["id"],
        "request": task,
        "family": row["family"],
        "source": row["source"],
        "tier": str(size),
        "available": len(tools),
        "seed": seed,
        "gold_strategy": row["strategy"],
        "gold_tools": sorted(gold),
        "gold_type": "NO_TOOL" if gold == {NO_TOOL} else "API",
        "r1": float(order[0] in gold),
        "mrr": 1 / (1 + min(order.index(n) for n in gold)),
        "r3": len(set(order[:3]) & gold) / len(gold),
        "rank1": order[0],
        "rank1_distractor": order[0] not in allowed,
        "selected_tool": prediction["tool"],
        "selected_distractor": prediction["tool"] not in allowed,
        "intervene": prediction["intervene"],
        "catalogue_sha256": fingerprint(json.dumps([t["name"] for t in tools])),
        "warm_ms": latency_ms,
    }


def aggregate(rows):
    """Aggregate paired permutations within one named source and gold subgroup."""
    return {
        "n_states": len({x["id"] for x in rows}),
        "n_requests": len({x["request"] for x in rows}),
        "families": len({x["family"] for x in rows}),
        "passes": len(rows),
        **{
            k: fmean(x[k] for x in rows)
            for k in ["r1", "mrr", "r3", "rank1_distractor", "selected_distractor"]
        },
        "warm_p50_ms": percentile([x["warm_ms"] for x in rows], 0.5),
        "warm_p95_ms": percentile([x["warm_ms"] for x in rows], 0.95),
    }


def grouped(rows):
    """Provide the complete source, target-type and tier comparison."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["source"], r["gold_type"], r["tier"]].append(r)
    return [
        {"source": s, "gold_type": k, "tier": t, **aggregate(g)}
        for (s, k, t), g in groups.items()
    ]


def run(project, output):
    """Run paired warm-cache inference from the verified 270M checkpoint on Kaggle CPU."""
    import torch

    from tcin_model.predict import Predictor

    if torch.cuda.is_available() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Run the full stress test on Kaggle CPU")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    inputs = Path("/kaggle/input")
    data = data_mount(inputs, Path("/kaggle/temp/catalogue-data"))
    groups, hashes = load_records(data)
    pinned = json.loads(
        (project / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    if normalize_hashes(hashes) != pinned["data_sha256"]:
        raise ValueError("Data revision mismatch")
    config = json.loads((project / "configs/encoders.json").read_text())
    directory, info = find_checkpoints(inputs, config, hashes, tiers=(TIER,))[TIER]
    for p, sha in pinned["checkpoint_sha256"][TIER].items():
        if info["artifact_sha256"]["checkpoint/" + p] != sha:
            raise ValueError("Trained checkpoint hash mismatch")
    model = Predictor.from_checkpoint(directory, device="cpu")
    panel = select_panel(groups, pinned)
    candidates = pool()
    decoys = {s["name"] for c in candidates.values() for s in c}
    known = {
        s["name"] for split in groups.values() for row in split for s in row["tools"]
    }
    if decoys & known:
        raise ValueError(
            "One of the distractor schemas was already present in the corpus"
        )
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(panel, 1):
        for seed in SEEDS:
            tiers = list(SIZES)
            random.Random(f"catalogue-v1/timing/{r['id']}/{seed}").shuffle(tiers)
            for size in tiers:
                tools = catalogue(r, size, seed, candidates)
                record = {"context": r["context"], "tools": tools}
                # Prime the complete catalogue outside the timed region. Never cache context scores.
                model.predict(record)
                canonical = describe_tools(record)[1]
                if not all(schema in model.model.tool_cache for schema in canonical):
                    raise ValueError("Schema cache was not warm")
                start = time.perf_counter_ns()
                pred = model.predict(record)
                ms = (time.perf_counter_ns() - start) / 1e6
                rows.append(item(r, size, seed, tools, pred, ms))
        print(f"Scored {i}/{len(panel)} states", flush=True)
    results = grouped(rows)
    with (output / "predictions.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(
        output / "report.json",
        {
            "groups": results,
            "states": len(panel),
            "requests": len({r["request"] for r in rows}),
            "ids": [r["id"] for r in panel],
            "hardware": hardware(torch),
            "seeds": SEEDS,
            "sizes": SIZES,
            "schema_pool_sha256": fingerprint(json.dumps(candidates, sort_keys=True)),
            "base_revision": config[TIER]["revision"],
            "checkpoint_sha256": pinned["checkpoint_sha256"][TIER],
            "data_sha256": pinned["data_sha256"],
        },
    )
    return results
