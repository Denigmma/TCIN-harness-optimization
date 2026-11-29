"""Benchmark two trained TCIN checkpoints on a fixed audit panel inside Kaggle CPU."""

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

from tcin_model.data import load_records
from tcin_model.kaggle_eval import (
    TIERS,
    data_mount,
    find_checkpoints,
    harness_smoke,
    normalize_hashes,
)


def write_json(path, data):
    """Write machine-readable measurements and reject invalid numeric values."""
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def percentile(values, fraction):
    """Linearly interpolate a percentile across sorted observations."""
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low = math.floor(position)
    return values[low] + (values[math.ceil(position)] - values[low]) * (position - low)


def hardware(torch):
    """Record CPU allocation and actual intra- and inter-op parallelism."""
    info = dict(
        line.split(":", 1)
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if ":" in line
    )
    model = next(
        (value.strip() for key, value in info.items() if key.strip() == "model name"),
        platform.machine(),
    )
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {
        "model": model,
        "logical_cpus": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "cgroup_cpu_max": quota.read_text().strip() if quota.is_file() else None,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "linux": platform.release(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
    }


def rss_mib():
    """Linux ru_maxrss is the process high-water mark in KiB."""
    if sys.platform != "linux":
        raise RuntimeError("The memory measurement requires Linux ru_maxrss semantics")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def worker(plan, tier, output):
    """Measure one checkpoint in a fresh process without other loaded models."""
    import torch

    from tcin_model.predict import Predictor

    if torch.cuda.is_available() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("This benchmark requires a Kaggle CPU session")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    os.environ["TCIN_BASE_MODEL_DIR"] = plan[tier]["backbone"]
    start = time.perf_counter()
    predictor = Predictor.from_checkpoint(plan[tier]["checkpoint"], device="cpu")
    model_load_s = time.perf_counter() - start
    if predictor.model.heads.training or predictor.model.backbone.training:
        raise RuntimeError("Head and encoder must both be in evaluation mode")
    rss_after_load = rss_mib()
    destination = output / tier
    destination.mkdir(parents=True, exist_ok=True)
    timings = {"cold": [], "warm": []}
    rows = plan["rows"]
    with (destination / "predictions.jsonl").open("w") as trace:
        for index, row in enumerate(rows, 1):
            predictor.model.tool_cache.clear()
            measured, predictions = {}, {}
            for phase in ("cold", "warm"):
                start = time.perf_counter_ns()
                prediction = predictor.predict(row)
                measured[phase] = (time.perf_counter_ns() - start) / 1e6
                timings[phase].append(measured[phase])
                predictions[phase] = prediction
            cold, warm = predictions["cold"], predictions["warm"]
            matching = all(
                cold[k] == warm[k] for k in ("strategy", "tool", "intervene")
            )
            aspect_drift = max(
                abs(cold["aspects"][k] - v) for k, v in warm["aspects"].items()
            )
            if not matching or aspect_drift > 1e-5:
                raise ValueError("Cold/warm inference changed the state decision")
            entry = {
                "id": row["id"],
                "source": row["source"],
                "strategy": warm["strategy"],
                "tool": warm["tool"],
                "aspects": warm["aspects"],
                "intervene": warm["intervene"],
                "estimated_effect": warm["estimated_effect"],
                "available_tools": len(row["tools"]),
                "schema_cache_entries": len(predictor.model.tool_cache),
                "cold_warm_max_aspect_drift": aspect_drift,
                "latency_ms": measured,
            }
            trace.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            trace.flush()
            if index % 4 == 0:
                print(
                    f"{tier}: {index}/{len(rows)} states, cold {measured['cold']:.1f} ms, warm {measured['warm']:.1f} ms",
                    flush=True,
                )
    peak = rss_mib()
    summary = {
        "hardware": hardware(torch),
        "states": len(rows),
        "batch_size": 1,
        "dtype": "float32",
        "model_load_s": model_load_s,
        "backbone_fetch_s": plan[tier]["fetch_s"],
        "peak_rss_after_load_mib": rss_after_load,
        "peak_rss_through_audit_mib": peak,
        "latency_ms": {
            phase: {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
            for phase, values in timings.items()
        },
        "checkpoint_sha256": plan[tier]["hashes"],
        "base_revision": plan[tier]["revision"],
    }
    if tier == "harrier-270m":
        write_json(destination / "native-smoke.json", harness_smoke(predictor.predict))
    write_json(destination / "summary.json", summary)


def run(project, scratch, output):
    """Resolve and verify pinned inputs, fetch bases and spawn independent measurements."""
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Only run inference in Kaggle")
    from huggingface_hub import snapshot_download

    mounted = Path("/kaggle/input")
    audit = json.loads(
        (project / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    data = data_mount(mounted, scratch / "data")
    split, hashes = load_records(data)
    if normalize_hashes(hashes) != audit["data_sha256"]:
        raise ValueError("Mounted data differs from the audit manifest")
    ids = audit["audit_ids"]
    lookup = {row["id"]: row for row in split["test"]}
    if len(ids) != 32 or len(set(ids)) != 32:
        raise ValueError("Expected exactly 32 distinct test states")
    records = [lookup[k] for k in ids]
    checkpoints = find_checkpoints(
        mounted, json.loads((project / "configs/encoders.json").read_text()), hashes
    )
    plan = {"rows": records}
    for tier in TIERS:
        directory, info = checkpoints[tier]
        encoder = info["manifest"]["encoder"]
        expected = audit["checkpoint_sha256"][tier]
        for name, digest in expected.items():
            if info["artifact_sha256"]["checkpoint/" + name] != digest:
                raise ValueError(f"Unexpected trained artifact: {tier} / {name}")
        start = time.perf_counter()
        backbone = snapshot_download(
            encoder["model_id"],
            revision=encoder["revision"],
            token=False,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.tiktoken",
            ],
            ignore_patterns=["*/*"],
        )
        plan[tier] = {
            "checkpoint": str(directory),
            "hashes": expected,
            "revision": encoder["revision"],
            "backbone": str(backbone),
            "fetch_s": time.perf_counter() - start,
        }
        print(
            f"{tier}: selected epoch {info['selected_epoch']}, backbone ready",
            flush=True,
        )
    scratch.mkdir(parents=True, exist_ok=True)
    plan_path = scratch / "audit-plan.json"
    write_json(plan_path, plan)
    output.mkdir(parents=True, exist_ok=True)
    for tier in TIERS:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "testing.bench.cpu_inference",
                "--worker",
                tier,
                "--plan",
                str(plan_path),
                "--output",
                str(output),
            ],
            check=True,
        )
    write_json(output / "manifest.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument(
        "--scratch", type=Path, default=Path("/kaggle/temp/tcin-cpu-bench-state")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=TIERS)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.plan.read_text()), args.worker, args.output)
    else:
        run(args.project, args.scratch, args.output)
