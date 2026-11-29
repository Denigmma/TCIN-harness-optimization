"""Collect only CPU audit measurements and the executed notebook, then verify them."""

import argparse
import hashlib
import json
import math
import shutil
import statistics
from collections import Counter
from pathlib import Path

from tcin_model.data import ASPECTS, STRATEGIES

ROOT = Path(__file__).resolve().parents[1]
JOB = "denismuradyan/tcin-harrier-cpu-inference"
TIERS = ("harrier-270m", "harrier-0.6b")
PATTERN = r"(^|/)(manifest\.json|cpu-latency\.png|cpu-inference-executed\.ipynb|harrier-(270m|0\.6b)/(predictions\.jsonl|summary\.json|native-smoke\.json))$"


def load(path):
    """Read the downloaded UTF-8 artifact."""
    return json.loads(path.read_text())


def fetch(version, destination):
    """Download the small result allowlist from the exact completed Kaggle version."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    from kaggle import api

    ref = f"{JOB}/{version}"
    status = str(api.kernels_status(ref).status).split(".")[-1]
    if status != "COMPLETE":
        raise ValueError(f"{ref} has status {status}")
    token = None
    while True:
        _, token = api.kernels_output(
            ref,
            path=str(destination),
            file_pattern=PATTERN,
            force=True,
            quiet=True,
            page_size=100,
            page_token=token,
        )
        if not token:
            break


def verify(root):
    """Recompute percentiles from matched state IDs and check the trained artifacts."""
    expected = load(ROOT / "testing/bench/manifests/cpu-harrier-v1.json")
    if load(root / "manifest.json") != expected:
        raise ValueError("Executed state panel or trained checkpoint manifest differs")
    results = {}
    traces = {}
    for tier in TIERS:
        summary = load(root / tier / "summary.json")
        entries = [
            json.loads(s)
            for s in (root / tier / "predictions.jsonl").read_text().splitlines()
        ]
        if [e["id"] for e in entries] != expected["audit_ids"] or len(entries) != 32:
            raise ValueError("State IDs or row ordering differs")
        if Counter(e["source"] for e in entries) != Counter(
            {"tau-retail-train": 16, "service-world/proxy-v2": 16}
        ):
            raise ValueError("Unexpected audit source mix")
        if summary["checkpoint_sha256"] != expected["checkpoint_sha256"][tier]:
            raise ValueError("Trained checkpoint digest mismatch")
        if (
            summary["hardware"]["torch_threads"],
            summary["hardware"]["torch_interop_threads"],
        ) != (2, 1):
            raise ValueError("Measured thread settings differ")
        if (
            not 0
            < summary["peak_rss_after_load_mib"]
            <= summary["peak_rss_through_audit_mib"]
        ):
            raise ValueError("Invalid process memory measurements")
        for e in entries:
            if (
                set(e["aspects"]) != set(ASPECTS)
                or not all(0 <= v <= 1 for v in e["aspects"].values())
                or e["strategy"] not in STRATEGIES
                or not e["tool"]
                or e["schema_cache_entries"] != e["available_tools"]
                or e["cold_warm_max_aspect_drift"] > 1e-5
            ):
                raise ValueError("Incomplete predictions or schema cache")
        for phase in ("cold", "warm"):
            values = [e["latency_ms"][phase] for e in entries]
            p50 = statistics.median(values)
            p95 = statistics.quantiles(values, n=100, method="inclusive")[94]
            if min(values) <= 0 or any(
                not math.isclose(summary["latency_ms"][phase][p], q)
                for p, q in (("p50", p50), ("p95", p95))
            ):
                raise ValueError("State timings disagree with the summary")
        results[tier] = summary
        traces[tier] = entries
    smoke = load(root / "harrier-270m/native-smoke.json")
    if (
        smoke["actor"] != "offline-scripted"
        or smoke["harness"] != "native"
        or smoke["arms"]["advised"]["advisor_calls"] <= 0
        or smoke["arms"]["control"]["advisor_calls"] != 0
    ):
        raise ValueError("Trained native integration smoke did not run")
    notebook = load(root / "cpu-inference-executed.ipynb")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code" and (
            cell.get("execution_count") is None
            or any(o["output_type"] == "error" for o in cell["outputs"])
        ):
            raise ValueError("CPU notebook did not execute all cells")
    return results, smoke, traces


def publish(root, version):
    """Preserve the exact executed notebook and generate a compact measured report."""
    results, smoke, traces = verify(root)
    saved = ROOT / "testing/bench/results/cpu-inference"
    saved.mkdir(parents=True, exist_ok=True)
    executed = ROOT / f"notebooks/executed/{JOB.split('/')[-1]}-v{version}.ipynb"
    executed.parent.mkdir(exist_ok=True)
    shutil.copyfile(root / "cpu-inference-executed.ipynb", executed)
    if (
        hashlib.sha256(executed.read_bytes()).digest()
        != hashlib.sha256((root / "cpu-inference-executed.ipynb").read_bytes()).digest()
    ):
        raise ValueError("Executed notebook copy differs")
    for tier in TIERS:
        for name in ("summary.json", "predictions.jsonl"):
            shutil.copyfile(root / tier / name, saved / (tier + "-" + name))
    shutil.copyfile(
        root / "harrier-270m/native-smoke.json", saved / "native-smoke.json"
    )
    shutil.copyfile(root / "cpu-latency.png", saved / "latency.png")
    hardware = results[TIERS[0]]["hardware"]
    rows = [
        "# CPU inference on Kaggle",
        "",
        "The two trained full TCIN checkpoints ran on the same frozen 32-state panel in a Kaggle CPU notebook. Each checkpoint ran in a fresh process. The benchmark uses FP32 and a batch size of one.",
        "",
        (
            f"Hardware: {hardware['model']}. Linux {hardware['linux']}, PyTorch {hardware['torch']}. "
            f"The host reported {hardware['logical_cpus']} logical CPUs, with affinity to {hardware['affinity_cpus']} CPUs and cgroup quota/period {hardware['cgroup_cpu_max']}. "
            "The benchmark fixed two Torch intra-op threads and one inter-op thread."
        ),
        "",
        "| Trained checkpoint | Base fetch (s) | Local model load (s) | Cold p50 / p95 (ms) | Warm p50 / p95 (ms) | Process peak RSS (MiB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tier, summary in results.items():
        c, w = summary["latency_ms"]["cold"], summary["latency_ms"]["warm"]
        rows.append(
            f"| {tier} | {summary['backbone_fetch_s']:.1f} | {summary['model_load_s']:.2f} | "
            f"{c['p50']:.1f} / {c['p95']:.1f} | {w['p50']:.1f} / {w['p95']:.1f} | "
            f"{summary['peak_rss_through_audit_mib']:.1f} |"
        )
    rows.extend(
        [
            "",
            "The two sources have different catalogues and input histories. Each row below contains 16 states.",
            "",
            "| Model | Source | Available tools | Cold p50 / p95 (ms) | Warm p50 / p95 (ms) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for tier, entries in traces.items():
        for source in sorted({e["source"] for e in entries}):
            selected = [e for e in entries if e["source"] == source]
            counts = ", ".join(
                str(n) for n in sorted({e["available_tools"] for e in selected})
            )
            distributions = []
            for phase in ("cold", "warm"):
                values = [e["latency_ms"][phase] for e in selected]
                median = statistics.median(values)
                tail = statistics.quantiles(values, n=100, method="inclusive")[94]
                distributions.append(f"{median:.1f} / {tail:.1f}")
            rows.append(
                f"| {tier} | {source} | {counts} | {distributions[0]} | {distributions[1]} |"
            )
    arms = smoke["arms"]
    rows.extend(
        [
            "",
            "![CPU latency by schema-cache condition](../testing/bench/results/cpu-inference/latency.png)",
            "",
            "The panel contains 16 held-out retail states spanning four observation scenarios and 16 Service World states spanning eight tasks. Both models processed the same IDs in the same order. For every state, the cold measurement starts with an empty schema-embedding cache. The warm measurement immediately repeats that state with its populated cache. Context encoding runs on both passes. Timing covers the full predictor call, including tokenization, conditional ranking and feedback assembly. It excludes model download, loading and actor generation.",
            "",
            "Peak RSS is the Linux process high-water mark through the audit, including the Python runtime, base encoder, adapter, heads and temporary tensors. Linux reports ru_maxrss in KiB; the benchmark divides by 1,024 to obtain MiB. Native harness verification runs after the memory measurement. With 32 observations, tail latency describes this sample and its two catalogues. The executed notebook preserves a Transformers tokenizer regex warning raised when loading the pinned base snapshots. The benchmark used the tokenizer files as distributed for these revisions.",
            "",
            (
                f"Runtime integration used the native harness, the offline scripted actor and case {smoke['case_id']}. "
                f"The advised arm executed {arms['advised']['tool_calls']} tool calls and {arms['advised']['advisor_calls']} trained predictor calls, emitting {arms['advised']['feedback_messages']} hints. "
                f"The control made {arms['control']['tool_calls']} tool calls and {arms['control']['advisor_calls']} predictor calls. The outcome checker recorded control={arms['control']['outcome']['success']} and advised={arms['advised']['outcome']['success']}."
            ),
            "",
            f"[Kaggle run, version {version}](https://www.kaggle.com/code/{JOB}) · [Executed notebook](../{executed.relative_to(ROOT).as_posix()}) · [Frozen states and checkpoint digests](../testing/bench/manifests/cpu-harrier-v1.json) · [Per-state predictions and measurements](../testing/bench/results/cpu-inference/) · [Native smoke](../testing/bench/results/cpu-inference/native-smoke.json)",
            "",
            "To regenerate the notebook bundle, run `.venv/bin/python scripts/prepare_cpu_inference.py`. To verify the downloaded results and rebuild this report, run `.venv/bin/python scripts/collect_cpu_inference.py --version "
            + str(version)
            + " --local-only`.",
        ]
    )
    (ROOT / "docs/cpu-inference.md").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    directory = ROOT / "outputs/cpu-inference" / f"v{args.version}"
    if not args.local_only:
        fetch(args.version, directory)
    publish(directory / "output", args.version)
