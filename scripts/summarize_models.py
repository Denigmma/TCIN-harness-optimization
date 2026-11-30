"""Build reproducible comparison tables and a figure from verified Kaggle artifacts."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    """Read the structured output from a training or evaluation notebook."""
    return json.loads(path.read_text())


def row_from_receipt(receipt, expected_hashes):
    """Keep only runs matching the published data and full example budget."""
    dest = receipt.parent
    (report,) = dest.rglob("test.json")
    run_dir = report.parent
    run = read(run_dir / "run.json")
    info = read(receipt)
    for filename, checksum in info["sha256"].items():
        with (dest / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Artifact changed after download: {filename}")
    if run["files_sha256"] != expected_hashes and sorted(
        run["files_sha256"].values()
    ) != sorted(expected_hashes.values()):
        raise ValueError("Training data digests differ from the release")
    if run["budget"]["limit"] != 0 or run["split_counts"] != {
        "train": 1704,
        "validation": 92,
        "test": 492,
    }:
        raise ValueError("This report compares full-corpus runs only")
    history = read(run_dir / "history.json")
    test = read(report)
    checkpoint = run_dir / "checkpoint"
    checkpoint_files = {
        str(p.relative_to(checkpoint)): {
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in sorted(checkpoint.rglob("*"))
        if p.is_file()
    }
    stats = {
        "encoder": run["budget"]["encoder"],
        "variant": dest.parent.name,
        "model_variant": run["variant"],
        "kernel": info["kernel"],
        "gpu": run["gpu"],
        "selected_epoch": read(run_dir / "selection.json")["epoch"],
        "epochs": len(history),
        "minutes": sum(h["seconds"] for h in history) / 60,
        "peak_gpu_gib": max(h["peak_gpu_gib"] for h in history),
        "trainable_parameters": run["trainable_parameters"],
        "checkpoint": {
            "directory": str(checkpoint.relative_to(ROOT)),
            "files": checkpoint_files,
            "base_id": run["encoder"]["model_id"],
            "base_revision": run["encoder"]["revision"],
        },
        "test": test,
        "proxy": {},
    }
    for mode in ("once", "repeat"):
        files = list(run_dir.rglob(f"{mode}/summary.json"))
        if files:
            stats["proxy"][mode] = read(files[0])
        elif stats["variant"] == "full" and stats["encoder"] in (
            "harrier-270m",
            "harrier-0.6b",
        ):
            extra = ROOT / "outputs/harrier-policy-evaluation/v1/output"
            path = extra / stats["encoder"] / "proxy" / mode / "summary.json"
            if path.is_file():
                member = read(extra / "members.json")[stats["encoder"]]
                if any(
                    checkpoint_files[name]["sha256"]
                    != member["artifact_sha256"]["checkpoint/" + name]
                    for name in (
                        "model.json",
                        "heads.safetensors",
                        "adapter/adapter_config.json",
                        "adapter/adapter_model.safetensors",
                    )
                ):
                    raise ValueError(
                        "Independent replay used a different trained checkpoint"
                    )
                stats["proxy"][mode] = read(path)
    return stats


def write_chart(rows, path):
    """Plot empirical quality and warm-cache timing for full model variants."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [r for r in rows if r["variant"] == "full"]
    if not selected:
        return
    names = [r["encoder"] for r in selected]
    fig, (quality, speed) = plt.subplots(
        1, 2, figsize=(10.6, 4.2), layout="constrained"
    )
    idx = list(range(len(names)))
    for offset, metric, label, color in (
        (-0.2, "strategy_accuracy", "Strategy", "#235b46"),
        (0.2, "joint_accuracy", "Strategy and tool", "#779ab1"),
    ):
        quality.bar(
            [i + offset for i in idx],
            [r["test"][metric] for r in selected],
            width=0.38,
            label=label,
            color=color,
        )
    quality.set_ylabel("Fraction correct on 492 held-out states")
    quality.set_ylim(0, 1.08)
    quality.legend(frameon=False)
    speed.plot(
        idx,
        [r["test"]["latency_p50_ms"] for r in selected],
        "o-",
        label="p50",
        color="#235b46",
    )
    speed.plot(
        idx,
        [r["test"]["latency_p95_ms"] for r in selected],
        "s--",
        label="p95",
        color="#ba6136",
    )
    speed.set_ylabel("Per-state advisor forward, ms")
    speed.set_ylim(bottom=0)
    speed.legend(frameon=False)
    for ax in (quality, speed):
        ax.set_xticks(idx, names, rotation=20)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    """Write portable results without including raw weights or participant data."""
    registry = read(ROOT / "configs/encoders.json")
    expected = read(ROOT / "data/release-v2.json")["records_sha256"]
    rows = []
    for tier in registry:
        receipts = (ROOT / "outputs" / tier).glob("*/v*/provenance.json")
        by_variant = {}
        for receipt in receipts:
            version = int(receipt.parent.name[1:])
            variant = receipt.parent.parent.name
            if variant not in by_variant or version > by_variant[variant][0]:
                by_variant[variant] = (version, receipt)
        for variant in sorted(by_variant, key=lambda name: (name != "full", name)):
            rows.append(row_from_receipt(by_variant[variant][1], expected))
    if not rows:
        raise SystemExit("No validated runs to summarize")
    out = ROOT / "testing/bench/results"
    (out / "trained-summary.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    write_chart(rows, ROOT / "docs/training-comparison.png")
    lines = [
        "# Measured Kaggle training results",
        "",
        (
            "The test split contains 444 constructed retail states and 48 service simulator states. "
            "It evaluates supervision and tool ranking. Each run selects its checkpoint on validation loss. "
            "The GPU time below sums epoch training and validation; download, final evaluation and notebook start-up are additional."
        ),
        "",
        "| Encoder | Variant | Epoch | Strategy accuracy | Joint accuracy | MRR | Recall@3 | Effect MAE | p50 / p95 ms | Peak GiB | Epoch total, min |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        t = r["test"]
        slug, version = r["kernel"].rsplit("/", 1)
        mae = f"{t['effect_mae']:.3f}" if t["effect_mae"] is not None else "n/a"
        lines.append(
            f"| [{r['encoder']}](https://www.kaggle.com/code/{slug}/versions/{version}) "
            f"| {r['variant']} | {r['selected_epoch']}/{r['epochs']} | {t['strategy_accuracy']:.3f} "
            f"| {t['joint_accuracy']:.3f} | {t['tool_mrr']:.3f} | {t['tool_recall_at_3']:.3f} "
            f"| {mae} | {t['latency_p50_ms']:.1f} / {t['latency_p95_ms']:.1f} "
            f"| {r['peak_gpu_gib']:.2f} | {r['minutes']:.1f} |"
        )
    lines += [
        "",
        "![TCIN held-out quality and latency](training-comparison.png)",
        "",
        (
            "Latency is a GPU-synchronized encoder/heads measurement for one state with the schema cache in its actual state. "
            "The harness and actor add their own latency. Machine-readable metrics include per-aspect error, calibration and pairwise accuracy. "
            "Feedback utility is measured separately from matching supervised labels. [Metrics](../testing/bench/results/trained-summary.json)"
        ),
        "",
    ]
    (ROOT / "docs/training-results.md").write_text("\n".join(lines))
    print("Compared", len(rows), "validated runs.")


if __name__ == "__main__":
    main()
