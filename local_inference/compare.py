"""Compare like-for-like predictions. Never write a result to the study queue."""

import argparse
import math
import statistics
from pathlib import Path

from local_inference.prepare import ART, HOME, read, require, save, sha
from scripts.remote_advisor_verify import verify_states
from tcin_harness.remote_advisor import TIERS
from tcin_harness.remote_advisor_crypto import digest


def times(values):
    """Use the nearest rank for the empirical 95th percentile."""
    return {
        "sum": sum(values),
        "median": statistics.median(values),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


def coordinates(mapping):
    """Align dynamic tool sets by key, never by serialization order."""
    flat = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            flat.update(
                {(key, *path): number for path, number in coordinates(value).items()}
            )
        else:
            require(
                isinstance(value, (float, int)) and math.isfinite(value),
                "Invalid score",
            )
            flat[(key,)] = value
    return flat


def agreement(pairs):
    """Separate matching silent states from exact matches on visible hints."""
    active = [(a, b) for a, b in pairs if a["intervene"] or b["intervene"]]
    fields = ("strategy", "tool", "intervene", "feedback")
    matches = {k: sum(a[k] == b[k] for a, b in pairs) for k in fields}
    deviations = {}
    for field in ("aspects", "strategies", "tools", "conditional_effects"):
        errors = []
        for a, b in pairs:
            av, bv = coordinates(a[field]), coordinates(b[field])
            require(av.keys() == bv.keys(), "Score dimensions changed")
            errors.extend(abs(av[k] - bv[k]) for k in av)
        deviations[field] = {"mae": statistics.mean(errors), "max_abs": max(errors)}
    return {
        "n": len(pairs),
        "matches": matches,
        "both_silent": len(pairs) - len(active),
        "either_active": len(active),
        "same_visible_text": sum(a["feedback"] == b["feedback"] for a, b in active),
        "same_visible_action": sum(
            a["intervene"] == b["intervene"]
            and a["strategy"] == b["strategy"]
            and a["tool"] == b["tool"]
            for a, b in active
        ),
        "signed_reference_hints": sum(b["intervene"] for a, b in pairs),
        "numeric": deviations,
    }


def summarize(run, tier, version):
    """Verify local order and any available signed CUDA archive before pairing."""
    require(run not in ("", ".", "..") and Path(run).name == run, "Invalid local run")
    folder = HOME / "results" / run / tier
    source = ART / "packets" / str(version)
    manifest = read(source / "packet-manifest.json")
    items = read(source / "inputs.json")["items"]
    runtime = read(folder / "runtime.json")
    predictions = read(folder / str(version) / "predictions.json")
    require(
        predictions["session"] == manifest["session"]
        and predictions["tier"] == runtime["tier"] == tier,
        "Wrong session or tier",
    )
    require(
        predictions["input_sha256"] == digest(items) == manifest["input_sha256"],
        "Different inputs",
    )
    expected = [(i, r["id"], i < 4) for i, r in enumerate(items) if r["tier"] == tier]
    outputs = predictions["outputs"]
    require(
        [(r["index"], r["id"], r["probe"]) for r in outputs] == expected,
        "Incomplete replay",
    )
    for r in outputs:
        require(
            read(folder / str(version) / f"{r['index']:03d}.json") == r,
            "Changed prediction",
        )
        require(
            r["value"]["intervene"] == bool(r["value"]["feedback"]), "Inconsistent gate"
        )
        require(
            math.isfinite(r["seconds"]) and r["seconds"] > 0, "Invalid elapsed time"
        )
    ref = source / "remote-advisor.json"
    reference = None
    if ref.is_file():
        ctrl = read(source / "controller.json")
        require(sha(ref) == ctrl["terminal_receipt_sha256"], "Different receipt")
        reference = read(ref)
        verify_states(items, reference, manifest)
    summary = {
        "version": version,
        "tier": tier,
        "run": run,
        "precision": runtime["precision"],
        "nf4": bool(runtime["nf4"]),
        "load_seconds": runtime["load_seconds"],
        "verification_seconds": runtime["preparation_seconds"],
        "wall_seconds": predictions["elapsed_seconds"],
        "max_sampled_driver_bytes": max(
            r["memory"]["mps_driver_bytes"] for r in outputs
        ),
        "reference_available": reference is not None,
    }
    differences = []
    for probe, label in ((False, "ordinary"), (True, "probes")):
        group = [r for r in outputs if r["probe"] == probe]
        if not group:
            continue
        stats = {
            "n": len(group),
            "local_hints": sum(r["value"]["intervene"] for r in group),
            "local_seconds": times([r["seconds"] for r in group]),
        }
        if reference:
            aligned = [reference["outputs"][r["index"]] for r in group]
            require(
                [a["id"] for a in aligned] == [r["id"] for r in group],
                "Reference order mismatch",
            )
            stats["cuda_seconds"] = times([a["gpu_seconds"] for a in aligned])
            stats["agreement"] = agreement(
                [(r["value"], a["value"]) for r, a in zip(group, aligned, strict=True)]
            )
            for r, a in zip(group, aligned, strict=True):
                changed = [
                    k
                    for k in ("strategy", "tool", "intervene", "feedback")
                    if r["value"][k] != a["value"][k]
                ]
                if changed:
                    differences.append(
                        {
                            "index": r["index"],
                            "id": r["id"],
                            "probe": probe,
                            "changed": changed,
                        }
                    )
        summary[label] = stats
    save(folder / str(version) / "differences.json", differences if reference else None)
    save(folder / str(version) / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("versions", type=int, nargs="+")
    args = parser.parse_args()
    for v in args.versions:
        s = summarize(args.name, args.tier, v)
        row = s.get("ordinary", {})
        print(
            v,
            args.tier,
            row.get("n"),
            row.get("local_seconds"),
            row.get("agreement", {}).get("matches"),
        )


if __name__ == "__main__":
    main()
