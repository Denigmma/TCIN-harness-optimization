"""Verified local TCIN serving for the expanded Workbench panel.

This loader leaves the original two-tier queue, signed receipts and source
pins intact. A caller owns durable storage and decides when to reuse a state.
No provider configuration or API credentials are needed.
"""

import argparse
import os
import platform
import statistics
import time
from importlib.metadata import version
from pathlib import Path
from threading import Lock

from local_inference import evidence
from local_inference.prepare import (
    ART,
    HOME,
    ROOT,
    materialize,
    read,
    require,
    save,
    sha,
)
from tcin_harness.remote_advisor import MODEL_HASH as ORIGINAL_MODELS
from tcin_harness.remote_advisor import PROTOCOL, request
from tcin_harness.remote_advisor_crypto import digest

ADDED = "qwen3-4b"
KERNEL = "denismuradyan/tcin-qwen3-4b/1"
MODEL_HASH = {
    **ORIGINAL_MODELS,
    ADDED: "0ab03902bdf62282f1a42715c054d844c55b23aa24beae05503689372d8a740d",
}
# Hash the decoded inventory so that filesystem enumeration order is irrelevant.
INVENTORY = {
    "harrier-0.6b": "879c71598ecbac76a3def0e2ce13eaa892c4ee33f13675342f75db2f62f4ac51",
    ADDED: "4fc4cb2fb04a352e56633ae94fac86df9b24934e8fb5b25fa13aae4a5d20cfbc",
    "qwen3-8b": "80f73a659d8dc96f5debed42c92ddde8e59f6b84661fc1ebd2c51fcd94209d3b",
}
TIERS = tuple(INVENTORY)
PACKAGES = {
    "torch": "2.15.0",
    "transformers": "4.57.6",
    "peft": "0.17.1",
    "safetensors": "0.8.0",
}
SOURCE_DIGEST = "94b36d15c9d25668bf01f42bf1dfdc5896732f38b998d06e7ffa5a52a6d41b6c"


def job(tier, record):
    """Apply the original panel allowlist and preserve IDs for historical models."""
    require(tier in TIERS, "Unknown local TCIN tier")
    if tier != ADDED:
        return request(tier, record)
    clean = request("qwen3-8b", record)["record"]
    data = {"tier": tier, "record": clean}
    return {"id": digest(dict(data, protocol=PROTOCOL, model=MODEL_HASH[tier])), **data}


def inventory(folder):
    """Hash all files in a private snapshot and reject links or incomplete downloads."""
    require(folder.is_dir() and not folder.is_symlink(), "Missing or linked directory")
    files = {}
    for path in sorted(folder.rglob("*")):
        require(not path.is_symlink(), "Unexpected symbolic link")
        if path.is_file():
            require(not path.name.endswith(".kaggle-partial"), "Incomplete download")
            files[path.relative_to(folder).as_posix()] = sha(path)
    require(files, "Empty snapshot")
    return files


def verify_bundle(tier, root):
    """Verify the entire approved inventory before importing any model weights."""
    require(tier in TIERS, "Unknown tier")
    bundle = read(root / "verified.json")
    require(digest(bundle) == INVENTORY[tier], "Unregistered model inventory")
    for directory, field in (("checkpoint", "files"), ("backbone", "backbone")):
        require(inventory(root / directory) == bundle[field], "Model files changed")
    meta = read(root / "checkpoint/model.json")
    require(
        bundle["files"]["model.json"] == MODEL_HASH[tier]
        and meta["format"] == 1
        and meta["encoder"] == bundle["encoder"],
        "Metadata mismatch",
    )
    return meta


def prepare_four():
    """Compare every fresh Kaggle file to the original training export and pin the model."""
    fresh = ART / "kaggle" / ADDED
    prior = ROOT / "outputs" / ADDED / "full/v1"
    downloaded = inventory(fresh)
    retained = inventory(prior)
    retained.pop("provenance.json")
    require(downloaded == retained, "Kaggle output differs from the original release")
    provenance = read(prior / "provenance.json")
    require(
        provenance["kernel"] == KERNEL
        and all(downloaded[k] == v for k, v in provenance["sha256"].items()),
        "Training provenance mismatch",
    )
    files = inventory(fresh / "output" / ADDED / "full/checkpoint")
    materialize({ADDED: {"kernel": KERNEL, "files": files}})
    verify_bundle(ADDED, ART / "models" / ADDED)
    save(
        ART / "kaggle" / "verified-qwen3-4b.json",
        {
            "kernel": KERNEL,
            "verified_utc_epoch": time.time(),
            "downloaded_file_sha256": downloaded,
            "all_output_files_identical": True,
            "checkpoint_manifest_sha256": digest(files),
            "inventory_sha256": INVENTORY[ADDED],
        },
    )


class MetalPredictors:
    """Load one resident encoder per requested tier and serialize Metal work."""

    def __init__(self, tiers=TIERS):
        tiers = tuple(tiers)
        require(
            tiers and len(set(tiers)) == len(tiers) and set(tiers) <= set(TIERS),
            "Expected distinct registered TCIN tiers",
        )
        require(digest(evidence.sources()) == SOURCE_DIGEST, "Inference code changed")
        require(
            all(version(k) == v for k, v in PACKAGES.items()),
            "Runtime version mismatch",
        )
        for key in (
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY",
        ):
            os.environ[key] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch

        from local_inference.replay import LocalEncoder, Predictor, memory

        require(torch.backends.mps.is_available(), "Apple Metal required")
        self.torch = torch
        self.lock = Lock()
        self.models = {}
        self.runtime = {
            "machine": platform.machine(),
            "macos": platform.mac_ver()[0],
            "python": platform.python_version(),
            "packages": dict(PACKAGES),
            "source_digest": SOURCE_DIGEST,
            "loader_sha256": sha(Path(__file__)),
            "device": "Apple Metal (MPS)",
            "precision": "float16",
            "recommended_mps_bytes": torch.mps.recommended_max_memory(),
            "models": {},
        }
        for tier in tiers:
            root = ART / "models" / tier
            meta = verify_bundle(tier, root)
            spec = meta["encoder"]
            torch.manual_seed(0)
            start = time.perf_counter()
            model = LocalEncoder(root, spec, "float16", spec["quantized"])
            self.models[tier] = Predictor(model, meta["temperatures"])
            torch.mps.synchronize()
            self.runtime["models"][tier] = {
                "load_seconds": time.perf_counter() - start,
                "inventory_sha256": INVENTORY[tier],
                "checkpoint_manifest_sha256": digest(
                    read(root / "verified.json")["files"]
                ),
                "nf4": model.quantization,
                "after_loading": memory(),
            }

    def predict(self, item):
        """Validate the state, time synchronized inference and check its decision."""
        tier = item["tier"]
        require(
            tier in self.models and item == job(tier, item["record"]),
            "Invalid local job",
        )
        with self.lock:
            self.torch.mps.synchronize()
            start = time.perf_counter()
            value = self.models[tier].predict(item["record"])
            self.torch.mps.synchronize()
            seconds = time.perf_counter() - start
        evidence.validate_value(item, value)
        return value, seconds


def smoke(tiers, name):
    """Replay synthetic states twice, including both historical local control probes."""
    require(
        Path(name).name == name and name not in ("", ".", ".."), "Invalid output name"
    )
    output = HOME / "results" / name
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    from local_inference.worker import references

    items, reference = references()
    expected = {i["id"]: i["action_sha256"] for i in reference["items"][:4]}
    records = {digest(i["record"]): i["record"] for i in items}
    engine = MetalPredictors(tiers)
    from local_inference.replay import memory

    save(output / "runtime.json", engine.runtime)
    summaries = {}
    for tier in tiers:
        states = [job(tier, record) for record in records.values()]
        results = []
        first = {}
        controls = 0
        for repeat in range(2):
            for state in states:
                value, seconds = engine.predict(state)
                ident = state["id"]
                fingerprint = evidence.action(value)
                require(
                    first.setdefault(ident, fingerprint) == fingerprint,
                    "Repeated action or rendered feedback changed",
                )
                if not repeat and ident in expected:
                    require(
                        expected[ident] == fingerprint, "Historical control differs"
                    )
                    controls += 1
                results.append(
                    {
                        "id": ident,
                        "repeat": repeat,
                        "seconds": seconds,
                        "value": value,
                        "memory": memory(),
                    }
                )
        require(controls == (0 if tier == ADDED else 2), "Missing control probes")
        save(output / f"{tier}.json", results)
        summaries[tier] = {
            "unique_states": len(states),
            "predictions": len(results),
            "historical_probes_matched": controls,
            "repeat_action_matches": len(states),
            "interventions_first_pass": sum(
                x["value"]["intervene"] for x in results if not x["repeat"]
            ),
            "median_seconds": statistics.median(x["seconds"] for x in results),
            "max_sampled_driver_bytes": max(
                x["memory"]["mps_driver_bytes"] for x in results
            ),
        }
        print(tier, summaries[tier], flush=True)
    save(output / "summary.json", summaries)


def main():
    """Prepare or exercise local snapshots without opening a provider connection."""
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-four", action="store_true")
    action.add_argument("--smoke", metavar="OUTPUT_NAME")
    parser.add_argument("--tiers", nargs="+", choices=TIERS, default=TIERS)
    args = parser.parse_args()
    if args.prepare_four:
        prepare_four()
    else:
        smoke(args.tiers, args.smoke)


if __name__ == "__main__":
    main()
