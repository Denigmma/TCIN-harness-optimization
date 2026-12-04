"""Replay one advisor offline. No dispatcher, network client or paid database is opened."""

import argparse
import os
import platform
import resource
import sys
import time
from collections import OrderedDict
from importlib.metadata import version
from pathlib import Path

for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from local_inference.prepare import ART, HOME, read, require, save, sha
from tcin_harness.remote_advisor import TIERS, request, verify_weights
from tcin_harness.remote_advisor_crypto import digest
from tcin_model.encoder import EncoderModel
from tcin_model.network import TCINHeads
from tcin_model.predict import Predictor


class LocalEncoder(EncoderModel):
    """Keep the original pooling, tool cache and heads with a Metal-compatible loader."""

    def __init__(self, root, spec, precision, nf4):
        self.device = torch.device("mps")
        self.spec = spec
        self.tool_cache = OrderedDict()
        backbone, checkpoint = root / "backbone", root / "checkpoint"
        opts = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(backbone, **opts)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModel.from_pretrained(
            backbone, dtype=getattr(torch, precision), use_safetensors=True, **opts
        )
        base.config.use_cache = False
        self.quantization = None
        if nf4:
            from .nf4 import restore_nf4

            self.quantization = restore_nf4(base)
        base.to(self.device)
        self.backbone = PeftModel.from_pretrained(
            base, str(checkpoint / "adapter"), is_trainable=False, local_files_only=True
        )
        self.heads = TCINHeads(base.config.hidden_size, spec["width"], spec["variant"])
        self.heads.load_state_dict(load_file(str(checkpoint / "heads.safetensors")))
        self.heads.to(self.device)
        self.set_training(False)


def memory():
    """Report sampled device allocation separately from process high-water RSS."""
    return {
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "mps_allocated_bytes": torch.mps.current_allocated_memory(),
        "mps_driver_bytes": torch.mps.driver_allocated_memory(),
    }


def checked_inputs(v, tier, weights):
    folder = ART / "packets" / str(v)
    cfg, manifest = read(folder / "inputs.json"), read(folder / "packet-manifest.json")
    verify_weights({t: m["files"] for t, m in cfg["models"].items()})
    require(cfg["models"][tier]["files"] == weights["files"], "Checkpoint mismatch")
    items = cfg["items"]
    require(digest(items) == manifest["input_sha256"], "Input digest mismatch")
    require([r["id"] for r in items] == manifest["ids"], "Order mismatch")
    require(
        [manifest["ids"][:2], manifest["ids"][2:4]] == manifest["probe_ids"],
        "Probe mismatch",
    )
    require(all(request(r["tier"], r["record"]) == r for r in items), "State changed")
    return manifest, [(i, r) for i, r in enumerate(items) if r["tier"] == tier]


def run(args):
    started = time.perf_counter()
    require(
        sys.platform == "darwin" and torch.backends.mps.is_available(),
        "Apple Metal required",
    )
    require(not args.nf4 or args.tier == "qwen3-8b", "Only Qwen uses NF4")
    require(
        Path(args.name).name == args.name and args.name not in ("", ".", ".."),
        "Invalid run name",
    )
    root = ART / "models" / args.tier
    verified = read(root / "verified.json")
    for folder, mapping in (("checkpoint", "files"), ("backbone", "backbone")):
        for name, h in verified[mapping].items():
            require(
                sha(root / folder / name) == h, "File differs from the verified bundle"
            )
    jobs = {v: checked_inputs(v, args.tier, verified) for v in args.versions}
    meta = read(root / "checkpoint/model.json")
    dest = HOME / "results" / args.name / args.tier
    dest.mkdir(parents=True, exist_ok=False)
    print("Loading", args.tier, args.precision, "nf4", args.nf4, flush=True)
    torch.manual_seed(0)
    load_start = time.perf_counter()
    model = LocalEncoder(root, meta["encoder"], args.precision, args.nf4)
    predictor = Predictor(model, meta["temperatures"])
    torch.mps.synchronize()
    info = {
        "mode": "offline_shadow",
        "tier": args.tier,
        "precision": args.precision,
        "nf4": model.quantization,
        "load_seconds": time.perf_counter() - load_start,
        "preparation_seconds": load_start - started,
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "packages": {
            k: version(k) for k in ("torch", "transformers", "peft", "safetensors")
        },
        "verified_bundle_sha256": sha(root / "verified.json"),
        "recommended_mps_bytes": torch.mps.recommended_max_memory(),
        "implementation_sha256": sha(Path(__file__)),
        "after_loading": memory(),
        "versions": args.versions,
    }
    save(dest / "runtime.json", info)
    print("Loaded in", round(info["load_seconds"], 2), "seconds", memory(), flush=True)
    for v, (manifest, items) in jobs.items():
        model.tool_cache.clear()
        folder = dest / str(v)
        outputs = []
        start = time.perf_counter()
        for i, row in items:
            torch.mps.synchronize()
            t = time.perf_counter()
            prediction = predictor.predict(row["record"])
            torch.mps.synchronize()
            result = {
                "id": row["id"],
                "index": i,
                "probe": i < 4,
                "seconds": time.perf_counter() - t,
                "memory": memory(),
                "value": prediction,
            }
            save(folder / f"{i:03d}.json", result)
            outputs.append(result)
            print(
                "version",
                v,
                "index",
                i,
                "seconds",
                round(result["seconds"], 3),
                flush=True,
            )
        summary = {
            "session": manifest["session"],
            "input_sha256": manifest["input_sha256"],
            "tier": args.tier,
            "elapsed_seconds": time.perf_counter() - start,
            "outputs": outputs,
        }
        save(folder / "predictions.json", summary)
    info.update(total_seconds=time.perf_counter() - started, final=memory())
    save(dest / "runtime.json", info)
    print("Finished", info["total_seconds"], info["final"], flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tier", choices=TIERS, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--precision", choices=("float16", "bfloat16"), default="bfloat16")
    p.add_argument("--nf4", action="store_true")
    p.add_argument("versions", type=int, nargs="+")
    run(p.parse_args())


if __name__ == "__main__":
    main()
