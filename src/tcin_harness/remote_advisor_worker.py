"""Finite Kaggle inference on immutable weights and allowlisted Workbench records."""

import time
from pathlib import Path

from .remote_advisor import canonical, request, verify_weights
from .remote_advisor_crypto import FILE_TRANSPORT, digest, sign_packet


class LoadedAdvisors:
    """Load each required released model once per bounded worker session."""

    def __init__(self, models):
        self.models = models
        self.loaded = {}

    def predictor(self, tier):
        import hashlib

        import torch

        from tcin_model.predict import Predictor

        if tier in self.loaded:
            return self.loaded[tier]
        if not torch.cuda.is_available():
            raise RuntimeError("The research worker requires a Kaggle GPU")
        cfg = self.models[tier]
        slug = cfg["kernel"].split("/")[1]
        paths = [
            p.parent
            for p in Path("/kaggle/input").rglob("checkpoint/model.json")
            if slug in p.parts
        ]
        valid = [
            p
            for p in paths
            if all(
                (p / k).is_file()
                and hashlib.sha256((p / k).read_bytes()).hexdigest() == v
                for k, v in cfg["files"].items()
            )
        ]
        if len(valid) != 1:
            raise RuntimeError("Expected exactly one pinned checkpoint")
        device = (
            "cuda:1"
            if tier == "qwen3-8b" and torch.cuda.device_count() > 1
            else "cuda:0"
        )
        self.loaded[tier] = Predictor.from_checkpoint(valid[0], device=device)
        return self.loaded[tier]

    def evaluate(self, items):
        """Use native single-state arithmetic while sharing weights and schema caches across the wave."""
        import torch

        answers = []
        for item in items:
            if request(item["tier"], item["record"]) != item:
                raise ValueError("Invalid input digest")
            predictor = self.predictor(item["tier"])
            device = predictor.model.device
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            value = predictor.predict(item["record"])
            torch.cuda.synchronize(device)
            answers.append(
                {
                    "id": item["id"],
                    "value": value,
                    "gpu_seconds": time.perf_counter() - start,
                    "gpu": torch.cuda.get_device_name(device),
                }
            )
        return answers


def run(cfg, output=Path("/kaggle/working/remote-advisor.json")):
    """Score two probe pairs, then the sealed natural batch. Only the final file leaves Kaggle."""
    start = time.monotonic()
    if cfg["mode"] != "batch" or cfg["transport"] != FILE_TRANSPORT:
        raise ValueError("Only immutable private file packets are supported")
    weights = {tier: model["files"] for tier, model in cfg["models"].items()}
    verify_weights(weights)
    items = cfg["items"]
    ids = [item["id"] for item in items]
    if (
        cfg["probe_ids"] != [ids[:2], ids[2:4]]
        or len(set(ids)) != len(ids)
        or len(ids) < 4
    ):
        raise ValueError(
            "Expected two ordered distinct probe pairs before ordinary states"
        )
    env = LoadedAdvisors(cfg["models"])
    answers = []
    for offset in (0, 2):
        pair = items[offset : offset + 2]
        if {item["tier"] for item in pair} != set(weights) or pair[0]["record"] != pair[
            1
        ]["record"]:
            raise ValueError(
                "A probe must exercise both registered checkpoints on the same state"
            )
        answers.extend(env.evaluate(pair))
        print(f"Checked {len(answers)} private probe predictions", flush=True)
    probe_wall = time.monotonic() - start
    for offset in range(4, len(items), 16):
        answers.extend(env.evaluate(items[offset : offset + 16]))
        print(
            f"Scored {len(answers) - 4} of {len(items) - 4} ordinary states", flush=True
        )
    packet = sign_packet(
        {
            "session": cfg["session"],
            "protocol": cfg["protocol"],
            "mode": "batch",
            "transport": FILE_TRANSPORT,
            "predictor_source": cfg["predictor_source"],
            "sha256": weights,
            "input_sha256": digest(items),
            "probe_ids": cfg["probe_ids"],
            "probe_wall_seconds": probe_wall,
            "wall_seconds": time.monotonic() - start,
            "completed": len(answers),
            "outputs": answers,
        }
    )
    output.write_text(canonical(packet))
    print(f"Saved {len(answers)} predictions in the private version output", flush=True)
