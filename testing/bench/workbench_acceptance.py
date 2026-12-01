"""Verify the frozen workbench CLI with a pinned real Harrier on Kaggle CPU."""

import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

from tcin_harness import workbench
from tcin_model.kaggle_eval import find_checkpoints
from testing.bench.run_v2 import corpus
from testing.bench.v2_grader import grade

FROZEN = {
    "original/cases.jsonl": "9b7db2bafc728def418bf3d2d058271854b10cc4310d31ef569fefa1835b1bcc",
    "annotated/outcomes.jsonl": "764597f44d205f1d9391cd5f0d62a41ecdb36915408f3a74fc2679eeaa9ee401",
}


def read(path):
    """Read an immutable JSON artifact."""
    return json.loads(path.read_text())


def packed(value):
    """Measure the same compact UTF-8 envelope as the actual native actor loop."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def summarize(out, cases, gold, ids, *, encoder=None):
    """Repeat the grader and reconstruct the exact actor input preceding each call."""
    rows = []
    decisions = []
    for arm in sorted(out.glob("arms/*/arm.json")):
        identity = read(arm)
        config = identity.get("identity", identity)
        condition = config["condition"]
        for ident in ids:
            receipt = read(arm.parent / "receipts" / (ident + ".json"))
            case = cases[ident]
            if len(receipt["turns"]) != 2 or receipt["status"] != "completed":
                raise ValueError(f"{condition}/{ident}: incomplete actor")
            history_size = 0
            initial_state = case["world"]
            for turn_no, turn in enumerate(receipt["turns"]):
                metrics = turn["metrics"]
                history = turn["history"]
                schemas = workbench.schemas(initial_state)
                checks = grade(
                    case,
                    gold[ident]["turns"],
                    turn_no,
                    turn["state"],
                    turn["answer"],
                    turn["trace"],
                )
                if checks != turn["grade"] or not checks["success"]:
                    raise ValueError(f"Grader rejected {ident} turn {turn_no + 1}")
                sizes = []
                for idx in range(history_size, len(history)):
                    if history[idx]["role"] != "assistant":
                        continue
                    payload = packed([history[:idx], schemas])
                    item = {
                        "condition": condition,
                        "id": ident,
                        "turn": turn_no + 1,
                        "decision": len(sizes) + 1,
                        "input_bytes": len(payload),
                    }
                    if encoder is not None:
                        item["local_o200k_tokens"] = len(
                            encoder.encode_ordinary(payload.decode())
                        )
                    decisions.append(item)
                    sizes.append(len(payload))
                if (
                    len(sizes) != metrics["model_calls"]
                    or sum(sizes) != metrics["serialized_actor_input_bytes"]
                ):
                    raise ValueError(
                        "Reconstructed prefix differs from native runtime counters"
                    )
                if metrics["cost_usd"] or metrics["billed_cost_calls"]:
                    raise ValueError("Offline actor incurred a charge")
                expected = metrics["tool_calls"] if condition == "checkpoint" else 0
                tools = [t for t in turn["trace"] if t["event"] == "tool"]
                sent = sum(bool(t.get("advisor", {}).get("feedback")) for t in tools)
                if (
                    expected != metrics["advisor_calls"]
                    or sent != metrics["feedback_messages"]
                ):
                    raise ValueError("Trace/metrics disagreement")
                rows.append(
                    {
                        "condition": condition,
                        "id": ident,
                        "family": case["family"],
                        "turn": turn_no + 1,
                        "passed": checks["success"],
                        **{
                            k: metrics[k]
                            for k in (
                                "elapsed_seconds",
                                "advisor_seconds",
                                "advisor_calls",
                                "model_calls",
                                "tool_calls",
                                "feedback_messages",
                                "serialized_actor_input_bytes",
                                "cost_usd",
                            )
                        },
                    }
                )
                history_size = len(history)
                initial_state = turn["state"]
    if len(rows) != 40:
        raise ValueError("Expected 10 cases × 2 turns × 2 arms")
    return rows, decisions


def main():
    """Run the exact CLI, then verify every per-turn receipt."""
    from importlib.metadata import version

    import tiktoken
    import torch
    from huggingface_hub import snapshot_download

    if torch.cuda.is_available() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("The workbench acceptance uses Kaggle CPU")
    project, out = (
        Path(os.environ["TCIN_PROJECT_ROOT"]),
        Path(os.environ["TCIN_OUTPUT_DIR"]),
    )
    audit = read(project / "testing/bench/manifests/cpu-harrier-v1.json")
    config = read(project / "configs/encoders.json")
    tier = "harrier-0.6b"
    checkpoint, info = find_checkpoints(
        Path("/kaggle/input"), config, audit["data_sha256"], (tier,)
    )[tier]
    hashes = audit["checkpoint_sha256"][tier]
    if any(info["artifact_sha256"]["checkpoint/" + k] != v for k, v in hashes.items()):
        raise ValueError("Trained checkpoint differs")
    os.environ["TCIN_BASE_MODEL_DIR"] = snapshot_download(
        config[tier]["model_id"],
        revision=config[tier]["revision"],
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
        ignore_patterns=["*/*"],
    )
    manifest, cases, gold = corpus(project / "data/workbench-v2")
    ids = [f + "-01" for f in manifest["families"]]
    if len(ids) != 10 or manifest["cases"] != 80 or manifest["sha256"] != FROZEN:
        raise ValueError("Unexpected corpus revision")
    for condition in ("silence", "checkpoint"):
        command = [
            sys.executable,
            "-m",
            "testing.bench.run_v2",
            "--actor",
            "offline-scripted",
            "--harness",
            "native",
            "--condition",
            condition,
            "--output",
            str(out / "arms"),
            "--seed",
            "10000",
            "--case-id",
            *ids,
        ]
        if condition == "checkpoint":
            command += ["--checkpoint", str(checkpoint)]
        subprocess.run(command, check=True)
    encoder = tiktoken.get_encoding("o200k_base")
    rows, decisions = summarize(out, cases, gold, ids, encoder=encoder)
    report = {
        "benchmark": manifest["benchmark"],
        "corpus_sha256": manifest["sha256"],
        "case_ids": ids,
        "actor": "offline-scripted",
        "harness": "native",
        "tier": tier,
        "checkpoint_sha256": hashes,
        "trained_kernel": "denismuradyan/tcin-harrier-0-6b/1",
        "selected_epoch": info["selected_epoch"],
        "backbone_revision": config[tier]["revision"],
        "device": "cpu",
        "seed": 10000,
        "input_token_estimator": "o200k_base applied to compact JSON [messages,schemas]",
        "tiktoken_version": version("tiktoken"),
        "turns": rows,
        "decisions": decisions,
    }
    (out / "workbench-acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
    for cond in ("silence", "checkpoint"):
        group = [d for d in decisions if d["condition"] == cond]
        print(
            cond, len(group), median(r["local_o200k_tokens"] for r in group), flush=True
        )


if __name__ == "__main__":
    main()
