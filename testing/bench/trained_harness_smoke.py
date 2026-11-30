"""Run one trained advisor through the three production harness entry points on CPU."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

from tcin_harness.evidence import make_packet
from tcin_harness.world import make_case
from tcin_model import load_advisor
from tcin_model.kaggle_eval import find_checkpoints

from .run_pairs import execute_pair

HARNESSES = ("native", "langgraph", "openai-agents")
TIER = "harrier-270m"
FRAMEWORKS = {"openai": "3.60.0", "openai-agents": "0.26.0", "langgraph": "1.2.24"}


def digest(value):
    """Encode a JSON value deterministically before computing the receipt."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def run(project, out):
    """Verify the source checkpoint, execute matched arms and preserve actual traces."""
    import torch
    from huggingface_hub import snapshot_download

    if torch.cuda.is_available() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("This notebook requires a Kaggle CPU session")
    if any(version(k) != v for k, v in FRAMEWORKS.items()):
        raise RuntimeError("Harness framework release mismatch")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    config = json.loads((project / "configs/encoders.json").read_text())
    manifest = json.loads(
        (project / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    path, metadata = find_checkpoints(
        Path("/kaggle/input"), config, manifest["data_sha256"], tiers=(TIER,)
    )[TIER]
    expected = manifest["checkpoint_sha256"][TIER]
    for name, sha in expected.items():
        if metadata["artifact_sha256"]["checkpoint/" + name] != sha:
            raise ValueError(f"Unexpected checkpoint bytes for {name}")
    spec = config[TIER]
    os.environ["TCIN_BASE_MODEL_DIR"] = snapshot_download(
        spec["model_id"],
        revision=spec["revision"],
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
        ignore_patterns=["*/*"],
    )
    actor = "offline-scripted"
    advisor = load_advisor(path, device="cpu")
    cases = [
        (77, make_case("library", 77, "book")),
        (10000, make_packet("service_credits", 10000, "total")),
    ]
    results = []
    traces = []
    for seed, case in cases:
        initial = digest(case)
        for harness in HARNESSES:
            pair = execute_pair(case, harness, actor, seed, advisor)
            if "error" in pair:
                raise RuntimeError(f"{harness}/{case['id']}: {pair['error']}")
            if digest(case) != initial:
                raise ValueError("A harness mutated the shared starting case")
            arms = pair["arms"]
            if arms["control"]["history"][:2] != arms["advised"]["history"][:2]:
                raise ValueError("Actor starting messages differ")
            row = {
                "case": case["id"],
                "seed": seed,
                "harness": harness,
                "initial_case_sha256": initial,
                "arms": {},
            }
            for label, arm in arms.items():
                tools = [e for e in arm["trace"] if e["event"] == "tool"]
                m = arm["metrics"]
                if (
                    arm["status"] != "completed"
                    or not tools
                    or not arm["grade"]["checks"]
                ):
                    raise ValueError(f"Unfinished or ungraded arm {label}")
                if m["cost_usd"] or m["billed_cost_calls"]:
                    raise ValueError("Unexpected billed request")
                if m["advisor_calls"] != (len(tools) if label == "advised" else 0):
                    raise ValueError("Unexpected post-tool advisor call count")
                row["arms"][label] = {
                    "success": arm["grade"]["success"],
                    "checks": arm["grade"]["checks"],
                    **{
                        k: m[k]
                        for k in (
                            "tool_calls",
                            "model_calls",
                            "advisor_calls",
                            "feedback_messages",
                            "advisor_seconds",
                            "cost_usd",
                        )
                    },
                }
            if row["arms"]["control"]["feedback_messages"]:
                raise ValueError("Silent control received a message")
            results.append(row)
            traces.append(
                {"harness": harness, "initial_case_sha256": initial, "pair": pair}
            )
            print(json.dumps(row), flush=True)
    for harness in HARNESSES:
        if not any(
            r["arms"]["advised"]["feedback_messages"]
            for r in results
            if r["harness"] == harness
        ):
            raise ValueError(f"No delivered trained feedback in {harness}")
    report = {
        "actor": actor,
        "checkpoint_kernel": "denismuradyan/tcin-harrier-270m/1",
        "checkpoint_sha256": expected,
        "backbone_revision": spec["revision"],
        "selected_epoch": metadata["selected_epoch"],
        "frameworks": FRAMEWORKS,
        "device": "cpu",
        "threads": 2,
        "results": results,
    }
    (out / "trained-harness-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "trained-harness-traces.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces)
    )


if __name__ == "__main__":
    run(Path(os.environ["TCIN_PROJECT_ROOT"]), Path(os.environ["TCIN_OUTPUT_DIR"]))
