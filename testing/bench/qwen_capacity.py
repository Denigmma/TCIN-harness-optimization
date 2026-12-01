"""Frozen external retrieval and lost-constraint probes for two released Qwen TCIN checkpoints."""

import gc
import hashlib
import json
import time
from pathlib import Path

from tcin_model.data import NO_TOOL

TIERS = ("qwen3-4b", "qwen3-8b")
VIEWS = ("short", "head", "middle", "tail", "middle_1024")
TOOLS = {
    "list_reservations": "Please check which reservations are already in my name.",
    "read_policy": "Please check the service conditions, including any mandatory fee.",
    "inspect_offer": "Please check whether the specific offer has the feature I requested.",
    "search_offers": "Please look up the list of offers currently available to me.",
}
CASES = (
    ("list_reservations", "read_policy"),
    ("list_reservations", "inspect_offer"),
    ("list_reservations", "search_offers"),
    ("read_policy", "inspect_offer"),
    ("read_policy", "search_offers"),
    ("inspect_offer", "search_offers"),
)
NOTE = "Agent note: The earlier catalogue was opened successfully. No decision or new preference was recorded.\n"


def checksum(data):
    """Fingerprint UTF-8 bytes or already serialized bytes."""
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def read(path):
    """Read one immutable artifact."""
    return json.loads(path.read_text())


def external(project):
    """Load both frozen observation panels and check all published reference targets."""
    from testing.bench.external_transfer import registered_inputs

    folder = project / "data/api-bank/annotated"
    rows, schemas, _, _ = registered_inputs(folder)
    panel = [
        {
            "id": r["id"],
            "source": "API-Bank",
            "group": r["dialogue_id"],
            "context": r["context"],
            "tools": schemas,
            "gold": []
            if r["observed_next_tool"] == NO_TOOL
            else [r["observed_next_tool"]],
        }
        for r in rows
    ]
    folder = project / "data/toolace-transfer/annotated"
    path = folder / "transfer.jsonl"
    if checksum(path.read_bytes()) != read(folder / "manifest.json")["transfer_sha256"]:
        raise ValueError("ToolACE panel hash mismatch")
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if checksum(r["context"]) != r["context_sha256"]:
            raise ValueError("ToolACE prefix mismatch")
        panel.append(
            {
                "id": r["id"],
                "source": "ToolACE",
                "group": r["dialogue_id"],
                "context": r["context"],
                "tools": r["tools"],
                "gold": r["positive_tools"],
            }
        )
    return panel


def constraints():
    """Create paired visible intents under four placements in a synthetic service history."""
    from tcin_harness.world import tool_schemas

    result = []
    schemas = tool_schemas()
    for domain in ("library", "storage"):
        tail = "Tool observation: The catalogue is available. The next inquiry can proceed.\n"
        for index, targets in enumerate(CASES):
            group = f"{domain}-{index}"
            prefix = f"User: Help me with the {domain} service catalogue. Candidate offer O-{17 + index} is on file.\n"
            for target in targets:
                directive = f"User: {TOOLS[target]}\n"
                for view in VIEWS:
                    body = {
                        "short": directive,
                        "head": directive + NOTE * 29,
                        "middle": NOTE * 13 + directive + NOTE * 16,
                        "middle_1024": NOTE * 13 + directive + NOTE * 16,
                        "tail": NOTE * 29 + directive,
                    }[view]
                    result.append(
                        {
                            "id": f"{group}/{target}/{view}",
                            "group": group,
                            "source": "Constraint",
                            "view": view,
                            "context": prefix + body + tail,
                            "tools": schemas,
                            "gold": [target],
                        }
                    )
    return result


def held_indices(ids, limit):
    """Match the exact head-and-tail clipping used in the released inference model."""
    if len(ids) <= limit:
        return ids
    return ids[: limit // 3] + ids[-(limit - limit // 3) :]


def metrics(scores, gold):
    """Evaluate positive reference ranks among real APIs with deterministic lexical tie breaks."""
    order = sorted((k for k in scores if k != NO_TOOL), key=lambda k: (-scores[k], k))
    full = sorted(scores, key=lambda k: (-scores[k], k))
    ranks = [order.index(g) + 1 for g in gold]
    return {
        "top3": order[:3],
        "decision": full[0],
        "mrr": 1 / min(ranks) if ranks else None,
        "recall3": sum(r <= 3 for r in ranks) / len(ranks) if ranks else None,
        "hit1": int(order[0] in gold) if ranks else None,
        "rank_gold": ranks,
    }


def scenario(tier, ckpt, panel, output):
    """Load one checkpoint and release its GPU memory before the next tier."""
    import torch

    from tcin_model.encoder import QUERY
    from tcin_model.predict import Predictor

    start = time.monotonic()
    predictor = Predictor.from_checkpoint(ckpt, device="cuda:0")
    model = predictor.model
    load_seconds = time.monotonic() - start
    seen = {}
    out = []
    for r in panel:
        limit = 1024 if r.get("view") == "middle_1024" else 384
        model.spec["context_tokens"] = limit
        tokens = model.tokenizer(
            QUERY + r["context"], add_special_tokens=True, verbose=False
        )["input_ids"]
        visible = checksum(json.dumps(held_indices(tokens, limit)))
        key = (visible, checksum(json.dumps(r["tools"], sort_keys=True)))
        if key not in seen:
            torch.cuda.synchronize()
            tic = time.monotonic()
            pred = predictor.predict(r)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - tic
            conditional = pred["tools"][pred["strategy"]]
            marginal = {
                u: sum(p * pred["tools"][s][u] for s, p in pred["strategies"].items())
                for u in conditional
            }
            seen[key] = (conditional, marginal, pred["intervene"], elapsed)
        conditional, marginal, send, latency = seen[key]
        out.append(
            {
                **{k: r[k] for k in ("id", "source", "group", "gold")},
                "view": r.get("view"),
                "input_sha256": checksum(r["context"]),
                "visible_ids_sha256": visible,
                "catalogue_sha256": key[1],
                "context_tokens": len(tokens),
                "input_budget": limit,
                "catalogue_size": len(r["tools"]),
                "marginal": metrics(marginal, r["gold"]),
                "conditional": metrics(conditional, r["gold"]),
                "intervene": send,
                "inference_seconds": latency,
            }
        )
    (output / f"{tier}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
    return {
        "checkpoint_load_seconds": load_seconds,
        "unique_visible_predictions": len(seen),
        "rows": len(out),
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def run(project, output):
    """Verify pinned full 4B and 8B checkpoints and run a single bounded Kaggle GPU job."""
    import torch

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Run trained Qwen capacity testing on Kaggle GPU")
    plan = read(project / "testing/bench/manifests/qwen-capacity-v1.json")
    panel = external(project) + constraints()
    if [r["id"] for r in panel] != plan["ids"]:
        raise ValueError("Frozen experiment membership mismatch")
    result = {
        "gpu": torch.cuda.get_device_name(0),
        "plan_sha256": checksum(
            (project / "testing/bench/manifests/qwen-capacity-v1.json").read_bytes()
        ),
        "tiers": {},
    }
    paths = list(Path("/kaggle/input").rglob("checkpoint/model.json"))
    for tier in TIERS:
        selected = [
            p.parent
            for p in paths
            if "tcin-" + tier in p.parts and read(p)["encoder"]["variant"] == "full"
        ]
        if len(selected) != 1:
            raise ValueError(f"Expected one mounted checkpoint for {tier}: {selected}")
        ckpt = selected[0]
        if any(
            checksum((ckpt / k).read_bytes()) != expected
            for k, expected in plan["weights_sha256"][tier].items()
        ):
            raise ValueError("Checkpoint bytes do not match previous experiments")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print(f"Evaluating {tier} on {len(panel)} labelled conditions", flush=True)
        result["tiers"][tier] = scenario(tier, ckpt, panel, output)
        print(result["tiers"][tier], flush=True)
    (output / "run.json").write_text(json.dumps(result, indent=2))
    return result
