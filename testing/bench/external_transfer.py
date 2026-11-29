"""Evaluate a frozen TCIN on recorded API-Bank observations in a Kaggle CPU session."""

import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from tcin_model.baselines import lexical
from tcin_model.data import NO_TOOL

METHODS = (
    "tcin_marginal",
    "tcin_policy",
    "bm25",
    "support_frequency",
    "always_no_tool",
)


def load(path):
    """Load one UTF-8 JSON artifact."""
    return json.loads(path.read_text())


def digest(path):
    """Return the SHA-256 of a local artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ranking(scores, gold):
    """Audit the exact gold rank interval and deterministic top five for each method."""
    if not scores or not all(math.isfinite(s) for s in scores.values()):
        raise ValueError("Expected a complete finite ranking")
    first = 1 + sum(score > scores[gold] for score in scores.values())
    last = sum(score >= scores[gold] for score in scores.values())
    order = sorted(scores, key=lambda u: (-scores[u], u))
    return {"gold_rank": [first, last], "top5": order[:5]}


def rank_metrics(ranks):
    """Average reciprocal rank and recall uniformly across the gold tie block."""
    first, last = ranks
    if not 1 <= first <= last:
        raise ValueError("Invalid rank interval")
    width = last - first + 1
    return {
        "mrr": sum(1 / k for k in range(first, last + 1)) / width,
        **{
            f"recall_at_{k}": max(0, min(k, last) - first + 1) / width
            for k in (1, 3, 5)
        },
    }


def summarize(rows):
    """Report per-state, by-target and dialogue-balanced summaries, plus call detection."""
    table = {}
    for method in METHODS:
        panels = {}
        for label, panel in (
            ("overall", rows),
            ("call", [r for r in rows if r["reference"] != NO_TOOL]),
            ("no_call", [r for r in rows if r["reference"] == NO_TOOL]),
        ):
            if not panel:
                continue
            entries = [rank_metrics(r[method]["gold_rank"]) for r in panel]
            dialogs = Counter(r["dialogue_id"] for r in panel)
            panels[label] = {
                "states": len(panel),
                "dialogues": len(dialogs),
                **{k: mean(e[k] for e in entries) for k in entries[0]},
                "top1": mean(r[method]["top5"][0] == r["reference"] for r in panel),
                "dialogue_macro_mrr": sum(
                    e["mrr"] / dialogs[r["dialogue_id"]] for r, e in zip(panel, entries)
                )
                / len(dialogs),
            }
        actual = [r["reference"] == NO_TOOL for r in rows]
        guessed = [r[method]["top5"][0] == NO_TOOL for r in rows]
        hits = sum(a and g for a, g in zip(actual, guessed))
        panels["no_call_decision"] = {
            "predicted_no_call": sum(guessed),
            "predicted_call": len(guessed) - sum(guessed),
            "no_call_precision": hits / sum(guessed) if any(guessed) else None,
            "no_call_recall": hits / sum(actual) if any(actual) else None,
            "call_recall": sum(not a and not g for a, g in zip(actual, guessed))
            / actual.count(False)
            if False in actual
            else None,
        }
        table[method] = panels
    return table


def registered_inputs(folder):
    """Verify the full frozen panel, schema catalogue, support counts and prefix hashes."""
    manifest = load(folder / "manifest.json")
    for name, checksum in manifest["file_sha256"].items():
        if digest(folder / name) != checksum:
            raise ValueError(f"Modified transfer input: {name}")
    rows = [
        json.loads(line)
        for line in (folder / "transfer.jsonl").read_text().splitlines()
    ]
    schemas = load(folder / "catalogue.json")
    names = {s["name"] for s in schemas} | {NO_TOOL}
    if len(rows) != manifest["eval_states"] or len({r["id"] for r in rows}) != len(
        rows
    ):
        raise ValueError("Missing or duplicated states in the held-out panel")
    if not all(
        r["observed_next_tool"] in names
        and hashlib.sha256(r["context"].encode()).hexdigest() == r["context_sha256"]
        and r["catalogue_sha256"] == manifest["file_sha256"]["catalogue.json"]
        for r in rows
    ):
        raise ValueError("Schema, context or reference mismatch")
    return rows, schemas, Counter(load(folder / "frequency-support.json")), manifest


def run():
    """Score observational targets using only the prefix and the full static catalogue."""
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("This transfer benchmark runs on Kaggle CPU only")
    import torch
    from huggingface_hub import snapshot_download

    from tcin_model.predict import Predictor

    if torch.cuda.is_available():
        raise RuntimeError("Expected a CPU session")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = Path(os.environ["TCIN_PROJECT_ROOT"])
    output = Path(os.environ["TCIN_OUTPUT_DIR"])
    rows, schemas, support, manifest = registered_inputs(
        root / "data/api-bank/annotated"
    )
    expected = load(root / "testing/bench/manifests/cpu-harrier-v1.json")[
        "checkpoint_sha256"
    ]["harrier-270m"]
    checkpoint = next(
        (
            p.parent
            for p in Path("/kaggle/input").rglob("model.json")
            if digest(p) == expected["model.json"]
        ),
        None,
    )
    if checkpoint is None or not all(
        digest(checkpoint / n) == h for n, h in expected.items()
    ):
        raise ValueError("The pinned trained 270M checkpoint is unavailable")
    encoder = load(checkpoint / "model.json")["encoder"]
    if (
        encoder["model_id"] != "microsoft/harrier-oss-v1-270m"
        or encoder["variant"] != "full"
    ):
        raise ValueError("Unexpected base or TCIN architecture")
    os.environ["TCIN_BASE_MODEL_DIR"] = snapshot_download(
        encoder["model_id"],
        revision=encoder["revision"],
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
        ignore_patterns=["*/*"],
    )
    predictor = Predictor.from_checkpoint(checkpoint, device="cpu")
    if predictor.model.heads.training or predictor.model.backbone.training:
        raise RuntimeError("A module is in training mode")
    names = [s["name"] for s in schemas] + [NO_TOOL]
    prior = {u: support[u] for u in names}
    fixed = {u: int(u == NO_TOOL) for u in names}
    scored = []
    started = time.monotonic()
    with (output / "predictions.jsonl").open("w") as writer:
        for i, item in enumerate(rows, 1):
            record = {"context": item["context"], "tools": schemas}
            pred = predictor.predict(record)
            strategies = pred["strategies"]
            marginal = {
                u: sum(p * pred["tools"][c][u] for c, p in strategies.items())
                for u in names
            }
            if not math.isclose(sum(marginal.values()), 1, abs_tol=1e-5):
                raise ValueError("Invalid marginalized tool probabilities")
            scores = (
                marginal,
                pred["tools"][pred["strategy"]],
                lexical(record)["tools"]["GATHER"],
                prior,
                fixed,
            )
            gold = item["observed_next_tool"]
            result = {k: item[k] for k in ("id", "dialogue_id", "context_sha256")}
            result.update(
                reference=gold,
                strategy=pred["strategy"],
                feedback_sent=pred["intervene"],
                **{k: ranking(v, gold) for k, v in zip(METHODS, scores)},
            )
            scored.append(result)
            writer.write(json.dumps(result, separators=(",", ":")) + "\n")
            if i % 20 == 0:
                print(f"{i}/{len(rows)} states scored", flush=True)
    report = {
        "source_manifest": manifest,
        "checkpoint_sha256": expected,
        "base_id": encoder["model_id"],
        "base_revision": encoder["revision"],
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "score_seconds": time.monotonic() - started,
        "predictions_sha256": digest(output / "predictions.jsonl"),
        "methods": summarize(scored),
    }
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
