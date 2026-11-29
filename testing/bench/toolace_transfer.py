"""Test the frozen unknown-catalogue routing rule once on the predefined ToolACE holdout."""

import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from statistics import fmean, quantiles

from tcin_model.baselines import lexical
from tcin_model.data import NO_TOOL, describe_tools
from testing.bench.external_transfer import digest, load

THRESHOLD = 0.6789755523204803
PANEL_SHA256 = "a461dbae93ce4a57d54e82c3fb607648b3bc0c023f0b6d4a463dea2b731b427f"
METHODS = ("cosine", "tcin_marginal", "tcin_policy", "bm25")


def stable_order(scores):
    """Resolve exact score ties by upstream endpoint spelling."""
    return sorted(scores, key=lambda u: (-scores[u], u))


def rank_metrics(scores, gold):
    """Score the first positive rank and fraction of observed endpoints retrieved in three."""
    order = stable_order(scores)
    if not gold or any(g not in scores for g in gold):
        raise ValueError("Missing or unsupported reference endpoint")
    ranks = [1 + order.index(g) for g in set(gold)]
    return {
        "mrr": 1 / min(ranks),
        "recall_at_3": fmean(r <= 3 for r in ranks),
        "hit_at_1": int(min(ranks) == 1),
    }


def summaries(rows):
    """Aggregate ranking, operational actions and paired uncertainty from scored dialogues."""
    calls = [r for r in rows if r["positive_tools"]]
    if len({r["dialogue_id"] for r in rows}) != len(rows) or not calls:
        raise ValueError("Each row must represent a distinct dialogue")
    out = {}
    intervals = {}
    for k in METHODS:
        metrics = [rank_metrics(r[k]["scores"], r["positive_tools"]) for r in calls]
        gate = Counter()
        for r in rows:
            sent = r[k]["action"] != NO_TOOL
            gold = r["positive_tools"]
            if gold:
                result = (
                    ("correct_api" if r[k]["action"] in gold else "wrong_api")
                    if sent
                    else "missed_call"
                )
            else:
                result = "unnecessary_call" if sent else "correct_silence"
            gate[result] += 1
        counts = {
            key: gate[key]
            for key in (
                "correct_api",
                "wrong_api",
                "missed_call",
                "unnecessary_call",
                "correct_silence",
            )
        }
        out[k] = {
            "call_ranking": {
                metric: fmean(m[metric] for m in metrics) for metric in metrics[0]
            },
            "counts": counts,
            "coverage": (len(rows) - gate["missed_call"] - gate["correct_silence"])
            / len(rows),
            "exact_action_accuracy": (gate["correct_api"] + gate["correct_silence"])
            / len(rows),
        }
        if k == "cosine":
            continue
        dense = [
            rank_metrics(r["cosine"]["scores"], r["positive_tools"]) for r in calls
        ]
        intervals[k] = {}
        for metric in ("mrr", "recall_at_3"):
            delta = [a[metric] - b[metric] for a, b in zip(dense, metrics)]
            rng = random.Random(42179)
            samples = [fmean(rng.choices(delta, k=len(delta))) for _ in range(5000)]
            q = quantiles(samples, n=1000, method="inclusive")
            intervals[k][metric] = {
                "delta": fmean(delta),
                "ci95": [q[24], q[974]],
                "wins": sum(x > 0 for x in delta),
                "ties": sum(x == 0 for x in delta),
                "losses": sum(x < 0 for x in delta),
            }
    return {
        "states": len(rows),
        "call": len(calls),
        "no_call": len(rows) - len(calls),
        "methods": out,
        "paired_cosine_minus": intervals,
        "bootstrap": {"seed": 42179, "repeats": 5000, "unit": "dialogue"},
    }


def run():
    """Verify pinned inputs, run each original prefix through the production advisor and score it."""
    if not Path("/kaggle/working").is_dir():
        raise RuntimeError("Run learned inference on Kaggle CPU")
    import torch
    from huggingface_hub import snapshot_download

    from tcin_model.catalogue import CatalogueAdvisor
    from tcin_model.encoder import QUERY
    from tcin_model.predict import Predictor

    if torch.cuda.is_available():
        raise RuntimeError("A CPU session is required")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = Path(os.environ["TCIN_PROJECT_ROOT"])
    output = Path(os.environ["TCIN_OUTPUT_DIR"])
    directory = root / "data/toolace-transfer/annotated"
    manifest = load(directory / "manifest.json")
    if (
        digest(directory / "transfer.jsonl") != PANEL_SHA256
        or manifest["transfer_sha256"] != PANEL_SHA256
    ):
        raise ValueError("Held-out states differ from the preregistered panel")
    rows = [
        json.loads(l) for l in (directory / "transfer.jsonl").read_text().splitlines()
    ]
    if [r["id"] for r in rows] != manifest["ids"]:
        raise ValueError("Holdout ordering or identity changed")
    expected = load(root / "testing/bench/manifests/cpu-harrier-v1.json")[
        "checkpoint_sha256"
    ]["harrier-270m"]
    ck = next(
        (
            p.parent
            for p in Path("/kaggle/input").rglob("model.json")
            if digest(p) == expected["model.json"]
        ),
        None,
    )
    if ck is None or not all(digest(ck / n) == h for n, h in expected.items()):
        raise ValueError("Pinned trained 270M weights are required")
    config = load(root / "configs/catalogue-retrieval.json")
    val = load(root / "testing/bench/results/dense-baseline/threshold.json")
    if (
        val["threshold"] != config["no_tool_threshold"]
        or val["threshold"] != THRESHOLD
        or val["diagnostics"]["call_states"] + val["diagnostics"]["no_tool_states"]
        != 92
    ):
        raise ValueError("The original internal validation threshold differs")
    os.environ["TCIN_BASE_MODEL_DIR"] = snapshot_download(
        config["model_id"],
        revision=config["revision"],
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
        ignore_patterns=["*/*"],
    )
    predictor = Predictor.from_checkpoint(ck, device="cpu")
    model = predictor.model
    if model.backbone.training or model.heads.training:
        raise ValueError("Expected frozen components in evaluation mode")
    policy = CatalogueAdvisor(predictor, config)
    preds = []
    smoke = []
    with (output / "predictions.jsonl").open("w") as writer:
        for i, row in enumerate(rows):
            observable = {"context": row["context"], "tools": row["tools"]}
            names, texts = describe_tools(observable)
            result = policy(observable)
            if result["catalogue_route"] != "frozen-retrieval":
                raise ValueError("Encountered a known training schema")
            dense = result["cosines"]
            if i < 4:
                with torch.inference_mode():
                    schema = model.tool_vectors(texts)
                    with model.backbone.disable_adapter():
                        vec = model.embed(
                            [QUERY + observable["context"]],
                            model.spec["context_tokens"],
                        )[0]
                    independent = dict(
                        zip(names[:-1], (schema @ vec).tolist(), strict=True)
                    )
                winner = stable_order(independent)[0]
                gated = winner if independent[winner] >= THRESHOLD else NO_TOOL
                if (
                    winner != result["candidate"]
                    or gated != result["tool"]
                    or not all(
                        math.isclose(dense[u], s, abs_tol=1e-6)
                        for u, s in independent.items()
                    )
                ):
                    raise ValueError(
                        "Deployment route disagrees with independent calculation"
                    )
                smoke.append(row["id"])
            pred = predictor.predict(observable)
            conditional = pred["tools"][pred["strategy"]]
            marginal = {
                n: sum(p * pred["tools"][s][n] for s, p in pred["strategies"].items())
                for n in names
            }
            bm25 = lexical(observable)["tools"]["GATHER"]
            r = {
                k: row[k]
                for k in (
                    "id",
                    "dialogue_id",
                    "context_sha256",
                    "catalogue_sha256",
                    "positive_tools",
                )
            }
            r["cosine"] = {"scores": dense, "action": result["tool"]}
            for name, scores in (
                ("tcin_marginal", marginal),
                ("tcin_policy", conditional),
                ("bm25", bm25),
            ):
                r[name] = {
                    "scores": {k: v for k, v in scores.items() if k != NO_TOOL},
                    "action": stable_order(scores)[0],
                }
            preds.append(r)
            writer.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
            if (i + 1) % 20 == 0:
                print(f"{i + 1}/{len(rows)} original observations scored", flush=True)
    report = {
        "metrics": summaries(preds),
        "manifest": manifest,
        "checkpoint_sha256": expected,
        "threshold": val,
        "route_config_sha256": digest(root / "configs/catalogue-retrieval.json"),
        "independently_recomputed_runtime_ids": smoke,
        "predictions_sha256": digest(output / "predictions.jsonl"),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    run()
