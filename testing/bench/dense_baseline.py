"""Compare the original Harrier retrieval geometry with TCIN on the same observed states."""

import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from statistics import fmean

from tcin_model.data import NO_TOOL, describe_tools, load_records
from tcin_model.kaggle_eval import data_mount, find_checkpoints, normalize_hashes
from tcin_model.report import descending
from testing.bench.cpu_inference import hardware, percentile, write_json
from testing.bench.external_transfer import registered_inputs


def threshold_diagnostics(rows, threshold):
    """Score API-needed versus NO_TOOL decisions for a fixed max-cosine threshold."""
    counts = {"true_no": 0, "false_no": 0, "true_call": 0, "false_call": 0}
    for row in rows:
        gold_no = not row["gold"]
        pred_no = row["max_cosine"] < threshold
        if pred_no:
            counts["true_no" if gold_no else "false_no"] += 1
        else:
            counts["false_call" if gold_no else "true_call"] += 1
    no = counts["true_no"] + counts["false_call"]
    call = counts["true_call"] + counts["false_no"]
    ratio_no = counts["true_no"] / no if no else None
    ratio_call = counts["true_call"] / call if call else None
    return {
        **counts,
        "no_tool_states": no,
        "call_states": call,
        "no_tool_recall": ratio_no,
        "call_recall": ratio_call,
        "balanced_accuracy": (ratio_no + ratio_call) / 2 if no and call else None,
    }


def fit_threshold(validation):
    """Maximize balanced no-call/call accuracy on validation; ties choose the smallest threshold."""
    values = sorted({row["max_cosine"] for row in validation})
    if not values:
        raise ValueError("Empty validation data")
    candidates = [
        values[0],
        *((a + b) / 2 for a, b in itertools.pairwise(values)),
        math.nextafter(values[-1], math.inf),
    ]
    scored = [(threshold_diagnostics(validation, t), t) for t in candidates]
    if scored[0][0]["balanced_accuracy"] is None:
        return {
            "threshold": None,
            "diagnostics": scored[0][0],
            "candidates": len(candidates),
        }
    best, t = max(scored, key=lambda x: (x[0]["balanced_accuracy"], -x[1]))
    return {"threshold": t, "diagnostics": best, "candidates": len(candidates)}


def retrieval(scores, gold):
    """Rank only actual APIs at matched support; score multi-positive labels."""
    order = descending({k: v for k, v in scores.items() if k != NO_TOOL})
    if not order or not set(gold) <= set(order):
        raise ValueError("Missing available positive tool or empty catalogue")
    result = {"first": order[0], "top3": order[:3]}
    if gold:
        ranks = [order.index(tool) + 1 for tool in set(gold)]
        result.update(
            hit1=float(min(ranks) == 1),
            mrr=1 / min(ranks),
            recall3=sum(r <= 3 for r in ranks) / len(ranks),
        )
    return result


def metadata(row):
    """Record stable state identity without serializing raw user messages."""
    gold = sorted(set(row["positive_tools"]) - {NO_TOOL})
    request = row.get("dialogue_id")
    if request is None:
        if row["source"].startswith("service-world"):
            request = row["id"].rsplit("-s", 1)[0]
        else:
            request = hashlib.sha256(
                row["context"].rsplit("\n", 1)[0].encode()
            ).hexdigest()
    return {
        "id": row["id"],
        "source": row["source"],
        "request": request,
        "gold": gold,
        "tools": len(row["tools"]),
    }


def dense_scores(model, row):
    """Compute pure cosine scores with normalized frozen context and schema vectors."""
    from tcin_model.encoder import QUERY

    names, texts = describe_tools(row)
    schemas = model.tool_vectors(texts)
    context = model.embed([QUERY + row["context"]], model.spec["context_tokens"])
    return dict(zip(names[:-1], (schemas @ context[0]).tolist(), strict=True))


def summarize(rows):
    """Restrict ranking to measured API-call targets; include all states for call detection and costs."""
    result = {}
    for source in sorted({r["source"] for r in rows}):
        group = [r for r in rows if r["source"] == source]
        calls = [r for r in group if r["gold"]]
        summary = {
            "states": len(group),
            "call_states": len(calls),
            "no_tool_states": len(group) - len(calls),
            "requests": len({r["request"] for r in group}),
            "call_requests": len({r["request"] for r in calls}),
        }
        for key in ("cosine", "policy", "marginal", "gold_strategy"):
            if not calls or key not in calls[0]:
                continue
            summary[key] = {
                k: fmean(r[key][k] for r in calls) for k in ("hit1", "mrr", "recall3")
            }
        for key in ("cosine", "tcin"):
            times = [r[key + "_warm_ms"] for r in group]
            summary[key + "_warm_ms"] = {
                "p50": percentile(times, 0.5),
                "p95": percentile(times, 0.95),
                "sum": sum(times),
            }
        for method in ("cosine", "policy", "marginal"):
            decisions = [r for r in group if r[method + "_no"] is not None]
            if decisions:
                summary[method + "_no_call"] = {
                    "correct_no": sum(
                        r[method + "_no"] and not r["gold"] for r in decisions
                    ),
                    "missed_call": sum(
                        bool(r[method + "_no"] and r["gold"]) for r in decisions
                    ),
                    "pred_no": sum(r[method + "_no"] for r in decisions),
                    "overall_top1": fmean(
                        (not r["gold"])
                        if r[method + "_no"]
                        else r[method]["first"] in r["gold"]
                        for r in decisions
                    ),
                }
        result[source] = summary
    return result


def timed(call, *args, **kwargs):
    """Time a synchronous end-to-end CPU call with perf_counter."""
    started = time.perf_counter_ns()
    result = call(*args, **kwargs)
    return result, (time.perf_counter_ns() - started) / 1e6


def run(project, out):
    """Run the paired frozen/learned comparison once on Kaggle CPU without changing any parameters."""
    import torch

    from tcin_model.predict import Predictor

    if torch.cuda.is_available() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("Full evaluation requires Kaggle CPU")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    inputs = Path("/kaggle/input")
    groups, hashes = load_records(data_mount(inputs, Path("/kaggle/temp/dense-data")))
    pinned = json.loads(
        (project / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    if normalize_hashes(hashes) != pinned["data_sha256"]:
        raise ValueError("Internal source checksum mismatch")
    config = json.loads((project / "configs/encoders.json").read_text())
    tier = "harrier-270m"
    p, info = find_checkpoints(inputs, config, hashes, tiers=(tier,))[tier]
    for name, value in pinned["checkpoint_sha256"][tier].items():
        if info["artifact_sha256"]["checkpoint/" + name] != value:
            raise ValueError("Checkpoint digest mismatch")
    predictor, initial_ms = timed(lambda: Predictor.from_checkpoint(p, device="cpu"))
    model = predictor.model
    if model.backbone.training or model.heads.training:
        raise ValueError("Expected frozen evaluation weights")
    primed = set()

    def prime(rows):
        schemas = list(
            dict.fromkeys(
                t for row in rows for t in describe_tools(row)[1] if t not in primed
            )
        )
        _, ms = timed(lambda: model.tool_vectors(schemas))
        primed.update(schemas)
        return {"new_schemas": len(schemas), "seconds": ms / 1000}

    internal_prime = prime(groups["validation"] + groups["test"])
    val = []
    with torch.inference_mode(), model.backbone.disable_adapter():
        for row in groups["validation"]:
            scores, ms = timed(dense_scores, model, row)
            val.append(
                {**metadata(row), "max_cosine": max(scores.values()), "latency_ms": ms}
            )
    config_threshold = fit_threshold(val)
    write_json(out / "threshold.json", config_threshold)
    write_json(out / "validation.json", val)
    print("Fixed validation threshold", config_threshold, flush=True)
    external, schemas, _, manifest = registered_inputs(
        project / "data/api-bank/annotated"
    )
    external = [
        {
            **r,
            "tools": schemas,
            "positive_tools": []
            if r["observed_next_tool"] == NO_TOOL
            else [r["observed_next_tool"]],
        }
        for r in external
    ]
    external_prime = prime(external)
    rows = groups["test"] + external
    results = {}
    with torch.inference_mode(), model.backbone.disable_adapter():
        for idx, r in enumerate(rows, 1):
            s, ms = timed(dense_scores, model, r)
            item = metadata(r)
            top = max(s.values())
            threshold = config_threshold["threshold"]
            item.update(
                max_cosine=top,
                cosine=retrieval(s, item["gold"]),
                cosine_warm_ms=ms,
                cosine_no=(top < threshold) if threshold is not None else None,
            )
            results[r["id"]] = item
            if idx % 100 == 0:
                print("Encoded with original Harrier", idx, len(rows), flush=True)
    for idx, r in enumerate(rows, 1):
        pred, ms = timed(predictor.predict, r)
        item = results[r["id"]]
        policy = pred["tools"][pred["strategy"]]
        marginal = {
            u: sum(pred["strategies"][c] * v[u] for c, v in pred["tools"].items())
            for u in policy
        }
        item.update(
            policy=retrieval(policy, item["gold"]),
            marginal=retrieval(marginal, item["gold"]),
            tcin_warm_ms=ms,
            policy_no=descending(policy)[0] == NO_TOOL,
            marginal_no=descending(marginal)[0] == NO_TOOL,
        )
        if "strategy" in r:
            item["gold_strategy"] = retrieval(
                pred["tools"][r["strategy"]], item["gold"]
            )
        if idx % 100 == 0:
            print("Encoded with trained TCIN", idx, len(rows), flush=True)
    items = list(results.values())
    if len(items) != len(rows):
        raise ValueError("Duplicate state ID")
    with (out / "predictions.jsonl").open("w") as stream:
        for item in items:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
    report = {
        "hardware": hardware(torch),
        "weight_load_seconds": initial_ms / 1000,
        "schema_precompute": {"internal": internal_prime, "external": external_prime},
        "threshold": config_threshold,
        "validation_encoding_seconds": sum(r["latency_ms"] for r in val) / 1000,
        "summary": summarize(items),
        "base_revision": config[tier]["revision"],
        "checkpoint_sha256": pinned["checkpoint_sha256"][tier],
        "data_sha256": pinned["data_sha256"],
        "external_sha256": manifest["file_sha256"],
    }
    write_json(out / "report.json", report)
    return report
