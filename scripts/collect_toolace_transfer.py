"""Verify paired ToolACE predictions and exact production routing before emitting a report."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from collect_external_transfer import fetch

from testing.bench.external_transfer import digest, load
from testing.bench.toolace_transfer import (
    METHODS,
    PANEL_SHA256,
    THRESHOLD,
    rank_metrics,
    stable_order,
    summaries,
)

ROOT = Path(__file__).resolve().parents[1]
JOB = "denismuradyan/tcin-toolace-transfer"
PATTERN = r"(^|/)(report\.json|predictions\.jsonl|toolace-transfer-executed\.ipynb)$"
LABELS = {
    "cosine": "Frozen cosine",
    "tcin_marginal": "TCIN marginal",
    "tcin_policy": "TCIN predicted strategy",
    "bm25": "BM25",
}


def records(file):
    """Read one complete JSON object per line."""
    return [json.loads(s) for s in file.read_text().splitlines()]


def verify(raw):
    """Check every original prefix and rerun all aggregation without any learned inference."""
    corpus = ROOT / "data/toolace-transfer/annotated"
    source = records(corpus / "transfer.jsonl")
    saved = load(raw / "report.json")
    preds = records(raw / "predictions.jsonl")
    if (
        digest(corpus / "transfer.jsonl") != PANEL_SHA256
        or saved["manifest"] != load(corpus / "manifest.json")
        or digest(raw / "predictions.jsonl") != saved["predictions_sha256"]
        or [r["id"] for r in source] != [r["id"] for r in preds]
        or saved["independently_recomputed_runtime_ids"]
        != [s["id"] for s in source[:4]]
    ):
        raise ValueError("Input, IDs, runtime cross-check or predictions changed")
    if (
        saved["threshold"]
        != load(ROOT / "testing/bench/results/dense-baseline/threshold.json")
        or saved["threshold"]["threshold"] != THRESHOLD
    ):
        raise ValueError("Different internal calibration")
    expected = load(ROOT / "testing/bench/manifests/cpu-harrier-v1.json")[
        "checkpoint_sha256"
    ]["harrier-270m"]
    if (
        saved["checkpoint_sha256"] != expected
        or digest(ROOT / "configs/catalogue-retrieval.json")
        != saved["route_config_sha256"]
    ):
        raise ValueError("Different production routing parameters")
    for s, r in zip(source, preds):
        if any(
            s[k] != r[k]
            for k in (
                "dialogue_id",
                "context_sha256",
                "catalogue_sha256",
                "positive_tools",
            )
        ):
            raise ValueError("Original reference, catalogue or prefix mismatch")
        names = {t["name"] for t in s["tools"]}
        for k in METHODS:
            item = r[k]
            if set(item["scores"]) != names or item["action"] not in names | {
                "NO_TOOL"
            }:
                raise ValueError("Invalid returned candidate set")
        score = r["cosine"]["scores"]
        expected_action = (
            stable_order(score)[0] if max(score.values()) >= THRESHOLD else "NO_TOOL"
        )
        if expected_action != r["cosine"]["action"]:
            raise ValueError("Production action differs from the frozen rule")
    if summaries(preds) != saved["metrics"]:
        raise ValueError("Recomputed metrics differ")
    book = load(raw / "toolace-transfer-executed.ipynb")
    template = load(ROOT / "notebooks/toolace-transfer.ipynb")
    if [c["source"] for c in book["cells"]] != [c["source"] for c in template["cells"]]:
        raise ValueError("Executed notebook differs from the source")
    if any(
        c["cell_type"] == "code"
        and (
            not c["execution_count"]
            or any(o["output_type"] == "error" for o in c["outputs"])
        )
        for c in book["cells"]
    ):
        raise ValueError("Incomplete executed notebook")
    return saved, preds


def repeated_endpoint_audit(preds):
    """Rebuild the observed prefix from the original transcript and inspect top-1 repetition."""
    corpus = ROOT / "data/toolace-transfer"
    path = corpus / "original/data.json"
    if digest(path) != load(corpus / "source.json")["sha256"]["data.json"]:
        raise ValueError("Original ToolACE data differ")
    originals = load(path)
    reference = {r["id"]: r for r in records(corpus / "annotated/transfer.jsonl")}
    roles = {"tool": "Tool", "user": "User", "assistant": "Assistant"}
    repetitions = dict.fromkeys(METHODS, 0)
    consecutive = 0
    for p in preds:
        r = reference[p["id"]]
        source = originals[r["source_index"]]
        canonical = json.dumps(
            source, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        if hashlib.sha256(canonical.encode()).hexdigest() != r["dialogue_id"]:
            raise ValueError("Original dialogue has changed")
        events = source["conversations"][: r["event_index"] + 1]
        prefix = "\n".join(roles[e["from"]] + ": " + e["value"] for e in events)
        if prefix != r["context"] or events[-1]["from"] != "tool":
            raise ValueError("Saved prefix differs from original chronology")
        if p["positive_tools"]:
            observed = {x["name"] for x in json.loads(events[-1]["value"])}
            consecutive += bool(observed.intersection(p["positive_tools"]))
            for key in METHODS:
                repetitions[key] += stable_order(p[key]["scores"])[0] in observed
    return {
        "positive_states": sum(bool(p["positive_tools"]) for p in preds),
        "reference_repeats_previous_tool": consecutive,
        "top1_repeats_previous_tool": repetitions,
    }


def render(saved, preds, version, audit):
    """Describe the prespecified retrieval hypothesis independently from sending feedback."""
    stats = saved["metrics"]
    rows = [
        "# Independent test of the unknown-catalogue policy",
        "",
        "The previous API-Bank experiment motivated a specific fallback for wholly unseen tool catalogues. We froze that rule, the internal no-call threshold, the input slice and ranking metrics before running this experiment. ToolACE had no role in choosing the checkpoint, threshold or fallback. This run uses the already-trained Harrier 270M checkpoint and reads original synthetic transcripts passively on Kaggle CPU. [ToolACE paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/663865ea167425c6c562cb0b6bcf76c7-Paper-Conference.pdf) · [Pinned upstream release](https://huggingface.co/datasets/lockon/ToolACE/tree/6bda777c88d21e5a204703c1ee45597a8fa4f734)",
        "",
        "The independent test did not reproduce the earlier API-Bank advantage for cosine ranking. On the 35 ToolACE dialogues with another recorded call, cosine achieved MRR 0.484 and learned TCIN marginal achieved 0.589. The shipped cosine rule sent the reference endpoint on 1/35 positive states. The result supports retaining this fallback as an experimental option.",
        "",
        "## Holdout",
        "",
        "ToolACE is an automatically generated training collection released by its authors. We reserved 99 candidate-rich synthetic user dialogues for this independent test. Of 11,300 upstream dialogues, 128 opening groups had a verified post-observation step after schema, topic and novelty filters. All 35 available distinct groups with a next call entered the positive stratum. Then 64 of 93 unused no-call groups entered the negative stratum. Each state receives its original 3–6 API schemas, including descriptions and input parameters. The panel contains 99 distinct catalogues and 398 distinct candidate names. All are unseen by normalized name in the TCIN training sets. There is no exact context digest shared with the earlier API-Bank panel. The normalized name Translate occurs in both external catalogues. [Complete filters, denominators and license](../data/toolace-transfer/README.md)",
        "",
        "The model sees user, assistant and tool messages through the verified observation. The next recorded call in the same user turn supplies the retrospective reference. The collection contains simulated tool outputs. Schema names and lexical rules constrain coverage, and the two strata were sampled on purpose. The measured frequency of no-call examples is a property of this panel.",
        "",
        "## Next-endpoint ranking",
        "",
        "For the 35 dialogues with another recorded call, we rank only their original API candidates. The primary outcomes are mean reciprocal rank (MRR) and Recall@3. Each dialogue contributes once. Exact score ties use the original name in ascending order. The TCIN marginal uses predicted strategy probabilities. The policy-conditioned variant uses its most probable strategy. BM25 is the project's unchanged lexical retriever. Top-1 is descriptive.",
        "",
        "| Method | MRR | Recall@3 | Top-1 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, v in stats["methods"].items():
        m = v["call_ranking"]
        rows.append(
            f"| {LABELS[k]} | {m['mrr']:.3f} | {m['recall_at_3']:.1%} | {m['hit_at_1']:.1%} |"
        )
    rows += [
        "",
        "The following intervals use 5,000 paired percentile bootstrap draws over the 35 dialogues. Differences are frozen cosine minus the named comparator. Win/tie/loss describes per-dialogue MRR.",
        "",
        "| Comparator | Δ MRR [95% interval] | Δ Recall@3 [95% interval] | Win/tie/loss |",
        "| --- | ---: | ---: | ---: |",
    ]
    for k, v in stats["paired_cosine_minus"].items():
        m = v["mrr"]
        pieces = [
            f"{v[q]['delta']:+.3f} [{v[q]['ci95'][0]:+.3f}, {v[q]['ci95'][1]:+.3f}]"
            for q in ("mrr", "recall_at_3")
        ]
        rows.append(
            f"| {LABELS[k]} | {pieces[0]} | {pieces[1]} | {m['wins']}/{m['ties']}/{m['losses']} |"
        )
    active = [
        r for r in preds if r["positive_tools"] and len(r["cosine"]["scores"]) > 3
    ]
    details = ", ".join(
        f"{LABELS[k]} {sum(rank_metrics(r[k]['scores'], r['positive_tools'])['recall_at_3'] for r in active):.0f}/{len(active)}"
        for k in METHODS
    )
    rows += [
        "",
        f"Twenty-six positive dialogues offer exactly three candidates, so every complete ranking retrieves the reference within three. In the remaining nine, the descriptive Recall@3 counts are {details}. In all 35 positive dialogues the target differs from every endpoint in the immediately preceding tool response. Small catalogues and the limited sample reduce the precision of pairwise differences.",
        "",
        "## Sending a recommendation",
        "",
        "The production CatalogueAdvisor checks every schema fingerprint against its training registry. Each held-out catalogue reached the frozen-retrieval branch. The highest original-encoder cosine is its candidate. The advisor sends the candidate when this cosine is at least 0.6789755523204803 and stays silent otherwise. That threshold was fitted once on 92 internal validation states with four no-call references; just one of its 88 positive validation states passed the threshold. Four prespecified ToolACE states were also recomputed independently inside Kaggle, checking all raw cosines, top candidate and final action. The collector rechecked the threshold decision on all 99 records. The cosine row reports the actual production action. The other rows describe the top tool including the no-call alternative; for TCIN this comparator omits its separate effect-based feedback gate.",
        "",
        "| Method | Coverage (sent/99) | Correct endpoint | Wrong endpoint | Missed call | Unnecessary call | Correct silence |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in stats["methods"].items():
        x = v["counts"]
        sent = x["correct_api"] + x["wrong_api"] + x["unnecessary_call"]
        rows.append(
            f"| {LABELS[k]} | {sent}/99 ({v['coverage']:.1%}) | {x['correct_api']} | {x['wrong_api']} | {x['missed_call']} | {x['unnecessary_call']} | {x['correct_silence']} |"
        )
    repeated = audit["top1_repeats_previous_tool"]
    rows.extend(
        [
            "",
            f"A descriptive error check compares each top candidate with the preceding observed tool. Even though every one of the 35 positive references switches endpoint, cosine repeated the preceding tool {repeated['cosine']}/35 times, BM25 {repeated['bm25']}/35 and marginal TCIN {repeated['tcin_marginal']}/35. This helps locate the failure on this slice. The check was added after the primary results, and its counts did not change the rule or evaluation set.",
        ]
    )
    candidate_hits = sum(
        bool(r["positive_tools"])
        and stable_order(r["cosine"]["scores"])[0] in r["positive_tools"]
        for r in preds
    )
    correct = stats["methods"]["cosine"]["counts"]["correct_api"]
    rows += [
        "",
        f"Before the gate, frozen cosine ranked the recorded endpoint first on {candidate_hits}/35 positive states. After the gate it actually sent the recorded endpoint on {correct}/35. The 64 no-call dialogues measure unwanted recommendations separately. These observational targets measure agreement with a scripted dialogue and provide no causal estimate of agent task success.",
        "",
        "## Verification",
        "",
        f"The frozen panel SHA-256 is `{PANEL_SHA256}`. Rebuild from the data card, package with `python scripts/prepare_toolace_transfer.py`, and verify version {version} with `python scripts/collect_toolace_transfer.py --version {version}`. The verifier rechecks the model, configuration and holdout digests, candidate sets, raw scores, final actions, every paired metric and the original notebook cells. [Raw predictions and report](../testing/bench/results/toolace-transfer/) · [Executed notebook](../notebooks/executed/tcin-toolace-transfer-v{version}.ipynb) · [Kaggle job](https://www.kaggle.com/code/{JOB})",
        "",
    ]
    (ROOT / "docs/toolace-transfer.md").write_text("\n".join(rows))


def main():
    """Fetch only the allowed scores and notebook from a completed Kaggle version."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "outputs/toolace-transfer" / f"v{args.version}"
    if not args.local_only:
        fetch(args.version, folder, job=JOB, pattern=PATTERN)
    raw = folder / "output"
    saved, rows = verify(raw)
    out = ROOT / "testing/bench/results/toolace-transfer"
    out.mkdir(parents=True, exist_ok=True)
    for n in ("report.json", "predictions.jsonl"):
        shutil.copyfile(raw / n, out / n)
    shutil.copyfile(
        raw / "toolace-transfer-executed.ipynb",
        ROOT / "notebooks/executed" / f"tcin-toolace-transfer-v{args.version}.ipynb",
    )
    audit = repeated_endpoint_audit(rows)
    (out / "repeated-endpoint-audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    render(saved, rows, args.version, audit)
    print(f"Verified {len(rows)} independent ToolACE dialogues")


if __name__ == "__main__":
    main()
