"""Download and validate the pinned, CPU-only API-Bank transfer evaluation."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from testing.bench.external_transfer import (
    METHODS,
    digest,
    load,
    registered_inputs,
    summarize,
)

JOB = "denismuradyan/tcin-api-bank-transfer"
PATTERN = r"(^|/)(summary\.json|predictions\.jsonl|external-transfer-executed\.ipynb)$"


def fetch(version, destination, *, job=JOB, pattern=PATTERN):
    """Read the exact completed private version and only the listed artifacts."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    from kaggle import api

    ref = f"{job}/{version}"
    status = str(api.kernels_status(ref).status).split(".")[-1]
    if status != "COMPLETE":
        raise ValueError(f"{ref} has status {status}")
    token = None
    while True:
        _, token = api.kernels_output(
            ref,
            path=str(destination),
            file_pattern=pattern,
            force=True,
            quiet=True,
            page_size=100,
            page_token=token,
        )
        if not token:
            break


def verify(folder):
    """Recompute all reported metrics from the downloaded per-state rank intervals."""
    ref_rows, schemas, _, manifest = registered_inputs(ROOT / "data/api-bank/annotated")
    saved = load(folder / "summary.json")
    rows_path = folder / "predictions.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    if [r["id"] for r in ref_rows] != [r["id"] for r in rows]:
        raise ValueError("State identities or ordering do not match")
    expected_weights = load(ROOT / "testing/bench/manifests/cpu-harrier-v1.json")[
        "checkpoint_sha256"
    ]["harrier-270m"]
    if (
        saved["checkpoint_sha256"] != expected_weights
        or saved["source_manifest"] != manifest
    ):
        raise ValueError("Unexpected trained weights or evaluation panel")
    if digest(rows_path) != saved["predictions_sha256"] or saved["device"] != "cpu":
        raise ValueError("Changed predictions or an unexpected device")
    candidates = {s["name"] for s in schemas} | {"NO_TOOL"}
    for row, ref in zip(rows, ref_rows):
        if (row["reference"], row["dialogue_id"], row["context_sha256"]) != (
            ref["observed_next_tool"],
            ref["dialogue_id"],
            ref["context_sha256"],
        ):
            raise ValueError("Reference or prefix mismatch")
        for method in METHODS:
            rank = row[method]
            if not 1 <= rank["gold_rank"][0] <= rank["gold_rank"][1] <= len(candidates):
                raise ValueError("Invalid rank interval")
            if len(set(rank["top5"])) != 5 or not set(rank["top5"]) <= candidates:
                raise ValueError("Invalid top five")
    if summarize(rows) != saved["methods"]:
        raise ValueError("Per-state ranking metrics disagree with the notebook report")
    executed = load(folder / "external-transfer-executed.ipynb")
    source = load(ROOT / "notebooks/external-transfer.ipynb")
    if [c["source"] for c in executed["cells"]] != [
        c["source"] for c in source["cells"]
    ]:
        raise ValueError("Executed notebook differs from its saved source")
    for cell in executed["cells"]:
        if cell["cell_type"] == "code" and (
            not cell["execution_count"]
            or any(o["output_type"] == "error" for o in cell["outputs"])
        ):
            raise ValueError("Incomplete executed notebook")
    return saved


def paired_call_intervals(rows, repeats=5000, seed=42179):
    """Resample whole call-bearing dialogues for MRR deltas with fixed tie handling."""
    import random
    from collections import defaultdict
    from statistics import quantiles

    from testing.bench.external_transfer import rank_metrics

    grouped = defaultdict(list)
    for row in rows:
        if row["reference"] != "NO_TOOL":
            grouped[row["dialogue_id"]].append(row)
    groups = [grouped[key] for key in sorted(grouped)]
    report = {}
    for baseline in ("bm25", "support_frequency", "always_no_tool"):
        rng = random.Random(seed)
        pairs = []
        for group in groups:
            delta = sum(
                rank_metrics(r["tcin_marginal"]["gold_rank"])["mrr"]
                - rank_metrics(r[baseline]["gold_rank"])["mrr"]
                for r in group
            )
            pairs.append((delta, len(group)))
        differences = []
        for _ in range(repeats):
            selected = rng.choices(pairs, k=len(pairs))
            differences.append(
                sum(p[0] for p in selected) / sum(p[1] for p in selected)
            )
        cutoffs = quantiles(differences, n=1000, method="inclusive")
        report[baseline] = {
            "delta_mrr": sum(p[0] for p in pairs) / sum(p[1] for p in pairs),
            "percentile_95": [cutoffs[24], cutoffs[974]],
        }
    return {
        "cohort": "observed next call",
        "clusters": len(groups),
        "draws": repeats,
        "seed": seed,
        "unit": "dialogue",
        "tcin_marginal_minus": report,
    }


def collect(version, local_only):
    """Retain the checked scientific artifacts without publishing the derived dataset."""
    raw = ROOT / "outputs/external-transfer" / f"v{version}"
    if not local_only:
        fetch(version, raw)
    folder = raw / "output"
    saved = verify(folder)
    public = ROOT / "testing/bench/results/external-transfer"
    public.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "predictions.jsonl"):
        shutil.copyfile(folder / name, public / name)
    entries = [
        json.loads(line)
        for line in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    (public / "paired-call-mrr.json").write_text(
        json.dumps(paired_call_intervals(entries), indent=2) + "\n"
    )
    executed = ROOT / "notebooks/executed" / f"tcin-api-bank-transfer-v{version}.ipynb"
    shutil.copyfile(folder / "external-transfer-executed.ipynb", executed)
    print(
        f"Verified {saved['source_manifest']['eval_states']} states, {len(METHODS)} methods; {executed.name}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int)
    parser.add_argument("--local-only", action="store_true")
    arguments = parser.parse_args()
    collect(arguments.version, arguments.local_only)
