"""Regrade Kaggle's frozen workbench checkpoint receipts and publish its CPU measurements."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
JOB = "denismuradyan/tcin-workbench-acceptance"
PATTERN = r"(^|/)(workbench-acceptance(?:-executed\.ipynb|\.json)|arms/[^/]+/(arm\.json|receipts/[^/]+\.json|summary-[^/]+\.json))$"


def fetch(version, dest):
    """Fetch only the measured artifacts from an exact completed private notebook."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    from kaggle import api

    ref = f"{JOB}/{version}"
    status = str(api.kernels_status(ref).status).split(".")[-1]
    if status != "COMPLETE":
        raise RuntimeError(f"{ref} has status {status}")
    import re
    import time
    from concurrent.futures import ThreadPoolExecutor

    import requests
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiListKernelSessionOutputRequest,
    )

    query = ApiListKernelSessionOutputRequest()
    query.user_name, query.kernel_slug = JOB.split("/")
    query.version_label = f"v{version}"
    query.page_size = 100
    selected = []
    with api.build_kaggle_client() as client:
        while True:
            page = client.kernels.kernels_api_client.list_kernel_session_output(query)
            selected.extend(
                item for item in page.files if re.search(PATTERN, item.file_name)
            )
            if not page.next_page_token:
                break
            query.page_token = page.next_page_token

    def retrieve(item):
        path = (dest / item.file_name).resolve()
        if not path.is_relative_to(dest.resolve()):
            raise ValueError("Invalid artifact filename")
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                response = requests.get(item.url, timeout=(12, 45))
                response.raise_for_status()
                json.loads(response.content)
                tmp = path.with_suffix(".partial")
                tmp.write_bytes(response.content)
                tmp.replace(path)
                return
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise RuntimeError(f"Failed to download {item.file_name}") from None
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(retrieve, selected))


def collect(folder, version):
    """Verify every grade, decision byte count and thresholded feedback counter before publication."""
    from testing.bench.run_v2 import corpus
    from testing.bench.workbench_acceptance import FROZEN, read, summarize

    report = read(folder / "workbench-acceptance.json")
    audit = read(ROOT / "testing/bench/manifests/cpu-harrier-v1.json")
    manifest, cases, gold = corpus(ROOT / "data/workbench-v2")
    ids = [f + "-01" for f in manifest["families"]]
    if (
        report["case_ids"] != ids
        or report["corpus_sha256"] != manifest["sha256"]
        or manifest["sha256"] != FROZEN
    ):
        raise ValueError("Selected panel differs")
    if report["checkpoint_sha256"] != audit["checkpoint_sha256"]["harrier-0.6b"]:
        raise ValueError("Checkpoint bytes differ")
    rows, decisions = summarize(folder, cases, gold, ids)
    if rows != report["turns"] or decisions != [
        {k: v for k, v in d.items() if k != "local_o200k_tokens"}
        for d in report["decisions"]
    ]:
        raise ValueError("Native traces and the published report differ")
    if any(d["local_o200k_tokens"] <= 0 for d in report["decisions"]):
        raise ValueError("Token estimate is incomplete")
    book = folder / "workbench-acceptance-executed.ipynb"
    if any(
        c.get("execution_count") is None
        or any(o["output_type"] == "error" for o in c["outputs"])
        for c in read(book)["cells"]
        if c["cell_type"] == "code"
    ):
        raise ValueError("Notebook execution is incomplete")
    copy = ROOT / f"notebooks/executed/tcin-workbench-acceptance-v{version}.ipynb"
    shutil.copyfile(book, copy)
    report["kernel"] = f"{JOB}/{version}"
    report["executed_notebook_sha256"] = hashlib.sha256(copy.read_bytes()).hexdigest()
    report["aggregate"] = {}
    for condition in ("silence", "checkpoint"):
        turns = [r for r in rows if r["condition"] == condition]
        states = [r for r in report["decisions"] if r["condition"] == condition]
        report["aggregate"][condition] = {
            "turns": len(turns),
            "passed": sum(r["passed"] for r in turns),
            **{
                k: sum(r[k] for r in turns)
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
            "median_input_bytes": median(r["input_bytes"] for r in states),
            "sum_o200k_tokens": sum(r["local_o200k_tokens"] for r in states),
            "median_o200k_tokens": median(r["local_o200k_tokens"] for r in states),
        }
    target = ROOT / "testing/bench/results/workbench-v2/trained-acceptance.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Trained acceptance on Workbench v2",
        "",
        "A private Kaggle CPU notebook ran the normal native Workbench command on the first case from each of ten held-out families. Each arm received the same two sequential user messages. The treatment loaded Harrier 0.6B full. The offline actor followed its deterministic policy. The collector verified all prefixed histories and recalculated every grade from the recorded final state.",
        "",
        "| Condition | Passed turns | Decisions | Tool calls | Advisor calls | Hints | Runtime (s) | Advisor (s) | Median local token estimate per decision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, stats in report["aggregate"].items():
        lines.append(
            f"| {condition} | {stats['passed']}/{stats['turns']} | {stats['model_calls']} | {stats['tool_calls']} | {stats['advisor_calls']} | {stats['feedback_messages']} | {stats['elapsed_seconds']:.2f} | {stats['advisor_seconds']:.2f} | {stats['median_o200k_tokens']:g} |"
        )
    lines += [
        "",
        "The model was selected by validation loss during the upstream training run. The linked measurements pin the corpus and trained components by SHA-256. Native prefix bytes count the compact JSON array of messages and exposed schemas at each decision. The o200k_base column counts that same serialization under a public tokenizer. Provider templates, response tokens and paid usage require a live run. Both arms recorded zero dollars in actor charges. Wall time sums completed turns and excludes initial model loading. Runtime acceptance on this scripted panel measures integration and overhead.",
        "",
        f"[Versioned Kaggle run](https://www.kaggle.com/code/{JOB}/versions/{version}) · [Executed notebook](../notebooks/executed/{copy.name}) · [Complete measurements](../testing/bench/results/workbench-v2/trained-acceptance.json)",
        "",
        "After restoring the versioned raw output, run the collector to verify it locally.",
        "",
        "```bash",
        f".venv/bin/python scripts/collect_workbench_acceptance.py --version {version} --local-only",
        "```",
        "",
    ]
    (ROOT / "docs/workbench-acceptance.md").write_text("\n".join(lines))
    print(report["aggregate"])


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(ROOT))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", type=int, required=True)
    p.add_argument("--local-only", action="store_true")
    args = p.parse_args()
    folder = ROOT / "outputs/workbench-acceptance" / f"v{args.version}"
    if not args.local_only:
        fetch(args.version, folder)
    collect(folder / "output", args.version)
