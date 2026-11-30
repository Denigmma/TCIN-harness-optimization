"""Verify both trajectories for each trained harness pair and publish a compact report."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from tcin_harness.evidence import grade_packet, make_packet
from tcin_harness.world import grade, make_case

ROOT = Path(__file__).resolve().parents[1]
JOB = "denismuradyan/tcin-trained-harness-smoke"
OUTPUTS = r"(^|/)(trained-harness-smoke(?:-executed\.ipynb|\.json)|trained-harness-traces\.jsonl)$"


def fetch(version, dest):
    """Fetch only the exact version's small integration artifacts."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    from kaggle import api

    ref = f"{JOB}/{version}"
    status = str(api.kernels_status(ref).status).split(".")[-1]
    if status != "COMPLETE":
        raise RuntimeError(f"{ref}: {status}")
    token = None
    while True:
        _, token = api.kernels_output(
            ref,
            path=str(dest),
            file_pattern=OUTPUTS,
            force=True,
            quiet=True,
            page_size=100,
            page_token=token,
        )
        if not token:
            break


def verify(directory):
    """Cross-check measured counters, messages, graders and original case bytes."""
    from testing.bench.trained_harness_smoke import FRAMEWORKS, HARNESSES, TIER, digest

    summary = json.loads((directory / "trained-harness-smoke.json").read_text())
    traces = [
        json.loads(s)
        for s in (directory / "trained-harness-traces.jsonl").read_text().splitlines()
    ]
    audit = json.loads(
        (ROOT / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    if (
        summary["checkpoint_sha256"] != audit["checkpoint_sha256"][TIER]
        or summary["frameworks"] != FRAMEWORKS
    ):
        raise ValueError("Weight or framework receipt mismatch")
    if (
        summary["actor"] != "offline-scripted"
        or summary["device"] != "cpu"
        or summary["selected_epoch"] != 2
    ):
        raise ValueError("Actor, hardware or checkpoint selection mismatch")
    cases = [
        make_case("library", 77, "book"),
        make_packet("service_credits", 10000, "total"),
    ]
    summaries = {(r["case"], r["harness"]): r for r in summary["results"]}
    expected = {(c["id"], h) for c in cases for h in HARNESSES}
    if set(summaries) != expected or len(traces) != 6 or len(summary["results"]) != 6:
        raise ValueError("Expected six complete pairs")
    for record in traces:
        pair = record["pair"]
        key = (pair["case"], record["harness"])
        row = summaries[key]
        expected.remove(key)
        case = next(c for c in cases if c["id"] == pair["case"])
        if (
            digest(case) != record["initial_case_sha256"]
            or digest(case) != row["initial_case_sha256"]
        ):
            raise ValueError("Wrong initial task, world or attachments")
        control, advised = pair["arms"]["control"], pair["arms"]["advised"]
        if (
            control["history"][:2] != advised["history"][:2]
            or control["history"][1]["content"] != case["message"]
        ):
            raise ValueError("Unequal actor inputs")
        for label, arm in pair["arms"].items():
            actions = [e for e in arm["trace"] if e["event"] == "tool"]
            envelopes = [
                json.loads(m["content"]) for m in arm["history"] if m["role"] == "tool"
            ]
            if len(envelopes) != len(actions):
                raise ValueError("Tool results missing from the message history")
            for event, envelope in zip(actions, envelopes, strict=True):
                if any(
                    event[k] != envelope[k]
                    for k in ("tool", "arguments", "observation")
                ):
                    raise ValueError(
                        "Public observation disagrees with the executed tool"
                    )
                if label == "control":
                    if "advisor" in event or "advisor" in envelope:
                        raise ValueError("Control received a recommendation")
                else:
                    prediction = event["advisor"]
                    if (
                        len(prediction["aspects"]) != 4
                        or not prediction["strategy"]
                        or not prediction["tool"]
                    ):
                        raise ValueError("Missing structured prediction")
                    if prediction["feedback"] != envelope.get("advisor", ""):
                        raise ValueError("Actor did not receive the recorded feedback")
            stats = row["arms"][label]
            checker = (
                grade_packet if case["world"].get("catalogue") == "documents" else grade
            )
            expected_grade = checker(case, arm["state"], arm["answer"])
            if arm["status"] != "completed" or expected_grade != arm["grade"]:
                raise ValueError("Regrading the final state changed its score")
            if any(stats[k] != expected_grade[k] for k in ("checks", "success")):
                raise ValueError("Grade summary disagrees with its trace")
            calls = len(actions) if label == "advised" else 0
            hints = sum("advisor" in item for item in envelopes)
            if (calls, hints, len(actions), 0) != tuple(
                stats[k]
                for k in (
                    "advisor_calls",
                    "feedback_messages",
                    "tool_calls",
                    "cost_usd",
                )
            ):
                raise ValueError("Trace and measured totals differ")
    if expected:
        raise ValueError("Incomplete integration cohort")
    return summary


def publish(directory, version):
    """Retain a measured summary and link to the raw notebook outputs."""
    summary = verify(directory)
    book = directory / "trained-harness-smoke-executed.ipynb"
    cells = json.loads(book.read_text())["cells"]
    if any(
        c.get("execution_count") is None
        or any(o["output_type"] == "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    ):
        raise ValueError("Unfinished CPU notebook")
    notebook = ROOT / f"notebooks/executed/tcin-trained-harness-smoke-v{version}.ipynb"
    shutil.copyfile(book, notebook)
    trace_sha = hashlib.sha256(
        (directory / "trained-harness-traces.jsonl").read_bytes()
    ).hexdigest()
    report_path = ROOT / "testing/bench/results/trained-harness-smoke.json"
    summary.update(kernel=f"{JOB}/{version}", trace_sha256=trace_sha)
    report_path.write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Trained advisor integration across three harnesses",
        "",
        "The production native loop, LangGraph StateGraph and OpenAI Agents SDK Runner each executed the same two tasks on Kaggle CPU. All six matched pairs used a scripted offline actor. The advisor loaded the trained Harrier 270M heads and LoRA adapter selected at epoch 2. Each arm received the same initial state, seed, system and user messages, attachments and tool budget.",
        "",
        "| Harness | Task | Control / advised success | Advisor calls | Hints delivered |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary["results"]:
        c, a = row["arms"]["control"], row["arms"]["advised"]
        lines.append(
            f"| {row['harness']} | {row['case']} | {int(c['success'])} / {int(a['success'])} | {a['advisor_calls']} | {a['feedback_messages']} |"
        )
    lines.extend(
        [
            "",
            "Each control had zero advisor calls. The collector verified four diagnostic scores at every advised tool observation, checked each delivered message against the actor-visible history, and graded both final states again. All actor requests were local. This exercise tests the transport and score plumbing. Volunteer preferences and real-actor effects require separate observations.",
            "",
            f"Frameworks were LangGraph {summary['frameworks']['langgraph']}, OpenAI Agents SDK {summary['frameworks']['openai-agents']} and OpenAI {summary['frameworks']['openai']}. The published JSON pins the checkpoint, backbone and trace digest. The complete per-tool predictions, histories, outcomes and state snapshots are in the versioned notebook output `output/trained-harness-traces.jsonl`. [Kaggle run](https://www.kaggle.com/code/{JOB}/versions/{version}) · [Measured JSON](../testing/bench/results/trained-harness-smoke.json) · [Executed notebook](../notebooks/executed/{notebook.name})",
            "",
            "After restoring the saved outputs, repeat local verification with the following command.",
            "",
            "```bash",
            f".venv/bin/python scripts/collect_trained_harness_smoke.py --version {version} --local-only",
            "```",
            "",
        ]
    )
    (ROOT / "docs/trained-harness-smoke.md").write_text("\n".join(lines))


if __name__ == "__main__":
    # A file-based invocation starts in scripts/, outside the benchmark namespace.
    if not __package__:
        sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    dest = ROOT / "outputs/trained-harness-smoke" / f"v{args.version}"
    if not args.local_only:
        fetch(args.version, dest)
    publish(dest / "output", args.version)
