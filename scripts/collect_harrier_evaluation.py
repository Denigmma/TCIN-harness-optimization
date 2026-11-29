"""Validate a downloaded, versioned policy evaluation against its row and trajectory records."""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    """Read a single small JSON output."""
    return json.loads(path.read_text())


def lines(path):
    """Read one record per line from the compressed report's extracted payload."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def verify(download, version):
    """Reconstruct metrics and reject missing decisions, inconsistent controls or truncated outputs."""
    from tcin_model.kaggle_eval import TIERS
    from tcin_model.proxy_eval import quantify
    from tcin_model.report import summary

    (members_file,) = download.rglob("members.json")
    root = members_file.parent
    metadata = load(members_file)
    final = load(root / "summary.json")
    if set(metadata) != set(TIERS) or set(final) != {*TIERS, "ensemble"}:
        raise ValueError("Unexpected evaluation members")
    book = root / "evaluation-executed.ipynb"
    cells = load(book)["cells"]
    if not all(
        c["execution_count"] is not None
        and all(o["output_type"] != "error" for o in c["outputs"])
        for c in cells
        if c["cell_type"] == "code"
    ):
        raise ValueError("Evaluation notebook did not finish")
    for filename in (
        "ranking-by-source.csv",
        "paired-policy-results.csv",
        "paired-policy-delta.png",
    ):
        if (root / filename).stat().st_size <= 0:
            raise ValueError(f"Empty output: {filename}")
    reference_ids = None
    reference_controls = {}
    for model, outputs in final.items():
        rows = lines(root / model / "details/test/predictions.jsonl")
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)) or (
            reference_ids is not None and ids != reference_ids
        ):
            raise ValueError("Mismatch in held-out state IDs")
        reference_ids = ids
        report = load(root / model / "details/test/report.json")
        if (
            summary(rows) != report["overall"]
            or report["overall"] != outputs["overall"]
        ):
            raise ValueError(f"State scores mismatched: {model}")
        if set(report["groups"]) != {
            "source",
            "gold_strategy",
            "gold_no_tool",
            "intervene",
        }:
            raise ValueError(f"Missing groups: {model}")
        for entry in outputs["proxy"]:
            mode = entry["mode"]
            pairs = lines(root / model / "proxy" / mode / "pairs.jsonl")
            recalculated = quantify(pairs)
            if any(recalculated[k] != v for k, v in entry.items() if k in recalculated):
                raise ValueError(f"Proxy outcomes mismatch: {model}/{mode}")
            key_values = {(r["state_id"], r["seed"]): r["control"] for r in pairs}
            if len(key_values) != len(pairs) or (
                reference_controls and key_values != reference_controls
            ):
                raise ValueError(f"Paired control branches differ: {model}/{mode}")
            reference_controls = key_values
            if entry != load(root / model / "proxy" / mode / "summary.json"):
                raise ValueError("Summary was not written from the selected mode")
    smoke_file = root / "smoke.json"
    emitted_smoke = any(
        "native_smoke" in str(item.get("text", ""))
        for cell in cells
        for item in cell.get("outputs", [])
    )
    if emitted_smoke and not smoke_file.is_file():
        raise FileNotFoundError(
            "Notebook emitted native smoke results but smoke.json is absent"
        )
    smoke = load(smoke_file) if smoke_file.is_file() else None
    if smoke is not None:
        control, advised = smoke["arms"]["control"], smoke["arms"]["advised"]
        if (
            smoke["actor"] != "offline-scripted"
            or smoke["harness"] != "native"
            or smoke["checkpoint"] != "harrier-270m/full"
            or control["advisor_calls"] != 0
            or advised["advisor_calls"] != advised["tool_calls"]
            or advised["advisor_calls"] <= 0
            or advised["estimated_cost_usd"] != 0
        ):
            raise ValueError("Native smoke counts or checkpoint identity do not match")
    target = (
        ROOT / "notebooks/executed" / f"tcin-harrier-policy-evaluation-v{version}.ipynb"
    )
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(book, target)
    return final, metadata, smoke


def markdown(results, metadata, smoke, version):
    """Write the factual evaluation record from checked files."""
    url = f"https://www.kaggle.com/code/denismuradyan/tcin-harrier-policy-evaluation/versions/{version}"
    header = [
        "# Held-out evaluation of the Harrier checkpoints",
        "",
        (
            f"The two full checkpoints and their equal-weight ensemble were scored on the same held-out states. "
            f"Their selected validation epochs were {metadata['harrier-270m']['selected_epoch']} (270M) "
            f"and {metadata['harrier-0.6b']['selected_epoch']} (0.6B). [Executed Kaggle notebook, version {version}]({url})"
        ),
        "",
        "| Policy | Source | States | Strategy accuracy | Tool MRR | Joint accuracy | Hints |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for model, result in results.items():
        for source, item in result["sources"].items():
            header.append(
                f"| {model} | {source} | {item['n']} | {item['strategy_correct']:.3f} | "
                f"{item['tool_mrr']:.3f} | {item['joint_correct']:.3f} | {item['active']} |"
            )
    first = next(iter(results.values()))["proxy"][0]
    header.extend(
        [
            "",
            (
                f"The replay experiment used {first['states']} post-tool checkpoints from "
                f"{first['request_clusters']} separate requests across {first['families']} held-out domains. "
                f"The scripted actor completed each checkpoint under {first['paired_repetitions']} fresh paired seeds. "
                "The interval resamples whole requests and includes all of their states and repetitions."
            ),
            "",
            "| Policy | Timing | Success without / with TCIN | Paired change | 95% request bootstrap | Wins / losses | Hints / changed actions |",
            "|---|---|---:|---:|---|---:|---:|",
        ]
    )
    positive = []
    for model, result in results.items():
        for item in result["proxy"]:
            low, high = item["paired_cluster_ci95"]
            if low > 0:
                positive.append(f"{model} ({item['mode']})")
            header.append(
                f"| {model} | {item['mode']} | {item['success_control']:.3f} / {item['success_advised']:.3f} | "
                f"{item['paired_delta']:+.3f} | [{low:+.3f}, {high:+.3f}] | {item['wins']} / {item['losses']} | "
                f"{item['hints_emitted']} / {item['next_actions_changed_by_hints']} |"
            )
    header.extend(
        [
            "",
            (
                "The positive bootstrap intervals belong to "
                + ", ".join(positive)
                + "."
                if positive
                else "None of the six request-cluster bootstrap intervals lies strictly above zero."
            )
            + " This experiment measures a stochastic simulator with a fixed compliance policy. "
            "The two test domains share training-time tool signatures. Transfer to LLM actors and new APIs requires the separate harness benchmark.",
        ]
    )
    if smoke is not None:
        arms = smoke["arms"]
        header.extend(
            [
                "",
                (
                    f"In a separate native harness smoke, the offline scripted actor made "
                    f"{arms['control']['actor_calls']} actor decisions and {arms['control']['tool_calls']} tool calls without TCIN. "
                    f"With the trained 270M checkpoint it made {arms['advised']['actor_calls']} decisions, "
                    f"{arms['advised']['tool_calls']} tool calls and {arms['advised']['advisor_calls']} actual advisor calls. "
                    f"{arms['advised']['feedback_messages']} suggestions reached its history. "
                    f"The grading outcomes were {arms['control']['outcome']['success']} and {arms['advised']['outcome']['success']}, respectively. "
                    "This smoke checks the integration point and checkpoint loading."
                ),
            ]
        )
    return "\n".join(header) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    report, members, smoke = verify(args.download, args.version)
    (ROOT / "docs/harrier-evaluation.md").write_text(
        markdown(report, members, smoke, args.version)
    )
    print("Evaluation notebook, metrics and paired trajectories verified")
