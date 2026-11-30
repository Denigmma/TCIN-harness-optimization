"""Rebuild portable comparisons from locally collected research artifacts."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "testing/bench/results"


def run(*args):
    """Run one report entry point from the repository root."""
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    """Use independently verified outcome and state reports for each available variant."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Require all four tiers, the matched control, four ablations and the ensemble.",
    )
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from testing.bench.compare_policies import REFERENCE, find_results

    directories = find_results()
    encoders = json.loads((ROOT / "configs/encoders.json").read_text())
    expected = {
        *encoders,
        "ensemble",
        *(
            f"{REFERENCE}-{variant}"
            for variant in (
                "without_cf",
                "without_strategy",
                "parallel",
                "without_diagnosis",
                "matched_reference",
            )
        ),
    }
    if args.require_complete and not expected <= directories.keys():
        raise SystemExit(
            "Missing collected policy outputs: "
            + ", ".join(sorted(expected - directories.keys()))
        )
    members = {
        name: folder / "details/test/predictions.jsonl"
        for name, folder in sorted(directories.items())
    }
    if REFERENCE not in members or len(members) < 2:
        raise SystemExit("Collect at least the full 270M and one other policy first")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "outputs/matplotlib-cache"))
    run("scripts/summarize_models.py")
    comparison = []
    audit = []
    for name, path in members.items():
        if name != REFERENCE:
            comparison.extend(["--compare", f"{name}={path}"])
        audit.extend(["--model", name, path])
    run(
        "-m",
        "testing.bench.compare_decisions",
        "--reference",
        f"{REFERENCE}={members[REFERENCE]}",
        *comparison,
        "--output",
        RESULTS / "paired-trained",
    )
    run(
        "data/tau-retail/audit_report.py",
        *audit,
        "--output",
        RESULTS / "retail-audit-trained.json",
    )
    run("testing/bench/oracle_diagnostic.py")
    run("-m", "testing.bench.compare_policies")
    if expected <= directories.keys():
        matched = f"{REFERENCE}-matched_reference"
        comparisons = []
        for name in sorted(
            n for n in expected if n.startswith(REFERENCE + "-") and n != matched
        ):
            comparisons.extend(["--compare", f"{name}={members[name]}"])
        run(
            "-m",
            "testing.bench.compare_decisions",
            "--reference",
            f"{matched}={members[matched]}",
            *comparisons,
            "--output",
            RESULTS / "paired-ablation",
        )
        run("-m", "scripts.ablation_report")
    audit_data = json.loads((RESULTS / "retail-audit-trained.json").read_text())
    report = [
        "# Trained policies on the blind retail audit",
        "",
        "Each independent reviewer rated the same 32 previously unreviewed goals. Strategy agreement is exact. Tool overlap accepts any reference tool and a joint empty tool set. The two internal reviewers agreed with each other on 25 strategies. The constructed silver labels and both reviewers represent separate references.",
        "",
        "| Policy | Reference | Strategy agreement | Tool overlap | Exact strategy and tool set |",
        "|---|---|---:|---:|---:|",
    ]
    for name, refs in audit_data["predictions"].items():
        for ref, cell in refs.items():
            v = cell["overall"]
            report.append(
                f"| {name} | {ref} | {v['strategy_agreement']:.1%} | "
                f"{v['tool_any_overlap_or_both_empty']:.1%} | {v['joint_strategy_and_tool_set_exact']:.1%} |"
            )
    (ROOT / "docs/retail-audit-models.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
