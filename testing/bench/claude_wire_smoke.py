"""Measure real Claude Code Messages envelopes for two offline Workbench arms."""

import argparse
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median

from claude_agent_sdk._cli_version import __cli_version__

from tcin_harness import run_turn

from .run_v2 import DATA, corpus
from .v2_grader import grade


def measure():
    """Verify both turns per family and aggregate bytes at the actual SDK boundary."""
    manifest, cases, gold = corpus(DATA)
    ids = [f + "-01" for f in manifest["families"]]
    report = {
        "sdk": version("claude-agent-sdk"),
        "bundled_cli": __cli_version__,
        "actor": "offline-scripted",
        "harness": "claude-agent-sdk",
        "corpus_sha256": manifest["sha256"],
        "cases": ids,
        "arms": {},
    }
    for name in ("silence", "fixed-message"):
        all_decisions = []
        routes = Counter()
        passed = sent = 0
        advisor = (
            None
            if name == "silence"
            else lambda _: {
                "feedback": "Check the latest tool result before the next decision."
            }
        )
        for ident in ids:
            case = cases[ident]
            state = case["world"]
            history = []
            for i, text in enumerate(case["messages"]):
                result = run_turn(
                    message=text,
                    history=history,
                    state=state,
                    actor_id="offline-scripted",
                    harness_id="claude-agent-sdk",
                    advisor=advisor,
                )
                if result["status"] != "completed":
                    raise RuntimeError(f"Incomplete turn at {ident}/{i + 1}")
                wire = next(e for e in result["trace"] if e["event"] == "claude_wire")
                routes.update(wire["routes"])
                for step, req in enumerate(wire["requests"], 1):
                    all_decisions.append(
                        {
                            "id": ident,
                            "turn": i + 1,
                            "step": step,
                            **{
                                k: req[k]
                                for k in (
                                    "request_bytes",
                                    "provider_body_bytes",
                                    "system_bytes",
                                    "tools_bytes",
                                    "message_bytes",
                                    "visible_hints",
                                    "provider_body_sha256",
                                    "tool_count",
                                )
                            },
                        }
                    )
                sent += result["metrics"]["feedback_messages"]
                passed += int(
                    grade(
                        case,
                        gold[ident]["turns"],
                        i,
                        result["state"],
                        result["answer"],
                        result["trace"],
                    )["success"]
                )
                history, state = result["history"], result["state"]
        if passed != 2 * len(ids) or set(routes) != {"/v1/messages", "/tcin/tool"}:
            raise ValueError(f"Unexpected actor outcome or HTTP route in {name}")
        report["arms"][name] = {
            "turns_passed": passed,
            "observed_routes": dict(routes),
            "delivered_hints": sent,
            "decisions": all_decisions,
            "median_provider_body_bytes": median(
                d["provider_body_bytes"] for d in all_decisions
            ),
            "total_provider_body_bytes": sum(
                d["provider_body_bytes"] for d in all_decisions
            ),
        }
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(measure(), indent=2) + "\n")
