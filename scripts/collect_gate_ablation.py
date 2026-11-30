"""Verify Kaggle's numerical decisions and rebuild the matched three-way trajectories."""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tcin_model.proxy_eval import experiment, read_traces
from testing.bench.gate_ablation import (
    MODES,
    NAMESPACE,
    POLICIES,
    compare,
    fingerprint,
    paired,
)


def read(path):
    """Read an application JSON artifact."""
    return json.loads(path.read_text())


class AuditReplay:
    """Replay downloaded numerical decisions by input hash and count every consultation."""

    def __init__(self, scores):
        self.scores = {r["context_sha256"]: r for r in scores}
        if len(self.scores) != len(scores):
            raise ValueError("Duplicate state hashes")
        self.visits = defaultdict(Counter)

    def policy(self, mode, name):
        """Reconstruct exactly the feedback visible to the original scripted actor."""

        def feedback(message, events):
            key = fingerprint(message + "\n" + json.dumps(events, ensure_ascii=False))
            row = self.scores[key]
            self.visits[key][f"{mode}/{name}"] += 1
            if name == "gated" and row["effect"] <= 0:
                return None
            return row["strategy"], row["tool"]

        return feedback


def first_divergences(rows):
    """Count the two actual next tool names at the first unequal action of a matched pair."""
    counts = Counter()
    for r in rows:
        arms = []
        for name in POLICIES:
            result = r[name]
            sequence = [(e["tool"], e["arguments"]) for e in result["events"]]
            sequence.append(("FINAL", result["answer"]))
            arms.append(sequence)
        for gated, always in zip(*arms):
            if gated != always:
                counts[gated[0] + " / " + always[0]] += 1
                break
    return dict(counts.most_common())


def collect(download, version):
    """Independently check all seeds, numerical gate decisions and complete control histories."""
    (artifact,) = download.rglob("summary.json")
    directory = artifact.parent
    report = read(artifact)
    scores = read(directory / "context-scores.json")
    pinned = read(ROOT / "testing/bench/manifests/cpu-harrier-v1.json")
    traces, digest = read_traces(ROOT / "data")
    if (
        report["source_sha256"] != digest
        or report["data_sha256"] != pinned["data_sha256"]
        or report["checkpoint_sha256"] != pinned["checkpoint_sha256"]["harrier-270m"]
        or report["dtype"] != "float32"
        or report["seed_namespace"] != NAMESPACE
        or report["repetitions"] != 4
        or report["unique_model_calls"] != len(scores)
    ):
        raise ValueError("Input or checkpoint mismatch")
    replay = AuditReplay(scores)
    extra = {}
    reference_control_sha = (
        "7f55d8d6581ff29c2f7e8dcd576e3258023f88cbb9aeb144ea65af8fc915c33e"
    )
    for mode in MODES:
        arms = {
            name: experiment(traces, replay.policy(mode, name), mode, 4, NAMESPACE)
            for name in POLICIES
        }
        recomputed = paired(arms)
        actual = [
            json.loads(l)
            for l in (directory / f"{mode}-trajectories.jsonl").read_text().splitlines()
        ]
        if actual != recomputed or compare(actual) != report["modes"][mode]:
            raise ValueError(f"Local replay disagrees for mode {mode}")
        if report["modes"][mode]["control_sha256"] != reference_control_sha:
            raise ValueError(
                "Silent histories differ from the original GPU policy comparison"
            )
        extra[mode] = first_divergences(actual)
    if dict(replay.visits) != {r["context_sha256"]: r["counts"] for r in scores}:
        raise ValueError("Unique context visitation counts disagree")
    if report["total_decision_visits"] != sum(
        sum(v.values()) for v in replay.visits.values()
    ):
        raise ValueError("Cache accounting mismatch")
    book = directory / "gate-ablation-executed.ipynb"
    parsed = nbformat.read(book, as_version=4)
    nbformat.validate(parsed)
    if any(
        c.execution_count is None or any(o.output_type == "error" for o in c.outputs)
        for c in parsed.cells
        if c.cell_type == "code"
    ):
        raise ValueError("Unfinished executed notebook")
    tracked = ROOT / "testing/bench/results/gate-ablation"
    tracked.mkdir(parents=True, exist_ok=True)
    report["reference_silent_control_from_harrier_policy_evaluation_v1"] = (
        reference_control_sha
    )
    report["first_different_actions_gated_vs_always"] = extra
    (tracked / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    name = f"tcin-gate-ablation-v{version}.ipynb"
    shutil.copyfile(book, ROOT / "notebooks/executed" / name)
    make_report(report, version, name)


def make_report(report, version, book):
    """Build an English report from the observed outcomes and action counts."""
    d = [
        "# Does the learned effect threshold help?",
        "",
        "We loaded the full trained Harrier 270M once on Kaggle CPU in FP32. For each observed history the checkpoint selected its preferred strategy and its highest-ranked tool under that strategy. The deployed policy sent that pair when its estimated effect was strictly positive. The always-send policy passed the same pair to the actor at every eligible decision. One shared cache served both policies and both modes. The checkpoint, calibration and scores were fixed throughout.",
        "",
        "## Paired outcomes",
        "",
        "| Advice opportunity | Policy | Success / 192 | Wins / losses vs silence | Hints sent | Next actions changed by hints | Mean tool calls |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    if all(r["gated_vs_always"]["ties"] == 192 for r in report["modes"].values()):
        one, every = (report["modes"][m] for m in MODES)
        saved = [
            r["always_vs_silence"]["hints_emitted"]
            - r["gated_vs_silence"]["hints_emitted"]
            for r in (one, every)
        ]
        d[2:2] = [
            (
                f"The threshold changed zero task outcomes in either mode. Relative to always sending, it saved {saved[0]} messages "
                f"on the first-decision comparison and {saved[1]} messages under repeated advice. "
                "All rescues and harmful outcomes relative to silence occurred on the same paired trials. "
                "The measured success gain over silence therefore also occurs when the gate is disabled."
            ),
            "",
        ]
    for mode, r in report["modes"].items():
        silent = r["gated_vs_silence"]
        d.append(
            f"| {mode} | Silence | {round(silent['success_control'] * 192)} | 0 / 0 | 0 | 0 | {silent['mean_control_tool_calls']:.2f} |"
        )
        for name in POLICIES:
            a = r[name + "_vs_silence"]
            d.append(
                f"| {mode} | {name} | {round(a['success_advised'] * 192)} | {a['wins']} / {a['losses']} | {a['hints_emitted']} | {a['next_actions_changed_by_hints']} | {a['mean_advised_tool_calls']:.2f} |"
            )
    d.extend(
        [
            "",
            "| Gated minus always-send | Difference, pp | 95% request-cluster interval, pp | Wins / losses / ties | Different tool histories | Different final answers | Different environment side effects |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for mode, r in report["modes"].items():
        a = r["gated_vs_always"]
        lo, hi = a["paired_cluster_ci95"]
        d.append(
            f"| {mode} | {100 * a['paired_delta']:+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | {a['wins']} / {a['losses']} / {a['ties']} | {r['different_tool_trajectories']} | {r['different_final_answers']} | {r['different_environment_effects']} |"
        )
    d.extend(
        [
            "",
            "Each mode used 48 held-out snapshots from eight original requests in two Service World families, with four fresh continuations per snapshot. A single policy consultation occurred at restored turn zero in once mode. In repeat mode the actor could receive feedback at every step. Every branch used the same fixed seeds, separate compliance draws and eleven-decision ceiling. Each bootstrap replicate sampled eight requests with replacement and retained all their snapshots and seeds. Intervals are percentile intervals from 2,000 replicates with seed 9702. When all observed pairs tie, every resample has difference zero. That degenerate interval does not establish equivalence on new requests.",
            "",
            "## Actions and harm",
            "",
            "| Mode | Suggested strategy / tool | Sent, gate | Changed action, gate | Sent, always | Changed action, always |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for mode, r in report["modes"].items():
        actions = r["actions"]
        for k in sorted(set(actions["always"]) | set(actions["gated"])):
            g = actions["gated"].get(k, {})
            a = actions["always"].get(k, {})
            d.append(
                f"| {mode} | {k} | {g.get('sent', 0)} | {g.get('changed_next_action', 0)} | {a.get('sent', 0)} | {a.get('changed_next_action', 0)} |"
            )
    d.extend(
        [
            "",
            "A changed next action means that the actor, on that exact visible history and random draw, selected a different call, arguments or final answer from its no-hint choice. Once an action differs, repeated advice can lead the actor to different subsequent histories. The table reports actual visits along each policy's trajectories. Both policies still require a checkpoint prediction at an eligible state. Sending fewer hints measures a reduction in messages; end-to-end LLM latency and token savings await a live actor.",
            "",
            "| Mode | Gate avoids harm from always-send | Gate causes harm where always-send preserves success | Gate forgoes a rescue by always-send | Gate rescues where always-send also fails |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mode, r in report["modes"].items():
        p = r["success_pattern_control_gated_always"]
        d.append(
            f"| {mode} | {p.get('110', 0)} | {p.get('101', 0)} | {p.get('001', 0)} | {p.get('010', 0)} |"
        )
    d.extend(
        [
            "",
            "The four columns condition on the same silent outcome and classify policy disagreements. A rescue turns a silent failure into success. Harm turns a silent success into failure. The summary file also contains all joint outcome counts, counts by independent request, and first differing action names in each paired trajectory.",
            "",
            "## Reproduction and scope",
            "",
            f"Across both modes, the two policies consulted the cache {report['total_decision_visits']:,} times on {report['unique_model_calls']:,} distinct histories. The source dataset and trained component hashes were verified before inference. We replayed every downloaded trajectory from its stored visible-context prediction and verified full state and log equality. Silent control histories also matched both modes and the archived Harrier GPU policy evaluation v1, byte-for-byte under canonical serialization. There were no calls to a language model or updates to weights.",
            "",
            "The experiment isolates the inference-time send decision for this checkpoint and scripted actor. The proxy consumes the strategy and tool symbolically. It does not interpret the natural-language template or the four diagnostic scores. Training without counterfactual losses changes the fitted weights and answers a different ablation question. The eight independent requests and one proxy actor limit extrapolation to real LLM behavior.",
            "",
            f"[Kaggle CPU version {version}](https://www.kaggle.com/code/denismuradyan/tcin-gate-ablation/versions/{version}) · [Executed notebook](../notebooks/executed/{book}) · [Verified counts and hashes](../testing/bench/results/gate-ablation/summary.json)",
        ]
    )
    (ROOT / "docs/gate-ablation.md").write_text("\n".join(d) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", type=Path, required=True)
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args()
    collect(args.download, args.version)
