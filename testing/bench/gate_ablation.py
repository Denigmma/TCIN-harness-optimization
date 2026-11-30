"""Isolate the deployed effect threshold using paired frozen Service World rollouts."""

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

from tcin_harness.world import tool_schemas
from tcin_model.data import NO_TOOL, STRATEGIES, load_records
from tcin_model.kaggle_eval import data_mount, find_checkpoints, normalize_hashes
from tcin_model.proxy_eval import experiment, quantify, read_traces
from testing.bench.cpu_inference import hardware, write_json

TIER = "harrier-270m"
NAMESPACE = "heldout-policy-eval-v1"
POLICIES = ("gated", "always")
MODES = ("once", "repeat")


def fingerprint(value):
    """Hash a deterministic JSON serialization including UTF-8 text and array order."""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


class SharedDecisions:
    """Encode each input once for both deployment policies and both time horizons."""

    def __init__(self, predict):
        self.predict = predict
        self.schemas = tool_schemas()
        self.names = {s["name"] for s in self.schemas} | {NO_TOOL}
        self.scores = {}
        self.visits = defaultdict(Counter)

    def policy(self, name, mode):
        """Expose the native effect gate or bypass only its send/suppress bit."""
        if name not in POLICIES or mode not in MODES:
            raise ValueError("Unknown evaluation arm")

        def suggest(message, events):
            context = message + "\n" + json.dumps(events, ensure_ascii=False)
            if context not in self.scores:
                out = self.predict({"context": context, "tools": self.schemas})
                c, u, effect = out["strategy"], out["tool"], out["estimated_effect"]
                if c not in STRATEGIES or u not in self.names:
                    raise ValueError("Invalid deployed action")
                if not math.isfinite(effect) or out["intervene"] != (effect > 0):
                    raise ValueError("Unexpected checkpoint gate")
                self.scores[context] = (c, u, effect)
            self.visits[context][f"{mode}/{name}"] += 1
            c, u, effect = self.scores[context]
            return (c, u) if name == "always" or effect > 0 else None

        return suggest

    def audit(self):
        """Publish compact action and visitation evidence without disclosing context text."""
        return [
            {
                "context_sha256": fingerprint(context),
                "strategy": c,
                "tool": u,
                "effect": effect,
                "counts": dict(self.visits[context]),
            }
            for context, (c, u, effect) in self.scores.items()
        ]


def paired(arms):
    """Match both feedback trajectories and check their complete cloned silent controls."""
    rows = []
    seen = set()
    for gated, always in zip(arms["gated"], arms["always"], strict=True):
        fields = ("state_id", "request_id", "family", "seed")
        if any(gated[k] != always[k] for k in fields):
            raise ValueError("Mismatched rollout identity")
        identity = (gated["state_id"], gated["seed"])
        if identity in seen or gated["control"] != always["control"]:
            raise ValueError("Duplicate seed or mismatched silent trajectory")
        seen.add(identity)
        row = {k: gated[k] for k in fields}
        row.update(
            control=gated["control"], gated=gated["advised"], always=always["advised"]
        )
        rows.append(row)
    return rows


def compare(rows):
    """Give direct paired effects, policy-to-control changes and action counts."""

    def contrasts(treated, control):
        return quantify(
            [{**row, "control": row[control], "advised": row[treated]} for row in rows]
        )

    actions = {}
    for name in POLICIES:
        table = defaultdict(Counter)
        for row in rows:
            for hint in row[name]["feedback"]:
                counts = table[hint["strategy"] + "/" + hint["tool"]]
                counts["sent"] += 1
                counts["changed_next_action"] += int(hint["changed_next_action"])
        actions[name] = dict(table)
    by_request = {}
    for key in sorted({r["request_id"] for r in rows}):
        group = [r for r in rows if r["request_id"] == key]
        by_request[key] = {
            "pairs": len(group),
            **{k: sum(r[k]["success"] for r in group) for k in ("control", *POLICIES)},
        }
    joint = Counter(
        "".join(str(int(r[k]["success"])) for k in ("control", *POLICIES)) for r in rows
    )
    return {
        "gated_vs_silence": contrasts("gated", "control"),
        "always_vs_silence": contrasts("always", "control"),
        "gated_vs_always": contrasts("gated", "always"),
        "control_sha256": fingerprint(
            [(r["state_id"], r["seed"], r["control"]) for r in rows]
        ),
        "different_tool_trajectories": sum(
            r["gated"]["events"] != r["always"]["events"] for r in rows
        ),
        "different_final_answers": sum(
            r["gated"]["answer"] != r["always"]["answer"] for r in rows
        ),
        "different_environment_effects": sum(
            r["gated"]["effects"] != r["always"]["effects"] for r in rows
        ),
        "success_pattern_control_gated_always": dict(sorted(joint.items())),
        "actions": actions,
        "by_request": by_request,
    }


def run(project, output):
    """Restore the full published model on CPU and execute fresh paired continuations."""
    import torch

    from tcin_model.predict import Predictor

    if not Path("/kaggle/working").is_dir() or torch.cuda.is_available():
        raise RuntimeError("The full checkpoint comparison requires Kaggle CPU")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    inputs = Path("/kaggle/input")
    data = data_mount(inputs, Path("/kaggle/temp/gate-data"))
    _, hashes = load_records(data)
    traces, trace_sha256 = read_traces(data)
    pinned = json.loads(
        (project / "testing/bench/manifests/cpu-harrier-v1.json").read_text()
    )
    config = json.loads((project / "configs/encoders.json").read_text())
    ckpt, info = find_checkpoints(inputs, config, hashes, tiers=(TIER,))[TIER]
    weights = pinned["checkpoint_sha256"][TIER]
    if normalize_hashes(hashes) != pinned["data_sha256"] or any(
        info["artifact_sha256"]["checkpoint/" + k] != sha for k, sha in weights.items()
    ):
        raise ValueError("Data or checkpoint differs from pinned run")
    start = time.perf_counter()
    predict = Predictor.from_checkpoint(ckpt, device="cpu")
    modules = (predict.model.heads, predict.model.backbone)
    if any(m.training for m in modules) or any(
        p.dtype != torch.float32 or p.device.type != "cpu"
        for m in modules
        for p in m.parameters()
    ):
        raise ValueError("A component is training or outside FP32 CPU")
    model_load = time.perf_counter() - start
    shared = SharedDecisions(predict.predict)
    report = {
        "seed_namespace": NAMESPACE,
        "repetitions": 4,
        "dtype": "float32",
        "source_sha256": trace_sha256,
        "checkpoint_sha256": weights,
        "data_sha256": normalize_hashes(hashes),
        "backbone_revision": config[TIER]["revision"],
        "hardware": hardware(torch),
        "model_load_seconds": model_load,
        "modes": {},
    }
    for mode in MODES:
        arms = {}
        for name in POLICIES:
            arms[name] = experiment(
                traces, shared.policy(name, mode), mode, 4, NAMESPACE
            )
            print(
                f"{mode} / {name}: {len(arms[name])} pairs, {len(shared.scores)} unique predictions",
                flush=True,
            )
        rows = paired(arms)
        result = compare(rows)
        s = result["gated_vs_always"]
        if (s["pairs"], s["states"], s["request_clusters"], s["families"]) != (
            192,
            48,
            8,
            2,
        ):
            raise ValueError("Unexpected test split or rollout count")
        with (output / f"{mode}-trajectories.jsonl").open("w") as dst:
            for r in rows:
                dst.write(json.dumps(r, ensure_ascii=False) + "\n")
        report["modes"][mode] = result
    if (
        report["modes"]["once"]["control_sha256"]
        != report["modes"]["repeat"]["control_sha256"]
    ):
        raise ValueError("Silent control differs across modes")
    audit = shared.audit()
    write_json(output / "context-scores.json", audit)
    report["unique_model_calls"] = len(audit)
    report["total_decision_visits"] = sum(sum(r["counts"].values()) for r in audit)
    report["initial_candidates"] = dict(
        Counter(
            ("send/" if r["effect"] > 0 else "suppress/")
            + r["strategy"]
            + "/"
            + r["tool"]
            for r in audit
            if r["counts"].get("once/gated", 0)
        )
    )
    report["total_seconds"] = time.perf_counter() - start
    write_json(output / "summary.json", report)
    return report
