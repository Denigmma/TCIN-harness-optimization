"""Diagnose archived 8B tool rankings from vectors and small heads only, with no fitting."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tcin_model.data import NO_TOOL, STRATEGIES, describe_tools
from tcin_model.network import TCINHeads
from tcin_model.predict import format_scores
from tcin_model.support_ranker import SupportRanker
from testing.bench.qwen_capacity import checksum, external, read
from testing.bench.qwen_representation import normalize

RESULT = ROOT / "testing/bench/results/ranker-diagnosis-v1"
RAW = ROOT / "outputs/qwen-representation-v1/v1/output"
CAP = ROOT / "testing/bench/results/qwen-capacity-v1"
PROBE = ROOT / "testing/bench/results/qwen-representation-v1"
CHECKPOINT = ROOT / "outputs/qwen3-8b/full/v1/output/qwen3-8b/full/checkpoint"
METHODS = (
    "original_cosine",
    "adapted_cosine",
    "projected_cosine",
    "joint_cosine",
    "head_raw_context",
    "head",
    "head_other_context",
    "head_zero_context",
    "neutral_logit_subtraction",
)


def load_lines(p):
    """Read the released newline-delimited state records in order."""
    return [json.loads(line) for line in p.read_text().splitlines()]


def order(scores, names):
    """Match the frozen evaluation's exact real-API tie rule."""
    return sorted(range(len(names)), key=lambda j: (-float(scores[j]), names[j]))


def ranks(scores, names, gold):
    """Record the first admissible gold rank and the three highest real APIs."""
    idx = order(scores, names)
    return {
        "rank": 1 + next(k for k, i in enumerate(idx) if names[i] in gold),
        "top3": [names[i] for i in idx[:3]],
    }


def summarize(record_list):
    """Aggregate state retrieval metrics; hits are counts, not proportions."""
    n = len(record_list)
    vals = [r["rank"] for r in record_list]
    return {
        "n": n,
        "mrr": fmean(1 / r for r in vals),
        "hit1": sum(r == 1 for r in vals),
        "hit3": sum(r <= 3 for r in vals),
        "median_gold_rank": median(vals),
        "mean_gold_rank": fmean(vals),
        "distinct_top1": len({r["top3"][0] for r in record_list}),
    }


class FrozenHead:
    """Hold only 128-wide projections, attention and output heads in a CPU process."""

    def __init__(self, schema_vecs):
        m = read(CHECKPOINT / "model.json")
        self.module = TCINHeads(4096, 128, "full").eval()
        self.module.load_state_dict(
            load_file(CHECKPOINT / "heads.safetensors", device="cpu")
        )
        self.temps = m["temperatures"]
        self.projected = self.module.tool(torch.from_numpy(schema_vecs.copy()).float())

    def apply(self, x, schema_ids):
        """Mirror the deployed path and expose intermediate vectors and conditional scores."""
        h = self.module
        q = h.context(x.float()).view(1, 1, -1)
        cand = torch.cat((self.projected[schema_ids], h.no_tool), dim=0)
        cat = cand.unsqueeze(0)
        attention, _ = h.attend(q, cat, cat, need_weights=False)
        joint = h.fuse(q + attention).flatten()
        diag = h.critic(joint).sigmoid()
        state = torch.cat((joint, diag))
        p = (h.strategy(state) / self.temps["strategy"]).softmax(0)
        codes = h.strategy_embeddings
        features = torch.cat(
            (
                state.expand(len(codes), len(cand), -1),
                codes[:, None, :].expand(-1, len(cand), -1),
                cand.expand(len(codes), -1, -1),
            ),
            dim=-1,
        )
        logits = h.rank(features).squeeze(-1) / self.temps["tools"]
        tc = logits.softmax(1)
        # Match the publisher's float-to-Python marginalization without an extra float32 sum.
        joint_mass = p.double() @ tc.double()
        return (
            q.flatten().numpy(),
            joint.numpy(),
            p.numpy(),
            tc.numpy(),
            joint_mass.numpy(),
            logits,
        )


def collapse(matrices, names):
    """Measure template-like ordering over a fixed catalogue by separating per-schema and row effects."""
    out = {}
    for method, mat in matrices.items():
        x = np.stack(mat)
        xc = x - x.mean(axis=1, keepdims=True)
        prior = np.repeat(xc.mean(0, keepdims=True), len(x), axis=0)
        scores = np.sum(prior * prior) / np.sum(xc * xc) if np.any(xc) else None
        orders = [order(xi, names) for xi in x]
        inverse = np.argsort(np.asarray(orders), axis=1)
        rho = np.corrcoef(inverse)
        out[method] = {
            "mean_pairwise_spearman": float(rho[np.triu_indices(len(x), 1)].mean()),
            "fixed_schema_share_of_centered_score_variance": float(scores)
            if scores is not None
            else None,
            "distinct_orders": len({tuple(o) for o in orders}),
            "top3_list_counts": dict(
                Counter(
                    " | ".join(names[j] for j in o[:3]) for o in orders
                ).most_common(5)
            ),
        }
    return out


def subsets(head, inputs, saved):
    """Thin a catalogue while preserving the recorded gold and a seeded, nested distractor order."""
    out = {}
    for n in (3, 6, 14, 28, 53):
        entries = []
        for r in inputs:
            full = saved[r["id"]]
            names = r["names"]
            gold = r["gold"]
            assert len(gold) == 1 and len(names) == 53
            gi = names.index(gold[0])
            for seed in range(8):
                distractors = [j for j in range(len(names)) if j != gi]
                random.Random(
                    "ranker-diagnosis-v1/" + r["id"] + "/" + str(seed)
                ).shuffle(distractors)
                ids = sorted([gi, *distractors[: n - 1]])
                new_names = [names[i] for i in ids]
                new_schema = [r["schema_indices"][i] for i in ids]
                p = head.apply(full["context"], new_schema)[4]
                entry = {"id": r["id"], "seed": seed}
                for key, scores in (
                    ("original", full["original_cosine"][ids]),
                    ("adapted", full["adapted_cosine"][ids]),
                    ("restricted_full_head", full["head"][ids]),
                    ("recomputed_head", p[:-1]),
                ):
                    entry[key] = ranks(scores, new_names, gold)
                entries.append(entry)
        out[str(n)] = {
            "draws": len(entries),
            "states": len(inputs),
            "seeds_per_state": 8,
            "metrics": {
                k: summarize([r[k] for r in entries])
                for k in (
                    "original",
                    "adapted",
                    "restricted_full_head",
                    "recomputed_head",
                )
            },
            "rerunning_subset_changes_top1_vs_restrict": sum(
                r["restricted_full_head"]["top3"][0] != r["recomputed_head"]["top3"][0]
                for r in entries
            ),
            "rerunning_subset_changes_gold_rank_vs_restrict": sum(
                r["restricted_full_head"]["rank"] != r["recomputed_head"]["rank"]
                for r in entries
            ),
        }
    return out


def training_support():
    """Summarize actual supervision, task families, strategy and the sentinel frequency."""
    manifest = read(CHECKPOINT.parent / "run.json")
    hashes = {}
    train_rows = []
    for path, digest in manifest["files_sha256"].items():
        relative = Path(*Path(path).parts[-3:])
        local = ROOT / "data" / relative
        if checksum(local.read_bytes()) != digest:
            raise ValueError(f"Different training dataset at {relative}")
        hashes[str(relative)] = digest
        train_rows.extend(r for r in load_lines(local) if r["split"] == "train")
    if len(train_rows) != manifest["split_counts"]["train"]:
        raise ValueError("Train split size disagrees with the archived fit")
    out = {}
    for src in sorted({r["source"] for r in train_rows}):
        rows = [r for r in train_rows if r["source"] == src]
        targets = Counter(t for r in rows for t in (r["positive_tools"] or [NO_TOOL]))
        out[src] = {
            "states": len(rows),
            "distinct_catalogues": len(
                {json.dumps(r["tools"], sort_keys=True) for r in rows}
            ),
            "unique_real_schemas": len({s["name"] for r in rows for s in r["tools"]}),
            "strategy_counts": dict(Counter(r["strategy"] for r in rows)),
            "membership_counts": dict(targets),
            "states_with_multiple_acceptable_tools": sum(
                len(r["positive_tools"]) > 1 for r in rows
            ),
            "no_tool_states": sum(
                not r["positive_tools"] or r["positive_tools"] == [NO_TOOL]
                for r in rows
            ),
            "pair_preferences": sum(len(r.get("preferences", [])) for r in rows),
            "measured_effects": sum(
                len(r.get("intervention_effects", [])) for r in rows
            ),
            "scenario_counts": dict(
                Counter(r.get("scenario", "native simulator") for r in rows)
            ),
        }
    return {"data_sha256": hashes, "sources": out}


def replay_feedback(
    head, input_record, index, ctx, raw, schema, archived, archived_cosines
):
    """Run the shipped policy on its original call panel with precomputed backbone evidence."""
    names, texts = describe_tools(input_record)
    if (
        names[:-1] != index["names"]
        or checksum(input_record["context"]) != archived["input_sha256"]
        or checksum(json.dumps(input_record["tools"], sort_keys=True))
        != archived["catalogue_sha256"]
        or input_record["gold"] != archived["gold"]
    ):
        raise ValueError(f"Different source context, schema or gold: {index['id']}")
    native = format_scores(
        head.module(ctx, schema), names, head.temps, trained_gate=True
    )
    if (
        native["tool"] != archived["conditional"]["decision"]
        or native["intervene"] != archived["intervene"]
    ):
        raise ValueError(
            f"Native tool or intervention disagrees with archive: {index['id']}"
        )
    # Substitute only the backbone outputs. Keep the production routing, selection,
    # effect check, tie breaking and text rendering, including their short circuits.
    native_shim = SimpleNamespace(predict=lambda record: native)
    scores = dict(zip(names[:-1], (schema @ raw).tolist(), strict=True))
    raw_top3 = sorted(scores, key=lambda n: (-scores[n], n))[:3]
    if raw_top3 != archived_cosines["original"]["top3"]:
        raise ValueError(
            f"Original dot-product order disagrees with the archive: {index['id']}"
        )
    with patch(
        "tcin_model.support_ranker.frozen_cosines", return_value=scores
    ) as frozen:
        routed = SupportRanker(native_shim).predict(input_record)
    semantic = routed["catalogue_route"] == "semantic"
    if semantic:
        frozen.assert_called_once_with(
            native_shim, input_record["context"], names[:-1], texts
        )
    else:
        frozen.assert_not_called()
    if routed["native_feedback"] != native["feedback"]:
        raise ValueError("The support policy changed its reported native reference")
    return {
        "route": routed["catalogue_route"],
        "ranked_first": routed["ranked_candidates"][0],
        "native_strategy": native["strategy"],
        "native_tool": native["tool"],
        "native_effect": native["estimated_effect"],
        "native_intervene": native["intervene"],
        "native_feedback": native["feedback"],
        "support_tool": routed["tool"],
        "support_effect": routed["estimated_effect"],
        "support_intervene": routed["intervene"],
        "support_feedback": routed["feedback"],
    }


def count_feedback(rows):
    """Count delivered correct endpoints per call and among hints, including abstentions."""
    out = {}
    operations = [r["operations"] for r in rows]
    for method in ("native", "support"):
        tools = [a[f"{method}_tool"] for a in operations]
        sent = [a[f"{method}_intervene"] for a in operations]
        messages = [a[f"{method}_feedback"] for a in operations]
        if sent != [bool(m) for m in messages]:
            raise ValueError("Message presence and intervention flag disagree")
        real = [
            flag and tool != NO_TOOL for flag, tool in zip(sent, tools, strict=True)
        ]
        correct = [
            delivered and tool in row["gold"]
            for delivered, tool, row in zip(real, tools, rows, strict=True)
        ]
        out[method] = {
            "call_states": len(rows),
            "sent_any": sum(sent),
            "sent_real_tool": sum(real),
            "sent_no_tool": sum(sent) - sum(real),
            "abstained": len(rows) - sum(sent),
            "sent_correct_top1": sum(correct),
        }
    paired = Counter()
    transitions = {
        (True, True): "correct_preserved",
        (False, True): "correct_rescued",
        (True, False): "correct_lost",
        (False, False): "neither_correct",
    }
    for name in transitions.values():
        paired[name] = 0
    for row, h in zip(rows, operations, strict=True):
        native_sent, support_sent = h["native_intervene"], h["support_intervene"]
        changed_tool = h["native_tool"] != h["support_tool"]
        ranked_correct = h["ranked_first"] in row["gold"]
        native_correct = native_sent and h["native_tool"] in row["gold"]
        support_correct = support_sent and h["support_tool"] in row["gold"]
        paired[transitions[native_correct, support_correct]] += 1
        paired["ranked_correct_top1"] += ranked_correct
        paired["ranked_correct_while_native_silent"] += (
            ranked_correct and not native_sent
        )
        paired["preserved_native_abstention"] += not native_sent and not support_sent
        paired["native_send_preserved"] += native_sent and support_sent
        paired["native_no_tool_send_preserved"] += (
            native_sent
            and support_sent
            and h["native_tool"] == h["support_tool"] == NO_TOOL
        )
        paired["substitution_attempt"] += native_sent and changed_tool
        paired["veto"] += native_sent and not support_sent
        paired["vetoed_candidate_was_gold"] += (
            native_sent and not support_sent and h["support_tool"] in row["gold"]
        )
        paired["changed_sent_to_sent"] += native_sent and support_sent and changed_tool
        paired["feedback_string_changed"] += (
            h["native_feedback"] != h["support_feedback"]
        )
        paired["new_feedback_on_native_abstention"] += support_sent and not native_sent
    out["paired"] = dict(paired)
    return out


def main():
    """Numerically decompose the released rankings with all inference restricted to the small heads."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    src = read(PROBE / "summary.json")
    cap = read(CAP / "external.json")
    for path, sha in (
        (RAW / "vectors.npz", src["raw_vectors_sha256"]),
        (RAW / "index.json", src["index_sha256"]),
        (CAP / "qwen3-8b.jsonl", cap["raw_sha256"]["qwen3-8b"]),
    ):
        if checksum(path.read_bytes()) != sha:
            raise ValueError(f"Different archived file: {path.name}")
    for name, sha in src["environment"]["checkpoint_sha256"].items():
        if checksum((CHECKPOINT / name).read_bytes()) != sha:
            raise ValueError(f"Checkpoint hash changed: {name}")
    index = read(RAW / "index.json")
    original_gpu = {r["id"]: r for r in load_lines(CAP / "qwen3-8b.jsonl")}
    shape_gpu = {r["id"]: r for r in load_lines(PROBE / "ranks.jsonl")}
    with np.load(RAW / "vectors.npz", allow_pickle=False) as vec:
        schemas = vec["schemas"].copy()
        vecs = {k: vec[k].copy() for k in ("original", "adapted")}
    torch.manual_seed(101)
    out = {
        "raw_vectors_sha256": src["raw_vectors_sha256"],
        "checkpoint_sha256": src["environment"]["checkpoint_sha256"],
        "training": training_support(),
        "positive_sources": {},
        "emission_replay_source_sha256": {
            name: checksum((ROOT / "src/tcin_model" / name).read_bytes())
            for name in ("support_ranker.py", "decision.py", "predict.py")
        },
        "runtime": "single-thread CPU, FP32 task heads from saved 8B vectors; no backbone loaded",
    }
    call_inputs = {r["id"]: r for r in external(ROOT) if r["gold"]}
    X = {k: torch.from_numpy(a) for k, a in vecs.items()}
    norm_s = normalize(schemas)
    rows = []
    retained = {}
    fixed = defaultdict(list)
    n_exact = Counter()
    counter_idx = {}
    for source in ("API-Bank", "ToolACE", "Constraint"):
        numbers = sorted(
            [i for i, r in enumerate(index) if r["source"] == source],
            key=lambda i: checksum(index[i]["id"]),
        )
        counter_idx.update(
            {n: numbers[(k + 1) % len(numbers)] for k, n in enumerate(numbers)}
        )
    intents = defaultdict(set)
    for r in index:
        if r["source"] == "Constraint":
            intents[r["group"]].update(r["gold"])
    with torch.inference_mode():
        head = FrozenHead(schemas)
        neutral_output = {}
        for i, r in enumerate(index):
            ids = r["schema_indices"]
            names = r["names"]
            key = r["id"]
            gold = r["gold"]
            if r["visible_sha256"] != original_gpu[key]["visible_ids_sha256"]:
                raise ValueError("Mismatched visible state")
            a = norm_s[ids] @ normalize(vecs["original"][i])
            b = norm_s[ids] @ normalize(vecs["adapted"][i])
            q, z, p, c, mass, logits = head.apply(X["adapted"][i], ids)
            raw_head = head.apply(X["original"][i], ids)[4]
            swapped = head.apply(X["adapted"][counter_idx[i]], ids)[4]
            catalogue = tuple(ids)
            if catalogue not in neutral_output:
                zero_input = torch.zeros_like(X["adapted"][i])
                neutral_output[catalogue] = head.apply(zero_input, ids)[4:]
            # Subtract row logits before softmax; strategy weights still use the real request.
            residual_cond = (logits - neutral_output[catalogue][1]).softmax(1)
            residual = (torch.from_numpy(p).double() @ residual_cond.double()).numpy()
            dense = normalize(head.projected[ids].numpy())
            methods = dict(
                zip(
                    METHODS,
                    (
                        a,
                        b,
                        dense @ normalize(q),
                        dense @ normalize(z),
                        raw_head[:-1],
                        mass[:-1],
                        swapped[:-1],
                        neutral_output[catalogue][0][:-1],
                        residual[:-1],
                    ),
                    strict=True,
                )
            )
            strat = int(p.argmax())
            d = {
                "id": key,
                "group": r["group"],
                "source": r["source"],
                "view": r["view"],
                "gold": gold,
                "catalogue_size": len(names),
                "max_strategy": STRATEGIES[strat],
                "strategy_probabilities": dict(
                    zip(STRATEGIES, p.tolist(), strict=True)
                ),
                "gate": original_gpu[key]["intervene"],
                "candidate_without_gate": original_gpu[key]["conditional"]["decision"],
                "marginal_decision": original_gpu[key]["marginal"]["decision"],
                "swapped_context_id": index[counter_idx[i]]["id"],
                "stages": {k: ranks(v, names, gold) for k, v in methods.items()},
                "strategy_rows": {
                    s: ranks(v[:-1], names, gold)
                    for s, v in zip(STRATEGIES, c, strict=True)
                },
            }
            if r["source"] == "Constraint":
                (other,) = intents[r["group"]] - set(gold)
                d["two_intent_margins"] = {
                    k: float(v[names.index(gold[0])] - v[names.index(other)])
                    for k, v in methods.items()
                }
            if key in call_inputs:
                d["operations"] = replay_feedback(
                    head,
                    call_inputs[key],
                    r,
                    X["adapted"][i],
                    X["original"][i],
                    torch.from_numpy(schemas[ids]),
                    original_gpu[key],
                    shape_gpu[key],
                )
            comparisons = [
                ("head", d["stages"]["head"], original_gpu[key]["marginal"]),
                (
                    "conditional",
                    d["strategy_rows"][STRATEGIES[strat]],
                    original_gpu[key]["conditional"],
                ),
                (
                    "original_cosine",
                    d["stages"]["original_cosine"],
                    shape_gpu[key]["original"],
                ),
                (
                    "adapted_cosine",
                    d["stages"]["adapted_cosine"],
                    shape_gpu[key]["adapted"],
                ),
            ]
            for label, pred, expected in comparisons:
                if (
                    pred["rank"] != min(expected["rank_gold"])
                    or pred["top3"] != expected["top3"]
                ):
                    raise ValueError(f"Head or cosine replay diverges at {key} {label}")
                n_exact[label] += 1
            rows.append(d)
            if r["source"] == "API-Bank":
                retained[key] = {**methods, "context": X["adapted"][i]}
                for k, v in methods.items():
                    fixed[k].append(v if k.endswith("cosine") else np.log(v))
            if r["source"] == "Constraint":
                retained[key] = {
                    "context_projected": q,
                    "context_joint": z,
                    "centered_head_logscore": np.log(mass[:-1])
                    - np.log(mass[:-1]).mean(),
                    "raw": vecs["original"][i],
                    "adapted": vecs["adapted"][i],
                }
        api = [r for r in index if r["source"] == "API-Bank"]
        out["api_fixed_catalogue"] = collapse(fixed, api[0]["names"])
        out["api_nested_catalogue"] = subsets(head, api, retained)
    out["exact_replays"] = dict(n_exact)
    for source in ("API-Bank", "ToolACE"):
        chosen = [r for r in rows if r["source"] == source]
        g = [r for r in original_gpu.values() if r["source"] == source]
        # An alternative strategy envelope is a label-dependent ceiling, not a selectable rule.
        best = [
            min((t for t in r["strategy_rows"].values()), key=lambda z: z["rank"])
            for r in chosen
        ]
        out["positive_sources"][source] = {
            "n": len(chosen),
            "groups": len({r["group"] for r in chosen}),
            "stages": {k: summarize([r["stages"][k] for r in chosen]) for k in METHODS},
            "top3_transitions": {
                f"{before}_to_{after}": dict(
                    Counter(
                        ("hit" if r["stages"][before]["rank"] <= 3 else "miss")
                        + "_to_"
                        + ("hit" if r["stages"][after]["rank"] <= 3 else "miss")
                        for r in chosen
                    )
                )
                for before, after in (
                    ("original_cosine", "adapted_cosine"),
                    ("adapted_cosine", "head"),
                    ("original_cosine", "head"),
                    ("head", "neutral_logit_subtraction"),
                )
            },
            "by_catalogue_size": {
                str(n): {
                    k: summarize(
                        [r["stages"][k] for r in chosen if r["catalogue_size"] == n]
                    )
                    for k in (
                        "original_cosine",
                        "head",
                        "head_zero_context",
                        "neutral_logit_subtraction",
                    )
                }
                for n in sorted({r["catalogue_size"] for r in chosen})
            },
            "conditional_strategies": {
                k: summarize([r["strategy_rows"][k] for r in chosen])
                for k in STRATEGIES
            },
            "max_strategy_counts": dict(Counter(r["max_strategy"] for r in chosen)),
            "best_per_state_strategy_row": summarize(best),
            "unchanged_top1_under_context_swap": sum(
                r["stages"]["head"]["top3"][0]
                == r["stages"]["head_other_context"]["top3"][0]
                for r in chosen
            ),
            "emitted_feedback": count_feedback(chosen),
            "gate_behavior": {
                key: {
                    "states": len(rr),
                    "sent": sum(r["intervene"] for r in rr),
                    "selected_no_tool": sum(
                        r["conditional"]["decision"] == NO_TOOL for r in rr
                    ),
                    "sent_and_no_tool": sum(
                        r["intervene"] and r["conditional"]["decision"] == NO_TOOL
                        for r in rr
                    ),
                }
                for key, rr in (
                    ("observed_call", [r for r in g if r["gold"]]),
                    ("observed_no_call", [r for r in g if not r["gold"]]),
                )
            },
        }
    constraints = defaultdict(list)
    for r in rows:
        if r["source"] == "Constraint":
            constraints[(r["group"], r["view"])].append(r)
    geometry = defaultdict(lambda: defaultdict(list))
    assignments = defaultdict(lambda: defaultdict(Counter))
    for (group, view), (a, b) in constraints.items():
        for stage in METHODS:
            margin = a["two_intent_margins"][stage] + b["two_intent_margins"][stage]
            result = "correct" if margin > 0 else "wrong" if margin < 0 else "tie"
            assignments[view][stage][result] += 1
        for stage in (
            "raw",
            "adapted",
            "context_projected",
            "context_joint",
            "centered_head_logscore",
        ):
            first = retained[a["id"]][stage]
            second = retained[b["id"]][stage]
            delta = normalize(first) - normalize(second)
            geometry[view][stage].append(float(delta @ delta / 2))
    out["paired_intent_assignment_counts"] = assignments
    out["intent_pairs_median_cosine_distance"] = {
        v: {k: median(l) for k, l in data.items()} for v, data in geometry.items()
    }
    RESULT.mkdir(exist_ok=True, parents=True)
    (RESULT / "summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    (RESULT / "states.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("Validated", dict(n_exact), "against the two archived Kaggle experiments.")


if __name__ == "__main__":
    main()
