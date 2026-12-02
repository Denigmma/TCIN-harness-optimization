"""Freeze and score observation-only catalogue routing on a held-out next-tool panel."""

import argparse
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PANEL = "data/confirmation-v1/annotated/confirmation.jsonl"
UPSTREAM = "data/confirmation-v1/manifest.json"
DISTRACTORS = "data/api-bank/annotated/catalogue.json"
FREEZE = "testing/bench/manifests/support-confirmation-v1.json"
SLUG = "tcin-8b-support-confirmation"
THRESHOLD = 14
BOOTSTRAP = 5000
SEED = 823111
SALT = "tcin-8b-support-confirmation-v1/2026-12-02"
METHODS = ("native", "cosine", "rule")
CONTRASTS = (("rule", "native"), ("cosine", "native"), ("rule", "cosine"))


def read(path):
    """Read one UTF-8 manifest."""
    return json.loads(path.read_bytes())


def lines(path):
    """Read the fixed sequence of UTF-8 observation records."""
    return [json.loads(v) for v in path.read_bytes().splitlines() if v]


def digest(value):
    """Hash bytes or a canonical JSON value."""
    if not isinstance(value, bytes):
        value = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    return hashlib.sha256(value).hexdigest()


def order(items, purpose, key=lambda x: x):
    """Choose deterministic candidates independently of model outputs."""
    return sorted(
        items, key=lambda item: (digest([SALT, purpose, key(item)]), key(item))
    )


def select_stress(rows):
    """Take six eligible call observations per source with distinct dialogues."""
    groups = defaultdict(list)
    for row in rows:
        if 1 <= len(row["positive_tools"]) <= THRESHOLD:
            groups[row["source"]].append(row)
    if len(groups) != 2:
        raise ValueError("Expected two independent sources")
    choices = []
    spare = []
    for source, cohort in sorted(groups.items()):
        selected = {}
        for row in order(cohort, "stress-observation", key=lambda r: r["id"]):
            selected.setdefault(row["dialogue_id"], row)
        distinct = list(selected.values())
        choices.extend(distinct[:6])
        spare.extend(distinct[6:])
    choices.extend(
        order(spare, "stress-fill", key=lambda r: r["id"])[: 12 - len(choices)]
    )
    if len(choices) != 12:
        raise ValueError("Twelve distinct source-dialogues are required")
    return choices


def create_plan(root):
    """Select all natural rows, nested stress inventories and balanced timing IDs before scoring."""
    paths = (PANEL, UPSTREAM, DISTRACTORS, "testing/bench/results/trained-summary.json")
    rows = lines(root / PANEL)
    by_id = {r["id"]: r for r in rows}
    if not rows or len(rows) != len(by_id):
        raise ValueError("Natural panel IDs must be unique")
    bank = {t["name"]: t for t in read(root / DISTRACTORS)}
    pools = {}
    for row in rows:
        tools = {t["name"]: t for t in row["tools"]}
        if (
            len(tools) != len(row["tools"])
            or not set(row["positive_tools"]) <= tools.keys()
        ):
            raise ValueError(f"Uncovered gold or duplicate names: {row['id']}")
        pools[row["id"]] = dict(bank, **tools)
    pairs = []
    timing = defaultdict(list)
    natural = []
    for row in rows:
        natural.append(row["id"])
        timing[
            "natural_small" if len(row["tools"]) <= THRESHOLD else "natural_large"
        ].append(row["id"])
    for row in select_stress(rows):
        ident = row["id"]
        own = {t["name"] for t in row["tools"]}
        gold = set(row["positive_tools"])
        pooled = pools[ident]
        names = sorted(gold)
        names += order(own - gold, [ident, "own-distractor"])
        names += order(pooled.keys() - own, [ident, "supplement"])
        if len(names) < 15:
            raise ValueError("Not enough distinct real candidate APIs")
        low = order(names[:14], [ident, "presentation"])
        high = list(low)
        pos = int(digest([SALT, ident, "new-position"]), 16) % 15
        high.insert(pos, names[14])
        pairs.append(
            {
                "id": ident,
                "source": row["source"],
                "dialogue_id": row["dialogue_id"],
                "gold_retained": sorted(gold),
                "catalogue_14": low,
                "catalogue_15": high,
                "added": names[14],
                "position": pos,
            }
        )
        for size in (14, 15):
            timing[f"stress_{size}"].append(f"stress/{ident}/{size}")
    timers = {}
    for group, ids in sorted(timing.items()):
        timers[group] = order(ids, ["timing", group])[:6]
    (checkpoint,) = [
        r
        for r in read(root / paths[-1])
        if r["encoder"] == "qwen3-8b" and r["variant"] == "full"
    ]
    return {
        "study": SLUG,
        "salt": SALT,
        "threshold_real_apis": THRESHOLD,
        "train_size_counts": {"6": 192, "14": 1512},
        "primary": "API-Bank L3 natural call-only MRR, support rule minus native learned marginal. Prespecified ToolACE preservation check by paired MRR and identical decisions on catalogues within training support.",
        "secondary": "Natural pooled and per-source call-only macro recall per state at 1/3, reciprocal rank, cosine comparisons, operational suggestions and no-call behaviour.",
        "statistics": {
            "cluster": "source plus dialogue_id",
            "sampling": "paired percentile bootstrap within source; row-weighted estimates",
            "replicates": BOOTSTRAP,
            "seed": SEED,
        },
        "api_bank_sensitivity": "Separate states leading directly to the next business endpoint from states with an intervening ToolSearcher. Secondary template-cluster bootstrap for the 10 API-Bank task templates, in addition to the primary dialogue clusters.",
        "stress_interpretation": "Descriptive gold-retaining intervention. Nested real candidate sets, one randomized insertion, unchanged context. Supplement from the prior API-Bank 53 catalogue.",
        "latency": {
            "cache": "warm after audit; one warm-up per method/input, two measured calls per method/input in crossover order; synchronized CUDA; median per input",
            "ids_by_stratum": timers,
        },
        "input_sha256": {p: digest((root / p).read_bytes()) for p in paths},
        "implementation_sha256": {
            name: digest((root / name).read_bytes())
            for name in [
                "testing/bench/support_confirmation.py",
                *[
                    f"src/tcin_model/{m}.py"
                    for m in (
                        "catalogue",
                        "data",
                        "decision",
                        "encoder",
                        "network",
                        "predict",
                        "support_ranker",
                    )
                ],
            ]
        },
        "checkpoint_kernel": checkpoint["kernel"],
        "checkpoint": checkpoint["checkpoint"],
        "natural_ids": natural,
        "stress_pairs": pairs,
    }


def records(root, plan):
    """Reconstruct exactly the predeclared natural and matched stress inputs."""
    rows = lines(root / PANEL)
    by_id = {r["id"]: r for r in rows}
    bank = {t["name"]: t for t in read(root / DISTRACTORS)}
    output = [dict(by_id[ident], panel="natural") for ident in plan["natural_ids"]]
    for pair in plan["stress_pairs"]:
        row = by_id[pair["id"]]
        tools = dict(bank, **{t["name"]: t for t in row["tools"]})
        for size in (14, 15):
            rid = f"stress/{pair['id']}/{size}"
            output.append(
                dict(
                    row,
                    id=rid,
                    pair=pair["id"],
                    panel=f"stress_{size}",
                    tools=[tools[n] for n in pair[f"catalogue_{size}"]],
                )
            )
    return output


def timed(record, native, router, torch, reverse):
    """Use a warm, synchronized ABBA crossover without audit-only cosine work."""
    methods = {"native": native.predict, "rule": router.predict}
    for key in ("native", "rule"):
        methods[key](record)
    labels = ["native", "rule", "rule", "native"]
    if reverse:
        labels = ["rule" if key == "native" else "native" for key in labels]
    out = defaultdict(list)
    for key in labels:
        torch.cuda.synchronize()
        tic = time.perf_counter()
        methods[key](record)
        torch.cuda.synchronize()
        out[key].append((time.perf_counter() - tic) * 1000)
    return dict(out)


def score(root, output):
    """Run the exact released 8B on Kaggle and store raw scores for local verification."""
    import torch

    from tcin_model.predict import Predictor
    from tcin_model.support_ranker import SupportRanker
    from testing.bench.journal import checkpoint_hashes

    plan = read(root / FREEZE)
    if plan != create_plan(root):
        raise ValueError(
            "Panel, source files or selection differ from the frozen design"
        )
    if not Path("/kaggle/input").is_dir() or not torch.cuda.is_available():
        raise ValueError("This worker needs Kaggle CUDA")
    matches = [
        p.parent
        for p in Path("/kaggle/input").rglob("checkpoint/model.json")
        if "tcin-qwen3-8b" in p.parts
    ]
    wanted = {k: v["sha256"] for k, v in plan["checkpoint"]["files"].items()}
    (checkpoint,) = [p for p in matches if checkpoint_hashes(p) == wanted]
    start = time.monotonic()
    native = Predictor.from_checkpoint(checkpoint, device="cuda:0")
    router = SupportRanker(native)
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - start
    timings = []
    cohort = records(root, plan)
    by_id = {r["id"]: r for r in cohort}
    start = time.monotonic()
    with (output / "ranks.jsonl").open("w") as stream:
        for i, row in enumerate(cohort):
            visible = {"context": row["context"], "tools": row["tools"]}
            out, raw = router.inspect(visible, include_cosine=True)
            names = [t["name"] for t in row["tools"]]
            marginal = {
                n: sum(
                    out["strategies"][c] * out["tools"][c][n] for c in out["strategies"]
                )
                for n in names
            }
            frozen = {
                k: out[k]
                for k in (
                    "native_feedback",
                    "native_tool",
                    "native_intervene",
                    "native_ranking",
                    "ranked_candidates",
                    "catalogue_route",
                    "tool",
                    "intervene",
                    "feedback",
                    "strategy",
                    "estimated_effect",
                )
            }
            effects = out["conditional_effects"]
            result = {
                "id": row["id"],
                "panel": row["panel"],
                "source": row["source"],
                "dialogue_id": row["dialogue_id"],
                "pair": row.get("pair"),
                "positive_tools": row["positive_tools"],
                "visible_sha256": digest(visible),
                "marginal": marginal,
                "cosine": raw,
                "native_effects": effects[out["strategy"]] if effects else None,
                **frozen,
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if (i + 1) % 25 == 0:
                print(f"Scored {i + 1}/{len(cohort)} frozen observations", flush=True)
    audit_seconds = time.monotonic() - start
    for group, ids in sorted(plan["latency"]["ids_by_stratum"].items()):
        for i, rid in enumerate(ids):
            row = by_id[rid]
            samples = timed(
                {"context": row["context"], "tools": row["tools"]},
                native,
                router,
                torch,
                i % 2,
            )
            timings.append(
                {
                    "id": rid,
                    "stratum": group,
                    "samples_ms": samples,
                    "median_ms": {k: statistics.median(v) for k, v in samples.items()},
                }
            )
    run = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "load_seconds": load_seconds,
        "audit_seconds": audit_seconds,
        "checkpoint_sha256": wanted,
        "source_sha256": digest((root / FREEZE).read_bytes()),
        "policy_sha256": digest(
            (root / "src/tcin_model/support_ranker.py").read_bytes()
        ),
        "worker_sha256": digest(Path(__file__).read_bytes()),
        "records": len(cohort),
        "ranks_sha256": digest((output / "ranks.jsonl").read_bytes()),
        "timings": timings,
    }
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return run


def main():
    """Freeze a protocol locally before the private inference notebook starts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.parse_args()
    file = ROOT / FREEZE
    plan = create_plan(ROOT)
    data = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
    if file.exists() and file.read_text() != data:
        raise ValueError("An existing freeze differs; choose a new protocol version")
    file.write_text(data)
    print(
        file, digest(data.encode()), len(plan["natural_ids"]), len(plan["stress_pairs"])
    )


if __name__ == "__main__":
    main()
