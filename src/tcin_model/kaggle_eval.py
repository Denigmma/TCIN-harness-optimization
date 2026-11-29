"""Resolve pinned Harrier checkpoints, restore dataset mounts and run their common evaluation."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from .data import load_records
from .ensemble import combine
from .proxy_eval import evaluate_proxy, read_traces
from .report import observation, write_reports

TIERS = ("harrier-270m", "harrier-0.6b")


def digest(path):
    """Hash artifact bytes without loading the whole checkpoint into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalize_hashes(hashes):
    """Drop Kaggle-specific mount prefixes when comparing training and evaluation bytes."""
    return {"/".join(Path(p).parts[-3:]): checksum for p, checksum in hashes.items()}


def find_checkpoints(input_root, config, hashes, tiers=TIERS):
    """Require one completed full-run checkpoint for each exact encoder revision and kernel source."""
    candidates = list(input_root.rglob("checkpoint/model.json"))
    found = {}
    for tier in tiers:
        slug = "tcin-" + tier.replace(".", "-")
        expected = config[tier]
        matches = []
        for path in candidates:
            if slug not in path.relative_to(input_root).parts:
                continue
            manifest = json.loads(path.read_text())
            spec = manifest.get("encoder", {})
            if (spec.get("variant"), spec.get("model_id"), spec.get("revision")) != (
                "full",
                expected["model_id"],
                expected["revision"],
            ):
                continue
            root = path.parent
            run_dir = root.parent
            files = [
                path,
                root / "heads.safetensors",
                root / "adapter/adapter_model.safetensors",
                root / "adapter/adapter_config.json",
                run_dir / "run.json",
                run_dir / "test.json",
                run_dir / "selection.json",
            ]
            if not all(p.is_file() and p.stat().st_size > 0 for p in files):
                raise ValueError(f"Incomplete artifacts under {root}")
            run = json.loads((run_dir / "run.json").read_text())
            if run.get("variant") != "full" or run["encoder"] != spec:
                raise ValueError(f"Training and checkpoint metadata disagree: {root}")
            if run["budget"]["limit"] != 0 or normalize_hashes(
                run["files_sha256"]
            ) != normalize_hashes(hashes):
                raise ValueError(f"Partial run or data revision mismatch: {root}")
            matches.append(
                (
                    root,
                    {
                        "tier": tier,
                        "kernel_source": slug,
                        "checkpoint_path": str(root.relative_to(input_root)),
                        "manifest": manifest,
                        "selected_epoch": json.loads(
                            (run_dir / "selection.json").read_text()
                        )["epoch"],
                        "gpu": run["gpu"],
                        "seed": run["seed"],
                        "training_counts": run["split_counts"],
                        "test_metrics": json.loads((run_dir / "test.json").read_text()),
                        "artifact_sha256": {
                            str(p.relative_to(run_dir)): digest(p) for p in files
                        },
                    },
                )
            )
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one matched full checkpoint for {tier}; found {len(matches)}"
            )
        found[tier] = matches[0]
    return found


def data_mount(input_root, scratch):
    """Locate the dataset directories or unpack the Kaggle per-directory ZIP convention."""
    name = "service-world"
    snapshots = list(input_root.rglob(f"{name}/original/branch-runs.jsonl"))
    if len(snapshots) == 1:
        parent = snapshots[0].parents[2]
        if (parent / "tau-retail/annotated/records.jsonl").is_file():
            return parent
    for name in ("service-world", "tau-retail"):
        archives = list(input_root.rglob(name + ".zip"))
        if len(archives) != 1:
            raise ValueError(
                f"Expected a mounted {name} directory or exactly one {name}.zip"
            )
        with ZipFile(archives[0]) as archive:
            nested = any(p.startswith(name + "/") for p in archive.namelist())
            target = scratch if nested else scratch / name
            for entry in archive.infolist():
                if (
                    not (target / entry.filename)
                    .resolve()
                    .is_relative_to(target.resolve())
                ):
                    raise ValueError(f"Invalid archive entry {entry.filename}")
            archive.extractall(target)
    return scratch


def memoize_scores(advisor):
    """Share deterministic member predictions on identical visible inputs across comparisons."""

    @lru_cache(maxsize=4096)
    def cached(context, schemas):
        return advisor({"context": context, "tools": json.loads(schemas)})

    def predict(row):
        schemas = json.dumps(row["tools"], sort_keys=True, ensure_ascii=False)
        return cached(row["context"], schemas)

    return predict


def run_evaluation(project, input_root, scratch, output, repetitions=4):
    """Score both released full checkpoints and their equal-weight ensemble on the same states."""
    import torch

    from . import load_advisor

    if not Path("/kaggle/working").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Full policy evaluation requires a Kaggle GPU session")
    data = data_mount(input_root, scratch)
    groups, hashes = load_records(data)
    traces, trace_hash = read_traces(data)
    config = json.loads((project / "configs/encoders.json").read_text())
    checkpoints = find_checkpoints(input_root, config, hashes)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {tier: info for tier, (_, info) in checkpoints.items()}
    (output / "members.json").write_text(json.dumps(metadata, indent=2))
    advisors = {
        tier: memoize_scores(load_advisor(directory, device="cuda:0"))
        for tier, (directory, _) in checkpoints.items()
    }
    models = dict(advisors)

    def ensemble(row):
        return combine([predict(row) for predict in advisors.values()])

    models["ensemble"] = ensemble
    smoke = harness_smoke(advisors["harrier-270m"])
    (output / "smoke.json").write_text(json.dumps(smoke, indent=2))
    print(json.dumps({"native_smoke": smoke}), flush=True)
    all_reports = {}
    for name, predict in models.items():
        print(f"Evaluating {name}", flush=True)
        info = {
            "method": name,
            "members": list(metadata) if name == "ensemble" else [name],
            "split": "test",
            "data_sha256": hashes,
        }
        observed = [observation(r, predict(r)) for r in groups["test"]]
        detailed = write_reports(output / name / "details/test", observed, info)
        paired = evaluate_proxy(
            traces,
            trace_hash,
            predict,
            name,
            output / name / "proxy",
            repetitions=repetitions,
        )
        all_reports[name] = {
            "overall": detailed["overall"],
            "sources": detailed["groups"]["source"],
            "proxy": paired,
        }
    (output / "summary.json").write_text(
        json.dumps(all_reports, indent=2, allow_nan=False)
    )
    return all_reports


def harness_smoke(advisor):
    """Use the native harness and fixture actor to verify real checkpoint feedback at post-tool boundaries."""
    from tcin_harness import run_turn
    from tcin_harness.world import grade, make_case

    case = make_case("library", seed=77, mode="book")
    arms = {}
    for name, member in (("control", None), ("advised", advisor)):
        result = run_turn(
            message=case["message"],
            state=case["world"],
            actor_id="offline-scripted",
            harness_id="native",
            advisor=member,
            seed=77,
        )
        metrics = result["metrics"]
        if (
            metrics["tool_calls"] <= 0
            or result["status"] != "completed"
            or metrics["advisor_calls"] != (metrics["tool_calls"] if member else 0)
        ):
            raise ValueError(f"Native post-tool integration check failed for {name}")
        arms[name] = {
            "actor_calls": metrics["model_calls"],
            "tool_calls": metrics["tool_calls"],
            "advisor_calls": metrics["advisor_calls"],
            "feedback_messages": metrics["feedback_messages"],
            "estimated_cost_usd": metrics["cost_usd"],
            "answer": result["answer"],
            "outcome": grade(case, result["state"], result["answer"]),
        }
    return {
        "checkpoint": "harrier-270m/full",
        "harness": "native",
        "actor": "offline-scripted",
        "case_id": case["id"],
        "arms": arms,
    }
