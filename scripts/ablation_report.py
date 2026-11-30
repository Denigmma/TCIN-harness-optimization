"""Verify Harrier component removals against the complete, contemporaneous training run."""

import argparse
import ast
import base64
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from testing.bench.compare_policies import compare, read, read_mode

TIER = "harrier-270m"
REFERENCE = "matched_reference"
ABLATIONS = ("without_diagnosis", "without_strategy", "parallel", "without_cf")
ARMS = (REFERENCE, *ABLATIONS, "full")
MODES = ("once", "repeat")
REQUIRED_SOURCES = (
    "configs/encoders.json",
    "notebooks/train_tcin.ipynb",
    *(
        f"src/tcin_model/{name}.py"
        for name in ("data", "encoder", "network", "train", "evaluate", "predict")
    ),
)
CHANGES = {
    REFERENCE: "All diagnostic, strategy, ranking and effect paths. Trained with the same package as the four simplifications.",
    "without_diagnosis": "Pass a zero vector in place of the predicted diagnostics to the strategy, rank and effect heads. The critic, its loss and its template output remain active.",
    "without_strategy": "Zero the strategy embeddings used in both tool and effect scoring. All strategies then have identical tool rankings and effect rows for a given state. The strategy classifier and its supervised loss remain active.",
    "parallel": "Zero both the diagnostic input to the downstream heads and the strategy embeddings for ranking and effect estimation. The supervised heads and shared state representation still train together.",
    "without_cf": "Drop both the pairwise intervention preference loss and the measured-effect regression loss. Mark the effect head as unsupervised and always send the selected strategy and tool. Training and sending behavior both change.",
    "full": "Historical full model, trained using an earlier source package. Its comparison measures run and implementation sensitivity.",
}
LABEL = {
    **{a: a for a in ABLATIONS},
    REFERENCE: "Matched full",
    "full": "Original full",
}


def sha(data):
    """Hash immutable artifact bytes."""
    return hashlib.sha256(data).hexdigest()


def cell_sources(book):
    """Compare original source cells independently of execution outputs or notebook IDs."""
    return [(c["cell_type"], "".join(c["source"])) for c in book["cells"]]


def inspect_source(book, executed=None):
    """Verify the embedded ZIP checksum, individual code files and executed cell text."""
    code = "".join(book["cells"][1]["source"])
    values = {
        n.targets[0].id: n.value.value
        for n in ast.parse(code).body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Constant)
    }
    blob = base64.b64decode(values["ARCHIVE"], validate=True)
    digest = sha(blob)
    if digest != values["DIGEST"]:
        raise ValueError("Archived training source checksum mismatch")
    with ZipFile(io.BytesIO(blob)) as archive:
        files = {name: sha(archive.read(name)) for name in archive.namelist()}
        if not set(REQUIRED_SOURCES) <= files.keys():
            raise ValueError("Training archive lacks required model or training source")
        if executed is not None and cell_sources(executed) != cell_sources(
            json.loads(archive.read("notebooks/train_tcin.ipynb"))
        ):
            raise ValueError(
                "The executed code cells differ from the submitted notebook"
            )
    wrapper = ast.parse(code)
    wrapper.body = [
        node
        for node in wrapper.body
        if not (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("ARCHIVE", "DIGEST", "VARIANT")
        )
    ]
    return {
        "bundle_sha256": digest,
        "wrapper_ast_without_variant_and_payload_sha256": sha(
            ast.dump(wrapper, include_attributes=False).encode()
        ),
        "files_sha256": files,
        "settings": {
            key: values[key]
            for key in ("TIER", "VARIANT", "EPOCHS", "LIMIT", "MICROBATCH")
            if key in values
        },
    }


def latest(arm):
    """Choose by numeric version among collected runs with verified receipts."""
    receipts = list((ROOT / "outputs" / TIER / arm).glob("v*/provenance.json"))
    return max(receipts, key=lambda p: int(p.parent.name[1:])) if receipts else None


def audit_arm(arm, receipt, source_root):
    """Verify collected artifacts, model identity, selected epoch, submitted code and schedule."""
    folder = receipt.parent
    provenance = read(receipt)
    version = int(folder.name[1:])
    slug = "tcin-" + TIER + ("" if arm == "full" else "-" + arm.replace("_", "-"))
    if provenance["kernel"].split("/") != ["denismuradyan", slug, str(version)]:
        raise ValueError(f"Incorrect kernel or version in {receipt}")
    for name, expected in provenance["sha256"].items():
        if sha((folder / name).read_bytes()) != expected:
            raise ValueError(f"Run artifact differs from receipt: {name}")
    (test_path,) = folder.rglob("test.json")
    path = test_path.parent
    run, test = read(path / "run.json"), read(test_path)
    selected, history = read(path / "selection.json"), read(path / "history.json")
    budget = run["budget"]
    model = read(path / "checkpoint/model.json")
    variant = "full" if arm == REFERENCE else arm
    if (
        not (
            variant == run["variant"] == budget["variant"] == run["encoder"]["variant"]
        )
        or model["encoder"] != run["encoder"]
    ):
        raise ValueError(f"Run variant metadata mismatch for {arm}")
    if (
        run["encoder"]["effect_supervised"] != (variant != "without_cf")
        or budget["encoder"] != TIER
        or test["examples"] != run["split_counts"]["test"]
        or test["examples"] != 492
    ):
        raise ValueError(f"Unexpected model or test split for {arm}")
    if [h["epoch"] for h in history] != list(range(1, budget["epochs"] + 1)):
        raise ValueError(f"Incomplete epoch history for {arm}")
    best = min(history, key=lambda h: h["validation"]["loss"])
    if selected != {
        "epoch": best["epoch"],
        "validation_loss": best["validation"]["loss"],
    }:
        raise ValueError(
            f"Checkpoint selection differs from validation results for {arm}"
        )
    (nb_path,) = folder.rglob("training-executed.ipynb")
    executed = read(nb_path)
    if any(
        c.get("execution_count") is None
        or any(o["output_type"] == "error" for o in c["outputs"])
        for c in executed["cells"]
        if c["cell_type"] == "code"
    ):
        raise ValueError(f"Incomplete executed training notebook for {arm}")
    # Versioned server downloads take precedence over local submission candidates.
    downloaded = source_root / slug / f"v{version}" / f"{slug}.ipynb"
    staged = ROOT / ".kaggle-staging" / slug / "train.ipynb"
    book_paths = [
        downloaded,
        source_root / slug / f"v{version}" / "train.ipynb",
        staged,
    ]
    book_path = next((p for p in book_paths if p.is_file()), None)
    source = inspect_source(read(book_path), executed) if book_path else None
    if source:
        source["origin"] = (
            "versioned_download" if book_path == downloaded else "local_archive"
        )
        source["submitted_notebook_sha256"] = sha(book_path.read_bytes())
        expected = {
            "TIER": TIER,
            "VARIANT": variant,
            "EPOCHS": budget["epochs"],
            "LIMIT": budget["limit"],
        }
        if "microbatch" in budget:
            expected["MICROBATCH"] = budget["microbatch"]
        if source["settings"] != expected:
            raise ValueError(
                f"Execution arguments differ from the submitted schedule for {arm}"
            )
        if arm == REFERENCE:
            link = folder / "ablation-source.json"
            if link.is_file():
                extra = read(link)
                if not (
                    extra["payload_sha256"] == source["bundle_sha256"]
                    and extra["executed_notebook_sha256"] == sha(nb_path.read_bytes())
                    and extra["version"] == version
                ):
                    raise ValueError("Matched-reference audit receipt mismatch")
    proxy = path / "proxy"
    if arm == "full" and not proxy.is_dir():
        candidates = (ROOT / "outputs/harrier-policy-evaluation").glob(
            "v*/output/members.json"
        )
        provenance_eval = max(candidates, key=lambda p: int(p.parents[1].name[1:]))
        member = read(provenance_eval)[TIER]
        for name, digest in member["artifact_sha256"].items():
            if sha((path / name).read_bytes()) != digest:
                raise ValueError(
                    "Proxy evaluation used different historical weights or metadata"
                )
        proxy = provenance_eval.parent / TIER / "proxy"
    modes = {mode: read_mode(proxy, mode) for mode in MODES}
    for mode, (_, info) in modes.items():
        method = read(proxy / mode / "summary.json")["method"]
        if isinstance(method, dict) and method != model:
            raise ValueError(
                f"Proxy summary and selected checkpoint disagree for {arm}"
            )
        m = info["metrics"]
        if (
            m["states"],
            m["pairs"],
            m["request_clusters"],
            m["families"],
            info["seeds"],
        ) != (48, 192, 8, 2, "heldout-policy-eval-v1"):
            raise ValueError(f"Unmatched test population for {arm}")
    once, repeat = (modes[mode][0] for mode in MODES)
    if once.keys() != repeat.keys() or any(
        once[k]["control"] != repeat[k]["control"] for k in once
    ):
        raise ValueError(f"Silent control differs across timing modes for {arm}")
    # Uniform budget fields exclude launcher paths and variant-dependent flags.
    schedule = {
        k: v
        for k, v in budget.items()
        if k not in ("output", "data", "config", "variant", "microbatch")
    }
    schedule["nominal_microbatch"] = budget.get("microbatch", 1)
    schedule["active_microbatch_by_epoch"] = [
        r.get("microbatch_used", 1) for r in history
    ]
    schedule["microbatch_reductions"] = run.get("microbatch_reductions", [])
    evidence = {
        "kernel": provenance["kernel"],
        "kernel_url": f"https://www.kaggle.com/code/denismuradyan/{slug}/versions/{version}",
        "schedule": schedule,
        "epoch_selected": selected["epoch"],
        "validation_loss": selected["validation_loss"],
        "runtime": {k: run[k] for k in ("python", "torch", "versions", "gpu")},
        "encoder": run["encoder"],
        "temperatures": model["temperatures"],
        "data_sha256": {
            "/".join(Path(k).parts[-3:]): v for k, v in run["files_sha256"].items()
        },
        "split_counts": run["split_counts"],
        "weights_and_artifacts_sha256": provenance["sha256"],
        "executed_notebook_sha256": sha(nb_path.read_bytes()),
        "source": source,
        "test": {
            k: test[k]
            for k in ("examples", "joint_accuracy", "tool_mrr", "strategy_accuracy")
        },
        "proxy": {mode: info for mode, (_, info) in modes.items()},
    }
    return evidence, {mode: pairs for mode, (pairs, _) in modes.items()}


def validate_cohort(arms):
    """Reject unmatched experimental conditions, including differences in archived training code."""
    matched = [name for name in arms if name != "full"]
    if not matched:
        return
    template = arms[matched[0]]
    for name, arm in arms.items():
        for k in ("schedule", "data_sha256", "split_counts", "runtime"):
            if arm[k] != template[k]:
                raise ValueError(f"Different {k} in {name}")
        encoder = lambda spec: {
            k: v for k, v in spec.items() if k not in ("variant", "effect_supervised")
        }
        if encoder(arm["encoder"]) != encoder(template["encoder"]):
            raise ValueError(f"Different base encoder in {name}")
        if any(
            arm["proxy"][m]["data_sha256"] != template["proxy"][m]["data_sha256"]
            for m in MODES
        ):
            raise ValueError(f"Different rollout corpus in {name}")
    codes = [arms[n]["source"] for n in matched if arms[n]["source"]]
    if any(
        s["bundle_sha256"] != codes[0]["bundle_sha256"]
        or s["wrapper_ast_without_variant_and_payload_sha256"]
        != codes[0]["wrapper_ast_without_variant_and_payload_sha256"]
        for s in codes
    ):
        raise ValueError("Source or wrapper differs across matched ablation arms")


def markdown(report):
    """Render verified effects, study controls, changes and limitations."""
    arms, contrasts = report["arms"], report["reference_minus_comparator"]
    d = [
        "# Harrier 270M component ablations",
        "",
        "We retrained the full model and four component variants on the same training implementation. Each row describes a single trained checkpoint. All comparisons use the checkpoint selected by the lowest validation loss for its own objective.",
        "",
        "| Checkpoint | Selected epoch | Test joint accuracy | Tool MRR | Repeat success / 192 | Repeat change vs silence, pp [95% interval] | Repeat hints |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, arm in arms.items():
        m = arm["proxy"]["repeat"]["metrics"]
        lo, hi = m["paired_cluster_ci95"]
        d.append(
            f"| {LABEL[name]} | {arm['epoch_selected']} | {arm['test']['joint_accuracy']:.3f} | {arm['test']['tool_mrr']:.3f} | {round(192 * m['success_advised'])} | {100 * m['paired_delta']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] | {m['hints_emitted']} |"
        )
    n = round(192 * arms[REFERENCE]["proxy"]["repeat"]["metrics"]["success_control"])
    d.extend(
        [
            "",
            f"The shared silent actor solved {n}/192 continuations. Joint accuracy requires the selected strategy and top tool to agree with supervision. MRR ranks the first acceptable tool under the labelled strategy and includes the NO_TOOL sentinel. These two supervised metrics use 492 held-out labelled states from the combined corpus. The closed-loop tests use 48 held-out Service World snapshots from eight requests in two families, with four common seeds per snapshot.",
            "",
            "## Direct matched contrasts",
            "",
            "| Comparator | Timing | Matched full / comparator, successes | Difference, pp [95% interval] | Full wins / ties / losses | Full / comparator, hints |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for name, by_mode in contrasts.items():
        for mode, m in by_mode.items():
            lo, hi = m["paired_cluster_ci95"]
            hints = [
                arms[k]["proxy"][mode]["metrics"]["hints_emitted"]
                for k in (REFERENCE, name)
            ]
            d.append(
                f"| {LABEL[name]} | {mode} | {round(192 * m['success_advised'])} / {round(192 * m['success_control'])} | {100 * m['paired_delta']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] | {m['wins']} / {m['ties']} / {m['losses']} | {hints[0]} / {hints[1]} |"
            )
    d.extend(
        [
            "",
            "The reference-minus-comparator interval resamples eight independent requests, keeping their snapshots and seeds together, across 2,000 bootstrap replicates. Once mode permits a hint only at the restored first decision. Repeat mode permits a hint at every decision. All pairs have the same silent trajectory down to the individual action, result and side effect.",
            "",
            "## Interpretation",
            "",
        ]
    )
    significant = [
        LABEL[n]
        for n in ABLATIONS
        if contrasts[n]["repeat"]["paired_cluster_ci95"][0] > 0
    ]
    d.append(
        "The repeated-advice comparison gave the matched full model an interval entirely above zero against "
        + ", ".join(significant)
        + "."
        if significant
        else "For repeated advice, none of the four comparisons establishes higher success for the matched full model with a paired interval entirely above zero."
    )
    ranked = arms["without_strategy"]
    reference = arms[REFERENCE]
    shift = 100 * (
        ranked["test"]["joint_accuracy"] - reference["test"]["joint_accuracy"]
    )
    rank_shift = ranked["test"]["tool_mrr"] - reference["test"]["tool_mrr"]
    control_repeat = reference["proxy"]["repeat"]["metrics"]
    simple_repeat = ranked["proxy"]["repeat"]["metrics"]
    d.append(
        f"\nRemoving the strategy embeddings from ranking and effect prediction changed joint accuracy by {shift:+.2f} percentage points "
        f"and conditional tool MRR by {rank_shift:+.3f} versus matched full. The two policies respectively solved "
        f"{round(192 * simple_repeat['success_advised'])} and {round(192 * control_repeat['success_advised'])} "
        f"of the 192 repeated-advice continuations. The direct paired interval is reported above."
    )
    negative = [
        LABEL[n]
        for n in ABLATIONS
        if contrasts[n]["repeat"]["paired_cluster_ci95"][1] < 0
    ]
    if negative:
        d.append(
            "The repeated-advice interval favored the simplified policy over the matched full model for "
            + ", ".join(negative)
            + "."
        )
    d.extend(
        [
            "",
            "There is one training seed per variant. The intervals describe requests under this simulator and exclude training-seed uncertainty. They are descriptive intervals for multiple comparisons. Differences in MRR or intermediate labels alone cannot establish a gain in the success of a real LLM actor.",
            "",
            "## What each comparison changes",
            "",
        ]
    )
    d.extend(f"- **{LABEL[n]}**. {CHANGES[n]}" for n in ARMS)
    d.extend(
        [
            "",
            "The separate fixed-weight gate study checks the effect of sending a selected hint under the original full checkpoint. [Gate ablation](gate-ablation.md)",
            "",
            "## Training provenance",
            "",
        ]
    )
    available = [n for n, a in arms.items() if a["source"]]
    if {REFERENCE, *ABLATIONS} <= set(available):
        d.append(
            "The five contemporaneous submissions have identical embedded ZIP bytes and identical executable wrappers after removing the payload, checksum and variant assignment. The archived notebook source was checked against the downloaded executed cells. Bundle SHA-256 is `"
            + arms[REFERENCE]["source"]["bundle_sha256"]
            + "`."
        )
    else:
        d.append(
            "Archived source was available for "
            + ", ".join(available)
            + ". The remaining training packages could not be byte-verified."
        )
    if all(
        arm["source"] and arm["source"]["origin"] == "versioned_download"
        for arm in arms.values()
    ):
        d.append(
            "\nAll six submitted source notebooks were retrieved independently from their numbered Kaggle versions. The JSON records each downloaded notebook hash and all hashes inside its embedded archive."
        )
    a, b = arms["full"]["source"], arms[REFERENCE]["source"]
    if a and b:
        changed = [
            k
            for k in REQUIRED_SOURCES
            if a["files_sha256"].get(k) != b["files_sha256"].get(k)
        ]
        d.append(
            "\nThe historical full submission has different file hashes for "
            + ", ".join(f"`{k}`" for k in changed)
            + ". The contemporaneous full checkpoint provides the controlled comparison on a common training implementation."
        )
    budget = arms[REFERENCE]["schedule"]
    d.extend(
        [
            "",
            f"Seed {budget['seed']}, {budget['epochs']} epochs, nominal microbatch {budget['nominal_microbatch']}, effective batch {budget['accumulate']}, context/schema limits {budget['context_tokens']}/{budget['tool_tokens']} tokens, learning rates {budget['head_lr']:g} for the heads and {budget['adapter_lr']:g} for the adapter. Every run used the same encoder revision, training and evaluation data hashes, runtime versions and Tesla T4 GPU model. The report includes the selected epochs and hashes of the weights, code, paired predictions and other source artifacts.",
            "",
            " · ".join(f"[{LABEL[k]}]({v['kernel_url']})" for k, v in arms.items()),
            "",
            "[Machine-readable report](../testing/bench/results/ablation-results.json)",
        ]
    )
    return "\n".join(d) + "\n"


def build(source_root, check_only=False):
    """Write reports only after all six collected arms have passed validation."""
    arms, rows, missing = {}, {}, []
    for arm in ARMS:
        receipt = latest(arm)
        if receipt is None:
            missing.append(arm)
            continue
        arms[arm], rows[arm] = audit_arm(arm, receipt, source_root)
    validate_cohort(arms)
    if check_only:
        print(f"Verified {', '.join(arms)}. Pending: {', '.join(missing) or 'none'}")
        return
    if missing:
        raise SystemExit(
            "Waiting for collected training receipts: " + ", ".join(missing)
        )
    contrasts = {
        arm: {mode: compare(rows[REFERENCE][mode], rows[arm][mode]) for mode in MODES}
        for arm in ARMS
        if arm != REFERENCE
    }
    payload = {
        "reference": REFERENCE,
        "arms": arms,
        "reference_minus_comparator": contrasts,
        "component_changes": CHANGES,
    }
    report = markdown(payload)
    (ROOT / "testing/bench/results/ablation-results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "docs/ablation-results.md").write_text(report)
    print("Verified six training arms and ten paired policy contrasts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, default=ROOT / "outputs/ablation-sources"
    )
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Audit available results without writing a partial table.",
    )
    args = parser.parse_args()
    build(args.source_root, args.check_inputs)
