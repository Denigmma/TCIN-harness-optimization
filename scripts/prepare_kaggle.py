"""Build a credential-free dataset release or executable Kaggle notebook bundle."""

import argparse
import base64
import hashlib
import io
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".kaggle-staging"
OWNER = "denismuradyan"
SLUG = "tcin-harness-optimization"
TIERS = tuple(json.loads((ROOT / "configs/encoders.json").read_text()))


def save(path, value):
    """Write readable JSON with a trailing newline."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def prepare_dataset():
    """Validate inputs and stage the released data tree with source licenses."""
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from tcin_model.data import load_records

    src = ROOT / "data"
    dest = STAGE / "dataset"
    groups, hashes = load_records(src)
    reviews = (src / "tau-retail/annotated/terra-review.jsonl").read_text().splitlines()
    audit = src / "tau-retail/annotated"
    if any(
        len((audit / f"audit-{name}.jsonl").read_text().splitlines()) != 32
        for name in ("cohort", "terra", "luna")
    ):
        raise ValueError("Release 3 requires a complete two-rater audit")
    if len(reviews) != 48 or not any(
        r.get("intervention_effects") for r in groups["train"]
    ):
        raise ValueError(
            "Dataset release requires the reviewed panel and measured effects"
        )
    if not all(
        sum(r.get("label_source") == "gpt-6.1-terra" for r in rows) == 16
        for rows in groups.values()
    ):
        raise ValueError("Run prepare.py --require-reviews before staging")
    if dest.exists():
        shutil.rmtree(dest)

    def exclude_local_files(directory, names):
        ignored = set(
            shutil.ignore_patterns("__pycache__", ".DS_Store")(directory, names)
        )
        # The upstream level-3 archive has example passwords. Ship its redacted derived panel.
        if Path(directory) == src / "confirmation-v1":
            ignored.add("original")
        return ignored

    shutil.copytree(src, dest, ignore=exclude_local_files)
    shutil.copyfile(ROOT / "LICENSE", dest / "LICENSE")
    payload_hashes = {
        str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(dest.glob("*/*/**/*"))
        if p.is_file()
        and p.relative_to(dest).parts[1] in {"original", "annotated"}
        and "__pycache__" not in p.parts
    }
    previous = json.loads((src / "release-v7.json").read_text())
    if any(payload_hashes.get(p) != h for p, h in previous["payload_sha256"].items()):
        raise ValueError(
            "The transfer release must preserve every previous data payload"
        )
    transfer = src / "api-bank/annotated"
    panel = json.loads((transfer / "manifest.json").read_text())
    if (
        len((transfer / "transfer.jsonl").read_text().splitlines())
        != panel["eval_states"]
    ):
        raise ValueError("Missing external transfer states")
    for filename, checksum in panel["file_sha256"].items():
        if hashlib.sha256((transfer / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"External panel digest mismatch: {filename}")
    second = src / "toolace-transfer/annotated"
    external = json.loads((second / "manifest.json").read_text())
    if (
        hashlib.sha256((second / "transfer.jsonl").read_bytes()).hexdigest()
        != external["transfer_sha256"]
    ):
        raise ValueError("ToolACE frozen evaluation panel differs from its manifest")
    bench = src / "workbench-v2"
    workbench = json.loads((bench / "manifest.json").read_text())
    if (
        workbench["cases"] != 80
        or len(workbench["families"]) != 10
        or workbench["turns_per_case"] != 2
    ):
        raise ValueError("The study expects 80 two-turn cases across ten families")
    for filename, checksum in workbench["sha256"].items():
        if hashlib.sha256((bench / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(
                f"Workbench v2 payload differs from its manifest: {filename}"
            )
    confirmation = json.loads((src / "confirmation-v1/manifest.json").read_text())
    panel_file = "confirmation-v1/annotated/confirmation.jsonl"
    if payload_hashes.get(panel_file) != confirmation["sha256"] or any(
        p.startswith("confirmation-v1/original/") for p in payload_hashes
    ):
        raise ValueError("Invalid confirmation panel or unredacted upstream input")
    notices = dest / "confirmation-v1/notices"
    if not (notices / "api-bank-data-MIT.txt").is_file():
        raise ValueError("Missing permission and attribution for API-Bank Level 3")
    save(
        dest / "manifest.json",
        {
            "rows": {k: len(v) for k, v in groups.items()},
            "records_sha256": hashes,
            "payload_sha256": payload_hashes,
            "document_test_cases": 18,
            "independent_ratings": 64,
            "external_api_bank_states": panel["eval_states"],
            "external_api_bank_dialogue_groups": panel["eval_dialogues"],
            "external_api_bank_upstream": panel["upstream_commit"],
            "toolace_transfer_states": external["counts"]["no_call_sampled"]
            + external["counts"]["call_sampled"],
            "toolace_upstream": external["revision"],
            "support_ranker_confirmation_states": confirmation["rows"],
            "confirmation_notices_sha256": {
                str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(notices.iterdir())
                if p.is_file()
            },
            "workbench_v2_cases": workbench["cases"],
            "workbench_v2_families": workbench["families"],
            "workbench_v2_turns_per_case": workbench["turns_per_case"],
        },
    )
    save(
        dest / "dataset-metadata.json",
        {
            "id": f"{OWNER}/{SLUG}",
            "title": "TCIN Harness Optimization",
            "subtitle": "Paired tool-agent rollouts and reviewed retail states for intervention learning",
            "licenses": [{"name": "other"}],
            "isPrivate": True,
            "description": (dest / "README.md").read_text(),
        },
    )
    return dest


def build_kernel(tier, epochs, limit, variant, microbatch=1):
    """Bundle the exact local source and preserve the executed training notebook."""
    if microbatch not in (1, 2, 4, 8):
        raise ValueError("Microbatch must be 1, 2, 4 or 8")
    variant_suffix = "" if variant == "full" else "-" + variant.replace("_", "-")
    slug = "tcin-" + tier.replace(".", "-") + variant_suffix
    dest = STAGE / slug
    dest.mkdir(parents=True, exist_ok=True)
    blob = io.BytesIO()
    with ZipFile(blob, "w", ZIP_DEFLATED) as archive:
        files = sorted((ROOT / "src/tcin_model").glob("*.py"))
        files += sorted((ROOT / "src/tcin_harness").glob("*.py"))
        files += [
            ROOT / "testing/bench/collect_branches.py",
            ROOT / "configs/encoders.json",
            ROOT / "notebooks/train_tcin.ipynb",
        ]
        for p in files:
            archive.write(p, p.relative_to(ROOT))
    payload = base64.b64encode(blob.getvalue()).decode()
    digest = hashlib.sha256(blob.getvalue()).hexdigest()
    book = json.loads((ROOT / "notebooks/train_tcin.ipynb").read_text())
    bootstrap = (ROOT / "scripts/kaggle_entry.py").read_text()
    params = {
        "TIER": tier,
        "EPOCHS": epochs,
        "LIMIT": limit,
        "VARIANT": variant,
        "MICROBATCH": microbatch,
        "ARCHIVE": payload,
        "DIGEST": digest,
    }
    source = "\n".join(f"{k} = {v!r}" for k, v in params.items()) + "\n" + bootstrap
    book["metadata"]["tcin"] = {
        "requested_microbatch": microbatch,
        "effective_batch": 8,
    }
    book["cells"] = [
        book["cells"][0],
        {
            "cell_type": "code",
            "id": "run-training",
            "metadata": {"jupyter": {"source_hidden": True}},
            "outputs": [],
            "execution_count": None,
            "source": source.splitlines(keepends=True),
        },
    ]
    save(dest / "train.ipynb", book)
    save(
        dest / "kernel-metadata.json",
        {
            "id": f"{OWNER}/{slug}",
            "title": slug.replace("-", " ").upper(),
            "code_file": "train.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{SLUG}"],
            "kernel_sources": [],
            "competition_sources": [],
        },
    )
    return dest


def main():
    """Stage release files or a particular training configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["dataset", *TIERS])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--microbatch", type=int, default=1, choices=(1, 2, 4, 8))
    parser.add_argument(
        "--variant",
        choices=[
            "full",
            "without_cf",
            "without_strategy",
            "without_diagnosis",
            "parallel",
        ],
        default="full",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.limit < 0:
        parser.error("Invalid epoch or example budget")
    print(
        prepare_dataset()
        if args.target == "dataset"
        else build_kernel(
            args.target, args.epochs, args.limit, args.variant, args.microbatch
        )
    )


if __name__ == "__main__":
    main()
