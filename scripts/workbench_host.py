"""Pack released Workbench inputs or take a locked snapshot of an existing study."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    """Read a project manifest."""
    return json.loads(path.read_text(encoding="utf-8"))


def pack_inputs():
    """Select executable sources and verify the full V6 and checkpoint inventories."""
    paths = [
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "scripts/fetch_backbones.py",
        "scripts/workbench_host.py",
        "configs/actors.json",
        "configs/encoders.json",
        "configs/study-v2.json",
        "testing/bench/manifests/openrouter-20261201.json",
        "testing/bench/results/trained-summary.json",
        "data/release-v6.json",
        "data/workbench-v2/manifest.json",
    ]
    for pattern in (
        "src/tcin_model/*.py",
        "src/tcin_harness/*.py",
        "testing/bench/*.py",
    ):
        paths.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    inputs = dict.fromkeys(paths)
    for name, digest in read_json(ROOT / "data/release-v6.json")[
        "payload_sha256"
    ].items():
        inputs["data/" + name] = digest
    for run in read_json(ROOT / "testing/bench/results/trained-summary.json"):
        rec = run["checkpoint"]
        base = ROOT / rec["directory"]
        names = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
        if names != set(rec["files"]):
            raise ValueError(f"Checkpoint inventory mismatch: {rec['directory']}")
        for name, spec in rec["files"].items():
            inputs[(base / name).relative_to(ROOT).as_posix()] = spec["sha256"]
    return inputs


def write_archive(base, files, destination):
    """Create one immutable archive and print an independent transport checksum."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent) as temp:
        with ZipFile(temp, "w") as archive:
            for name, digest in sorted(files.items()):
                path = base / name
                if path.is_symlink() or not path.resolve().is_relative_to(base):
                    raise ValueError(f"Unexpected input path: {name}")
                content = path.read_bytes()
                if digest and hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Input checksum mismatch: {name}")
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, content)
        temp.flush()
        os.fsync(temp.fileno())
        temp.seek(0)
        checksum = hashlib.file_digest(temp, "sha256").hexdigest()
        try:
            os.link(temp.name, destination)
        except FileExistsError:
            with destination.open("rb") as existing:
                if hashlib.file_digest(existing, "sha256").hexdigest() != checksum:
                    raise FileExistsError(
                        f"{destination} contains a different version; choose a fresh name"
                    ) from None
    print(f"{checksum}  {destination} ({len(files)} files)")


def snapshot(study, destination):
    """Copy the stopped parent and each child journal with their run locks held."""
    from testing.bench.journal import run_lock

    if destination.is_relative_to(study) or not (study / "study.json").is_file():
        raise ValueError(
            "Choose an existing study and a destination outside its journal"
        )
    with ExitStack() as locks:
        locks.enter_context(run_lock(study))
        for arm in sorted((study / "arms").glob("*")):
            if arm.is_dir():
                locks.enter_context(run_lock(arm))
        files = {
            p.relative_to(study).as_posix(): None
            for p in study.rglob("*")
            if p.is_file()
        }
        write_archive(study, files, destination)


def preflight(output, cuda):
    """Run the actual offline harnesses and optional CUDA checkpoint forwards on a cold host."""
    from testing.bench.plan_v2 import build
    from testing.bench.run_v2 import protocol_fingerprint

    plan = build("recommended")
    runs = [
        (harness, "fixture", None)
        for harness in ("native", "langgraph", "openai-agents", "claude-agent-sdk")
    ]
    if cuda:
        import torch

        if not torch.cuda.is_available():
            raise ValueError("This host has no visible CUDA device")
        if os.getenv("TCIN_BASE_MODEL_DIR"):
            raise ValueError("Use the four pinned snapshots under TCIN_BASE_MODEL_ROOT")
        base = Path(os.getenv("TCIN_BASE_MODEL_ROOT", ROOT / "outputs/backbones"))
        for rec in plan["checkpoints"].values():
            manifest = (
                base / rec["base_id"] / rec["base_revision"] / "tcin-snapshot.json"
            )
            if not manifest.is_file():
                raise ValueError(f"Missing pinned base manifest: {manifest}")
            runs.append(("native", "checkpoint", ROOT / rec["directory"]))
    output.mkdir(parents=True, exist_ok=False)
    env = {
        **os.environ,
        "OPENROUTER_API_KEY": "",
        "TCIN_ENABLE_LIVE": "0",
        "OPENAI_AGENTS_DISABLE_TRACING": "1",
        "HF_HUB_OFFLINE": "1",
    }
    fingerprint = protocol_fingerprint()
    constraints = sorted(
        f"{k[8:]}=={v}"
        for k, v in fingerprint.items()
        if k.startswith("package:") and v != "absent"
    )
    (output / "constraints.txt").write_text("\n".join(constraints) + "\n")
    from testing.bench import journal

    rows = []
    observed = set()
    for harness, condition, checkpoint in runs:
        command = [
            sys.executable,
            "-m",
            "testing.bench.run_v2",
            "--actor",
            "offline-scripted",
            "--harness",
            harness,
            "--condition",
            condition,
            "--case-id",
            "source-search-01",
            "--output",
            str(output / "arms"),
        ]
        if checkpoint:
            command.extend(["--checkpoint", str(checkpoint)])
        started = time.monotonic()
        subprocess.run(
            command, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL
        )
        elapsed = time.monotonic() - started
        present = set((output / "arms").glob("*/summary-*.json"))
        (new_summary,) = present - observed
        observed = present
        rows.append(
            {
                "harness": harness,
                "condition": condition,
                "directory": checkpoint.relative_to(ROOT).as_posix()
                if checkpoint
                else None,
                "checkpoint_sha256": journal.checkpoint_hashes(checkpoint),
                "wall_seconds": elapsed,
                "summary": read_json(new_summary),
            }
        )
        print(f"{harness} {condition} {checkpoint or ''}: {elapsed:.2f}s", flush=True)
    summaries = [read_json(p) for p in (output / "arms").glob("*/summary-*.json")]
    if len(summaries) != len(runs) or not all(
        s["passed_turns"] == 2
        and s["observed_metrics"]["advisor_calls"] > 0
        and s["observed_metrics"]["cost_usd"] == 0
        for s in summaries
    ):
        raise ValueError(f"Inspect offline receipts under {output}")
    journal.save(
        output / "preflight.json",
        {
            "cuda": torch.cuda.get_device_name(0) if cuda else None,
            "corpus_sha256": read_json(ROOT / "data/workbench-v2/manifest.json")[
                "sha256"
            ],
            "arms": rows,
        },
    )
    print(f"Passed {len(runs)} offline arms, {2 * len(runs)} turns, $0 actor charges")


def main():
    """Package verified inputs or save a stopped experiment without sending requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("pack").add_argument("--out", type=Path, required=True)
    smoke = sub.add_parser("preflight")
    smoke.add_argument("--out", type=Path, required=True)
    smoke.add_argument("--cuda", action="store_true")
    copy = sub.add_parser("snapshot")
    copy.add_argument("--study", type=Path, required=True)
    copy.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "pack":
        write_archive(ROOT, pack_inputs(), args.out.resolve())
    elif args.action == "preflight":
        preflight(args.out.resolve(), args.cuda)
    else:
        snapshot(args.study.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
