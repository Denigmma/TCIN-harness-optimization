"""Dispatch the pre-registered Workbench study from the persistent local controller."""

import argparse
import hashlib
import itertools
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tcin_harness.paid_transport import ROUTES, initialize_ledger, totals
from testing.bench import journal
from testing.bench.run_v2 import DATA, ROOT, corpus, protocol_fingerprint
from testing.bench.variant_a_design import CONFIG, STUDY, ordered_jobs, plan
from testing.bench.variant_a_runner import arm_dir, qualify, run_job, use_registry

KNOWN = {"completed", "actor_failure"}


def file_hash(path):
    """Hash a local artifact without loading an entire archive into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def announce(study, kind, **stats):
    """Commit a compact event log without private model text or account details."""
    item = {"utc": time.time(), "event": kind, **stats}
    with (study / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(item, sort_keys=True), flush=True)


def validate_registry(design):
    """Verify that the billing implementation enforces the registered model routes."""
    actors = design["config"]["actors"]
    for row in actors:
        route = ROUTES[row["id"]]
        if (route.tag, float(route.input_rate), float(route.output_rate)) != (
            row["route"],
            row["input_usd_per_million"],
            row["output_usd_per_million"],
        ):
            raise ValueError(f"Billing configuration mismatch for {row['id']}")
    if set(ROUTES) != {row["id"] for row in actors}:
        raise ValueError("Unexpected paid route registry")


def old_cuda_evidence(design):
    """Verify the earlier per-tier GPU results against this experiment's weights."""
    path = ROOT / "testing/bench/results/workbench-v2/cuda-preflight.json"
    rec = journal.read_json(path)
    if rec["corpus_sha256"] != design["cases_sha256"] or not rec["cuda"]:
        raise ValueError("CUDA preflight used another benchmark")
    for tier, weights in design["checkpoints"].items():
        arm = rec["arms"][tier]
        if not (
            arm["checkpoint_sha256"] == weights["sha256"]
            and arm["passed_turns"] == 2
            and arm["advisor_calls"] > 0
        ):
            raise ValueError(f"Missing prior two-turn CUDA verification: {tier}")
    return {"kernel": rec["kernel"], "cuda": rec["cuda"], "sha256": file_hash(path)}


def gpu_evidence(design, queue):
    """Verify the final private GPU receipt and two distinct queue completions per tier."""
    from tcin_harness.remote_advisor import PROTOCOL

    status = journal.read_json(queue / "current.json")
    if status["phase"] != "complete":
        raise RuntimeError("The live GPU transport verification is pending")
    receipt = status["receipt"]
    if receipt["protocol"] != PROTOCOL or receipt["session"] != status["session"]:
        raise ValueError("Advisor receipt does not identify this session")
    for tier, weights in design["checkpoints"].items():
        if receipt["sha256"][tier] != weights["sha256"]:
            raise ValueError("Unexpected remote weights")
    with sqlite3.connect(f"file:{queue / 'remote.sqlite3'}?mode=ro", uri=True) as db:
        completed = db.execute(
            "SELECT payload,result FROM jobs WHERE result IS NOT NULL AND error IS NULL"
        ).fetchall()
    counts = {}
    devices = set()
    for payload, out in completed:
        item, result = json.loads(payload), json.loads(out)
        if (
            item["id"] != result["id"]
            or not result["gpu"]
            or result["gpu_seconds"] <= 0
        ):
            raise ValueError("Malformed inference receipt")
        if not isinstance(result["value"]["feedback"], str):
            raise TypeError("Incomplete TCIN output")
        counts[item["tier"]] = counts.get(item["tier"], 0) + 1
        devices.add(result["gpu"])
    if any(counts.get(tier, 0) < 2 for tier in design["checkpoints"]):
        raise ValueError(
            "Both native models must return distinct held-out smoke states"
        )
    return {
        "version": status["version"],
        "receipt_sha256": journal.digest(receipt),
        "devices": sorted(devices),
        "verified_states": counts,
    }


def preflight(study, design):
    """Exercise all 160 offline turns, grade mutations and real CLI recovery tests."""
    from testing.bench.audit_v2 import validate

    audit = validate()
    validate_registry(design)
    tests = [
        "tests/test_paid_transport.py",
        "tests/test_harness_codex.py",
        "tests/test_bench_resume.py",
        "tests/test_variant_a_study.py",
        "tests/test_variant_a_recovery.py",
    ]
    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in {"OPENROUTER_API_KEY", "TCIN_ACTORS_CONFIG"}
    }
    clean["TCIN_ENABLE_LIVE"] = "0"
    check = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *tests],
        cwd=ROOT,
        env=clean,
        capture_output=True,
        text=True,
        check=False,
    )
    (study / "preflight-tests.txt").write_text(check.stdout + check.stderr)
    if check.returncode or " skipped" in check.stdout or " passed" not in check.stdout:
        raise RuntimeError(
            "Offline qualification tests did not all pass; see preflight-tests.txt"
        )
    return {
        "design": journal.digest(design),
        "cases": audit["cases"],
        "turns": audit["turns"],
        "tools": len(audit["fixture_tool_counts"]),
        "grader_checks": sum(c["passed"] for c in audit["grader_challenges"].values()),
        "offline_tests": check.stdout.strip().splitlines()[-1],
        "cli_version": subprocess.check_output(
            ["codex", "--version"], text=True
        ).strip(),
        "cuda": old_cuda_evidence(design),
        "test_sources": {p: file_hash(ROOT / p) for p in tests},
    }


def check_preflight(study, design):
    """Require a successful current software gate before opening the account."""
    record = journal.read_json(study / "preflight.json")
    if (
        record["design"] != journal.digest(design)
        or record["test_sources"]
        != {p: file_hash(ROOT / p) for p in record["test_sources"]}
        or record["software"] != fingerprint(design, with_gpu=False)
    ):
        raise ValueError("Preflight evidence must be refreshed for this program")
    return record


def fingerprint(design, *, with_gpu=True):
    """Bind the harness, policy, grader and scheduling sources to the paid run."""
    sources = protocol_fingerprint()
    # The local controller only dispatches inference to Kaggle, regardless of local GPU flags.
    sources.pop("inference_device", None)
    if not with_gpu:
        # The independent qualification uses a fixed synthetic hint, without remote inference.
        sources = {
            k: v
            for k, v in sources.items()
            if not k.startswith("src/tcin_harness/remote_advisor")
        }
    for name in ("variant_a_runner", "variant_a_design", "variant_a_study"):
        p = Path(__file__).with_name(name + ".py")
        sources[name] = file_hash(p)
    return {
        "sources": sources,
        "design": journal.digest(design),
        "cli": subprocess.check_output(["codex", "--version"], text=True).strip(),
    }


def latest_qualification(study, model, harness):
    """A later explicit repair can supersede an earlier engineering attempt."""
    queue = study / "qualification" / model.replace("/", "--") / harness
    rec = sorted(queue.glob("qualification-stock-*.json"))
    return journal.read_json(rec[-1]) if rec else None


def consented_cells(design):
    """Yield the exact fifteen registered actor and executor combinations."""
    cfg = design["config"]
    return list(
        itertools.product(
            [a["id"] for a in cfg["actors"]], [h["id"] for h in cfg["harnesses"]]
        )
    )


def wait_for_provider(study):
    """Observe the service-wide retry deadline before submitting another scenario."""
    data = totals(study / "billing.sqlite3")
    if data["blocking_uncertain"]:
        raise RuntimeError("Unresolved charge requires read-only reconciliation")
    delay = data["not_before_utc"] - time.time()
    if delay > 0:
        announce(study, "rate_limit_pause", seconds=round(delay, 1))
    while delay > 0:
        time.sleep(min(60, delay))
        delay = data["not_before_utc"] - time.time()
    return data


def qualification(study, design, attempt, only, retry_429=False):
    """Qualify all independently testable cells, halting on ambiguous provider charges."""
    cells = consented_cells(design)
    if only and tuple(only) not in cells:
        raise ValueError("Requested cell is not registered")
    for model, harness in [tuple(only)] if only else cells:
        previous = latest_qualification(study, model, harness)
        if previous and previous.get("passed"):
            continue
        wait_for_provider(study)
        rec = qualify(
            study, model, harness, attempt=attempt, retry_rejected_429=retry_429
        )
        announce(
            study,
            "qualification",
            actor=model,
            harness=harness,
            passed=rec["passed"],
            status=rec["status"],
            turns=len(rec["turns"]),
            answers=rec.get("answers_match"),
        )
    return all((latest_qualification(study, *c) or {}).get("passed") for c in cells)


def block_costs(study, design, through):
    """Return actual per-cell block charges, independently of grader outcomes."""
    ids = {
        case: b for b, group in enumerate(design["blocks"][:through]) for case in group
    }
    data = [
        dict.fromkeys(
            (
                (a, h, c)
                for a, h in consented_cells(design)
                for c in design["config"]["conditions"]
            ),
            0.0,
        )
        for _ in range(through)
    ]
    with sqlite3.connect(f"file:{study / 'billing.sqlite3'}?mode=ro", uri=True) as db:
        rows = db.execute(
            "SELECT actor_id,harness_id,condition,episode_id,sum(cost_pico) "
            "FROM paid_requests WHERE phase='ordinary' GROUP BY 1,2,3,4"
        )
        for a, h, c, episode, cost in rows:
            case = episode.split("/")[-1]
            if case in ids:
                data[ids[case]][a, h, c] += (cost or 0) / 1e12
    return data


def forecast(history, margin=1.25):
    """Estimate the next complete block using the pre-registered upper planning margin."""
    if not history:
        raise ValueError("A realized block is required to estimate the next one")
    return margin * sum(
        max(history[-1][k], sum(x[k] for x in history) / len(history))
        for k in history[-1]
    )


def snapshot(study, tag):
    """Back up committed billing, advisor outputs and episode records, then verify the zip."""
    backup = study / "backups"
    journal.durable_directory(backup)
    dest = backup / (tag + ".zip")
    if dest.exists():
        if file_hash(dest) != (backup / (tag + ".sha256")).read_text().strip():
            raise ValueError("Existing backup digest mismatch")
        return
    with tempfile.TemporaryDirectory(dir=backup) as path:
        root = Path(path)
        private = root / "state.zip"
        with ZipFile(private, "w", ZIP_DEFLATED, compresslevel=3) as archive:
            for db in (
                study / "billing.sqlite3",
                study / "advisor/remote.sqlite3",
                study / "outcomes.sqlite3",
            ):
                if not db.is_file():
                    continue
                backup_db = root / db.name
                with (
                    sqlite3.connect(f"file:{db}?mode=ro", uri=True) as src,
                    sqlite3.connect(backup_db) as dst,
                ):
                    src.backup(dst)
                    if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                        raise ValueError(
                            "SQLite backup did not pass its integrity check"
                        )
                archive.write(backup_db, str(db.relative_to(study)))
            paths = [
                *study.glob("arms/*/*/*/receipts/*.json"),
                *study.glob("arms/*/*/*/attempts/**/*.json"),
                *study.glob("qualification/**/*.json"),
                *study.glob("protocol/*.json"),
                *study.glob("*.json"),
                *study.glob("events.jsonl"),
            ]
            for p in sorted(paths):
                archive.write(p, str(p.relative_to(study)))
        with ZipFile(private, "r") as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid archive CRC")
        os.chmod(private, 0o600)
        with private.open("rb") as stream:
            os.fsync(stream.fileno())
        checksum = file_hash(private)
        journal.atomic_write(backup / (tag + ".sha256"), checksum + "\n")
        private.replace(dest)
        journal.sync_directory(backup)


def run_block(study, design, block, workers, retry_429=False):
    """Keep limited independent episodes active and stop dispatch on infrastructure errors."""
    from testing.bench.variant_a_store import index_episode

    _, cases, outcomes = corpus(DATA)
    pending = iter(ordered_jobs(design, block))
    active = {}
    done = 0
    halted = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while not halted and len(active) < workers:
                job = next(pending, None)
                if job is None:
                    break
                handle = pool.submit(
                    run_job,
                    study,
                    job,
                    cases,
                    outcomes,
                    design["config"]["seed"],
                    retry_rejected_429=retry_429,
                )
                active[handle] = job
            if not active:
                break
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for handle in ready:
                job = active.pop(handle)
                try:
                    row = handle.result()
                    index_episode(study, job, row)
                    status, problem = row["status"], row.get("problem")
                except Exception as error:  # noqa: BLE001 - preserve partial externally billed episodes
                    status, problem = "infrastructure_error", type(error).__name__
                if status not in KNOWN:
                    halted.append([*job, status, problem])
                    announce(
                        study, "episode_hold", cell=job, status=status, reason=problem
                    )
                else:
                    done += 1
                    if done % 25 == 0:
                        announce(study, "block_progress", block=block, episodes=done)
    return done, halted


def ready_worker(study, design):
    """Verify fresh authenticated contact and live forwards for both registered weights."""
    path = study / "advisor/current.json"
    if not path.is_file():
        return False
    gpu = journal.read_json(path)
    return (
        gpu.get("phase") == "connected"
        and set(gpu.get("warmed_tiers", [])) == set(design["checkpoints"])
        and 0 <= time.time() - gpu.get("last_seen", 0) <= 120
    )


def await_workers(study, design, wait):
    """Keep the one-off experiment ready without sending actors to an unavailable GPU."""
    queue = ROOT / "runs/remote-advisor-smoke"
    marker = queue / "current.json"
    while True:
        phase = journal.read_json(marker).get("phase") if marker.exists() else None
        if phase == "complete":
            smoke = gpu_evidence(design, queue)
            if ready_worker(study, design):
                return smoke
        if not wait:
            raise RuntimeError(
                "The live GPU smoke and the two warmed ordinary advisors are required"
            )
        time.sleep(10)


def run_blocks(study, design, workers, retry_429=False, wait=False):
    """Wrap each balanced block in a durable, receipt-backed resource decision."""
    from testing.bench.variant_a_report import build, render
    from testing.bench.variant_a_store import check, rebuild

    if not all(
        (latest_qualification(study, *c) or {}).get("passed")
        for c in consented_cells(design)
    ):
        raise RuntimeError(
            "One or more of the fifteen live transport checks is incomplete"
        )
    state = study / "protocol"
    journal.durable_directory(state)
    journal.verify_run(state, "main.json", fingerprint(design), resume=True)
    rebuild(study, design)
    for block, cases in enumerate(design["blocks"], 1):
        jobs = ordered_jobs(design, block)
        if all(
            (f := arm_dir(study, a, h, c) / "receipts" / (i + ".json")).is_file()
            and journal.read_json(f)["status"] in KNOWN
            for a, h, c, i in jobs
        ):
            snapshot(study, f"block-{block:02}")
            continue
        finance = wait_for_provider(study)
        projected = (
            forecast(block_costs(study, design, block - 1)) if block > 1 else None
        )
        remaining = (
            design["config"]["limits"]["ordinary_usd"]
            - finance["incurred_usd"]
            - finance["reserved_usd"]
        )
        if projected is not None and projected >= remaining:
            announce(
                study,
                "cost_stop",
                before_block=block,
                projected=projected,
                incurred=finance["incurred_usd"],
            )
            return
        if not ready_worker(study, design):
            await_workers(study, design, wait)
        announce(study, "block_start", block=block, cases=cases, projected=projected)
        done, halted = run_block(study, design, block, workers, retry_429)
        integrity = check(study, design)
        if not integrity["ok"]:
            journal.save(study / "index-mismatch.json", integrity)
            raise RuntimeError(
                "The SQL outcome index differs from its episode receipts"
            )
        analysis = build(study)
        journal.save(study / "independent-report.json", analysis)
        journal.atomic_write(study / "independent-report.md", render(analysis))
        announce(
            study,
            "block_end",
            block=block,
            completed=done,
            holds=halted,
            incurred=totals(study / "billing.sqlite3")["incurred_usd"],
        )
        snapshot(
            study,
            (
                f"block-{block:02}"
                if not halted
                else f"partial-{block:02}-{time.time_ns()}"
            ),
        )
        if halted:
            raise RuntimeError(
                "Dispatch is paused on a recorded infrastructure outcome"
            )


def main():
    """Run a single audited stage. Network requests require the explicit live switch."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("preflight", "qualify", "run", "status"))
    p.add_argument("--study", type=Path, default=STUDY)
    p.add_argument("--live", action="store_true")
    p.add_argument(
        "--wait-for-gpu",
        action="store_true",
        help="Wait for both registered warm checkpoints before a block.",
    )
    p.add_argument("--only", nargs=2, metavar=("ACTOR", "HARNESS"))
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument(
        "--retry-429",
        action="store_true",
        help="Retry only an audited, eligible rate-limited ordinal.",
    )
    p.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    args = p.parse_args()
    study = args.study.resolve()
    journal.durable_directory(study)
    if study == STUDY.resolve():
        study.chmod(0o700)
    design = plan()
    db = study / "billing.sqlite3"
    if args.stage == "status":
        rec = totals(db)
        print({k: v for k, v in rec.items() if not k.startswith("baseline_")})
        return
    with journal.run_lock(study / "dispatcher"):
        if args.stage == "preflight":
            data = preflight(study, design)
            use_registry(CONFIG)
            data["software"] = fingerprint(design, with_gpu=False)
            journal.save(study / "preflight.json", data)
            announce(
                study,
                "preflight",
                result=data["offline_tests"],
                cases=data["cases"],
                grader_checks=data["grader_checks"],
                tools=data["tools"],
            )
            return
        if not args.live or args.attempt < 1:
            raise SystemExit(
                "Authorized live execution requires --live and a positive attempt"
            )
        use_registry(CONFIG)
        check_preflight(study, design)
        initialize_ledger(db)
        os.environ["TCIN_ENABLE_LIVE"] = "1"
        os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"
        if args.stage == "qualify":
            try:
                passed = qualification(
                    study, design, args.attempt, args.only, args.retry_429
                )
            finally:
                snapshot(study, f"qual-{time.time_ns()}")
            print(f"All 15 technical qualifications completed: {passed}")
        else:
            announce(study, "ordinary_dispatcher", waiting_for_cuda=args.wait_for_gpu)
            smoke = await_workers(study, design, args.wait_for_gpu)
            journal.save(study / "gpu-evidence.json", smoke)
            run_blocks(study, design, args.workers, args.retry_429, args.wait_for_gpu)


if __name__ == "__main__":
    main()
