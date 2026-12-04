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
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from tcin_harness.paid_transport import (
    ROUTES,
    initialize_ledger,
    parallel_dispatch,
    totals,
)
from testing.bench import journal
from testing.bench.run_v2 import DATA, ROOT, corpus, protocol_fingerprint
from testing.bench.variant_a_design import CONFIG, FROZEN, STUDY, ordered_jobs, plan
from testing.bench.variant_a_drain import (
    DispatcherControl,
    OperatorDrain,
    request_drain,
)
from testing.bench.variant_a_runner import arm_dir, qualify, run_job, use_registry

KNOWN = {"completed", "actor_failure"}
LOCAL_SOURCES = tuple(
    "local_inference/" + name + ".py"
    for name in ("activate", "evidence", "worker", "nf4", "prepare", "replay")
)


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
        "tests/test_paid_undelivered.py",
        "tests/test_paid_responses.py",
        "tests/test_variant_a_responses_retry.py",
        "tests/test_paid_price_refusal.py",
        "tests/test_paid_price_recovery.py",
        "tests/test_paid_route_change.py",
        "tests/test_paid_provider_trial.py",
        "tests/test_variant_a_report.py",
        "tests/test_variant_a_price_resume.py",
        "tests/test_variant_a_route_schedule.py",
        "tests/test_variant_a_price_parking.py",
        "tests/test_variant_a_operator_drain.py",
        "tests/test_paid_transport_overlap.py",
        "tests/test_parallel_transport.py",
        "tests/test_parallel_waves.py",
        "tests/test_harness_codex.py",
        "tests/test_bench_resume.py",
        "tests/test_variant_a_study.py",
        "tests/test_variant_a_recovery.py",
        "tests/test_variant_a_waves.py",
        "tests/test_local_transition.py",
        "tests/test_local_worker.py",
        "tests/test_local_wave_report.py",
        "tests/test_local_replay.py",
        "tests/test_local_nf4.py",
        "tests/test_remote_advisor.py",
        "tests/test_remote_advisor_prewarm.py",
        "tests/test_remote_advisor_supervisor.py",
        "tests/test_variant_a_retry_gate.py",
        "tests/test_variant_a_physical_retry.py",
        "tests/test_variant_a_undelivered_retry.py",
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
        or record["software"] != fingerprint(design)
    ):
        raise ValueError("Preflight evidence must be refreshed for this program")
    return record


def fingerprint(design):
    """Bind the harness, policy, grader and scheduling sources to the paid run."""
    sources = protocol_fingerprint()
    # The registered worker attests its own device separately from the dispatcher.
    sources.pop("inference_device", None)
    # The same preflight authorizes ordinary execution. Include the actual file
    # worker and verifier even for the synthetic qualification gate.
    for name in ("variant_a_runner", "variant_a_design", "variant_a_study"):
        p = Path(__file__).with_name(name + ".py")
        sources[name] = file_hash(p)
    for path in (
        *(ROOT / name for name in LOCAL_SOURCES),
        ROOT / "testing/bench/variant_a_gate.py",
        ROOT / "testing/bench/variant_a_responses.py",
        ROOT / "testing/bench/variant_a_price_resume.py",
        ROOT / "src/tcin_harness/paid_tariff.py",
        ROOT / "src/tcin_harness/paid_route_change.py",
        ROOT / "src/tcin_harness/paid_provider_trial.py",
        ROOT / "testing/bench/variant_a_drain.py",
        ROOT / "testing/bench/variant_a_waves.py",
        ROOT / "testing/bench/variant_a_store.py",
        ROOT / "scripts/remote_advisor_supervisor.py",
        ROOT / "scripts/remote_advisor_batch.py",
        ROOT / "notebooks/remote-advisor.ipynb",
        ROOT / "scripts/remote_advisor.py",
        ROOT / "scripts/remote_advisor_verify.py",
        ROOT / "scripts/remote_advisor_kaggle.py",
        ROOT / "testing/bench/manifests/variant-a-gate65-siblings.json",
    ):
        if path.is_file():
            sources[str(path.relative_to(ROOT))] = file_hash(path)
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


def wait_for_provider(study, *, isolate_504=False, isolate_responses=False):
    """Observe the service-wide retry deadline before submitting another scenario."""
    data = totals(study / "billing.sqlite3")
    if data["blocking_uncertain"]:
        from tcin_harness.paid_transport import (
            reconcile_pending_429,
            reconcile_received,
        )

        db = study / "billing.sqlite3"
        reconcile_pending_429(db, wait=True)
        if isolate_504 and totals(db)["blocking_uncertain"]:
            from tcin_harness.paid_transport import reconcile_pending_undelivered_504

            reconcile_pending_undelivered_504(db, wait=True)
        if isolate_responses and totals(db)["blocking_uncertain"]:
            from tcin_harness.paid_transport import (
                reconcile_pending_undelivered_responses,
            )

            reconcile_pending_undelivered_responses(db, wait=True)
        if totals(db)["blocking_uncertain"]:
            from tcin_harness.paid_transport import reconcile_pending_price_refusal

            reconcile_pending_price_refusal(db, wait=True)
        if totals(db)["blocking_uncertain"]:
            reconcile_received(db)
        data = totals(db)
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


def block_costs(study, design, through, project=False):
    """Aggregate receipts, optionally pricing earlier usage at current planning caps."""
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
        from tcin_harness import paid_transport as billing

        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        columns = "actor_id,harness_id,condition,episode_id,cost_pico"
        if project:
            from tcin_harness.paid_price_refusal import ACTOR

            route = billing.active_route(db, ACTOR)
            columns += ",id,input_tokens,output_tokens,status"
        rows = db.execute(f"SELECT {columns} FROM paid_requests WHERE phase='ordinary'")
        for row in rows:
            case = row["episode_id"].split("/")[-1]
            if case in ids:
                cell = row["actor_id"], row["harness_id"], row["condition"]
                cost = (
                    billing.projected_cost_pico(db, row, route=route)
                    if project
                    else row["cost_pico"]
                )
                data[ids[case]][cell] += (cost or 0) / 1e12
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
                *study.glob("advisor/sessions/*/controller.json"),
                *study.glob("advisor/sessions/*/verified-smoke.json"),
                *study.glob("advisor/sessions/*/probe-registration.json"),
                *study.glob("advisor/sessions/*/remote-advisor.json"),
                *study.glob("advisor/sessions/*/quota-at-submission.json"),
                *study.glob("advisor/sessions/*/packet-manifest.json"),
                *study.glob("advisor/current.json"),
                *study.glob("advisor/local/**/*.json"),
                *study.glob("advisor/wave-stop"),
                *study.glob("advisor/wave-events.jsonl"),
                *study.glob("*.json"),
                *study.glob("events.jsonl"),
            ]
            # Only private file packets need their notebook for a version match
            # after interruption between submission and acknowledgement.
            for manifest in study.glob("advisor/sessions/*/packet-manifest.json"):
                staged = manifest.parent / "stage/remote-advisor.ipynb"
                if staged.is_file():
                    paths.append(staged)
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


def run_block(
    study,
    design,
    block,
    workers,
    retry_429=False,
    *,
    gpu_waves=False,
    wait_for_supervisor=False,
    retry_undelivered_504=False,
    retry_undelivered_responses=False,
    retry_price_refusal=False,
    control=None,
):
    """Keep limited independent episodes active and stop dispatch on infrastructure errors."""
    from testing.bench.variant_a_store import index_episode

    _, cases, outcomes = corpus(DATA)
    from tcin_harness.paid_transport import price_hold

    if gpu_waves or (
        (study / "billing.sqlite3").is_file()
        and price_hold(study / "billing.sqlite3", "deepseek/deepseek-v4.1-flash")
    ):
        from testing.bench.variant_a_runner import (
            pending_rate_limit,
            route_price_parking,
        )
        from testing.bench.variant_a_waves import schedule

        def execute_job(job):
            return run_job(
                study,
                job,
                cases,
                outcomes,
                design["config"]["seed"],
                retry_rejected_429=retry_429,
                retry_undelivered_504=retry_undelivered_504,
                retry_undelivered_responses=retry_undelivered_responses,
                retry_price_refusal=retry_price_refusal,
                wave_design=design if gpu_waves else None,
                wait_for_supervisor=wait_for_supervisor,
            )

        return schedule(
            study,
            design,
            block,
            workers,
            ordered_jobs(design, block),
            execute_job,
            index_episode,
            announce,
            price_gate=lambda job, receipt=None: route_price_parking(
                study, job, receipt
            ),
            monitor_gpu=gpu_waves,
            route_breaks=gpu_waves,
            control=control,
            wait_for_supervisor=wait_for_supervisor,
            billing_delay=(
                lambda job, receipt: pending_rate_limit(
                    study,
                    job,
                    receipt,
                    allow_429=retry_429,
                    allow_504=retry_undelivered_504,
                    allow_responses=retry_undelivered_responses,
                    allow_price=retry_price_refusal,
                )
            )
            if retry_429
            or retry_undelivered_504
            or retry_undelivered_responses
            or retry_price_refusal
            else None,
        )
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
                    **(
                        {"retry_undelivered_504": True} if retry_undelivered_504 else {}
                    ),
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
        if ready_worker(study, design) and (queue / "verified-smoke.json").is_file():
            current = journal.read_json(study / "advisor/current.json")
            if current.get("prewarm_receipt_sha256"):
                return combined_gpu_evidence(study, design, queue, current)
        if phase == "complete":
            smoke = gpu_evidence(design, queue)
            if ready_worker(study, design):
                return smoke
        if not wait:
            raise RuntimeError(
                "The live GPU smoke and the two warmed ordinary advisors are required"
            )
        time.sleep(10)


def combined_gpu_evidence(study, design, queue, current):
    """Verify two real forward passes per model before admitting a combined GPU session."""
    from scripts.remote_advisor_kaggle import PREDICTION_HASH

    receipt = queue / "verified-smoke.json"
    local = study / "advisor/sessions" / current["session"] / receipt.name
    digest = current["prewarm_receipt_sha256"]
    if (
        not local.is_file()
        or file_hash(local) != digest
        or file_hash(receipt) != digest
    ):
        raise ValueError(
            "The controller and ordinary GPU do not share the verified receipt"
        )
    verified = journal.read_json(local)
    if any(verified[k] != current[k] for k in ("session", "version", "worker_public")):
        raise ValueError("Smoke receipt does not identify this active private GPU")
    weights = {
        tier: journal.digest(rec["sha256"])
        for tier, rec in design["checkpoints"].items()
    }
    if (
        verified["checkpoint_files_sha256"] != weights
        or verified["predictor_source"] != PREDICTION_HASH
        or verified["wave_sizes"] != [2, 2]
        or verified["distinct_states"] != 2
    ):
        raise ValueError("The combined GPU smoke did not verify both frozen predictors")
    rows = verified["predictions"]
    if (
        len(rows) != 4
        or len({p["id"] for p in rows}) != 4
        or any(sum(p["tier"] == tier for p in rows) != 2 for tier in weights)
        or any(not p["gpu"] or p["predictor_seconds"] <= 0 for p in rows)
    ):
        raise ValueError("Incomplete GPU warm-up predictions")
    return {
        "version": current["version"],
        "session": current["session"],
        "receipt_sha256": digest,
        "verified_states": dict.fromkeys(weights, 2),
        "devices": sorted({p["gpu"] for p in rows}),
        "mode": "combined",
    }


def register_runtime(study, current, repair=None):
    """Keep immutable initial and subsequent transport revisions on the same frozen design."""
    state = study / "protocol"
    journal.durable_directory(state)
    roots = sorted(state.glob("revision-*.json"))
    if not (state / "main.json").is_file():
        journal.verify_run(state, "main.json", current, resume=True)
        return
    before = (
        journal.read_json(roots[-1])["runtime"]
        if roots
        else journal.read_json(state / "main.json")
    )
    if before == current:
        return
    changed = {
        k
        for k in before["sources"].keys() | current["sources"].keys()
        if before["sources"].get(k) != current["sources"].get(k)
    }
    allowed = {
        *LOCAL_SOURCES,
        "src/tcin_harness/paid_transport.py",
        "src/tcin_harness/paid_undelivered.py",
        "src/tcin_harness/paid_responses.py",
        "src/tcin_harness/paid_price_refusal.py",
        "src/tcin_harness/paid_tariff.py",
        "src/tcin_harness/paid_route_change.py",
        "src/tcin_harness/paid_provider_trial.py",
        "testing/bench/variant_a_price_resume.py",
        "variant_a_runner",
        "variant_a_study",
        "testing/bench/variant_a_gate.py",
        "testing/bench/variant_a_responses.py",
        "testing/bench/variant_a_drain.py",
        "testing/bench/variant_a_waves.py",
        "testing/bench/run_v2.py",
        "testing/bench/variant_a_store.py",
        "scripts/remote_advisor_supervisor.py",
        "scripts/remote_advisor_batch.py",
        "notebooks/remote-advisor.ipynb",
        "src/tcin_harness/remote_advisor_crypto.py",
        "src/tcin_harness/remote_advisor_worker.py",
        "scripts/remote_advisor.py",
        "scripts/remote_advisor_verify.py",
        "scripts/remote_advisor_kaggle.py",
        "testing/bench/manifests/variant-a-gate65-siblings.json",
    }
    codex_adapter = "src/tcin_harness/codex.py"
    if (
        before["sources"].get(codex_adapter)
        == "36fa5239678f3d8247c0c5f982486fecb78c92e424dc32caada89992c768dd92"
        and current["sources"].get(codex_adapter)
        == "50bc777d85fe1167f5df1e099efc1732ccaa0aeb51085b1cc2b0e566cede57f5"
    ):
        # This verified edit disables marketplace Git only inside the benchmark worker.
        allowed.add(codex_adapter)
    if (
        not repair
        or before["design"] != current["design"]
        or before["cli"] != current["cli"]
        or not changed
        or not changed <= allowed
    ):
        raise ValueError(f"Unregistered runtime changes: {sorted(changed)}")
    db = study / "billing.sqlite3"
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as conn:
        last, total = conn.execute(
            "SELECT max(id),COUNT(*) FROM paid_requests WHERE phase='ordinary'"
        ).fetchone()
    if not total:
        raise ValueError("A transport revision must document a real ordinary request")
    row = {
        "runtime": current,
        "previous_sha256": journal.digest(before),
        "changed": sorted(changed),
        "reason": repair,
        "through_billing_id": last,
        "utc": time.time(),
    }
    journal.save(state / f"revision-{len(roots) + 1:03}.json", row)
    announce(
        study,
        "transport_revision",
        changed=sorted(changed),
        through_billing_id=last,
        reason=repair,
    )


def managed_block(
    study,
    design,
    block,
    workers,
    retry_429,
    *,
    gpu_waves=False,
    wait_for_supervisor=False,
    retry_undelivered_504=False,
    retry_undelivered_responses=False,
    retry_price_refusal=False,
    control=None,
):
    """Resume audited rate-limit or delayed billing holds only when the ledger advances."""
    last_progress = None
    while True:
        done, halted = run_block(
            study,
            design,
            block,
            workers,
            retry_429,
            **({"control": control} if control else {}),
            **({"retry_undelivered_504": True} if retry_undelivered_504 else {}),
            **({"retry_price_refusal": True} if retry_price_refusal else {}),
            **(
                {"retry_undelivered_responses": True}
                if retry_undelivered_responses
                else {}
            ),
            **(
                {"gpu_waves": True, "wait_for_supervisor": wait_for_supervisor}
                if gpu_waves
                else {}
            ),
        )
        if control:
            control.checkpoint(block, done, halted)
        if (
            not halted
            or not (
                retry_429
                or retry_undelivered_504
                or retry_undelivered_responses
                or retry_price_refusal
            )
            or any(
                h[-1] not in {"PaidError", "AwaitingOtherBilling", "ProviderCooldown"}
                for h in halted
            )
        ):
            return done, halted
        finance = wait_for_provider(
            study,
            **({"isolate_504": True} if retry_undelivered_504 else {}),
            **({"isolate_responses": True} if retry_undelivered_responses else {}),
        )
        with sqlite3.connect(
            f"file:{study / 'billing.sqlite3'}?mode=ro", uri=True
        ) as conn:
            progress = conn.execute(
                "SELECT max(id),count(*) FROM paid_requests WHERE phase='ordinary'"
            ).fetchone()
        if progress == last_progress:
            return done, halted
        last_progress = progress
        announce(
            study,
            "audited_resume",
            block=block,
            through_billing_id=progress[0],
            unresolved_reserve=finance["reserved_usd"],
        )


def was_admitted(study, design, block):
    """Reuse the durable admission of this exact block after a technical restart."""
    events = study / "events.jsonl"
    if not events.exists():
        return False
    expected = journal.digest(design)
    if journal.read_json(study / "protocol/main.json")["design"] != expected:
        raise ValueError("Block admission belongs to another study design")
    with events.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                continue
            row = json.loads(line)
            if row.get("event") == "block_start" and row.get("block") == block:
                if row.get("cases") != design["blocks"][block - 1] or (
                    row.get("design_sha256", expected) != expected
                ):
                    raise ValueError(
                        "Previously admitted block has different cases or design"
                    )
                return True
    return False


def run_blocks(
    study,
    design,
    workers,
    retry_429=False,
    wait=False,
    repair=None,
    *,
    gpu_waves=False,
    retry_undelivered_504=False,
    retry_undelivered_responses=False,
    retry_price_refusal=False,
    control=None,
    stop_after_block=None,
):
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
    amendment = verify_provider_record(study, design)
    sealed_after = (amendment and amendment["approval"]["after_block"]) or 0
    register_runtime(study, fingerprint(design), repair)
    rebuild(study, design)
    for block, cases in enumerate(design["blocks"], 1):
        if stop_after_block is not None and block > stop_after_block:
            announce(study, "planned_boundary_stop", after_block=stop_after_block)
            return
        if control:
            control.checkpoint(block)
        jobs = ordered_jobs(design, block)
        if all(
            (f := arm_dir(study, a, h, c) / "receipts" / (i + ".json")).is_file()
            and journal.read_json(f)["status"] in KNOWN
            for a, h, c, i in jobs
        ):
            # A restored study may omit the original zip. Never fabricate a new
            # archive under the historical label after the provider boundary.
            if block > sealed_after:
                snapshot(study, f"block-{block:02}")
            continue
        finance = wait_for_provider(
            study,
            **({"isolate_504": True} if retry_undelivered_504 else {}),
            **({"isolate_responses": True} if retry_undelivered_responses else {}),
        )
        projected = (
            forecast(block_costs(study, design, block - 1, project=True))
            if block > 1
            else None
        )
        remaining = (
            design["config"]["limits"]["ordinary_usd"]
            - finance["incurred_usd"]
            - finance["reserved_usd"]
        )
        resumed = was_admitted(study, design, block)
        if not resumed and projected is not None and projected >= remaining:
            announce(
                study,
                "cost_stop",
                before_block=block,
                projected=projected,
                incurred=finance["incurred_usd"],
            )
            return
        if gpu_waves:
            from testing.bench.variant_a_waves import check_supervisor

            check_supervisor(
                study / "advisor",
                design,
                wait,
                **({"stopping": control.requested} if control else {}),
            )
            if control:
                control.checkpoint(block)
        elif not ready_worker(study, design):
            await_workers(study, design, wait)
        announce(
            study,
            "block_start",
            block=block,
            cases=cases,
            design_sha256=journal.digest(design),
            previously_admitted=resumed,
            current_unreserved_usd=remaining,
            projected=projected,
            workers=workers,
            gpu_waves=gpu_waves,
        )
        done, halted = managed_block(
            study,
            design,
            block,
            workers,
            retry_429,
            **({"control": control} if control else {}),
            **({"retry_undelivered_504": True} if retry_undelivered_504 else {}),
            **({"retry_price_refusal": True} if retry_price_refusal else {}),
            **(
                {"retry_undelivered_responses": True}
                if retry_undelivered_responses
                else {}
            ),
            **({"gpu_waves": True, "wait_for_supervisor": wait} if gpu_waves else {}),
        )
        if control:
            control.checkpoint(block, done, halted)
        integrity = check(study, design)
        if not integrity["ok"]:
            journal.save(study / "index-mismatch.json", integrity)
            raise RuntimeError(
                "The SQL outcome index differs from its episode receipts"
            )
        analysis = build(study)
        journal.save(study / "independent-report.json", analysis)
        journal.atomic_write(study / "independent-report.md", render(analysis))
        with control.block_boundary(block, done, halted) if control else nullcontext():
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


def finish_operator_drain(study, design, control, stop):
    """Observe indexed receipts and seal a technical backup while keeping the block open."""
    from testing.bench.variant_a_store import DATABASE, check, rebuild

    if not (study / DATABASE).is_file():
        rebuild(study, design)
    integrity = check(study, design)
    request = journal.read_json(control.path)
    tag = "operator-drain-" + control.identity["run_id"]
    record = {
        **request,
        "block": stop.block,
        "known_this_scan": stop.completed,
        "holds": stop.holds,
        "index_ok": integrity["ok"],
        "utc": time.time(),
    }
    journal.save(study / (tag + ".json"), record)
    snapshot(study, tag)
    digest = (study / "backups" / (tag + ".sha256")).read_text().strip()
    if digest != file_hash(study / "backups" / (tag + ".zip")):
        raise ValueError("Operator drain backup digest mismatch")
    announce(
        study,
        "operator_drain",
        **{k: v for k, v in record.items() if k != "utc"},
        snapshot=tag,
        snapshot_sha256=digest,
    )
    if stop.holds or not integrity["ok"]:
        raise RuntimeError(
            "The dispatcher drained with infrastructure holds or an inconsistent index"
        )


def authorize_price(study, design, approval_file):
    """Apply the documented Baidu amendment without scheduling an actor decision."""
    from tcin_harness import paid_transport as billing

    if journal.read_json(study / "protocol/main.json")["design"] != journal.digest(
        design
    ):
        raise ValueError("Price amendment belongs to another study")
    approval = journal.read_json(approval_file) if approval_file else None
    path = study / "protocol" / "baidu-price-amendment.json"
    if path.exists() and journal.read_json(path).get("approval") != approval:
        raise ValueError("Conflicting saved price amendment")
    if approval is not None:
        limits = design["config"]["limits"]
        if (
            approval != billing.price_approval_document()
            or approval["ordinary_usd"] != limits["ordinary_usd"]
            or approval["hard_usd"] != limits["absolute_usd"]
        ):
            raise ValueError(
                "Price approval differs from the documented scope or budget"
            )
    result = billing.authorize_price_recovery(
        study / "billing.sqlite3", request_id=956, approval=approval
    )
    record = {
        "design_sha256": journal.digest(design),
        "approval": approval,
        "decision": {
            key: result[key]
            for key in (
                "status",
                "request_id",
                "rate_sha256",
                "input_rate",
                "output_rate",
                "approval_sha256",
            )
        },
    }
    if path.exists() and journal.read_json(path) != record:
        raise ValueError("Conflicting saved price amendment")
    journal.save(path, record)
    announce(study, "price_amendment", **record["decision"])
    snapshot(study, "baidu-price-amendment-" + journal.digest(record)[:16])


def provider_runtimes(study, design):
    """Verify the whole registered lineage without requiring an old installation on disk."""
    folder = study / "protocol"
    root = journal.read_json(folder / "main.json")
    design_hash = journal.digest(design)
    cli = root.get("cli")
    if not cli or root.get("design") != design_hash or not root.get("sources"):
        raise ValueError("Invalid provider study design or CLI registration")
    history = [{"revision": 0, "software_sha256": journal.digest(root)}]
    cutoff = 0
    for index, path in enumerate(sorted(folder.glob("revision-*.json")), 1):
        rec = journal.read_json(path)
        current = rec["runtime"]
        if (
            path.name != f"revision-{index:03}.json"
            or rec["previous_sha256"] != history[-1]["software_sha256"]
            or rec["through_billing_id"] < cutoff
            or current.get("design") != design_hash
            or current.get("cli") != cli
            or not current.get("sources")
        ):
            raise ValueError("Invalid registered provider runtime chain")
        cutoff = rec["through_billing_id"]
        history.append({"revision": index, "software_sha256": journal.digest(current)})
    return history


def provider_runtime(study, design, repair):
    """Use the ordinary revision gate before any technical send or prospective activation."""
    provider_runtimes(study, design)
    current = check_preflight(study, design)["software"]
    register_runtime(study, current, repair)
    latest = provider_runtimes(study, design)[-1]
    if latest["software_sha256"] != journal.digest(current):
        raise ValueError("Current software differs from registered runtime")
    return latest


def verify_provider_prefix(study, design, con, epoch):
    """Recheck the exact receipt bytes and billing cut without needing old zip files."""
    from testing.bench.variant_a_runner import episode_key

    after = epoch["approval"]["after_block"]
    boundary = epoch["boundary"]
    if after is None and boundary is None:
        return
    if (
        not boundary
        or not after
        or boundary["after_block"] != after
        or not 1 <= after < len(design["blocks"])
    ):
        raise ValueError("Invalid registered provider boundary")
    keys = {}
    for index in range(1, after + 1):
        for job in ordered_jobs(design, index):
            path = arm_dir(study, *job[:3]) / "receipts" / (job[3] + ".json")
            if not path.is_file():
                raise ValueError("Missing sealed provider receipt")
            keys[episode_key("ordinary", *job)] = file_hash(path)
    cases = sorted({k.rsplit("/", 1)[-1] for k in keys})
    if (
        len(keys) != boundary["episodes"]
        or journal.digest(keys) != boundary["prefix_sha256"]
        or cases != boundary["cases"]
    ):
        raise ValueError("Sealed provider prefix changed")
    cutoff = epoch["through_request_id"]
    old = {
        r[0]
        for r in con.execute(
            "SELECT DISTINCT episode_id FROM paid_requests WHERE phase='ordinary' AND id<=?",
            (cutoff,),
        )
    }
    if old != set(keys):
        raise ValueError("Historical billing coverage differs from provider prefix")
    sealed = set(cases)
    for row in con.execute(
        "SELECT DISTINCT episode_id FROM paid_requests WHERE phase='ordinary' AND id>?",
        (cutoff,),
    ):
        if row[0].rsplit("/", 1)[-1] in sealed:
            raise ValueError("Later ordinary billing inside sealed provider prefix")


def verify_provider_record(study, design, *, reporting=False):
    """Do not resume an interrupted provider amendment without its matching record."""
    from tcin_harness import paid_route_change as change

    path = study / "protocol" / "provider-amendment.json"
    db = study / "billing.sqlite3"
    if not db.exists() and not path.exists():
        return
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as c:
        if (
            not c.execute(
                "SELECT 1 FROM sqlite_master WHERE name='paid_metadata'"
            ).fetchone()
            and not path.exists()
        ):
            return
        c.row_factory = sqlite3.Row
        c.execute("BEGIN")
        epoch = change.epoch(c)
        if (
            epoch
            and change.pt.trial.require(study, c, epoch["approval"]["new_route"])
            != epoch["qualification"]
        ):
            raise ValueError("Changed provider qualification")
        if epoch:
            if epoch["qualification"]["runtime"] not in provider_runtimes(
                study, design
            ):
                raise ValueError(
                    "Qualification software is absent from registered history"
                )
            verify_provider_prefix(study, design, c, epoch)
        if (
            not reporting
            and c.execute(
                "SELECT 1 FROM paid_metadata WHERE key='provider_transfer_hold'"
            ).fetchone()
        ):
            raise ValueError("A provider transfer has unresolved evidence")
    if not epoch and not path.exists():
        return
    if (
        not epoch
        or not path.exists()
        or journal.read_json(path)
        != {
            "design_sha256": journal.digest(design),
            "decision": epoch,
        }
    ):
        raise ValueError(
            "Incomplete provider amendment. Restore its protocol record before dispatch."
        )
    return epoch


def provider_boundary(study, design, con, after):
    """Attest all receipts and snapshot digests, and reject any later admission or billing."""
    from testing.bench.variant_a_runner import episode_key
    from testing.bench.variant_a_store import check

    if not 1 <= after < len(design["blocks"]):
        raise ValueError("Boundary outside registered block sequence")
    if any(
        was_admitted(study, design, n)
        for n in range(after + 1, len(design["blocks"]) + 1)
    ):
        raise ValueError("A later block has already been admitted")
    keys = {}
    seals = {}
    for index in range(1, after + 1):
        tag = f"block-{index:02}"
        backup = study / "backups" / (tag + ".zip")
        checksum = (study / "backups" / (tag + ".sha256")).read_text().strip()
        if file_hash(backup) != checksum:
            raise ValueError("Completed block snapshot mismatch")
        seals[tag] = checksum
        with ZipFile(backup) as archive:
            for job in ordered_jobs(design, index):
                path = arm_dir(study, *job[:3]) / "receipts" / (job[3] + ".json")
                receipt = journal.read_json(path)
                if receipt.get("id") != job[3] or receipt.get("status") not in KNOWN:
                    raise ValueError("Incomplete prefix at provider boundary")
                receipt_hash = file_hash(path)
                with archive.open(path.relative_to(study).as_posix()) as frozen:
                    if (
                        hashlib.file_digest(frozen, "sha256").hexdigest()
                        != receipt_hash
                    ):
                        raise ValueError(
                            "Completed receipt differs from block snapshot"
                        )
                keys[episode_key("ordinary", *job)] = receipt_hash
    rows = con.execute(
        "SELECT DISTINCT episode_id FROM paid_requests WHERE phase='ordinary'"
    )
    if {r[0] for r in rows} != set(keys):
        raise ValueError("Prefix coverage differs from the paid episode set")
    if not check(study, design)["ok"]:
        raise ValueError("Receipt index mismatch at provider boundary")
    return {
        "after_block": after,
        "episodes": len(keys),
        "prefix_sha256": journal.digest(keys),
        "cases": sorted({k.rsplit("/", 1)[-1] for k in keys}),
        "snapshots": seals,
    }


def qualify_provider(study, design, path, *, repair=None):
    """Use the original two-turn stock qualification under an isolated trial identity."""
    from tcin_harness import paid_provider_trial as trial
    from tcin_harness import paid_route_change as change
    from testing.bench.variant_a_runner import _qualify_turns

    if journal.read_json(study / "protocol/main.json")["design"] != journal.digest(
        design
    ):
        raise ValueError("Candidate belongs to a different design")
    doc = journal.read_json(path)
    if (
        doc.get("ordinary_including_qualification_usd")
        != design["config"]["limits"]["ordinary_usd"]
        or doc.get("hard_usd") != design["config"]["limits"]["absolute_usd"]
    ):
        raise ValueError("Candidate exceeds study limits")
    db = study / "billing.sqlite3"
    runtime = provider_runtime(study, design, repair)
    wait_for_provider(study)
    trial.start(db, doc, runtime=runtime)
    tag = doc["route"]
    for harness in trial.HARNESSES:
        receipt = trial.receipt_path(study, tag, harness)
        previous = journal.read_json(receipt) if receipt.exists() else None
        if not previous or previous.get("status") == "ready":
            wait_for_provider(study)
            change.verify_quote(
                change.catalogue(tag), change.target(tag), at=time.time()
            )
            journal.durable_directory(receipt.parent)
            if harness == "codex-cli":
                trial.verify_codex_restart(db, tag, previous)
            with trial.permit(db, tag, harness):
                previous = _qualify_turns(
                    study,
                    change.ACTOR,
                    harness,
                    trial.case(tag),
                    receipt,
                    previous,
                    None,
                )
        passed = trial.passed(previous)
        announce(
            study,
            "provider_trial",
            route=tag,
            harness=harness,
            passed=passed,
            turns=len(previous.get("turns", [])),
        )
        if not passed:
            raise RuntimeError(
                "Candidate stopped without activation. Resolve any uncertain charge before ordinary work."
            )
    return trial.seal(study, tag)


def authorize_provider(study, design, path, *, repair=None):
    """Record the exact actor-specific change and checkpoint before any future dispatch."""
    from tcin_harness import paid_route_change as change

    design_sha = journal.digest(design)
    if journal.read_json(study / "protocol/main.json")["design"] != design_sha:
        raise ValueError("Provider amendment belongs to a different study")
    doc = journal.read_json(path)
    limits = design["config"]["limits"]
    if (
        doc.get("ordinary_including_qualification_usd") != limits["ordinary_usd"]
        or doc.get("hard_usd") != limits["absolute_usd"]
    ):
        raise ValueError("Conflicting study limits")
    target = study / "protocol" / "provider-amendment.json"
    if target.exists() and journal.read_json(target)["decision"]["approval"] != doc:
        raise ValueError("Conflicting provider approval")
    grant = change.authorize(
        study / "billing.sqlite3",
        approval=doc,
        runtime=provider_runtime(study, design, repair),
        boundary_check=lambda con, n: provider_boundary(study, design, con, n),
    )
    record = {"design_sha256": design_sha, "decision": grant}
    if target.exists() and journal.read_json(target) != record:
        raise ValueError("Conflicting provider record")
    journal.save(target, record)
    verify_provider_record(study, design)
    announce(
        study,
        "provider_amendment",
        actor=doc["actor"],
        route=doc["new_route"],
        through_billing_id=grant["through_request_id"],
        rate_sha256=grant["rate_sha256"],
    )
    snapshot(study, "provider-amendment-" + journal.digest(record)[:16])


def main():
    """Run a single audited stage. Network requests require the explicit live switch."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "preflight",
            "qualify",
            "run",
            "status",
            "drain",
            "authorize-price",
            "authorize-provider",
            "qualify-provider",
        ),
    )
    p.add_argument(
        "--trial-approval",
        type=Path,
        help="Exact reviewed candidate qualification scope. Does not activate the route.",
    )
    p.add_argument(
        "--provider-approval",
        type=Path,
        help="Reviewed single-provider amendment for a documented rate incident.",
    )
    p.add_argument(
        "--price-approval",
        type=Path,
        help="Exact private record of approval for the amended tariff.",
    )
    p.add_argument(
        "--retry-price-refusal",
        action="store_true",
        help="Recover the isolated price refusal only under a registered financial amendment.",
    )
    p.add_argument("--study", type=Path, default=STUDY)
    p.add_argument("--live", action="store_true")
    p.add_argument(
        "--register-transport-repair",
        help="Document a real, tested runtime repair with invariant data and model settings.",
    )
    p.add_argument(
        "--wait-for-gpu",
        action="store_true",
        help="Wait for the registered private Kaggle file supervisor before a block.",
    )
    p.add_argument("--only", nargs=2, metavar=("ACTOR", "HARNESS"))
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument(
        "--retry-429",
        action="store_true",
        help="Retry only an audited, eligible rate-limited ordinal.",
    )
    p.add_argument(
        "--retry-undelivered-504",
        action="store_true",
        help="Permit one funded replacement of an independently isolated, undelivered provider timeout.",
    )
    p.add_argument(
        "--retry-undelivered-responses",
        action="store_true",
        help="Permit one independently isolated Responses replacement after replaying the authenticated Workbench prefix.",
    )
    p.add_argument(
        "--gpu-waves",
        action="store_true",
        help="Park eligible ordinary episodes for authenticated GPU waves.",
    )
    p.add_argument(
        "--local-metal",
        action="store_true",
        help="Require the registered resident Apple Metal worker for this run.",
    )
    p.add_argument(
        "--stop-after-block",
        type=int,
        choices=range(1, 9),
        help="Finish and snapshot this prefix, then return before admitting the next block.",
    )
    p.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    p.add_argument(
        "--max-in-flight",
        type=int,
        choices=range(1, 31),
        default=1,
        help="Physical request window for the local ordinary dispatcher.",
    )
    p.add_argument(
        "--pid",
        type=int,
        help="Exact PID from the active ordinary GPU-wave dispatcher.",
    )
    p.add_argument("--run-id", help="Exact UUID from dispatcher/active.json.")
    p.add_argument(
        "--design-sha256", help="Exact design digest from dispatcher/active.json."
    )
    args = p.parse_args()
    if args.max_in_flight > 1 and not (
        args.stage == "run"
        and args.local_metal
        and args.gpu_waves
        and args.max_in_flight <= args.workers
    ):
        p.error(
            "Parallel transport requires local ordinary waves and enough episode workers"
        )
    if (args.stage == "qualify-provider") != bool(args.trial_approval):
        p.error("qualify-provider requires its own --trial-approval document")
    if args.stop_after_block is not None and args.stage != "run":
        p.error("--stop-after-block requires run")
    if (args.stage == "authorize-provider") != bool(args.provider_approval):
        p.error("authorize-provider requires its own --provider-approval document")
    if args.price_approval and args.stage != "authorize-price":
        p.error("--price-approval is restricted to authorize-price")
    if args.retry_price_refusal and (args.stage != "run" or not args.gpu_waves):
        p.error("--retry-price-refusal requires ordinary run --gpu-waves")
    if args.stage == "drain":
        if not (args.pid and args.run_id and args.design_sha256) or args.live:
            p.error("drain requires --pid, --run-id and --design-sha256 in local mode")
        design = journal.read_json(FROZEN)
        if journal.digest(design) != args.design_sha256:
            p.error("The supplied digest differs from the frozen design")
        print(
            json.dumps(
                request_drain(
                    args.study.resolve(), design, pid=args.pid, run_id=args.run_id
                )
            )
        )
        return
    if any(v is not None for v in (args.pid, args.run_id, args.design_sha256)):
        p.error("Dispatcher identity flags apply only to the local drain command")
    if args.stage == "run" and not args.gpu_waves:
        p.error(
            "Ordinary execution requires --gpu-waves with the registered inference worker"
        )
    if args.retry_undelivered_504 and args.stage != "run":
        p.error("--retry-undelivered-504 is restricted to ordinary execution")
    if args.retry_undelivered_responses and (args.stage != "run" or not args.gpu_waves):
        p.error("--retry-undelivered-responses requires ordinary run --gpu-waves")
    if args.gpu_waves and args.stage != "run":
        p.error("--gpu-waves is restricted to ordinary execution")
    study = args.study.resolve()
    if args.local_metal and args.stage != "run":
        p.error("--local-metal applies only to ordinary execution")
    if (
        args.stage == "run"
        and args.local_metal != (study / "advisor/local/activation.json").is_file()
    ):
        p.error("--local-metal must match the recorded inference transition")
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
            data["software"] = fingerprint(design)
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
        checked = check_preflight(study, design)
        initialize_ledger(db)
        os.environ["TCIN_ENABLE_LIVE"] = "1"
        os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"
        if args.stage == "qualify-provider":
            announce(
                study,
                "provider_trial_preflight",
                design_sha256=journal.digest(design),
                software_sha256=journal.digest(checked["software"]),
                approval_sha256=file_hash(args.trial_approval),
            )
            try:
                qualify_provider(
                    study,
                    design,
                    args.trial_approval,
                    repair=args.register_transport_repair,
                )
            finally:
                snapshot(study, f"provider-trial-{time.time_ns()}")
            return
        if args.stage == "authorize-provider":
            authorize_provider(
                study,
                design,
                args.provider_approval,
                repair=args.register_transport_repair,
            )
            return
        if args.stage == "authorize-price":
            authorize_price(study, design, args.price_approval)
            return
        if args.stage == "qualify":
            try:
                passed = qualification(
                    study, design, args.attempt, args.only, args.retry_429
                )
            finally:
                snapshot(study, f"qual-{time.time_ns()}")
            print(f"All 15 technical qualifications completed: {passed}")
        else:
            dispatch = (
                parallel_dispatch(db, args.max_in_flight)
                if args.max_in_flight > 1
                else nullcontext()
            )
            manager = (
                DispatcherControl(study, design)
                if args.gpu_waves
                else nullcontext(None)
            )
            with dispatch, manager as control:
                announce(
                    study,
                    "ordinary_dispatcher",
                    waiting_for_cuda=args.wait_for_gpu and not args.local_metal,
                    local_metal=args.local_metal,
                    max_in_flight=args.max_in_flight,
                    **({"identity": control.identity} if control else {}),
                )
                try:
                    if control:
                        from testing.bench.variant_a_waves import check_supervisor

                        verified = check_supervisor(
                            study / "advisor",
                            design,
                            args.wait_for_gpu,
                            stopping=control.requested,
                        )
                        control.checkpoint()
                        journal.save(study / "wave-supervisor-evidence.json", verified)
                    else:
                        smoke = await_workers(study, design, args.wait_for_gpu)
                        journal.save(study / "gpu-evidence.json", smoke)
                    run_blocks(
                        study,
                        design,
                        args.workers,
                        args.retry_429,
                        args.wait_for_gpu,
                        args.register_transport_repair,
                        gpu_waves=args.gpu_waves,
                        retry_undelivered_504=args.retry_undelivered_504,
                        retry_undelivered_responses=args.retry_undelivered_responses,
                        retry_price_refusal=args.retry_price_refusal,
                        control=control,
                        stop_after_block=args.stop_after_block,
                    )
                    if control:
                        control.close_admissions()
                except OperatorDrain as stop:
                    finish_operator_drain(study, design, control, stop)
                except BaseException:
                    snapshot(study, f"interrupted-{time.time_ns()}")
                    raise


if __name__ == "__main__":
    main()
