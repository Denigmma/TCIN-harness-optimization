"""Run a finite Kaggle experiment queue, polling active runs and collecting checkpoints."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from collect_run import collect
from prepare_kaggle import OWNER, ROOT, TIERS, build_kernel

CLI = str(Path(sys.executable).with_name("kaggle"))
DEFAULT_PLAN = [(tier, "full") for tier in (*TIERS[:2], *reversed(TIERS[2:]))] + [
    ("harrier-270m", variant)
    for variant in ("without_cf", "without_strategy", "parallel", "without_diagnosis")
]


def state_file(path, jobs):
    """Atomically preserve the exact version and state of each study arm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(jobs, indent=2) + "\n")
    tmp.replace(path)


def kaggle(*args):
    """Execute a Kaggle CLI request and treat printed server failures as failures."""
    result = subprocess.run(
        [CLI, "kernels", *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
        timeout=180,
    )
    message = result.stdout.strip()
    if result.returncode or "Kernel push error:" in message:
        raise RuntimeError(message[-1200:])
    return message


def status_for(ref):
    """Retry read-only status failures without resubmitting a remote experiment."""
    interval = 10
    while True:
        try:
            return kaggle("status", ref)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            message = str(exc).lower()
            if not isinstance(exc, subprocess.TimeoutExpired) and not any(
                token in message
                for token in (
                    "timeout",
                    "timed out",
                    "connection",
                    "temporarily unavailable",
                    "429",
                    "502",
                    "503",
                    "504",
                    "remote end closed",
                    "dns",
                )
            ):
                raise
            print(f"Read-only status retry for {ref} in {interval}s", flush=True)
            time.sleep(interval)
            interval = min(60, interval * 2)


def submit(job):
    """Push a single new training run and keep the actual server version."""
    folder = build_kernel(job["tier"], 3, 0, job["variant"], job.get("microbatch", 1))
    msg = kaggle(
        "push", "-p", str(folder), "-t", "32400", "--accelerator", "NvidiaTeslaT4"
    )
    match = re.search(r"version (\d+) successfully pushed", msg, re.IGNORECASE)
    if not match:
        raise RuntimeError("Unexpected Kaggle push response: " + msg)
    job.update(phase="running", version=int(match[1]), slug=folder.name)


def monitor(ledger, reserve_policy_evaluation=False):
    """Run at most two simultaneous GPU sessions, reusing persisted receipts."""
    jobs = json.loads(ledger.read_text())
    while not all(j["phase"] == "collected" for j in jobs):
        try:
            for job in jobs:
                if job["phase"] != "running":
                    continue
                ref = f"{OWNER}/{job['slug']}/{job['version']}"
                status = status_for(ref)
                if "COMPLETE" in status:
                    collect(job["tier"], job["version"], job["variant"])
                    job["phase"] = "collected"
                    print("Collected", ref, flush=True)
                    state_file(ledger, jobs)
                elif any(word in status for word in ("ERROR", "CANCEL", "FAILED")):
                    job["phase"] = "failed"
                    state_file(ledger, jobs)
                    raise SystemExit(f"Inspect the Kaggle log: {ref} {status}")
            if any(j["phase"] == "failed" for j in jobs):
                raise SystemExit("A failed job requires a diagnosis before retrying.")
            slots = 2 - sum(j["phase"] == "running" for j in jobs)
            if (
                reserve_policy_evaluation
                and slots
                and all(j["phase"] == "collected" for j in jobs[:2])
            ):
                receipt = ledger.parent / "harrier-eval-receipt.json"
                busy = True
                if receipt.exists():
                    external = json.loads(receipt.read_text())
                    status = status_for(f"{external['kernel']}/{external['version']}")
                    busy = any(
                        word in status for word in ("QUEUED", "RUNNING", "INITIAL")
                    )
                slots -= int(busy)
            pending = [j for j in jobs if j["phase"] == "pending"]
            for job in pending[:slots]:
                try:
                    submit(job)
                except RuntimeError as exc:
                    if "session count" in str(exc).lower():
                        break
                    raise
                state_file(ledger, jobs)
                print("Started", job["slug"], job["version"], flush=True)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            print("Cloud request needs recheck:", str(exc)[:350], flush=True)
            # A push network timeout can hide a server-side success. A human must
            # reconcile the remote receipt before another billable submission.
            raise SystemExit(1) from exc
        if not all(j["phase"] == "collected" for j in jobs):
            time.sleep(45)


def main():
    """Initialize once, then resume the exact finite project ledger."""
    from tcin_harness.settings import configure

    configure(("KAGGLE_API_TOKEN",))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger", type=Path, default=ROOT / "runs/cloud/study-ledger.json"
    )
    parser.add_argument("--init", action="store_true")
    parser.add_argument(
        "--reserve-policy-evaluation",
        action="store_true",
        help="Reserve one slot after both Harriers for the separate evaluation notebook.",
    )
    args = parser.parse_args()
    if args.init:
        if args.ledger.exists():
            parser.error("Ledger already exists")
        state_file(
            args.ledger,
            [{"tier": t, "variant": v, "phase": "pending"} for t, v in DEFAULT_PLAN],
        )
    else:
        monitor(args.ledger, args.reserve_policy_evaluation)


if __name__ == "__main__":
    main()
