"""Launch, resume or inspect a finite private Kaggle advisor session for Workbench v2."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.remote_advisor_batch import reconcile_batch
from scripts.remote_advisor_kaggle import (
    ROOT,
    SLUG,
    SubmissionRefused,
)
from scripts.remote_advisor_verify import runtime_metrics
from tcin_harness.remote_advisor import (
    DEFAULT_QUEUE,
    PROTOCOL,
    TIERS,
    AdvisorQueue,
    canonical,
    request,
)

HANDLE = "denismuradyan/" + SLUG


def atomic(path, value):
    """Persist a journal change before acknowledging its effect."""
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w") as stream:
        stream.write(canonical(value))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def retire_unfinished_probes(q, folder):
    """Keep aborted synthetic probes in the audit database and out of subsequent GPU waves."""
    manifest = folder / "probe-registration.json"
    if not manifest.is_file():
        return
    data = json.loads(manifest.read_bytes())
    expected = data.pop("sha256", None)
    valid = expected == hashlib.sha256(canonical(data).encode()).hexdigest()
    if not valid or data["session"] != folder.name or data["protocol"] != PROTOCOL:
        raise ValueError("Invalid probe registration")
    keys = [key for group in data["probe_ids"] for key in group]
    with q.connect() as db:
        db.executemany(
            """UPDATE jobs SET owner=NULL,until=NULL,error='abandoned synthetic prewarm'
            WHERE id=? AND result IS NULL AND error IS NULL""",
            [(key,) for key in keys],
        )


def restricted_environment():
    """Never pass provider or project credentials to the Kaggle subprocess."""
    allow = (
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
        "KAGGLE_CONFIG_DIR",
        "KAGGLE_API_TOKEN",
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
    )
    return {k: os.environ[k] for k in allow if k in os.environ}


def kaggle(*args):
    """Use only the authenticated official CLI for private submission and attestation."""
    binary = ROOT / ".venv/bin/kaggle"
    return subprocess.run(
        [str(binary), *args],
        check=False,
        capture_output=True,
        text=True,
        env=restricted_environment(),
        timeout=100,
    )


def smoke_items(nonce=""):
    """Create two independent observable states under both model tiers."""
    from tcin_harness.context import observable_context
    from tcin_harness.workbench import schemas

    panel = {
        v["id"]: v
        for v in map(
            json.loads,
            (ROOT / "data/workbench-v2/original/cases.jsonl").read_text().splitlines(),
        )
    }
    items = []
    for ident in ("source-search-01", "service-book-01"):
        case = panel[ident]
        tool = schemas(case["world"])
        history = [{"role": "user", "content": case["messages"][0]}]
        event = {
            "tool": tool[0]["name"],
            "arguments": {},
            "observation": {"status": "synthetic transport smoke" + nonce},
        }
        record = {"context": observable_context(history, event), "tools": tool}
        items.extend(request(tier, record) for tier in TIERS)
    return items


def quota_snapshot():
    """Read the accelerator allowance and whether account-level overage billing is enabled."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetAcceleratorQuotaStatisticsRequest,
    )

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_accelerator_quota_statistics(
            ApiGetAcceleratorQuotaStatisticsRequest()
        )
    quota = response.gpu_quota
    used = quota.time_used.total_seconds()
    reserved = quota.time_reserved.total_seconds()
    allowed = quota.total_time_allowed.total_seconds()
    return {
        "observed_at": time.time(),
        "used_seconds": used,
        "reserved_seconds": reserved,
        "allowed_seconds": allowed,
        "reported_unreserved_seconds": max(0, allowed - used - reserved),
        "minimum_seconds": quota.minimum_time_allowed.total_seconds(),
        "pay_to_scale": quota.is_pay_to_scale_enabled,
        "reset": response.quota_refresh_time.isoformat(),
    }


def submit(stage, seconds, *, free_reserve=None):
    """Require a confirmed version number; a quota or admission reply is not a launch."""
    try:
        quota = quota_snapshot()
    except Exception as error:
        raise SubmissionRefused(
            "Kaggle quota could not be verified before submission"
        ) from error
    atomic(stage.parent / "quota-at-submission.json", quota)
    if quota["pay_to_scale"] is not False:
        raise SubmissionRefused(
            "Free-only inference requires Kaggle pay-to-scale to be disabled"
        )
    if (
        free_reserve is not None
        and quota["reported_unreserved_seconds"] < seconds + free_reserve
    ):
        raise SubmissionRefused(
            "Current free quota does not cover this bounded version and reserve"
        )
    reply = kaggle(
        "kernels",
        "push",
        "-p",
        str(stage),
        "--accelerator",
        "NvidiaTeslaT4",
        "-t",
        str(seconds),
    )
    info = reply.stdout + "\n" + reply.stderr
    if "Kernel push error:" in info:
        raise SubmissionRefused(
            "Kaggle refused the private GPU submission: " + info[-650:]
        )
    match = re.search(
        r"\bkernel version\s+(\d+)\s+successfully pushed\b", info, re.IGNORECASE
    )
    if reply.returncode or not match:
        raise RuntimeError(
            "Private GPU submission lacks a confirmed version: " + info[-1300:]
        )
    return int(match.group(1))


def main():
    """Submit a bounded private file packet or recover its existing version."""
    from scripts.remote_advisor_supervisor import install_clock, natural_pending

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=["batch", "recover", "status", "metrics", "quota", "drain"]
    )
    parser.add_argument("--queue-dir", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--batch-size", type=int, default=160)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--free-reserve-seconds", type=int, default=300)
    parser.add_argument("--queue-seconds", type=int, default=4 * 3600)
    parser.add_argument("--recover-version", type=int)
    parser.add_argument("--publish-probe-to", type=Path)
    args = parser.parse_args()
    if (
        not 1 <= args.batch_size <= 300
        or not 600 <= args.max_seconds <= 1800
        or args.free_reserve_seconds < 300
    ):
        parser.error(
            "Expected 1–300 ordinary states, a 600–1800 second compute window and a free reserve of at least 300 seconds"
        )
    queue = AdvisorQueue(args.queue_dir)
    if args.command == "status":
        print(queue.status())
    elif args.command == "metrics":
        data = runtime_metrics(queue)
        atomic(queue.home / "inference-metrics.json", data)
        print(canonical(data))
    elif args.command == "quota":
        snapshot = canonical(quota_snapshot())
        with (queue.home / "quota-samples.jsonl").open("a") as audit:
            fcntl.flock(audit, fcntl.LOCK_EX)
            audit.write(snapshot + "\n")
            audit.flush()
            os.fsync(audit.fileno())
        print(snapshot)
    elif args.command == "drain":
        (queue.home / "wave-stop").touch()
    else:
        with (queue.home / "dispatcher.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (queue.home / "local/activation.json").exists():
                raise SystemExit(
                    "Kaggle submissions are disabled after the local transition"
                )
            journal = queue.home / "current.json"
            if args.command == "recover" and (
                not journal.exists()
                or json.loads(journal.read_bytes()).get("phase")
                in {"complete", "failed"}
            ):
                raise SystemExit("No interrupted private file submission")
            install_clock(queue.home)
            reconcile_batch(
                args,
                queue,
                launch=submit,
                kaggle_call=kaggle,
                handle=HANDLE,
                persist=atomic,
                probes=smoke_items,
                pending=natural_pending,
                retire=retire_unfinished_probes,
            )


if __name__ == "__main__":
    main()
