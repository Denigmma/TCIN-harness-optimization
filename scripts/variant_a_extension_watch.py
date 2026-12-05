"""Record private progress snapshots and flag stalled, failed or expensive runs."""

import argparse
import json
import time

from scripts.variant_a_extension_status import status
from testing.bench.variant_a_extension import STUDY


def watch(log, interval=60, stale_seconds=600):
    """Observe one dispatcher log. Never send, restart or modify any job."""
    last_change = time.monotonic()
    previous = None
    # Interrupted rows remain visible until the resumed episode is re-indexed.
    inherited = {
        v
        for v in status()["review"]
        if isinstance(v, str) and v in {"infrastructure_error", "unknown_outcome"}
    }
    while True:
        state = status()
        size = log.stat().st_size
        marker = (
            state["observed"],
            state["last_physical_id"],
            state["in_flight"],
            size,
        )
        if marker != previous:
            previous = marker
            last_change = time.monotonic()
        inherited.intersection_update(v for v in state["review"] if isinstance(v, str))
        problems = [
            v for v in state["review"] if not isinstance(v, str) or v not in inherited
        ]
        if time.monotonic() - last_change > stale_seconds:
            problems.append("No progress in dispatcher log or either database")
        if state["operating_headroom_usd"] < 0:
            problems.append("Operating allowance exhausted")
        with log.open("rb") as stream:
            stream.seek(max(0, size - 8192))
            tail = stream.read().splitlines()
        for line in reversed(tail):
            if line.startswith(b"Traceback (most recent call last)"):
                problems.append("Dispatcher traceback")
                break
            if b'"event": "extension_hold"' in line:
                problems.append("Admission hold")
                break
        print(
            json.dumps({"time": time.time(), "state": state, "alerts": problems}),
            flush=True,
        )
        # Keep recording while the dispatcher drains and reconciles an identified refusal.
        if (
            "Dispatcher traceback" in problems
            or time.monotonic() - last_change > stale_seconds
        ):
            return 2
        if (
            not state["remaining"]
            or state["stop_requested"]
            or any(
                b'"event": "extension_paused"' in line
                or b'"event": "extension_complete"' in line
                for line in tail
            )
        ):
            return 0
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_name")
    args = parser.parse_args()
    folder = STUDY / "extension"
    path = folder / args.log_name
    if path.resolve().parent != folder.resolve() or path.suffix != ".log":
        parser.error("Expected one local extension log")
    return watch(path)


if __name__ == "__main__":
    raise SystemExit(main())
