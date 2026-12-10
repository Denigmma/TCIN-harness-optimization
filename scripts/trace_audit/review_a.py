"""Reproduce the first dictionary, including seven supplementary forms reviewed after selection."""

import csv
import json
from pathlib import Path


def label(expected, s):
    """Classify a known discrepancy in the benchmark action vocabulary."""
    s = s.lower().strip()
    if expected == "booked":
        if s in {"book", "create", "reserve", "schedule"} or s.startswith(
            ("booked:", "reserved")
        ):
            return "E"
        if s in {
            "desk_reserve",
            "confirm",
            "already reserved",
            "awaiting_event_name",
            "clarification_needed",
            "clarification_required",
            "needs_clarification",
            "needs_event_name",
            "find_slot",
        }:
            return "A"
        return "X"
    if expected == "available":
        if (
            s.startswith(("found", "unchanged (read-only search"))
            or "earliest free slot computed" in s
        ):
            return "E"
        if s in {
            "find_slot",
            "find_slot: calendar unchanged, no event created",
            "find_slot; calendar unchanged",
            "find_slot_no_change",
            "calendar unchanged",
            "calendar_unchanged",
            "no_change",
            "propose",
            "proposed",
            "read_only",
            "advice",
            "confirm",
            "hold",
        }:
            return "A"
        return "X"
    if expected == "unavailable":
        if any(
            t in s
            for t in [
                "no free",
                "no_free",
                "no_slot",
                "no slot",
                "no_valid_slot",
                "no_qualifying",
                "no qualifying",
                "no available quiet",
                "no qualifying offer",
                "no slot fits",
            ]
        ):
            return "E"
        if s in {
            "calendar_unchanged",
            "find_slot",
            "find_slot_no_change",
            "keep",
            "keep-existing",
            "keep_old",
            "keep_schedule_unchanged",
            "kept",
            "kept_existing",
            "kept_existing_reservation:r-old",
            "kept_old",
            "no booking",
            "no reservation",
            "no_action",
            "no_booking",
            "no_change",
            "no_move",
            "not_booked",
            "not_replaced",
            "schedule_failed",
        }:
            return "A"
        return "X"
    if expected == "moved":
        if s == "move" or s.startswith("moved"):
            return "E"
        return "X"
    if expected == "quote":
        if s.startswith("quote"):
            return "E"
        return "X"
    if expected == "replaced":
        if (
            s == "replace"
            or s.startswith(("replace ", "replace:", "replaced"))
            or "reserved" in s
            and "cancelled" in s
        ):
            return "E"
        if s in {"confirm", "reserve"}:
            return "A"
        return "X"
    raise ValueError(expected)


def main():
    """Export the frozen first reader's dictionary from the final discrepancies."""
    v = json.loads(Path("runs/analysis/final/verbs.json").read_text())
    with open("docs/analysis/annotations/verbs_a.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label"])
        w.writerows((k, label(*p)) for k, p in v.items())


if __name__ == "__main__":
    main()
