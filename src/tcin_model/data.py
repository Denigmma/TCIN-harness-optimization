"""Validation, serialization and split integrity for TCIN training records."""

import hashlib
import json
import math
from pathlib import Path

STRATEGIES = ("CONTINUE", "GATHER", "RETRY", "REPLAN")
ASPECTS = ("goal_relevance", "progress", "sufficiency", "consistency")
NO_TOOL = "NO_TOOL"
SPLITS = ("train", "validation", "test")


def describe_tools(record):
    """Return the dynamic catalogue in its original ordering and canonical text."""
    if not isinstance(record["context"], str) or not record["context"].strip():
        raise ValueError("Expected a non-empty context string")
    names, texts = [], []
    for wrapped in record["tools"]:
        tool = wrapped.get("function", wrapped)
        name = tool["name"]
        if (
            not isinstance(name, str)
            or not name.strip()
            or name == NO_TOOL
            or name in names
        ):
            raise ValueError(f"Invalid or duplicate tool name: {name!r}")
        names.append(name)
        schema = json.dumps(
            tool.get("parameters", {}), ensure_ascii=False, sort_keys=True
        )
        texts.append(f"{name}\n{tool.get('description', '')}\n{schema}")
    return names + [NO_TOOL], texts


def validate_record(record):
    """Verify all optional counterfactual pairs use members of this catalogue."""
    names, _ = describe_tools(record)
    if record["split"] not in SPLITS or record["strategy"] not in STRATEGIES:
        raise ValueError("Unknown split or strategy")
    if not all(
        isinstance(record[k], str) and record[k].strip() for k in ("id", "family")
    ):
        raise ValueError("Missing state or family identifier")
    aspects = record["aspects"]
    if len(aspects) != len(ASPECTS) or any(not 0 <= x <= 1 for x in aspects):
        raise ValueError("Expected four diagnostic labels in [0,1]")
    if not isinstance(record["positive_tools"], list) or set(
        record["positive_tools"]
    ) - set(names):
        raise ValueError("Positive tools outside the catalogue")
    seen_arms = set()
    for arm in record.get("intervention_effects", []):
        key = (arm["strategy"], arm["tool"])
        if key in seen_arms or key[0] not in STRATEGIES or key[1] not in names:
            raise ValueError("Unknown or duplicate measured intervention")
        if not math.isfinite(arm["delta"]) or not -1 <= arm["delta"] <= 1:
            raise ValueError("Expected a measured intervention effect in [-1,1]")
        seen_arms.add(key)
    for pair in record.get("preferences", []):
        for side in ("better", "worse"):
            if (
                pair[side]["tool"] not in names
                or pair[side]["strategy"] not in STRATEGIES
            ):
                raise ValueError("Invalid counterfactual alternative")
        if pair["better"] == pair["worse"]:
            raise ValueError("Identical preference alternatives")
        if not math.isfinite(pair["weight"]) or pair["weight"] <= 0:
            raise ValueError("Preference weights must be positive and finite")


def load_records(root):
    """Read the annotated inputs, reject leakage and return their file digests."""
    groups = {key: [] for key in SPLITS}
    hashes, families, seen_ids = {}, {}, set()
    for path in sorted(Path(root).rglob("annotated/records.jsonl")):
        digest = hashlib.sha256()
        with path.open("rb") as rows:
            for i, raw in enumerate(rows, 1):
                digest.update(raw)
                try:
                    record = json.loads(raw)
                    validate_record(record)
                    if record["id"] in seen_ids:
                        raise ValueError("Duplicate state identifier")
                    seen_ids.add(record["id"])
                    split = record["split"]
                    if families.setdefault(record["family"], split) != split:
                        raise ValueError("One family occurs in multiple splits")
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{i}: {exc}") from exc
                groups[split].append(record)
        hashes[str(path.relative_to(root))] = digest.hexdigest()
    if not all(groups.values()):
        raise ValueError(
            f"Need populated train, validation and test splits under {root}"
        )
    return groups, hashes
