"""Freeze an independent held-out cohort and collect two isolated internal ratings."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

from prepare import OUT, ROOT, STRATEGIES, read_jsonl, write_jsonl

VERSION = "tcin-tau-retail-audit-v1"
MODELS = {"terra": "gpt-6.1-terra", "luna": "gpt-6-luna"}
KINDS = ("auth", "profile", "retry", "verified")
MANIFEST = OUT / "audit-cohort.jsonl"


def digest(text):
    """Generate deterministic sampling keys without touching a model prediction."""
    return hashlib.sha256(text.encode()).hexdigest()


def goal_id(row):
    """Group all observable variants of the very same user instruction."""
    return digest(row["context"].rsplit("\n", 1)[0].strip())


def select(rows, previous):
    """Select eight unseen test goals per scenario using only public IDs and text."""
    prior_ids = {r["id"] for r in previous}
    used = {goal_id(r) for r in rows if r["id"] in prior_ids}
    cohort = []
    for scenario in KINDS:
        candidates = sorted(
            (
                r
                for r in rows
                if r["split"] == "test"
                and r["scenario"] == scenario
                and r["id"] not in prior_ids
            ),
            key=lambda r: digest(f"{VERSION}/{r['id']}"),
        )
        count = 0
        for row in candidates:
            goal = goal_id(row)
            if goal in used:
                continue
            used.add(goal)
            cohort.append(
                {
                    "id": row["id"],
                    "case_id": "C" + digest(f"blind/{VERSION}/{row['id']}")[:12],
                    "scenario": scenario,
                    "goal_sha256": goal,
                    "version": VERSION,
                }
            )
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError(f"Insufficient unique fresh goals in {scenario}")
    return cohort


def snapshot():
    """Verify the saved selection still matches the original deterministic protocol."""
    records = read_jsonl(OUT / "records.jsonl")
    old = read_jsonl(OUT / "terra-review.jsonl")
    cohort = select(records, old)
    if MANIFEST.exists():
        if read_jsonl(MANIFEST) != cohort:
            raise ValueError(
                "The frozen cohort no longer agrees with the current sources"
            )
    else:
        write_jsonl(MANIFEST, cohort)
    return records, cohort, old


def fields(names, ids):
    """Constrain the rater to opaque case IDs and currently public tool names."""
    props = {
        "case_id": {"type": "string", "enum": ids},
        "strategy": {"type": "string", "enum": list(STRATEGIES)},
        "positive_tools": {"type": "array", "items": {"type": "string", "enum": names}},
        "aspects": {"type": "array", "items": {"type": "number"}},
        "rationale": {"type": "string"},
    }
    inner = {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"reviews": {"type": "array", "items": inner}},
        "required": ["reviews"],
        "additionalProperties": False,
    }


def label(batch, model):
    """Start a fresh low-reasoning read-only session, giving it no study metadata."""
    names = [t["name"] for t in batch[0]["tools"]]
    if any(r["tools"] != batch[0]["tools"] for r in batch):
        raise ValueError("Cannot share differing API catalogues")
    payload = {
        "catalogue": batch[0]["tools"],
        "cases": [{"case_id": r["case_id"], "context": r["context"]} for r in batch],
    }
    rubric = (ROOT / "prompts/audit.txt").read_text()
    ids = [r["case_id"] for r in batch]
    with tempfile.TemporaryDirectory() as temporary:
        loc = Path(temporary)
        schema, output = loc / "schema.json", loc / "ratings.json"
        schema.write_text(json.dumps(fields(names, ids)))
        command = [
            "codex",
            "exec",
            "--ephemeral",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-C",
            temporary,
            "-m",
            model,
            "-c",
            'model_reasoning_effort="low"',
            "-c",
            'web_search="disabled"',
        ]
        for feature in (
            "shell_tool",
            "unified_exec",
            "apps",
            "multi_agent",
            "multi_agent_v2",
            "plugins",
            "image_generation",
        ):
            command.extend(["--disable", feature])
        command.extend(["--output-schema", str(schema), "-o", str(output), "-"])
        proc = subprocess.run(
            command,
            input=rubric + "\n" + json.dumps(payload),
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=300,
            check=False,
        )
        if proc.returncode:
            errors = [
                l[:240]
                for l in proc.stderr.splitlines()
                if "error" in l.lower()
                and not any(
                    w in l.lower() for w in ("token", "key", "payload", "authorization")
                )
            ]
            raise RuntimeError(
                f"Internal rater {model} failed: "
                + (errors[-1] if errors else str(proc.returncode))
            )
        rows = json.loads(
            output.read_text()
            .strip()
            .removeprefix("```json")
            .removesuffix("```")
            .strip()
        )["reviews"]
    if Counter(r["case_id"] for r in rows) != Counter(ids):
        raise ValueError("Rater omitted or repeated a case")
    for row in rows:
        scores = row["aspects"]
        tools = row["positive_tools"]
        if (
            row["strategy"] not in STRATEGIES
            or len(scores) != 4
            or not all(
                type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1
                for v in scores
            )
            or not set(tools) <= set(names)
            or len(tools) != len(set(tools))
            or not row["rationale"].strip()
        ):
            raise ValueError("Invalid rater response")
    return rows


def run(who):
    """Discard a two-case smoke result, then persist only complete, validated batches."""
    records, cohort, old = snapshot()
    by_id = {r["id"]: r for r in records}
    keymap = {r["case_id"]: r["id"] for r in cohort}

    def blind(member):
        row = by_id[member["id"]]
        return {
            "case_id": member["case_id"],
            "context": row["context"],
            "tools": row["tools"],
        }

    excluded = {r["id"] for r in old} | set(keymap.values())
    smoke = [r for r in records if r["split"] == "test" and r["id"] not in excluded]
    probes = [
        min((r for r in smoke if r["scenario"] == k), key=lambda r: r["id"])
        for k in ("auth", "verified")
    ]
    label(
        [blind({"id": r["id"], "case_id": f"S{i}"}) for i, r in enumerate(probes)],
        MODELS[who],
    )
    path = OUT / f"audit-{who}.jsonl"
    past = read_jsonl(path) if path.exists() else []
    if len({r["case_id"] for r in past}) != len(past) or any(
        r.get("annotator") != MODELS[who] or keymap.get(r["case_id"]) != r["id"]
        for r in past
    ):
        raise ValueError("Existing audit ratings do not match the protocol")
    completed = {r["case_id"] for r in past}
    ordered = sorted(cohort, key=lambda r: digest(f"{who}/order/{r['case_id']}"))
    pending = [r for r in ordered if r["case_id"] not in completed]
    for i in range(0, len(pending), 8):
        reviews = label([blind(r) for r in pending[i : i + 8]], MODELS[who])
        for review in reviews:
            past.append(
                {**review, "id": keymap[review["case_id"]], "annotator": MODELS[who]}
            )
        write_jsonl(path, past)
        print(f"{who}: {len(past)}/{len(cohort)}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", *MODELS])
    stage = p.parse_args().stage
    if stage == "freeze":
        _, panel, _ = snapshot()
        print(len(panel), "fresh unique goals", digest(MANIFEST.read_text()))
    else:
        run(stage)
