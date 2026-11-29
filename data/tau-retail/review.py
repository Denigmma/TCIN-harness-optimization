"""Generate bounded semantic reviews with the user's authenticated internal Codex model."""

import json
import subprocess
import tempfile
from pathlib import Path

from prepare import OUT, ROOT, apply_reviews, build_records, read_jsonl, write_jsonl

MODEL = "gpt-6.1-terra"


def label(batch):
    """Run a read-only ephemeral review; keep only validated JSON results."""
    prompt = (ROOT / "prompts/review.txt").read_text()
    payload = (
        prompt
        + f"\nUse annotator {MODEL}. Return an object with a reviews array, matching the supplied schema.\n"
        + json.dumps(batch)
    )
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "result.json"
        names = sorted({name for row in batch for name in row["tools"]})
        fields = {
            "id": {"type": "string", "enum": [r["id"] for r in batch]},
            "aspects": {"type": "array", "items": {"type": "number"}},
            "strategy": {
                "type": "string",
                "enum": ["CONTINUE", "GATHER", "RETRY", "REPLAN"],
            },
            "positive_tools": {
                "type": "array",
                "items": {"type": "string", "enum": names},
            },
            "rationale": {"type": "string"},
            "annotator": {"type": "string"},
        }
        item = {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }
        schema = {
            "type": "object",
            "properties": {"reviews": {"type": "array", "items": item}},
            "required": ["reviews"],
            "additionalProperties": False,
        }
        schema_path = Path(work) / "schema.json"
        schema_path.write_text(json.dumps(schema))
        proc = subprocess.run(
            [
                "codex",
                "exec",
                "--ephemeral",
                "--ignore-user-config",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-C",
                work,
                "-m",
                MODEL,
                "-c",
                'model_reasoning_effort="low"',
                "--output-schema",
                str(schema_path),
                "-o",
                str(target),
                "-",
            ],
            check=False,
            input=payload,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=240,
        )
        if proc.returncode:
            errors = [
                line[:280]
                for line in proc.stderr.splitlines()
                if "error" in line.lower() and "token" not in line.lower()
            ]
            raise RuntimeError(
                errors[-1] if errors else "Internal annotator unavailable"
            )
        result = json.loads(
            target.read_text()
            .strip()
            .removeprefix("```json")
            .removesuffix("```")
            .strip()
        )["reviews"]
    if [r["id"] for r in result] != [r["id"] for r in batch]:
        raise ValueError("Review IDs do not match")
    for r in result:
        r["annotator"] = MODEL
    apply_reviews(build_records(), result)
    return result


def main():
    """Smoke-test without retaining responses, then resume a validated review batch."""
    panel = read_jsonl(OUT / "review-input.jsonl")
    label([panel[0], panel[6]])
    destination = OUT / "terra-review.jsonl"
    existing = read_jsonl(destination) if destination.exists() else []
    completed = {r["id"] for r in existing}
    remaining = [r for r in panel if r["id"] not in completed]
    for start in range(0, len(remaining), 6):
        existing.extend(label(remaining[start : start + 6]))
        write_jsonl(destination, existing)
        print("Reviewed", len(existing), "of", len(panel), flush=True)


if __name__ == "__main__":
    main()
