"""Build weak post-observation supervision from the pinned retail training tasks."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "original" / "tau_bench" / "envs" / "retail"
OUT = ROOT / "annotated"
ORDER = re.compile(r"#W\d+")
FIELDS = ("goal relevance", "progress", "information sufficiency", "consistency")
STRATEGIES = ("CONTINUE", "GATHER", "RETRY", "REPLAN")


def read_jsonl(path):
    """Read line-delimited UTF-8 JSON records."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    """Replace the JSONL file only after fully encoding its rows."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(path)


def load_schemas():
    """Read constant upstream schemas without importing executable tool classes."""
    tools = []
    for p in sorted((SOURCE / "tools").glob("*.py")):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name == "get_info":
                tools.append(ast.literal_eval(node.body[-1].value)["function"])
    return [t for t in tools if t["name"] not in {"think", "calculate"}]


def load_tasks():
    """Extract only declarative tasks from the official training split."""
    script = ast.parse((SOURCE / "tasks_train.py").read_text())
    sequence = next(n.value for n in script.body if isinstance(n, ast.Assign))
    for task in sequence.elts:
        fields = {k.arg: k.value for k in task.keywords}
        actions = [
            {k.arg: ast.literal_eval(k.value) for k in a.keywords}
            for a in fields["actions"].elts
        ]
        yield ast.literal_eval(fields["instruction"]), actions


def build_records():
    """Create replayed read-only snapshots and distinct post-observation scenarios."""
    orders = json.loads((SOURCE / "data" / "orders.json").read_text())
    tools = load_schemas()
    records = []
    families = {}
    for instruction, actions in load_tasks():
        match = ORDER.search(instruction)
        if not match or match.group() not in orders or not actions:
            continue
        order_id = match.group()
        order = orders[order_id]
        family = "retail-" + "+".join(a["name"] for a in actions)
        if family not in families:
            bucket = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) % 10
            families[family] = (
                "test" if bucket == 0 else "validation" if bucket == 1 else "train"
            )
        details = {
            "order_id": order_id,
            "status": order["status"],
            "items": [i.get("name") for i in order["items"]],
        }
        action = actions[0]["name"]
        if action not in {t["name"] for t in tools}:
            continue
        variants = [
            (
                "verified",
                f"Identity verified. The user confirmed the requested changes after the details were displayed. get_order_details({order_id}) returned {json.dumps(details)}.",
                "CONTINUE",
                [action],
                [0.95, 0.8, 0.85, 0.95],
            ),
            (
                "retry",
                f"Identity verified. get_order_details({order_id[:-1]}) returned Error: order not found.",
                "RETRY",
                ["get_order_details"],
                [0.85, 0.1, 0.1, 0.25],
            ),
            (
                "auth",
                f"Identity still unverified. list_all_product_types returned the product catalogue. Requested order: {order_id}.",
                "REPLAN",
                [
                    "find_user_id_by_email"
                    if "@" in instruction
                    else "find_user_id_by_name_zip"
                ],
                [0.2, 0.05, 0.1, 0.45],
            ),
            (
                "profile",
                f"Identity verified. get_user_details returned this order in the customer's history: {order_id}. Order contents and status still unknown.",
                "GATHER",
                ["get_order_details"],
                [0.95, 0.55, 0.25, 0.95],
            ),
        ]
        for kind, observation, strategy, positives, aspects in variants:
            key = hashlib.sha256((instruction + kind).encode()).hexdigest()[:20]
            records.append(
                {
                    "id": "retail-" + key,
                    "family": family,
                    "split": families[family],
                    "context": instruction.strip() + "\n" + observation,
                    "tools": tools,
                    "aspects": aspects,
                    "strategy": strategy,
                    "positive_tools": positives,
                    "preferences": [],
                    "source": "tau-retail-train",
                    "scenario": kind,
                    "label_source": "constructed-weak-v1",
                }
            )
    return records


def apply_reviews(records, reviews):
    """Validate semantic reviews before replacing weak labels."""
    lookup = {r["id"]: r for r in records}
    seen = set()
    for review in reviews:
        row = lookup[review["id"]]
        if row["id"] in seen:
            raise ValueError("Duplicate review")
        seen.add(row["id"])
        scores = review["aspects"]
        tools = {t["name"] for t in row["tools"]}
        if (
            len(scores) != 4
            or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in scores)
            or review["strategy"] not in STRATEGIES
            or not set(review["positive_tools"]) <= tools
            or not review["rationale"].strip()
        ):
            raise ValueError(f"Invalid review for {row['id']}")
        row.update({k: review[k] for k in ("strategy", "aspects", "positive_tools")})
        row["label_source"] = review["annotator"]
    return seen


def main():
    """Generate a stratified review batch and the combined training file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-reviews", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = build_records()
    unique = {r["id"]: r for r in rows}
    rows = sorted(unique.values(), key=lambda r: r["id"])
    panel = []
    for split in ("train", "validation", "test"):
        for kind in ("verified", "retry", "auth", "profile"):
            sample = [r for r in rows if r["split"] == split and r["scenario"] == kind][
                :4
            ]
            panel.extend(
                {
                    "id": r["id"],
                    "context": r["context"],
                    "tools": [t["name"] for t in r["tools"]],
                }
                for r in sample
            )
    write_jsonl(OUT / "review-input.jsonl", panel)
    path = OUT / "terra-review.jsonl"
    reviewed = apply_reviews(rows, read_jsonl(path)) if path.exists() else set()
    if args.require_reviews and reviewed != {r["id"] for r in panel}:
        raise ValueError("Review batch incomplete or unexpected ids")
    write_jsonl(OUT / "records.jsonl", rows)
    print(
        dict(Counter(r["split"] for r in rows)),
        "review panel",
        len(panel),
        "reviewed",
        len(reviewed),
    )


if __name__ == "__main__":
    main()
