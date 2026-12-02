"""Measure request-independent repeat/switch controls on the frozen external prefixes."""

import importlib.util
import json
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tcin_model.encoder import QUERY
from testing.bench.qwen_capacity import checksum, external, held_indices
from testing.bench.support_confirmation import FREEZE, PANEL, digest, lines, read

TARGET = ROOT / "testing/bench/results/support-confirmation-v1/last-tool-control.json"


def ace_parser():
    """Load the call-batch parser used in both ToolACE extractions."""
    spec = importlib.util.spec_from_file_location(
        "toolace_prepare", ROOT / "data/toolace-transfer/prepare.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.called_names


def score(row, parse_call, tokenizer, archived):
    """Choose real candidates using only the preceding visible operation and schemas."""
    names = [t["name"] for t in row["tools"]]
    prefix = row["context"]
    if row["source"].lower() == "toolace":
        before, sep, payload = prefix.rpartition("\nTool: ")
        event_start = len(QUERY) + before.rindex("\nAssistant: ")
        if not sep:
            raise ValueError(f"No terminal ToolACE observation: {row['id']}")
        observed = {item["name"] for item in json.loads(payload)}
        called = parse_call(before.rpartition("\nAssistant: ")[2], names)
        if called is None or observed != set(called):
            raise ValueError(f"Call and observation disagree: {row['id']}")
    else:
        event_start = len(QUERY) + prefix.rindex("\nTool ")
        latest = re.fullmatch(
            r"Tool (\w+) \{.*?\} returned \{.*\}", prefix.splitlines()[-1]
        )
        if latest is None:
            raise ValueError(f"No terminal API-Bank business observation: {row['id']}")
        observed = {latest[1]}
    if not observed or not observed <= set(names):
        raise ValueError(f"Unknown previous endpoint: {row['id']}")

    text = QUERY + prefix
    encoded = tokenizer.encode(text)
    limit = 384
    ids = held_indices(encoded.ids, limit)
    if row["id"] in archived and checksum(json.dumps(ids)) != archived[row["id"]]:
        raise ValueError(f"Different encoder-visible tokens: {row['id']}")
    clipped = len(encoded.ids) > limit
    visible = True
    if clipped:
        left = encoded.offsets[limit // 3 - 1][1]
        right = encoded.offsets[-(limit - limit // 3)][0]
        visible = all(
            any(
                m.end() + event_start <= left or m.start() + event_start >= right
                for m in re.finditer(re.escape(name), text[event_start:])
            )
            for name in observed
        )

    repeat = next(iter(observed)) if len(observed) == 1 else None
    other = set(names) - observed
    switch = next(iter(other)) if len(other) == 1 else None
    return {
        "id": row["id"],
        "source": row["source"],
        "dialogue": row["dialogue_id"],
        "width": len(names),
        "clipped": clipped,
        "all_last_names_visible_to_8b": visible,
        "observed_batch": sorted(observed),
        "repeat": repeat,
        "unique_switch": switch,
        "gold": row["positive_tools"],
        "search_between": row.get("search_between"),
        "template": row.get("task_template"),
    }


def describe(rows):
    """Report each top-one rule only where its candidate is uniquely determined."""
    calls = [r for r in rows if r["gold"]]
    no_calls = [r for r in rows if not r["gold"]]
    rule_summary = {}
    for rule in ("repeat", "unique_switch"):
        valid = [r for r in calls if r[rule] is not None]
        hits = sum(r[rule] in r["gold"] for r in valid)
        retained = [r for r in valid if r["all_last_names_visible_to_8b"]]
        rule_summary[rule] = {
            "encoder_visible_defined_calls": len(retained),
            "encoder_visible_correct": sum(r[rule] in r["gold"] for r in retained),
            "defined_calls": len(valid),
            "correct": hits,
            "accuracy_given_defined": hits / len(valid) if valid else None,
            "defined_no_calls": sum(r[rule] is not None for r in no_calls),
        }
    return {
        "states": len(rows),
        "clipped_call_states": sum(r["clipped"] for r in calls),
        "last_names_visible_call_states": sum(
            r["all_last_names_visible_to_8b"] for r in calls
        ),
        "call_states": len(calls),
        "no_call_states": len(no_calls),
        "call_dialogues": len({r["dialogue"] for r in calls}),
        "reference_reuses_any_in_last_batch": sum(
            bool(set(r["observed_batch"]).intersection(r["gold"])) for r in calls
        ),
        "calls_with_multi_endpoint_last_batch": sum(
            len(r["observed_batch"]) > 1 for r in calls
        ),
        "rules": rule_summary,
    }


def main():
    """Score both discovery sources and both held-out confirmation sources offline."""
    plan = read(ROOT / FREEZE)
    if digest((ROOT / PANEL).read_bytes()) != plan["input_sha256"][PANEL]:
        raise ValueError("Confirmation panel differs from freeze")
    discovery = [
        dict(r, dialogue_id=r["group"], positive_tools=r["gold"])
        for r in external(ROOT)
    ]
    cohorts = {"discovery": discovery, "confirmation": lines(ROOT / PANEL)}
    checkpoint = (
        ROOT / "outputs/qwen3-8b/full/v1/output/qwen3-8b/full/checkpoint/model.json"
    )
    tier = read(checkpoint)["encoder"]
    snapshot = ROOT / "outputs/backbones" / tier["model_id"] / tier["revision"]
    tokenizer_path = snapshot / "tokenizer.json"
    token_hash = checksum(tokenizer_path.read_bytes())
    if (
        token_hash != read(snapshot / "tcin-snapshot.json")["sha256"]["tokenizer.json"]
        or tier["context_tokens"] != 384
    ):
        raise ValueError("Unexpected 8B tokenizer or input window")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    archived = {
        r["id"]: r["visible_ids_sha256"]
        for r in lines(ROOT / "testing/bench/results/qwen-capacity-v1/qwen3-8b.jsonl")
    }
    if not {r["id"] for r in discovery} <= set(archived):
        raise ValueError("Missing discovery-state token checks")
    parse_call = ace_parser()
    result = {
        "tokenizer_sha256": token_hash,
        "confirmation_protocol_sha256": digest((ROOT / FREEZE).read_bytes()),
        "input_sha256": {
            name: digest((ROOT / name).read_bytes())
            for name in (
                PANEL,
                "data/api-bank/annotated/transfer.jsonl",
                "data/api-bank/annotated/catalogue.json",
                "data/toolace-transfer/annotated/transfer.jsonl",
            )
        },
        "cohorts": {},
        "observations": [],
    }
    for panel, raw in cohorts.items():
        cases = [score(r, parse_call, tokenizer, archived) for r in raw]
        result["cohorts"][panel] = {
            source: describe([r for r in cases if r["source"] == source])
            for source in sorted({r["source"] for r in cases})
        }
        if panel == "confirmation":
            l3 = [r for r in cases if r["source"] == "api-bank-l3" and r["gold"]]
            result["api_bank_l3_subgroups"] = {
                name: describe([r for r in l3 if r["search_between"] is after])
                for name, after in (("after_discovery", True), ("direct", False))
            }
        result["observations"].extend(dict(panel=panel, **r) for r in cases)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["cohorts"], indent=2))


if __name__ == "__main__":
    main()
