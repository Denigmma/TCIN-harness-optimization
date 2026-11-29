"""Extract retrospective next-tool targets from immutable human-authored API-Bank traces."""

import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "original"
OUT = ROOT / "annotated"
CANDIDATE = "lv1-lv2-samples/level-1-given-desc"
NO_TOOL = "NO_TOOL"
TYPE_MAP = {
    "str": "string",
    "int": "integer",
    "bool": "boolean",
    "list": "array",
    "list(str)": "array",
}


def encode(obj):
    """Encode normalized UTF-8 JSON deterministically."""
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(data):
    """Return a SHA-256 digest for a string or bytes."""
    return hashlib.sha256(
        data if isinstance(data, bytes) else data.encode()
    ).hexdigest()


def read_events(path):
    """Read recorded events without importing API-Bank or its simulated services."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def catalogue():
    """Parse documented fields and schema literals from every concrete API class."""
    schemas = []
    for path in sorted((RAW / "apis").glob("*.py")):
        nodes = ast.parse(path.read_text()).body
        for node in nodes:
            if not isinstance(node, ast.ClassDef) or not any(
                isinstance(b, ast.Name) and b.id == "API" for b in node.bases
            ):
                continue
            fields = {
                s.targets[0].id: s.value
                for s in node.body
                if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
            }
            params = ast.literal_eval(fields["input_parameters"])
            props = {
                p: {"type": TYPE_MAP[d["type"]], "description": d["description"]}
                for p, d in params.items()
            }
            for p, d in params.items():
                if d["type"] == "list(str)":
                    props[p]["items"] = {"type": "string"}
            schemas.append(
                {
                    "name": node.name,
                    "description": ast.literal_eval(fields["description"]),
                    "parameters": {"type": "object", "properties": props},
                }
            )
    if len({s["name"] for s in schemas}) != 53:
        raise ValueError("Unexpected upstream API catalogue")
    return sorted(schemas, key=lambda s: s["name"])


def next_tool(events, index):
    """Identify the first later call in the same user turn, across assistant prose."""
    for after in events[index + 1 :]:
        if after["role"] == "User":
            break
        if after["role"] == "API":
            return after["api_name"]
    return NO_TOOL


def context(prefix):
    """Serialize observed utterances/results and mask credentials revealed in this prefix."""
    lines = []
    sensitive = set()
    for e in prefix:
        if e["role"] in ("AI", "User"):
            lines.append(
                ("Assistant" if e["role"] == "AI" else "User") + ": " + e["text"]
            )
        elif e["role"] == "API":
            name = e["api_name"]
            params = e["param_dict"]
            result = e["result"]
            for key, val in params.items():
                if (
                    any(word in key.lower() for word in ("password", "token"))
                    and isinstance(val, str)
                    and val
                ):
                    sensitive.add(val)
            observed = result.get("output")
            if (
                name in ("GetUserToken", "RegisterUser")
                and isinstance(observed, str)
                and observed
            ):
                sensitive.add(observed)
            lines.append(
                "Tool "
                + name
                + " "
                + encode(params)
                + " returned "
                + encode({"output": observed, "exception": result.get("exception")})
            )
        else:
            raise ValueError(f"Unknown recorded role: {e['role']}")
    visible = "\n".join(lines)
    for value in sorted(sensitive, key=lambda s: (-len(s), s)):
        visible = re.sub(
            r"(?<!\w)" + re.escape(value) + r"(?!\w)", "[credential]", visible
        )
    return visible


def normalized(name):
    """Compare endpoint spellings ignoring underscores, capitalization and punctuation."""
    return re.sub("[^a-z0-9]", "", name.casefold())


def build():
    """Freeze dialogue groups before scoring and hold out support for a count prior."""
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((RAW / "file-sha256.json").read_text())
    for name, checksum in hashes.items():
        if digest((RAW / name).read_bytes()) != checksum:
            raise ValueError(f"Upstream digest mismatch: {name}")
    schemas = catalogue()
    names = {t["name"] for t in schemas}
    raw_files = sorted((RAW / CANDIDATE).glob("*.jsonl"))
    if len(raw_files) != 214:
        raise ValueError("Incomplete original transcript directory")
    eligible = defaultdict(list)
    for path in raw_files:
        events = read_events(path)
        if sum(e["role"] == "API" for e in events) < 2:
            continue
        goal = next(e["text"] for e in events if e["role"] == "User")
        key = " ".join(goal.casefold().split())
        eligible[key].append((digest(encode(events)), path, events))
    corpus = sorted(
        (digest("tcin-api-bank-v1:" + key), min(items, key=lambda item: item[0]))
        for key, items in eligible.items()
    )
    rows = []
    mapping = {}
    support = Counter()
    holdout = Counter()
    schema_blob = encode(schemas) + "\n"
    schema_sha = digest(schema_blob)
    (OUT / "catalogue.json").write_text(schema_blob)
    for n, (_, (dialogue, path, events)) in enumerate(corpus):
        identifier = "apibank-" + dialogue[:24]
        partition = "transfer" if n < 80 else "frequency_support"
        mapping[identifier] = {
            "file": str(path.relative_to(RAW)),
            "partition": partition,
            "upstream_sha256": digest(path.read_bytes()),
        }
        for index, e in enumerate(events):
            if e["role"] != "API":
                continue
            gold = next_tool(events, index)
            if gold not in names | {NO_TOOL}:
                raise ValueError(f"Unknown recorded endpoint {gold}")
            if partition == "frequency_support":
                support[gold] += 1
                continue
            prefix = context(events[: index + 1])
            holdout[gold] += 1
            rows.append(
                {
                    "id": identifier + f"-e{index}",
                    "dialogue_id": identifier,
                    "event_index": index,
                    "source": "api-bank/level-1-given-desc",
                    "split": "external-transfer",
                    "context": prefix,
                    "context_sha256": digest(prefix),
                    "catalogue_sha256": schema_sha,
                    "observed_next_tool": gold,
                }
            )
    if not support or len({r["dialogue_id"] for r in rows}) != 80:
        raise ValueError("Incomplete disjoint support or test panel")
    (OUT / "transfer.jsonl").write_text("".join(encode(row) + "\n" for row in rows))
    (OUT / "frequency-support.json").write_text(encode(dict(support)) + "\n")
    (OUT / "dialogues.json").write_text(encode(mapping) + "\n")
    training_names = set()
    for path in sorted(ROOT.parent.glob("*/annotated/records.jsonl")):
        for row in read_events(path):
            if row["split"] == "train":
                training_names.update(
                    t.get("function", t)["name"] for t in row["tools"]
                )
    if not training_names:
        raise ValueError("Restore the training corpus to audit name overlap")
    candidates = {
        k: sorted(t for t in training_names if normalized(t) == normalized(k))
        for k in sorted(names)
    }
    transfer_calls = sum(v for k, v in holdout.items() if k != NO_TOOL)
    meta = {
        "upstream_commit": "f30ccf22b4e2617fab32958d4c03f5c1f2e7dfcf",
        "original_dialogues": len(raw_files),
        "eligible_multi_call_dialogues": sum(map(len, eligible.values())),
        "unique_openers": len(eligible),
        "frequency_support_dialogues": len(corpus) - 80,
        "frequency_support_states": sum(support.values()),
        "eval_dialogues": 80,
        "eval_states": len(rows),
        "no_call": holdout[NO_TOOL],
        "call": transfer_calls,
        "distinct_observed_call_targets": len(set(holdout) - {NO_TOOL}),
        "catalogue_size": len(schemas),
        "unseen_exact_candidate_names": len(names - training_names),
        "normalized_name_overlaps": {k: v for k, v in candidates.items() if v},
        "call_states_unseen_normalized": sum(
            v for k, v in holdout.items() if k != NO_TOOL and not candidates[k]
        ),
        "file_sha256": {
            f: digest((OUT / f).read_bytes())
            for f in (
                "catalogue.json",
                "frequency-support.json",
                "transfer.jsonl",
                "dialogues.json",
            )
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    build()
