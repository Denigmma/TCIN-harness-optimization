"""Freeze an independent domain-filtered holdout from ToolACE's synthetic dialogues."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
THRESHOLD = 0.6789755523204803
SALT = "tcin-toolace-v1:"
MARKER = "Here is a list of functions in JSON format that you can invoke:"
DOMAINS = re.compile(
    r"\b(?:weather|forecast|temperature|train|bus|flight|hotel|travel|route|trip|tourist|airport|restaurant|menu|recipe|ingredient|cook|food|cuisine|museum|library|book|music|song|movie|film|concert|sports?|football|soccer|basketball|tennis|game|city|cities|parks?|landmark|translate|translation|dictionary|language|calendar|events?|shopping|product|delivery|package|order|retail|reservation|address|map|store|shops?|news|population|distance|geograph\w*)\b",
    re.IGNORECASE,
)
EXCLUDED = re.compile(
    r"\b(?:phishing|exploit|malware|ddos|porn\w*|weapon\w*|firearm\w*|bomb\w*|missile\w*|gun|rifle|ammunition|explosive\w*|terroris\w*|assault|self.harm|suicid\w*|cryptocurrenc\w*|bitcoin|ethereum|wallet|banking|bank.account|credit.card|social.security|medical|medication|patient|diagnos\w*|prescription|private.key|cyberattack|hacking|vulnerabilit\w*|sex\w*|drugs?|kill(?:ing)?|blood|forensic|ballistic\w*|fraud|password|secret.key)\b",
    re.IGNORECASE,
)
ROLES = {"user": "User", "assistant": "Assistant", "tool": "Tool"}


def canonical(obj):
    """Serialize canonical UTF-8 JSON."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha(text):
    """Hash identifiers and contents using SHA-256."""
    return hashlib.sha256(
        text if isinstance(text, bytes) else text.encode()
    ).hexdigest()


def normalize(name):
    """Normalize endpoint spellings for OOD name checks."""
    return re.sub("[^a-z0-9]", "", name.casefold())


def schemas(system):
    """Extract only the upstream JSON function list from the static system field."""
    if MARKER not in system:
        return []
    tail = system.split(MARKER, 1)[1].strip()
    try:
        tools, _ = json.JSONDecoder().raw_decode(tail)
    except ValueError:
        return []
    if not isinstance(tools, list) or any(
        not isinstance(t, dict)
        or not isinstance(t.get("name"), str)
        or not isinstance(t.get("parameters"), dict)
        or not isinstance(t.get("description"), str)
        for t in tools
    ):
        return []
    if len({normalize(t["name"]) for t in tools}) != len(tools):
        return []
    return [
        {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        }
        for t in tools
    ]


def called_names(text, names):
    """Read complete top-level bracketed call syntax, preserving spelling and batches."""
    text = text.strip()
    if not text.startswith("[") or not text.endswith("]"):
        return None
    body = text[1:-1].strip()
    found = []
    while body:
        match = next((name for name in names if body.startswith(name + "(")), None)
        if match is None:
            return None
        i = len(match)
        stack = []
        quote = None
        escape = False
        for j in range(i, len(body)):
            char = body[j]
            if quote is not None:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == quote:
                    quote = None
            elif char in ('"', "'"):
                quote = char
            elif char in "([{":
                stack.append(char)
            elif char in ")]}":
                if not stack or stack.pop() != {")": "(", "]": "[", "}": "{"}[char]:
                    return None
                if not stack:
                    break
        else:
            return None
        found.append(match)
        body = body[j + 1 :].strip()
        if body:
            if not body.startswith(",") or not body[1:].strip():
                return None
            body = body[1:].strip()
    return list(dict.fromkeys(found)) if found else None


def next_targets(events, index, names):
    """Get the first following assistant call batch before the next user turn."""
    for e in events[index + 1 :]:
        if e["from"] == "user":
            break
        if e["from"] == "tool":
            return None
        content = e["value"].strip()
        if content.startswith("["):
            return called_names(content, names)
    return []


def state_candidates(events, tools):
    """Require an actual returned tool object with the same names as its preceding call."""
    names = [t["name"] for t in tools]
    states = []
    for i, event in enumerate(events):
        if event["from"] != "tool" or i == 0 or events[i - 1]["from"] != "assistant":
            continue
        called = called_names(events[i - 1]["value"], names)
        try:
            outputs = json.loads(event["value"])
        except ValueError:
            continue
        if (
            not called
            or not isinstance(outputs, list)
            or not outputs
            or any(not isinstance(r, dict) or "results" not in r for r in outputs)
            or {r.get("name") for r in outputs} != set(called)
        ):
            continue
        targets = next_targets(events, i, names)
        if targets is None:
            continue
        prefix = "\n".join(
            ROLES[e["from"]] + ": " + e["value"] for e in events[: i + 1]
        )
        states.append((i, prefix, targets))
    return states


def build():
    """Select hash-ordered, opening-disjoint dialogues and commit all inputs before inference."""
    out = ROOT / "annotated"
    out.mkdir(exist_ok=True)
    path = ROOT / "original/data.json"
    inventory = json.loads((ROOT / "source.json").read_text())
    if sha(path.read_bytes()) != inventory["sha256"]["data.json"]:
        raise ValueError("Unexpected upstream data checksum")
    data = json.loads(path.read_bytes())
    training = set()
    for file in sorted(ROOT.parent.glob("*/annotated/records.jsonl")):
        for line in file.read_text().splitlines():
            r = json.loads(line)
            if r["split"] == "train":
                training.update(
                    normalize(t.get("function", t)["name"]) for t in r["tools"]
                )
    if not training:
        raise ValueError("Training tool name registry needed")
    counts = Counter()
    by_group = {}
    for idx, row in enumerate(data):
        counts["original_dialogues"] += 1
        events = row.get("conversations")
        if not events or not all(
            e.get("from") in ROLES and isinstance(e.get("value"), str) for e in events
        ):
            continue
        tools = schemas(row["system"])
        if not 3 <= len(tools) <= 24:
            continue
        counts["valid_3_to_24_schemas"] += 1
        if any(normalize(t["name"]) in training for t in tools):
            continue
        counts["all_names_unseen"] += 1
        first_user = next((e["value"] for e in events if e["from"] == "user"), "")
        if not DOMAINS.search(first_user) or EXCLUDED.search(canonical(row)):
            continue
        counts["allowed_domain_dialogues"] += 1
        group = sha(" ".join(first_user.casefold().split()))
        states = state_candidates(events, tools)
        if not states:
            continue
        counts["with_valid_post_observation"] += 1
        dialogue = sha(canonical(row))
        previous = by_group.get(group)
        if previous is None or dialogue < previous[0]:
            by_group[group] = dialogue, idx, tools, states
    counts["distinct_openers"] = len(by_group)
    pools = {"call": [], "no_call": []}
    for group, (dialogue, idx, tools, states) in by_group.items():
        for event, prefix, gold in states:
            key = "call" if gold else "no_call"
            item = {
                "id": "toolace-" + dialogue[:24] + f"-e{event}",
                "dialogue_id": dialogue,
                "source_index": idx,
                "opener_sha256": group,
                "event_index": event,
                "source": "ToolACE",
                "context": prefix,
                "context_sha256": sha(prefix),
                "tools": tools,
                "catalogue_sha256": sha(canonical(tools)),
                "positive_tools": gold,
            }
            pools[key].append((sha(SALT + item["id"]), item))
    selected = []
    used = set()
    for key, pool in pools.items():
        counts[f"{key}_eligible_states"] = len(pool)
        counts[f"{key}_eligible_groups"] = len({r["opener_sha256"] for _, r in pool})
        available = {r["opener_sha256"] for _, r in pool} - used
        counts[f"{key}_groups_after_excluding_used"] = len(available)
        n = 0
        for _, r in sorted(pool, key=lambda x: x[0]):
            if r["opener_sha256"] in used:
                continue
            selected.append(r)
            used.add(r["opener_sha256"])
            n += 1
            if n == 64:
                break
        counts[f"{key}_sampled"] = n
    if not all(counts[k + "_sampled"] for k in pools):
        raise ValueError(f"Upstream lacks usable states: {dict(counts)}")
    selected.sort(key=lambda r: r["id"])
    target = out / "transfer.jsonl"
    target.write_text("".join(canonical(r) + "\n" for r in selected))
    manifest = {
        "revision": REVISION,
        "input_sha256": inventory["sha256"]["data.json"],
        "transfer_sha256": sha(target.read_bytes()),
        "threshold": THRESHOLD,
        "counts": dict(counts),
        "catalogue_min": min(len(r["tools"]) for r in selected),
        "catalogue_max": max(len(r["tools"]) for r in selected),
        "catalogue_histogram": dict(
            sorted(Counter(len(r["tools"]) for r in selected).items())
        ),
        "distinct_candidate_names": len(
            {t["name"] for r in selected for t in r["tools"]}
        ),
        "multi_positive_states": sum(len(r["positive_tools"]) > 1 for r in selected),
        "ids": [r["id"] for r in selected],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "ids"}, indent=2))


if __name__ == "__main__":
    build()
