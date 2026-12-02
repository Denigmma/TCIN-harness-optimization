"""Freeze disjoint API-Bank level-3 and ToolACE post-observation confirmation panels."""

import ast
import gzip
import hashlib
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent
SALT = "tcin-confirm-8b-dec02-v1:"
MORE_DOMAINS = re.compile(
    r"\b(?:office|document|invoice|schedule|appointment|ticket|meeting|presentation|"
    r"manufacturing|inventory|business|company|companies|workplace|industry|ecommerce|"
    r"project|currency|discount|stock|portfolio|transport|car|vehicle|traffic|railway|rail|"
    r"census|journal|press|grammar|word|definition|text|image|photo|photograph|youtube|"
    r"video|playlist|lyrics|artist|entertainment|holiday|art|painting|exhibition|education|"
    r"school|academic|university|research|publication|conference|classroom|author|editor|"
    r"content|animal|pet|garden|plant|geology|satellite|environment|pollution|energy|air quality|"
    r"water quality|climate|coffee|meal|hotel|holidays|airline|itinerary|transportation|destination|"
    r"property|construction|interior|space|planets|astronomy|earthquake|earth|media|market|demographic|"
    r"demographics|metric|statistics|dataset|postal|zip code|local|website|podcast|subscription|catalog|"
    r"catalogue|episode|color|colour|country|countries|town|towns|brand|design|news|employee|charity|"
    r"charities|clothing|fashion|race|racing|jokes?|horoscope|calendar|celebrity|phone|mobile|rental|"
    r"collection|shopping|purchase|retailer|storefront|conversion|shipping|delivery)\b",
    re.IGNORECASE,
)


def module(path):
    """Reuse the original complete call parser and typed schema rules."""
    spec = importlib.util.spec_from_file_location(
        path.parent.name + "_extraction", path
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


ACE = module(DATA / "toolace-transfer/prepare.py")
API = module(DATA / "api-bank/prepare.py")


def load(path):
    """Read a JSON file."""
    return json.loads(path.read_bytes())


def rows(path):
    """Stream JSON lines."""
    with path.open() as handle:
        yield from (json.loads(line) for line in handle if line.strip())


def word_hash(text):
    """Match case-folded openers independently of whitespace or punctuation."""
    return ACE.sha(" ".join(re.findall(r"\w+", text.casefold())))


def ranked_id(s):
    """Predeclare selection without using model output."""
    return ACE.sha(SALT + s)


def registry():
    """Collect training and prior-panel names, openers and exact contexts used for exclusions."""
    training_names, prior_names, openers, contexts = set(), set(), set(), set()
    fingerprints = {}
    for p in (
        DATA / "service-world/annotated/records.jsonl",
        DATA / "tau-retail/annotated/records.jsonl",
    ):
        fingerprints[str(p.relative_to(DATA))] = ACE.sha(p.read_bytes())
        for r in rows(p):
            if r["split"] == "train":
                training_names.update(
                    ACE.normalize(t.get("function", t)["name"]) for t in r["tools"]
                )
                openers.add(word_hash(r["context"].splitlines()[0]))
                contexts.add(word_hash(r["context"]))
    for p in (
        DATA / "api-bank/annotated/transfer.jsonl",
        DATA / "toolace-transfer/annotated/transfer.jsonl",
        DATA / "api-bank/annotated/dialogues.json",
        DATA / "api-bank/annotated/catalogue.json",
    ):
        fingerprints[str(p.relative_to(DATA))] = ACE.sha(p.read_bytes())
    prior_names.update(
        ACE.normalize(t["name"])
        for t in load(DATA / "api-bank/annotated/catalogue.json")
    )
    for source in ("api-bank", "toolace-transfer"):
        for r in rows(DATA / source / "annotated/transfer.jsonl"):
            contexts.add(word_hash(r["context"]))
            openers.add(word_hash(r["context"].splitlines()[0].removeprefix("User: ")))
            prior_names.update(ACE.normalize(t["name"]) for t in r.get("tools", []))
    all_l1 = sorted((DATA / "api-bank/original" / API.CANDIDATE).glob("*.jsonl"))
    if len(all_l1) != 214:
        raise ValueError("Restore the complete earlier API-Bank level-1 source")
    for p in all_l1:
        ev = API.read_events(p)
        openers.update(word_hash(e["text"]) for e in ev if e["role"] == "User")
    return training_names, prior_names, openers, contexts, fingerprints


def catalogue():
    """Read level-3 API classes as static declarations without executing source."""
    result = []
    declared = load(ROOT / "upstream.json")["api_bank_github_blobs"]
    for name, checksum in declared.items():
        raw = (ROOT / "original" / name).read_bytes()
        git_blob = hashlib.sha1(
            f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False
        )
        if git_blob.hexdigest() != checksum:
            raise ValueError(f"Static upstream source changed: {name}")
    for path in sorted((ROOT / "original/lv3_apis").glob("*.py")):
        cls = next(
            n for n in ast.parse(path.read_bytes()).body if isinstance(n, ast.ClassDef)
        )
        if cls.name == "ToolSearcher":
            continue
        fields = {
            s.targets[0].id: s.value
            for s in cls.body
            if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
        }
        args = ast.literal_eval(fields["input_parameters"])
        props = {}
        for name, a in args.items():
            kind = a["type"]
            props[name] = {
                "type": {**API.TYPE_MAP, "float": "number"}[kind],
                "description": a["description"],
            }
            if kind == "list(str)":
                props[name]["items"] = {"type": "string"}
        result.append(
            {
                "name": cls.name,
                "description": ast.literal_eval(fields["description"]),
                "parameters": {"type": "object", "properties": props},
            }
        )
    if len(result) != 21:
        raise ValueError("Expected the complete 21-operation level-3 catalogue")
    return sorted(result, key=lambda t: t["name"])


def record(source, dialogue, opener, event, context, tools, positive, **metadata):
    """Keep inputs physically distinct from annotations in every row."""
    return {
        "id": f"{source}-{dialogue[:24]}-e{event}",
        "source": source,
        "dialogue_id": dialogue,
        "opener_sha256": word_hash(opener),
        "event_index": event,
        "context": context,
        "context_sha256": ACE.sha(context),
        "tools": tools,
        "catalogue_sha256": ACE.sha(ACE.canonical(tools)),
        "positive_tools": positive,
        **metadata,
    }


def api_rows(blocked, blocked_context, train_names, prior_names):
    """Select disjoint requests per stratum, preserving repeated calls and proper user prefixes."""
    raw = ROOT / "original/api-bank-level-3.json"
    if (
        ACE.sha(raw.read_bytes())
        != load(ROOT / "upstream.json")["api_bank_hf_level3_sha256"]
    ):
        raise ValueError("Unexpected level-3 file")
    tasks = load(raw)
    tools = catalogue()
    tool_names = {t["name"] for t in tools}
    if {ACE.normalize(n) for n in tool_names} & train_names:
        raise ValueError("API-Bank training name overlap")
    groups = defaultdict(list)
    for i, task in enumerate(tasks):
        events = [
            (j, e)
            for j, e in enumerate(task["apis"])
            if e["api_name"] != "ToolSearcher"
        ]
        if len(events) < 2 or any(e["api_name"] not in tool_names for _, e in events):
            raise ValueError("Expected original multi-operation domain tasks")
        requirement = task["requirement"].strip()
        op = word_hash(requirement)
        if op in blocked:
            raise ValueError("A level-3 requirement duplicates an exposed opener")
        unique = list(dict.fromkeys(e["api_name"] for _, e in events))
        group = "/".join(unique[:2])
        groups[group].append((ranked_id(op), i, task, events))
    if sorted(map(len, groups.values())) != [5] * 10:
        raise ValueError("Unexpected ten level-3 task groups")
    out = []
    eligible = Counter()
    gap = Counter()
    for template, members in sorted(groups.items()):
        for slot, (_, source_index, task, events) in enumerate(sorted(members)):
            required = task["requirement"].strip()
            dialogue = ACE.sha(ACE.canonical(task))
            prefix = [{"role": "User", "text": required}]
            for k, (event, e) in enumerate(events):
                observed = e["output"]
                if observed["api_name"] != e["api_name"]:
                    raise ValueError("Unexpected observed operation")
                prefix.append(
                    {
                        "role": "API",
                        "api_name": e["api_name"],
                        "param_dict": e["input"],
                        "result": observed,
                    }
                )
                positive = [events[k + 1][1]["api_name"]] if k + 1 < len(events) else []
                partition = "call" if positive else "no_call"
                eligible[partition] += 1
                if (slot < 2) == bool(positive):
                    continue
                context = API.context(prefix)
                if word_hash(context) in blocked_context:
                    raise ValueError("Previously exposed exact prefix")
                gap_search = bool(positive and events[k + 1][0] > event + 1)
                gap[
                    ("search_between" if gap_search else "direct")
                    if positive
                    else "terminal"
                ] += 1
                out.append(
                    record(
                        "api-bank-l3",
                        dialogue,
                        required,
                        event,
                        context,
                        tools,
                        positive,
                        source_index=source_index,
                        task_template=template,
                        search_between=gap_search,
                    )
                )
    return out, {
        "original_requests": len(tasks),
        "source_templates": len(groups),
        "eligible_post_business_states": dict(eligible),
        "observed_transitions": dict(gap),
        "unique_prior_name_overlap": sorted(
            n for n in tool_names if ACE.normalize(n) in prior_names
        ),
        "seen_training_names": 0,
        "catalogue_size": len(tools),
    }


def ace_rows(blocked, blocked_context, seen):
    """Enforce fresh catalogues and openers, then balance exact width and call status."""
    path = DATA / "toolace-transfer/original/data.json"
    if (
        ACE.sha(path.read_bytes())
        != load(DATA / "toolace-transfer/source.json")["sha256"]["data.json"]
    ):
        raise ValueError("Unexpected ToolACE source")
    corpus = load(path)
    counts = Counter()
    groups = {}
    old_ids = {
        r["dialogue_id"]
        for r in rows(DATA / "toolace-transfer/annotated/transfer.jsonl")
    }
    for idx, raw in enumerate(corpus):
        events = raw.get("conversations")
        if not events or not all(
            e.get("from") in ACE.ROLES and isinstance(e.get("value"), str)
            for e in events
        ):
            continue
        tools = ACE.schemas(raw["system"])
        if not 2 <= len(tools) <= 24:
            continue
        counts["with_2_to_24_schemas"] += 1
        if any(ACE.normalize(t["name"]) in seen for t in tools):
            continue
        counts["entire_catalogue_name_disjoint"] += 1
        opener = next((e["value"] for e in events if e["from"] == "user"), "")
        if (
            not opener
            or not (ACE.DOMAINS.search(opener) or MORE_DOMAINS.search(opener))
            or ACE.EXCLUDED.search(ACE.canonical(raw))
        ):
            continue
        group = word_hash(opener)
        if group in blocked:
            continue
        counts["allowed_openers_outside_exposure"] += 1
        states = ACE.state_candidates(events, tools)
        if not states:
            continue
        dialogue = ACE.sha(ACE.canonical(raw))
        if dialogue in old_ids:
            raise ValueError("Previously used dialogue")
        if group in groups and groups[group][0] <= dialogue:
            continue
        groups[group] = (dialogue, idx, opener, tools, states)
    pools = defaultdict(list)
    for dialogue, idx, opener, tools, states in groups.values():
        for event, prefix, positive in states:
            if word_hash(prefix) in blocked_context:
                continue
            item = record(
                "toolace",
                dialogue,
                opener,
                event,
                prefix,
                tools,
                positive,
                source_index=idx,
            )
            width = "two" if len(tools) == 2 else "three_plus"
            pools[width, ("call" if positive else "no_call")].append(item)
    used_groups = set()
    used_tools = set()
    selected = []
    strata = {}
    for width, status in (
        ("three_plus", "call"),
        ("two", "call"),
        ("three_plus", "no_call"),
        ("two", "no_call"),
    ):
        pool = pools[width, status]
        limit = 24 if status == "call" else 12
        summary = {
            "eligible_states": len(pool),
            "eligible_dialogues": len({r["opener_sha256"] for r in pool}),
            "target": limit,
            "selected": 0,
        }
        for row in sorted(pool, key=lambda r: ranked_id(r["id"])):
            names = {ACE.normalize(t["name"]) for t in row["tools"]}
            if row["opener_sha256"] in used_groups or names & used_tools:
                continue
            selected.append(row)
            used_groups.add(row["opener_sha256"])
            used_tools.update(names)
            summary["selected"] += 1
            if summary["selected"] == limit:
                break
        strata[width + "_" + status] = summary
    return selected, {
        "original_dialogues": len(corpus),
        "filter_counts": dict(counts),
        "unique_post_observation_openers": len(groups),
        "strata": strata,
        "disjoint_tool_names_across_selected_dialogues": len(used_tools),
        "multi_positive_states": sum(len(r["positive_tools"]) > 1 for r in selected),
    }


def build():
    """Validate the exclusion manifests before writing a deterministic portable panel."""
    train, prior, op, prefixes, dependencies = registry()
    api, api_meta = api_rows(op, prefixes, train, prior)
    api_names = {ACE.normalize(t["name"]) for t in api[0]["tools"]}
    via_api = {r["opener_sha256"] for r in api}
    ace, ace_meta = ace_rows(
        op | via_api,
        prefixes | {word_hash(r["context"]) for r in api},
        train | prior | api_names,
    )
    complete = sorted(api + ace, key=lambda r: r["id"])
    if len({r["id"] for r in complete}) != len(complete) or len(
        {r["context_sha256"] for r in complete}
    ) != len(complete):
        raise ValueError("Repeated confirmation row or prefix")
    source_meta = {"api-bank-l3": api_meta, "toolace": ace_meta}
    for source, meta in source_meta.items():
        subset = [r for r in complete if r["source"] == source]
        counts = {}
        strata = []
        for key, positive in (("call", True), ("no_call", False)):
            part = [r for r in subset if bool(r["positive_tools"]) == positive]
            groups = {r["dialogue_id"] for r in part}
            strata.append(groups)
            counts[key] = {"states": len(part), "dialogues": len(groups)}
        if strata[0] & strata[1]:
            raise ValueError("Overlapping call/no-call dialogue assignment")
        meta["selected"] = counts
        meta["distinct_dialogues"] = len(set.union(*strata))
    data = "".join(ACE.canonical(r) + "\n" for r in complete).encode()
    compressed = gzip.compress(data, compresslevel=9, mtime=0)
    # Normalize the platform-specific gzip OS byte as required for reproducible archives.
    compressed = compressed[:9] + bytes([255]) + compressed[10:]
    info = {
        "protocol": "confirmation-v1",
        "sha256": ACE.sha(data),
        "gzip_sha256": ACE.sha(compressed),
        "rows": len(complete),
        "prior_inputs_sha256": dependencies,
        "panel": source_meta,
        "source_files": {
            "api_bank_level3": load(ROOT / "upstream.json")[
                "api_bank_hf_level3_sha256"
            ],
            "toolace": load(DATA / "toolace-transfer/source.json")["sha256"][
                "data.json"
            ],
        },
        "selection_salt": SALT,
        "supervised_train_names": len(train),
        "prior_external_names": len(prior),
        "ids": [r["id"] for r in complete],
    }
    frozen = ROOT / "manifest.json"
    if frozen.exists() and load(frozen) != info:
        raise ValueError("Frozen manifest differs from reconstructed panel")
    out = ROOT / "annotated"
    out.mkdir(exist_ok=True)
    if not frozen.exists():
        frozen.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    (out / "confirmation.jsonl").write_bytes(data)
    (ROOT / "frozen.jsonl.gz").write_bytes(compressed)
    print(
        json.dumps({k: v["selected"] for k, v in source_meta.items()}), info["sha256"]
    )


if __name__ == "__main__":
    build()
