"""Audit content on the final panel after scripts.trace_audit.extract."""

import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import pandas as pd

from testing.bench.v2_grader import evidence_ok, grade, norm

from .analysis import ANN, interval, read, save
from .extract import (
    ARMS,
    BASE,
    FINAL,
    KEY,
    canonical,
    digest,
    receipt_reader,
    require,
    x,
)

IDENTITY = KEY + ["condition"]
ID_FIELDS = {"event", "draft", "source", "offer", "passage", "url"}
SOURCE_KEYS = {"id", "document", "document_id", "rule_id", "rule_document_id"}


def selected_paths(root):
    """Use the attempt already selected by extract, including its own public/local hash."""
    base = root / "variant-a-v1"
    uri = (base / "outcomes.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        paths = {
            digest([r[k] for k in IDENTITY]): (
                base.name + "/" + r["receipt_path"],
                r["receipt_sha256"],
            )
            for r in db.execute("SELECT * FROM combined_panel")
        }
    with (root / "variant-a-v1-retry-once/paired-files.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["retry_status"] == "completed":
                uid = digest([r[k] for k in IDENTITY] + ["retry"])
                paths[uid] = r["retry_receipt"], r["retry_sha256"]
    return paths


def matching_id(obj, keys, metadata):
    """Reject ambiguous IDs and every attribute that cannot be independently checked."""
    candidates = obj.keys() & keys
    if len(candidates) != 1:
        return None
    key = next(iter(candidates))
    for k in obj.keys() - {key}:
        if k not in metadata or canonical(obj[k]) != canonical(metadata[k]):
            return None
    return obj[key] if isinstance(obj[key], str) else None


def source_metadata(case, contract, index, source):
    tickets = [
        json.loads(next(s[8:] for s in m.splitlines() if s.startswith("Ticket: ")))
        for m in case["messages"][: index + 1]
    ]
    doc = next((f for f in case["world"]["files"] if f["id"] == source), None)
    if not doc:
        return {}
    meta = {**doc["rules"], **tickets[0], **tickets[-1]}
    if "exclude" in meta:
        meta["excluded"] = [meta["exclude"]]
        if tickets[-1]["request"] == "balance":
            meta["remaining_target"] = contract["fields"]["value"]
    if contract["draft"]:
        meta["time"] = contract["draft"]["start"]
    return meta


def row_ids(rows, world):
    """Keep row multiplicity. Validate any data supplied alongside a row ID."""
    records = {r["id"]: r for r in world.get("stock", []) + world.get("ledger", [])}
    ids = []
    for row in rows:
        if not isinstance(row, dict):
            ids.append(row)
            continue
        key = row.get("id")
        if not isinstance(key, str) or key not in records:
            return None
        meta = {**records[key], "time": None}
        if "stock" in world:
            meta["available"] = meta["units"] - meta["reserved"]
        ids.append(matching_id(row, {"id"}, meta))
    return ids


def unpack(parsed, case, contract, index):
    """Extract typed identifiers only. Never infer a missing ID from the gold answer."""
    result = parsed.copy()
    fields = contract["fields"]
    for key in fields.keys() & parsed.keys() & ID_FIELDS:
        value = parsed[key]
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if isinstance(value, dict):
            if key == "source":
                meta = source_metadata(case, contract, index, fields[key])
                identifier = matching_id(value, SOURCE_KEYS, meta)
                # Metadata belongs to the cited file, even when the grader also
                # permits an independently confirmed calendar event as a source.
                if len(value) > 1 and norm(identifier) != norm(fields[key]):
                    continue
                value = identifier
            elif key == "passage":
                value = matching_id(value, {"id"}, {"text": fields["quote"]})
            elif key == "offer":
                for offer in case["world"]["offers"]:
                    if offer["id"] == value.get("id"):
                        value = matching_id(
                            value, {"id"}, {**offer, "total": fields["total"]}
                        )
                        break
            else:
                value = matching_id(value, {"id"}, {})
        if isinstance(value, str) and norm(value) not in {"none", "n/a", "no match"}:
            result[key] = value
    if "rows" in fields and isinstance(parsed.get("rows"), list):
        ids = row_ids(parsed["rows"], case["world"])
        if ids is not None:
            result["rows"] = ids
    return result


def assess(ep, raw, case, contracts, audits, accepted):
    history = []
    fixes = {"action": [], "ids": [], "history": []}
    failures = []
    complete = raw["status"] == "completed" and len(raw["turns"]) == 2
    fractions = []
    strict = True
    for i, t in enumerate(raw["turns"]):
        audit = audits.pop((ep.uid, i + 1))
        checks = t["grade"]["checks"]
        bad = {k for k, ok in checks.items() if not ok}
        require(
            audit.bad == "|".join(sorted(bad)) and audit.status == t["status"], ep.uid
        )
        complete &= t["status"] == "completed"
        strict &= not bad
        fields = contracts[i]["fields"]
        parsed = t["grade"]["receipt"] or {}
        revised = unpack(parsed, case, contracts[i], i)
        if revised != parsed:
            new = grade(case, contracts, i, t["state"], canonical(revised), t["trace"])[
                "checks"
            ]
            for k in sorted(bad):
                if k.startswith("fact_") and new[k]:
                    fixes["ids"].append(f"{i + 1}.{k}")
                    bad.remove(k)
        action = parsed.get("action")
        # This is a lexical match only. The score below requires verified effects.
        if (
            "fact_action" in bad
            and isinstance(action, str)
            and (fields["action"], norm(action)) in accepted
        ):
            fixes["action"].append(f"{i + 1}.fact_action")
            bad.remove("fact_action")
        history.extend(t["trace"])
        if (
            case["family"] == "source-search"
            and i == 1
            and "required_evidence" in bad
            and evidence_ok(contracts[i]["evidence"], history)
        ):
            fixes["history"].append("2.required_evidence")
            bad.remove("required_evidence")
        missed = sum("fact_" + k in bad for k in fields)
        fractions.append(1 - missed / len(fields) if t["status"] == "completed" else 0)
        failures.extend(f"{i + 1}.{k}" for k in sorted(bad))
    strict &= complete
    require(complete == bool(ep.complete) and strict == bool(ep.strict), ep.uid)
    if not complete:
        failures.append("stop")
    remaining = {s.split(".")[-1] for s in failures}
    effects = complete and not any(
        k != "receipt_fields" and k != "required_evidence" and not k.startswith("fact_")
        for k in remaining
    )
    proof = complete and "required_evidence" not in remaining
    schema = complete and "receipt_fields" not in remaining
    facts = sum(fractions) / 2
    score = facts if effects and proof and schema else 0
    passed = not failures
    require((score == 1) == passed and (passed or not strict), ep.uid)
    needed = [k for k, v in fixes.items() if v]
    return {
        "uid": ep.uid,
        "actor": ep.actor,
        "harness": ep.harness,
        "case_id": ep.case_id,
        "family": ep.family,
        "condition": ep.condition,
        "strict": int(strict),
        "complete": int(complete),
        "effects": int(effects),
        "proof": int(proof),
        "schema": int(schema),
        "facts": facts,
        "content_score": score,
        "content_pass": int(passed),
        "added_by": "+".join(needed) if passed else "",
        **{k + "_fixes": "|".join(v) for k, v in fixes.items()},
        "remaining": "|".join(failures),
    }


def summarize(frame):
    control = frame[frame.condition == ARMS[0]].set_index(KEY)
    output = []
    for arm in ARMS:
        group = frame[frame.condition == arm].set_index(KEY).reindex(control.index)
        require(len(group) == 2880 and group.uid.notna().all(), arm)
        delta = group.content_pass - control.content_pass
        lo, hi = interval(pd.Series(delta.to_numpy(), index=group.family))
        additions = group.added_by.value_counts()
        output.append(
            {
                "condition": arm,
                "n": len(group),
                "strict": group.strict.sum(),
                **{
                    k + "_only": additions.get(k, 0)
                    for k in ["action", "ids", "history"]
                },
                "combined": group.added_by.str.contains("+", regex=False).sum(),
                "content_pass": group.content_pass.sum(),
                "rate": group.content_pass.mean(),
                "wins": (delta == 1).sum(),
                "losses": (delta == -1).sum(),
                "delta_pp": delta.mean() * 100,
                "low_pp": lo,
                "high_pp": hi,
                **{
                    k: group[k].mean()
                    for k in [
                        "complete",
                        "effects",
                        "proof",
                        "schema",
                        "facts",
                        "content_score",
                    ]
                },
            }
        )
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, help="Public dataset root used for extract"
    )
    folder = parser.parse_args().dataset
    require(FINAL, "Run extract and content with TCIN_PANEL=final")
    root = folder / "runs" if folder else BASE.parent
    _, cases, gold = x.corpus(folder / "workbench-v2" if folder else x.DATA)
    paths = selected_paths(root)
    panel = read("episodes")
    turns = read("turns")
    audits = {(r.uid, r.turn): r for r in turns.itertuples()}
    require(
        len(audits) == len(turns) and panel.uid.nunique() == len(panel) == 11520,
        "coverage",
    )
    with (ANN / "dictionary.csv").open() as stream:
        dictionary = list(csv.DictReader(stream))
        observed = {a for ids in panel.action_ids for a in ids.split("|")} - {
            "",
            "missing",
        }
        require(
            observed <= {digest([r["expected"], r["returned"]]) for r in dictionary},
            "dictionary misses an observed action",
        )
        accepted = {
            (r["expected"], r["returned"])
            for r in dictionary
            if r["a"] == r["b"] == "E"
        }
    rows = []
    with ExitStack() as stack:
        load = receipt_reader(root, stack, folder is not None)
        for ep in panel.itertuples():
            path, sha = paths[ep.uid]
            data = load(path)
            require(hashlib.sha256(data).hexdigest() == sha, path)
            rows.append(
                assess(
                    ep,
                    json.loads(data),
                    cases[ep.case_id],
                    gold[ep.case_id]["turns"],
                    audits,
                    accepted,
                )
            )
    require(not audits, "unused turn checks")
    frame = pd.DataFrame(rows)
    summary = summarize(frame)
    save(frame, "content_metrics")
    save(summary, "content_summary")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
