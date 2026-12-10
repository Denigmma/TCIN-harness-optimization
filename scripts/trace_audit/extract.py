"""Reconstruct the frozen panel, replay each tool and derive outcome-independent features."""

import argparse
import copy
import csv
import hashlib
import json
import os
import sqlite3
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.variant_a_diagnostics import score
from scripts.variant_a_extension_report import x
from tcin_harness.workbench import execute
from testing.bench.v2_grader import evidence_ok, grade

ROOT = x.ROOT
BASE = x.STUDY
FINAL = os.environ.get("TCIN_PANEL", "final") == "final"
OUT = ROOT / "runs/analysis" / ("final" if FINAL else "")
DOC = ROOT / "docs/analysis"
ARMS = ["silence", "harrier-0.6b", "qwen3-4b", "qwen3-8b"]
KEY = ["actor", "harness", "case_id"]
WRITES = {
    "desk_edit_code",
    "desk_event",
    "desk_save_draft",
    "desk_reserve",
    "desk_cancel",
}


def canonical(value):
    """Serialize synthetic observations consistently across traces."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()[:16]


def require(test, context):
    if not test:
        raise ValueError(str(context))


def win(values, tail=0.05):
    """Winsorized arithmetic mean. Do not silently drop observations."""
    v = np.asarray(values, dtype=float)
    require(len(v) and np.isfinite(v).all() and (v >= 0).all(), "invalid duration")
    return np.clip(v, *np.quantile(v, [tail, 1 - tail])).mean()


def reference(case, contracts):
    """Count observable contract obligations. This is a lower bound, not an optimal policy."""
    return sum(len(t["events"]) + len(t["evidence"]) for t in contracts)


def packet_turn(t):
    """Blind human-readable audit cards. Exclude actor IDs, feedback and grader scores."""
    tools = []
    for e in t["trace"]:
        if e["event"] != "tool":
            continue
        obs = e["observation"]
        core = {
            k: v
            for k, v in obs.items()
            if k
            in (
                "error",
                "id",
                "url",
                "path",
                "passing",
                "total",
                "reservation",
                "event",
                "draft",
                "updated",
                "cancelled",
            )
        }
        tools.append([e["tool"].removeprefix("desk_"), e["arguments"], core])
    return {
        "stop": t["status"],
        "tools": tools,
        "answer": t["answer"],
        "writes": t["state"].get("events", []),
        "drafts": t["state"].get("drafts", {}),
        "verification": {
            k: v
            for k, v in t["grade"]["checks"].items()
            if k.startswith(
                ("draft_", "held_out_", "workspace_", "ordered_", "visible_")
            )
        },
    }


def evaluate(raw, row, case, contracts, origins, decisions, tools, turnrows, labels):
    """Replay the actual trace and evaluate independent checks at each observed turn."""
    r = json.loads(raw)
    require(
        r["id"] == ("retry1-" if row.get("replaced") else "") + row["case_id"]
        and hashlib.sha256(raw).hexdigest() == row["receipt_sha256"],
        row["case_id"],
    )
    uid = digest(
        [row[k] for k in KEY + ["condition"]]
        + (["retry"] if row.get("replaced") else [])
    )
    common = {
        k: row[k] for k in KEY + ["condition", "family", "block", "coverage_group"]
    }
    stats = Counter()
    state = copy.deepcopy(case["world"])
    observed = []
    all_bad = set()
    missed = []
    action_ids = []
    prefix = []
    hint_at = None
    first_tool = None
    first_batch = None
    seen_gpu = False
    clean = not bool(r.get("recovery"))
    evidence_needed = sum(len(c["evidence"]) for c in contracts)
    writes_needed = sum(len(c["events"]) for c in contracts)
    for it, t in enumerate(r["turns"]):
        turn = it + 1
        check = t["grade"]["checks"]
        c = contracts[it]
        bad = {k for k, v in check.items() if not v}
        all_bad.update(bad)
        status = t["status"]
        missed.append(sorted(bad))
        seen = set()
        writes = Counter(map(tuple, c["events"]))
        required = list(c["evidence"])
        local = []
        hints = []
        earlier_error = None
        step = 0
        for e in t["trace"]:
            if e["event"] == "actor":
                step += 1
                prefix.append([turn, "decision", e["calls"], e.get("finish_reason")])
                decisions.append(
                    {
                        "uid": uid,
                        "actor": row["actor"],
                        "harness": row["harness"],
                        "turn": turn,
                        "step": step,
                        "seconds": e["seconds"],
                        "inp": e["input_tokens"],
                        "out": e["output_tokens"],
                    }
                )
                if hints:
                    last = hints[-1]
                    if last and last != "NO_TOOL":
                        stats["next_eligible"] += 1
                        stats["next_match"] += int(last in e["calls"])
                hints = []
                continue
            if e["event"] != "tool":
                continue
            name = e["tool"]
            args = e["arguments"]
            obs = e["observation"]
            before = len(state["events"])
            actual = execute(state, name, args)
            require(actual == obs, (uid, turn, name, "observation mismatch"))
            delta = state["events"][before:]
            observed.append(e)
            local.append(e)
            prefix.append([turn, name, args, obs])
            err = "error" in obs
            sig = canonical([name, args, obs])
            repeat = sig in seen and name not in WRITES
            seen.add(sig)
            matched_read = next(
                (i for i, v in enumerate(required) if evidence_ok([v], [e])), None
            )
            matched_write = False
            for event in map(tuple, delta):
                if writes[event]:
                    writes[event] -= 1
                    matched_write = True
                else:
                    stats["extra_write"] += 1
            if matched_read is not None:
                required.pop(matched_read)
            role = (
                "error"
                if err
                else "write"
                if matched_write
                else "other_write"
                if delta
                else "evidence"
                if matched_read is not None
                else "repeat"
                if repeat
                else "other_read"
            )
            if earlier_error is not None and not err and name in earlier_error:
                stats["same_tool_recovery"] += 1
                earlier_error.remove(name)
            if err:
                if earlier_error is None:
                    earlier_error = set()
                earlier_error.add(name)
            stats.update(
                {
                    "errors": int(err),
                    "repeat": int(repeat),
                    "writes": len(delta),
                    "write_match": int(matched_write),
                    "read_match": int(matched_read is not None),
                    "invalid_event": int(
                        name == "desk_event"
                        and obs.get("error") == "invalid slot or event"
                        and bool((args or {}).get("event"))
                        and (args or {}).get("event") not in state["calendar"]
                    ),
                }
            )
            adv = e.get("advisor") or {}
            visible = bool((adv.get("feedback") or "").strip())
            remote = adv.get("remote_advisor", {})
            if remote:
                if "Metal" in remote["gpu"]:
                    key = (
                        row["condition"],
                        remote["id"],
                        "original"
                        if row["coverage_group"] == "original"
                        else "extension",
                    )
                    dur = remote.get("origin_gpu_seconds")
                    if dur is not None:
                        require(
                            origins.setdefault(key, dur) == dur, "inconsistent origin"
                        )
                else:
                    seen_gpu = True
            if visible and first_batch is None:
                first_batch = (turn, step)
            if first_batch == (turn, step):
                # Include every tool chosen in this decision, even an invalid name.
                hint_at = len(prefix)
                if visible:
                    first_tool = adv["tool"]
            if visible:
                hints.append(adv["tool"])
            tools.append(
                dict(
                    uid=uid,
                    turn=turn,
                    step=step,
                    name=name,
                    role=role,
                    error=str(obs.get("error", "")),
                    repeat=int(repeat),
                    visible=int(visible),
                    strategy=adv.get("strategy"),
                    suggested=adv.get("tool"),
                    effect=adv.get("estimated_effect"),
                    **{k: v for k, v in adv.get("aspects", {}).items()},
                )
            )
        require(state == t["state"], (uid, turn, "state mismatch"))
        require(
            grade(case, contracts, it, state, t["answer"] or "", t["trace"])
            == t["grade"],
            (uid, "grade mismatch"),
        )
        facts = [v for k, v in check.items() if k.startswith("fact_")]
        stats["fact_credit"] += sum(facts) / len(facts) if status == "completed" else 0
        stats["first_ok"] += int(
            it == 0 and status == "completed" and t["grade"]["success"]
        )
        stats["second_ok"] += int(
            it == 1 and status == "completed" and t["grade"]["success"]
        )
        stats["history_evidence"] += int(evidence_ok(c["evidence"], observed))
        if "fact_action" in bad:
            got = (t["grade"].get("receipt") or {}).get("action")
            if isinstance(got, str):
                key = [c["fields"]["action"], " ".join(got.lower().split())]
                aid = digest(key)
                labels[aid] = key
                action_ids.append(aid)
            else:
                action_ids.append("missing")
        prefix.append([turn, "answer", t["answer"], status])
        turnrows.append(
            {
                "uid": uid,
                "turn": turn,
                "status": status,
                "passed": int(status == "completed" and t["grade"]["success"]),
                "bad": "|".join(sorted(bad)),
                "format": t["grade"]["response_format"],
                "read_missing": len(required),
                "write_missing": sum(writes.values()),
                "tools": len(local),
                "calls": t["metrics"]["model_calls"],
                "observed_s": t["metrics"].get("elapsed_seconds"),
                "advisor_wait_s": t["metrics"].get("advisor_seconds"),
            }
        )
    metrics, _ = score(r, contracts)
    complete = bool(metrics["completed"])
    strict = int(metrics["strict"])
    require(strict == row["scored_success"] and len(observed) == row["tool_calls"], uid)
    reason = (
        "pass"
        if strict
        else r["turns"][-1]["status"]
        if not complete
        else "world"
        if any(k.startswith("draft_") for k in all_bad)
        or all_bad
        & {
            "workspace_state",
            "ordered_writes",
            "draft_DF-NEW",
            "source_changed",
            "held_out_regressions",
        }
        else "receipt"
        if "receipt_fields" in all_bad
        else "action_only"
        if all_bad == {"fact_action"}
        else "proof_only"
        if all_bad <= {"required_evidence", "visible_tests_after_last_edit"}
        else "facts_or_multiple"
    )
    stats_keys = [
        "errors",
        "repeat",
        "writes",
        "write_match",
        "read_match",
        "extra_write",
        "invalid_event",
        "same_tool_recovery",
        "next_eligible",
        "next_match",
        "first_ok",
        "second_ok",
    ]
    n = len(observed)
    z = dict(
        uid=uid,
        replaced=int(bool(row.get("replaced"))),
        **common,
        strict=strict,
        complete=int(complete),
        reason=reason,
        turns=len(r["turns"]),
        bad="|".join(sorted(all_bad)),
        action_ids="|".join(action_ids),
        fact_score=stats["fact_credit"] / 2,
        needed=reference(case, contracts),
        required_reads=evidence_needed,
        required_writes=writes_needed,
        coverage=(stats["read_match"] + stats["write_match"])
        / reference(case, contracts),
        history_proof=int(complete and stats["history_evidence"] == 2),
        state=int(metrics["state"]),
        ordered=int(metrics["writes"]),
        evidence=int(metrics["evidence"]),
        four_verbs=int(metrics["four_verbs"]),
        without_action=int(metrics["without_action"]),
        without_proof=int(complete and not all_bad - {"required_evidence"}),
        operational=int(
            complete
            and not {
                k
                for k in all_bad
                if not k.startswith("fact_")
                and k not in ("receipt_fields", "required_evidence")
            }
        ),
        calls=row["model_calls"],
        tools=n,
        hints=row["feedback_messages"],
        lookups=r["metrics"]["advisor_calls"],
        input_tokens=row["input_tokens"],
        output_tokens=row["output_tokens"],
        observed_s=row["elapsed_seconds"],
        local_clean=int(clean and not seen_gpu),
        interrupted=int(not clean),
        **{k: stats[k] for k in stats_keys},
    )
    card = {
        "uid": uid,
        "case_id": row["case_id"],
        "turns": [packet_turn(t) for t in r["turns"]],
    }
    return (
        z,
        card,
        {
            "prefix": [digest(v) for v in prefix],
            "hint_at": hint_at,
            "target": first_tool,
            "events": [
                [v[0], v[1], v[2] if v[1] == "decision" else None] for v in prefix
            ],
        },
    )


def timing(panel, decisions, origins):
    """Estimate serial service time from actual actor steps and local uncached predictions."""
    d = pd.DataFrame(decisions)
    require(
        (
            d.groupby("uid").size().sort_index()
            == panel.set_index("uid").calls.sort_index()
        ).all(),
        "decision coverage",
    )
    local = pd.DataFrame(
        [(a, b, t) for (a, _, b), t in origins.items()],
        columns=["condition", "cohort", "seconds"],
    )
    local.to_csv(OUT / "local_seconds.csv", index=False)
    for tail, label in [(0, "raw"), (0.01, "w01"), (0.05, "w05"), (0.10, "w10")]:
        per = (
            local.groupby("condition")
            .seconds.apply(lambda s, tail=tail: win(s, tail))
            .to_dict()
        )
        per["silence"] = 0
        # Both arms share the same clipping bounds in each actor and harness.
        d[label] = d.groupby(["actor", "harness"]).seconds.transform(
            lambda v, tail=tail: v.clip(v.quantile(tail), v.quantile(1 - tail))
        )
        panel["actor_" + label] = panel.uid.map(d.groupby("uid")[label].sum())
        panel["tcin_" + label] = panel.lookups * panel.condition.map(per)
        panel["serial_" + label] = panel["actor_" + label] + panel["tcin_" + label]
    d["common_step"] = d.groupby(["actor", "harness"]).w05.transform("mean")
    panel["standard_s"] = (
        panel.uid.map(d.groupby("uid").common_step.sum()) + panel.tcin_w05
    )
    d.to_csv(OUT / "decisions.csv", index=False)
    return panel


def receipt_reader(root, stack, published):
    """Read local receipts, a compact public archive, or Kaggle v9's expanded tree."""
    if published:
        for name in ("traces.tcin", "traces.zip"):
            path = root / name
            if path.is_file():
                return stack.enter_context(zipfile.ZipFile(path)).read
        if (root / "traces").is_dir():
            root = root / "traces"
    root = root.resolve()

    def read(relative):
        """Keep paths from a downloaded index inside the chosen data tree."""
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Receipt path escapes the dataset: {relative}")
        return path.read_bytes()

    return read


def main():
    """Build episode, turn and tool tables without contacting a model."""
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Downloaded Kaggle dataset root containing workbench-v2/ and runs/",
    )
    args = parser.parse_args()
    base = args.dataset / "runs/variant-a-v1" if args.dataset else BASE
    _, cases, gold = x.corpus(args.dataset / "workbench-v2" if args.dataset else x.DATA)
    with ExitStack() as stack:
        read = receipt_reader(base.parent, stack, args.dataset is not None)
        db = sqlite3.connect(
            (base / "outcomes.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        )
        stack.callback(db.close)
        db.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM combined_panel ORDER BY actor,harness,case_id,condition"
            )
        ]
        require(len(rows) == 11520, "incomplete panel")
        labels = {}
        origins = {}
        decisions = []
        tools = []
        turns = []
        episodes = []
        cards = {}
        prefixes = {}
        index = stack.enter_context(
            (base.parent / "variant-a-v1-retry-once/paired-files.csv").open()
        )
        retries = {
            tuple(r[k] for k in KEY + ["condition"]): r
            for r in csv.DictReader(index)
            if r["retry_status"] == "completed"
        }
        require(len(retries) == 275, "completed retry inventory")
        for row in rows:
            k = row["case_id"]
            raw = read(base.name + "/" + row["receipt_path"])
            retry = retries.get(tuple(row[k] for k in KEY + ["condition"]))
            if FINAL and retry:
                require(
                    json.loads(raw)["status"] == "actor_failure",
                    "attempt was already complete",
                )
                raw = read(retry["retry_receipt"])
                replacement = json.loads(raw)
                require(replacement["status"] == "completed", "retry did not finish")
                row.update(replacement["metrics"])
                row.update(
                    replaced=True,
                    receipt_sha256=retry["retry_sha256"],
                    scored_success=int(replacement["success"]),
                )
            ep, card, prefix = evaluate(
                raw,
                row,
                cases[k],
                gold[k]["turns"],
                origins,
                decisions,
                tools,
                turns,
                labels,
            )
            episodes.append(ep)
            cards[ep["uid"]] = card
            prefixes[ep["uid"]] = prefix
    p = timing(pd.DataFrame(episodes), decisions, origins)
    require(
        p.uid.nunique() == len(p)
        and (
            (FINAL and p.replaced.sum() == 275 and p.strict.sum() == 2289)
            or (not FINAL and len(turns) == 21485 and len(tools) == 59925)
        ),
        "coverage",
    )
    p.to_csv(OUT / "episodes.csv", index=False)
    pd.DataFrame(turns).to_csv(OUT / "turns.csv", index=False)
    pd.DataFrame(tools).to_csv(OUT / "tools.csv", index=False)
    for name, obj in [
        ("cards", cards),
        ("prefixes", prefixes),
        ("verbs", labels),
        (
            "cases",
            {
                k: {"messages": cases[k]["messages"], "gold": gold[k]["turns"]}
                for k in p.case_id.unique()
            },
        ),
    ]:
        (OUT / f"{name}.json").write_text(canonical(obj))
    print(
        len(labels),
        p.groupby("condition")[["strict", "serial_w05", "calls", "coverage"]].mean(),
    )


if __name__ == "__main__":
    main()
