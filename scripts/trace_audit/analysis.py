"""Paired, reproducible summaries. No API credentials, actor calls or training required."""

import json

import numpy as np
import pandas as pd

from .extract import ARMS, DOC, FINAL, KEY, OUT, require, win

TAB = (DOC if FINAL else DOC / "frozen") / "tables"
ANN = DOC / "annotations"
LABEL = dict(zip(ARMS, ["Контроль", "Harrier 0,6B", "Qwen 4B", "Qwen 8B"]))
ACT = [
    "Haiku 5.5",
    "DeepSeek Flash",
    "Gemma 26B",
    "Llama Scout",
    "Ministral 14B",
    "GPT Luna",
    "Qwen 14B",
    "Qwen 32B",
    "GLM Flash",
]
HAR = ["Claude Code", "Codex CLI", "LangGraph", "Native"]


def read(name, folder=OUT):
    return pd.read_csv(folder / (name + ".csv"), keep_default_na=False)


def save(d, name, folder=TAB):
    d.to_csv(folder / (name + ".csv"), index=False, float_format="%.8g")
    return d


def interval(values):
    """Reuse the frozen family resampling convention with the entire family kept together."""
    import random

    groups = [np.asarray(z) for _, z in values.groupby(level=0, sort=True)]
    rng = random.Random(1701)
    totals = np.array([v.sum() for v in groups])
    counts = np.array([len(v) for v in groups])
    draws = np.array(
        [rng.choices(range(len(groups)), k=len(groups)) for _ in range(2000)]
    )
    return np.sort(totals[draws].sum(1) / counts[draws].sum(1) * 100)[[49, 1949]]


def verdicts(a):
    """Project two independent dictionaries onto records that failed only the action test."""
    paths = [ANN / f"verbs_{i}.csv" for i in "ab"]
    if not all(p.exists() for p in paths):
        return a
    ids = json.loads((OUT / "verbs.json").read_text())
    votes = []
    for p in paths:
        d = pd.read_csv(p, dtype=str, keep_default_na=False).set_index("id")
        require(
            d.index.is_unique
            and set(d.index) >= set(ids)
            and set(d.label) <= set("EAX"),
            p,
        )
        votes.append(set(d.index[d.label == "E"]))
    for name, accepted in [
        ("lex_a", votes[0]),
        ("lex_b", votes[1]),
        ("consensus", votes[0] & votes[1]),
        ("union", votes[0] | votes[1]),
    ]:
        a[name] = (
            (a.strict == 1)
            | (
                (a.reason == "action_only")
                & a.action_ids.map(
                    lambda s, accepted=accepted: set(s.split("|")) <= accepted
                )
            )
        ).astype(int)
    return a


def prepare():
    a = verdicts(read("episodes"))
    a["population"] = np.where(a.actor.str.startswith("qwen/"), "Qwen", "other")
    a["no_error"] = (a.errors == 0).astype(int)
    a["visible"] = (a.hints > 0).astype(int)
    a["no_extra_write"] = (a.extra_write == 0).astype(int)
    a["state_and_writes"] = a.state * a.ordered
    a["immutable_history"] = (
        (a.strict == 1)
        | (
            (a.family == "source-search")
            & (a.without_proof == 1)
            & (a.history_proof == 1)
        )
    ).astype(int)
    for k, n, d in [
        ("error_rate", "errors", "tools"),
        ("repeat_rate", "repeat", "tools"),
        ("write_recall", "write_match", "required_writes"),
        ("read_recall", "read_match", "required_reads"),
        ("agreement", "next_match", "next_eligible"),
        ("visibility", "hints", "lookups"),
    ]:
        a[k] = a[n] / a[d].replace(0, np.nan)
    a["progress"] = (a.first_ok + a.second_ok) / 2
    a["useful_floor"] = (a.read_match + a.write_match) / a.tools.replace(0, np.nan)
    a["success_per_10_calls"] = 10 * a.strict / a.calls.replace(0, np.nan)
    valid = a.groupby(KEY).local_clean.transform("min")
    a["balanced_local"] = valid
    a["balanced_complete"] = valid * a.groupby(KEY).complete.transform("min")
    require((a.groupby(KEY).condition.nunique() == 4).all(), "pair keys")
    require(
        a.coverage.between(0, 1).all() and (a.hints <= a.lookups).all(),
        "invalid coverage",
    )
    return a


def compare(a):
    prefixes = json.loads((OUT / "prefixes.json").read_text())
    base = a[a.condition == ARMS[0]].set_index(KEY)
    pairs = []
    for r in a[a.condition != ARMS[0]].itertuples():
        b = base.loc[(r.actor, r.harness, r.case_id)]
        t = prefixes[r.uid]
        s = prefixes[b.uid]
        h = t["hint_at"]
        relation = (
            "silent"
            if h is None
            else "aligned"
            if t["prefix"][:h] == s["prefix"][:h]
            else "different"
        )
        pairs.append(
            {
                "uid": r.uid,
                "baseline": b.uid,
                "actor": r.actor,
                "harness": r.harness,
                "family": r.family,
                "case_id": r.case_id,
                "population": r.population,
                "condition": r.condition,
                "control": b.strict,
                "advised": r.strict,
                "delta": r.strict - b.strict,
                "failed_side": r.reason
                if b.strict and not r.strict
                else b.reason
                if r.strict and not b.strict
                else "",
                "prefix": relation,
                "length": np.sign(r.calls - b.calls),
                "calls_delta": r.calls - b.calls,
                "coverage_delta": r.coverage - b.coverage,
                "error_delta": r.errors - b.errors,
                "match": r.next_match > 0,
            }
        )
    return pd.DataFrame(pairs)


def effect_tables(a, p):
    groups = [
        [],
        ["actor"],
        ["harness"],
        ["family"],
        ["population"],
        ["actor", "harness"],
        ["population", "family"],
        ["population", "harness"],
        ["case_id"],
    ]
    allrows = []
    for keys in groups:
        for vals, g in p.groupby(["condition"] + keys):
            ci = (
                interval(g.set_index("family").delta)
                if len(keys) <= 1
                and (not keys or keys[0] in ["actor", "harness", "population"])
                else [None, None]
            )
            allrows.append(
                {
                    "group": "+".join(keys) or "all",
                    "level": " / ".join(vals[1:]) or "all",
                    "condition": vals[0],
                    "n": len(g),
                    "control": g.control.sum(),
                    "passes": g.advised.sum(),
                    "win": (g.delta == 1).sum(),
                    "loss": (g.delta == -1).sum(),
                    "both": (g.control * g.advised).sum(),
                    "neither": ((g.control + g.advised) == 0).sum(),
                    "delta_pp": 100 * g.delta.mean(),
                    "low": ci[0],
                    "high": ci[1],
                    "shorter": (g.length < 0).sum(),
                    "same": (g.length == 0).sum(),
                    "longer": (g.length > 0).sum(),
                    "calls_delta": g.calls_delta.mean(),
                }
            )
    save(pd.DataFrame(allrows), "effects")
    for keys, name in [
        (["condition", "population", "prefix"], "prefix"),
        (["condition", "population", "failed_side"], "reversals"),
    ]:
        g = p if name == "prefix" else p[p.delta != 0]
        save(
            g.groupby(keys)
            .delta.agg(
                n="size",
                win=lambda v: (v == 1).sum(),
                loss=lambda v: (v == -1).sum(),
                net="sum",
            )
            .reset_index(),
            name,
        )
    rows = []
    for family in sorted(a.family.unique()):
        for c, g in p[p.family != family].groupby("condition"):
            rows.append(
                {"excluded": family, "condition": c, "delta_pp": 100 * g.delta.mean()}
            )
    save(pd.DataFrame(rows), "leave_one_family_out")


def timings(a):
    local = read("local_seconds")
    rows = []
    for c in ARMS:
        g = a[a.condition == c]
        s = local[local.condition == c].seconds
        z = {
            "condition": c,
            "n": len(s),
            "local_mean": s.mean(),
            "median": s.median(),
            "p95": s.quantile(0.95),
            "local_w05": win(s) if len(s) else np.nan,
        }
        for k in [
            "calls",
            "tools",
            "lookups",
            "tcin_w05",
            "actor_w05",
            "serial_raw",
            "serial_w01",
            "serial_w05",
            "serial_w10",
            "standard_s",
        ]:
            z[k] = g[k].mean()
        for col in ["balanced_local", "balanced_complete"]:
            t = g[g[col] == 1].observed_s
            z.update(
                {
                    col + "_n": len(t),
                    col + "_median": t.median(),
                    col + "_p95": t.quantile(0.95),
                    col + "_mean": t.mean(),
                    col + "_w05": win(t),
                }
            )
        rows.append(z)
    save(pd.DataFrame(rows), "timing")


def main():
    a = prepare()
    p = compare(a)
    a["all_complete"] = a.groupby(KEY).complete.transform("min")
    complete = a[a.all_complete == 1]
    save(
        complete.groupby("condition")
        .agg(
            n=("uid", "size"),
            passes=("strict", "sum"),
            success=("strict", "mean"),
            cases=("case_id", "nunique"),
        )
        .reset_index(),
        "common_completed",
    )
    save(
        complete.groupby(["condition", "population"])
        .agg(n=("uid", "size"), passes=("strict", "sum"), success=("strict", "mean"))
        .reset_index(),
        "common_completed_population",
    )
    save(a, "scored", OUT)
    save(p, "paired", OUT)
    timings(a)
    effect_tables(a, p)
    metrics = [k for k in a.select_dtypes("number") if k != "block"]
    for cols, name in [
        (["condition"], "overview"),
        (["population", "condition"], "populations"),
        (["actor", "condition"], "actors"),
        (["harness", "condition"], "harnesses"),
        (["family", "condition"], "families"),
        (["actor", "harness", "condition"], "cells"),
        (["population", "family", "condition"], "mechanisms"),
    ]:
        save(a.groupby(cols)[metrics].mean().reset_index(), name)
    save(a.groupby(["condition", "reason"]).size().reset_index(name="n"), "failures")
    t = read("tools").merge(
        a[["uid", "condition", "population", "family"]],
        on="uid",
        validate="many_to_one",
    )
    save(t.groupby(["condition", "role"]).size().reset_index(name="n"), "roles")
    save(
        t[t.visible == 1]
        .groupby(["condition", "strategy", "suggested"])
        .size()
        .reset_index(name="n"),
        "advice",
    )
    save(
        t[t.error != ""]
        .groupby(["condition", "name", "error"])
        .size()
        .reset_index(name="n"),
        "tool_errors",
        OUT,
    )
    u = read("turns").merge(
        a[["uid", "condition", "family"]], on="uid", validate="many_to_one"
    )
    save(
        u.groupby(["condition", "turn", "status", "format"])
        .size()
        .reset_index(name="n"),
        "turns",
    )
    print(read("effects", TAB).head(3).to_string(index=False))


if __name__ == "__main__":
    main()
