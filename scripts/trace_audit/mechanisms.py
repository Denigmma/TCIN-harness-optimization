"""Check whether aligned next decisions match advice, and quantify family-level sensitivity."""

import json

import pandas as pd

from .analysis import ARMS, OUT, interval, read, save


def follows(prefix, start, target):
    """Treat a missing next decision on the same turn as a non-match."""
    ev = prefix["events"]
    return int(
        start < len(ev)
        and ev[start][0] == ev[start - 1][0]
        and ev[start][1] == "decision"
        and target in ev[start][2]
    )


def main():
    a = read("scored").set_index("uid")
    p = read("paired")
    paths = json.loads((OUT / "prefixes.json").read_text())
    matches = []
    for r in p[p.prefix == "aligned"].itertuples():
        t = paths[r.uid]
        b = paths[r.baseline]
        h = t["hint_at"]
        target = t["target"]
        if not target or target == "NO_TOOL":
            continue
        matches.append(
            {
                "condition": r.condition,
                "population": r.population,
                "family": r.family,
                "target": target,
                "uid": r.uid,
                "baseline": r.baseline,
                "control": follows(b, h, target),
                "advised": follows(t, h, target),
                "win": int(r.delta > 0),
                "loss": int(r.delta < 0),
            }
        )
    m = save(pd.DataFrame(matches), "aligned_decisions", OUT)
    for groups, name in [
        (["condition", "population"], "first_match"),
        (["condition", "population", "target"], "first_target"),
    ]:
        save(
            m.groupby(groups)
            .agg(
                n=("uid", "size"),
                control=("control", "sum"),
                advised=("advised", "sum"),
                win=("win", "sum"),
                loss=("loss", "sum"),
            )
            .reset_index(),
            name,
        )
    rows = []
    for c in ARMS[1:]:
        g = p[p.condition == c]
        effects = g.groupby(["family", "population"]).delta.mean().unstack()
        interaction = effects.Qwen - effects.other
        lo, hi = interval(interaction)
        rows.append(
            {
                "condition": c,
                "interaction_pp": 100 * interaction.mean(),
                "low": lo,
                "high": hi,
            }
        )
    save(pd.DataFrame(rows), "interaction")
    rows = []
    for c in ARMS[1:]:
        g = p[p.condition == c]
        for name, z in [
            ("all", g),
            ("Qwen", g[g.population == "Qwen"]),
            ("other", g[g.population == "other"]),
        ]:
            for key in [
                "strict",
                "complete",
                "state",
                "ordered",
                "evidence",
                "four_verbs",
                "without_action",
                "without_proof",
                "immutable_history",
                "coverage",
                "fact_score",
                "first_ok",
                "second_ok",
                "consensus",
            ]:
                if key not in a:
                    continue
                ctrl = a.loc[z.baseline, key].to_numpy()
                treated = a.loc[z.uid, key].to_numpy()
                delta = pd.Series(treated - ctrl, index=z.family)
                lo, hi = interval(delta)
                rows.append(
                    {
                        "condition": c,
                        "population": name,
                        "metric": key,
                        "n": len(g) if name == "all" else len(z),
                        "control": ctrl.mean(),
                        "advised": treated.mean(),
                        "delta_pp": 100 * delta.mean(),
                        "low": lo,
                        "high": hi,
                    }
                )
    save(pd.DataFrame(rows), "sensitivity")
    t = read("tools")
    z = t.merge(
        a[["condition", "family", "population"]], left_on="uid", right_index=True
    )
    save(
        z[z.visible == 1]
        .groupby(["condition", "strategy"])
        .size()
        .reset_index(name="n"),
        "strategies",
    )
    save(
        z.groupby(["condition", "family"])
        .agg(
            n=("uid", "size"),
            errors=("error", lambda v: (v != "").sum()),
            repeat=("repeat", "sum"),
            visible=("visible", "sum"),
        )
        .reset_index(),
        "by_task_tools",
    )
    # Never label every auxiliary lookup as an error. Report observable evidence separately.
    counts = a.groupby(["condition", "population"])[
        [
            "tools",
            "calls",
            "errors",
            "repeat",
            "read_match",
            "write_match",
            "required_reads",
            "required_writes",
            "extra_write",
            "same_tool_recovery",
            "next_eligible",
            "next_match",
            "hints",
            "lookups",
        ]
    ].sum()
    save(counts.reset_index(), "action_counts")


if __name__ == "__main__":
    main()
