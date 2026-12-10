"""Audit masked comparisons and release one joinable row per final episode."""

import json

import numpy as np
import pandas as pd

from .analysis import ANN, ARMS, OUT, interval, read, require, save


def agreement(left, right):
    """Unweighted Cohen agreement, including ties and explicit uncertainty."""
    a = np.asarray(left)
    b = np.asarray(right)
    require(a.shape == b.shape and a.ndim == 1 and len(a) > 0, "paired ratings")
    observed = (a == b).mean()
    chance = sum((a == v).mean() * (b == v).mean() for v in set(a) | set(b))
    return {
        "n": len(a),
        "same": int((a == b).sum()),
        "agreement": observed,
        "kappa": (observed - chance) / (1 - chance) if chance < 1 else None,
    }


def read_votes(name):
    d = pd.read_csv(ANN / f"{name}.csv", dtype=str, keep_default_na=False).set_index(
        "id"
    )
    require(d.index.is_unique, name)
    return d


def winner(choice, right):
    """Decode orientation only after annotation."""
    if choice in ("T", "U"):
        return choice
    return "advised" if (choice == "R") == bool(right) else "control"


def main():
    a = read("scored")
    p = read("paired")
    links = read("links").set_index("id")
    va, vb = map(read_votes, ["verbs_a", "verbs_b"])
    verbs = json.loads((OUT / "verbs.json").read_text())
    require(set(va.index) == set(vb.index) == set(verbs), "dictionary coverage")
    v = pd.DataFrame.from_dict(
        verbs, orient="index", columns=["expected", "returned"]
    ).rename_axis("id")
    v["a"] = va.label
    v["b"] = vb.label
    save(v.reset_index(), "dictionary", ANN)
    rows = [
        dict(sample="verbs", **agreement(v.a, v.b)),
        dict(sample="accept", **agreement(v.a == "E", v.b == "E")),
    ]
    l, r = map(read_votes, ["pairs_a", "pairs_b"])
    require(set(l.index) == set(links.index), "missing main vote")
    require(
        set(r.index)
        == {
            json.loads(line)["id"]
            for line in (OUT / "blind_check.jsonl").read_text().splitlines()
        },
        "missing second vote",
    )
    for vote in (l, r):
        require(
            set(vote.choice) <= set("LRTU")
            and set(vote.review) <= {"direct", "rule"}
            and vote.note.str.strip().ne("").all(),
            "invalid rating",
        )
    keys = [
        "invoice-audit-02",
        "invoice-audit-04",
        "source-search-04",
        "source-search-05",
        "calendar-book-04",
    ]
    meta = a.set_index("uid")
    links["case_id"] = links.treated.map(meta.case_id)
    links["condition"] = links.treated.map(meta.condition)
    links["population"] = links.treated.map(meta.population)
    links["delta"] = links.treated.map(p.set_index("uid").delta)
    links["gold_family_example"] = links.case_id.isin(keys).astype(int)
    for name, vote in [("a", l), ("b", r)]:
        links[name] = [
            winner(vote.loc[i, "choice"], side) if i in vote.index else ""
            for i, side in links.right_treated.items()
        ]
        links["method_" + name] = vote.review
        links["reason_" + name] = vote.reason
    save(links.reset_index(), "review_index", ANN)
    for name, g in [
        ("pairs", links.loc[r.index]),
        ("outside_examples", links.loc[r.index].query("gold_family_example==0")),
        (
            "both_direct",
            links.loc[r.index].query("method_a=='direct' and method_b=='direct'"),
        ),
    ]:
        if len(g):
            rows.append(
                dict(
                    sample=name,
                    **agreement(l.loc[g.index, "choice"], r.loc[g.index, "choice"]),
                )
            )
    print(save(pd.DataFrame(rows), "agreement"))
    for cols, name in [
        (["condition", "delta"], "preferences"),
        (["condition", "population", "delta"], "preferences_by_actor_group"),
        (["condition", "reason_a"], "preference_reasons"),
    ]:
        save(
            links.groupby(cols + ["a"]).size().unstack(fill_value=0).reset_index(), name
        )
    eligible = set(a[a.all_complete == 1].uid)
    rows = []
    for arm in ARMS[1:]:
        g = p[(p.condition == arm) & p.uid.isin(eligible)]
        lo, hi = interval(g.set_index("family").delta)
        rows.append(
            {
                "condition": arm,
                "n": len(g),
                "win": (g.delta == 1).sum(),
                "loss": (g.delta == -1).sum(),
                "delta_pp": 100 * g.delta.mean(),
                "low": lo,
                "high": hi,
            }
        )
    save(pd.DataFrame(rows), "common_completed_effects")
    # Public metrics contain only synthetic benchmark keys and numerical results.
    save(a.drop(columns=["observed_s"]), "episode_metrics")
    save(p, "pair_metrics")
    turns = read("turns")
    save(turns.drop(columns=["observed_s", "advisor_wait_s"]), "turn_metrics")
    tools = read("tools")
    tools["error"] = tools.error.ne("").astype(int)
    tools["ordinal"] = tools.groupby(["uid", "turn"]).cumcount() + 1
    save(
        tools[["uid", "turn", "step", "ordinal", "role", "error", "repeat", "visible"]],
        "tool_metrics",
    )
    save(
        read("retry_scores", OUT.parent)
        if not (OUT / "retry_scores.csv").exists()
        else read("retry_scores"),
        "repeat_metrics",
    )
    print(links.groupby(["condition", "delta", "a"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
