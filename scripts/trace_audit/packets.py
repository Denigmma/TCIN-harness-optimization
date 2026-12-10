"""Generate deterministic, blinded paired review packets with retained linkage kept separately."""

import json
import random

from .extract import ARMS, KEY, OUT, canonical, digest, pd


def main():
    """Cover all discordances and sample both types of tied outcome."""
    rng = random.Random(9217)
    a = pd.read_csv(OUT / "episodes.csv").set_index(KEY + ["condition"])
    cards = json.loads((OUT / "cards.json").read_text())
    cases = json.loads((OUT / "cases.json").read_text())
    links = []
    packets = []
    base = a.xs(ARMS[0], level="condition")
    for arm in ARMS[1:]:
        b = a.xs(arm, level="condition").loc[base.index]
        keep = base.strict != b.strict
        for val in (0, 1):
            ties = base[~keep & (base.strict == val)]
            for _, g in ties.groupby("family"):
                keep.loc[rng.choice(list(g.index))] = True
        for k, r in base[keep].iterrows():
            t = b.loc[k]
            swap = rng.randrange(2)
            pair = [r.uid, t.uid][:: 1 - 2 * swap]
            pid = digest(["pair", *pair])
            links.append(
                {
                    "id": pid,
                    "baseline": r.uid,
                    "treated": t.uid,
                    "right_treated": 1 - swap,
                    "discordant": int(r.strict != t.strict),
                }
            )
            packets.append(
                {
                    "id": pid,
                    "case": k[-1],
                    "L": cards[pair[0]]["turns"],
                    "R": cards[pair[1]]["turns"],
                }
            )
    rng.shuffle(packets)
    for which, seq in [("all", packets), ("check", packets[::5])]:
        (OUT / f"blind_{which}.jsonl").write_text(
            "".join(canonical(p) + "\n" for p in seq)
        )
    pd.DataFrame(links).to_csv(OUT / "links.csv", index=False)
    print(len(links), sum(v["discordant"] for v in links), len(cases))


if __name__ == "__main__":
    main()
