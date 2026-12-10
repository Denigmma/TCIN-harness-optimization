"""Visualize practical judgments without extrapolating beyond discordant pairs."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import ARMS, LABEL, TAB, read
from .figures import finish


def main():
    """Split strict wins and losses according to the masked practical review."""
    votes = read("preferences", TAB)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, delta, title in zip(
        axes, [1, -1], ["Строгий выигрыш TCIN", "Строгая потеря TCIN"], strict=True
    ):
        data = votes[votes.delta == delta].set_index("condition").loc[ARMS[1:]]
        key = "advised" if delta > 0 else "control"
        for j, (_, r) in enumerate(data.iterrows()):
            n = r[key]
            tie = r["T"]
            ax.barh(j, n, color="#117e73" if delta > 0 else "#bd553c", height=0.6)
            ax.barh(j, tie, left=n, color="#d8e0ea", height=0.6)
            ax.text(
                n / 2, j, str(n), color="white", ha="center", va="center", weight="bold"
            )
            ax.text(n + tie / 2, j, str(tie), ha="center", va="center", weight="bold")
        ax.set_yticks(np.arange(3), [LABEL[k] for k in ARMS[1:]])
        ax.set_xlim(0, 125)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("Число пар")
    fig.suptitle(
        "Цветом показано подтверждённое предпочтение стороны, серым отмечено равенство",
        fontsize=12,
    )
    finish(fig, "preferences")


if __name__ == "__main__":
    main()
