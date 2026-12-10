"""Show how paired differences depend on the evaluation definition."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import ARMS, DOC, LABEL, TAB, read
from .figures import C, finish


def main():
    """Place the single-attempt, final, content and matched-completion estimates together."""
    frozen = read("effects", DOC / "frozen/tables").query("group=='all'")
    final = read("effects", TAB).query("group=='all'")
    semantic = read("content_summary", TAB).rename(
        columns={"low_pp": "low", "high_pp": "high"}
    )
    common = read("common_completed_effects", TAB)
    labels = ["Первая попытка", "Итоговая выборка", "По содержанию", "Все 4 завершены"]
    fig, ax = plt.subplots(figsize=(10, 5.3))
    for j, c in enumerate(ARMS[1:]):
        for i, d in enumerate([frozen, final, semantic, common]):
            row = d.set_index("condition").loc[c]
            x, lo, hi = map(float, [row.delta_pp, row.low, row.high])
            y = i + (j - 1) * 0.22
            ax.plot([lo, hi], [y, y], color=C[j + 1], lw=2)
            ax.scatter(x, y, s=47, color=C[j + 1], label=LABEL[c] if i == 0 else None)
    ax.axvline(0, color="#687683", ls="--", lw=1)
    ax.set_yticks(range(4), labels)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Разница относительно контроля, п.п. с интервалом по семействам задач"
    )
    ax.set_title("Зависимость оценки от критерия успеха и состава сравнения")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    finish(fig, "sensitivity")


if __name__ == "__main__":
    main()
