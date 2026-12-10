"""Generate print and screen versions of the study figures from the same tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from .analysis import ACT, ARMS, DOC, HAR, LABEL, TAB, read, save

C = ["#67778a", "#00988a", "#bf792c", "#4661ba"]
P = [
    "#2464a7",
    "#009686",
    "#e59724",
    "#ae5684",
    "#5b6274",
    "#79ac54",
    "#6345ae",
    "#cd5045",
    "#56a6d9",
]
F = [
    "Бронирование зала",
    "Перенос встречи",
    "Правка кода",
    "Черновик",
    "Передача задачи",
    "Счёт",
    "Замена услуги",
    "Заказ услуги",
    "Поиск источника",
    "Остатки",
]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd3da",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.axisbelow": True,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#233346",
        "text.color": "#18283a",
    }
)


def finish(fig, key):
    """Keep a single figure geometry for both export formats."""
    for ext in ["png", "pdf"]:
        fig.savefig(
            DOC / "figures" / f"{key}.{ext}",
            dpi=180,
            bbox_inches="tight",
            metadata={"Creator": "TCIN", "CreationDate": None, "ModDate": None}
            if ext == "pdf"
            else {},
        )
    plt.close(fig)


def heat(ax, array, x, y, title, limit, fmt="+.1f"):
    ax.imshow(array, cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    ax.set_xticks(range(len(x)), x)
    ax.set_yticks(range(len(y)), y)
    ax.tick_params(length=0)
    ax.set_title(title)
    for (i, j), v in np.ndenumerate(array):
        ax.text(
            j,
            i,
            format(v, fmt).replace("-", "−"),
            ha="center",
            va="center",
            color="white" if abs(v) > limit * 0.62 else "#122839",
            fontsize=9,
        )


def main():
    a = read("scored")
    e = read("effects", TAB)
    p = read("paired")
    names = list(LABEL.values())
    actor = sorted(a.actor.unique())
    fig, ax = plt.subplots(figsize=(13, 5))
    v = (
        a.pivot_table(index="condition", columns="actor", values="strict").loc[ARMS]
        * 100
    )
    for j, key in enumerate(actor):
        ax.bar(np.arange(4) + (j - 4) * 0.095, v[key], 0.087, label=ACT[j], color=P[j])
    ax.set_xticks(range(4), names)
    ax.grid(axis="y", alpha=0.2)
    ax.set_ylim(0, 36)
    ax.set_ylabel("Успех на обоих ходах, %")
    ax.set_title("По 320 эпизодов на каждую пару модели агента и режима")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
    finish(fig, "actors")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.1))
    for j, (ax, c) in enumerate(zip(axes, ARMS[1:])):
        z = (
            p[p.condition == c]
            .pivot_table(index="actor", columns="harness", values="delta")
            .values
            * 100
        )
        heat(ax, z, HAR, ACT if not j else [""] * 9, LABEL[c] + ", п.п.", 18)
        ax.tick_params(axis="x", labelrotation=25)
    finish(fig, "harness")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    for i, group in enumerate(["Qwen", "other"]):
        z = (
            p[p.population == group]
            .pivot_table(index="family", columns="condition", values="delta")
            .values
            * 100
        )
        heat(
            axes[i],
            z,
            names[1:],
            F if not i else [""] * 10,
            [
                "2 агента Qwen, 64 пары на ячейку",
                "Остальные 7 агентов, 224 пары на ячейку",
            ][i],
            35,
        )
    finish(fig, "families")
    fig, ax = plt.subplots(figsize=(9, 5.4))
    g = e[(e.group == "actor") & (e.condition == ARMS[-1])]
    for i, r in enumerate(g.itertuples()):
        ax.plot([float(r.low), float(r.high)], [i, i], lw=2, color=C[3])
        ax.scatter(r.delta_pp, i, color=C[3], s=42)
    ax.set_yticks(range(9), ACT)
    ax.invert_yaxis()
    ax.axvline(0, color="#87929e", ls="--")
    ax.set_xlabel("Изменение доли успехов, п.п.")
    ax.set_title("TCIN 8B относительно контроля. Интервалы по 10 семействам задач")
    finish(fig, "intervals")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for j, c in enumerate(ARMS):
        g = a[a.condition == c].groupby("calls").strict.agg(["mean", "size"])
        x = g.index
        axes[0].step(
            x, 100 * g["size"] / 2880, where="mid", color=C[j], label=names[j], lw=2
        )
        g = g[g["size"] >= 30]
        axes[1].plot(g.index, 100 * g["mean"], ".-", lw=2, color=C[j])
    for ax in axes:
        ax.set_xlabel("Решений агента за эпизод")
        ax.grid(alpha=0.2)
    axes[0].set_title("Доля эпизодов данной длины, %")
    axes[0].legend(frameon=False)
    axes[1].set_title("Успех при данной длине, % (n ≥ 30)")
    finish(fig, "length")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for j, c in enumerate(ARMS[1:]):
        z = (
            p[p.condition == c]
            .calls_delta.clip(-6, 6)
            .value_counts()
            .reindex(range(-6, 7), fill_value=0)
        )
        ax.bar(
            z.index + (j - 1) * 0.26, z / 28.8, 0.24, color=C[j + 1], label=names[j + 1]
        )
    ax.set_xticks(range(-6, 7), ["≤−6", *map(str, range(-5, 6)), "≥6"])
    ax.set_xlabel("Разница числа решений за эпизод")
    ax.set_ylabel("Доля пар, %")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_title("В одних и тех же сценариях длина меняется в обе стороны")
    finish(fig, "histogram")
    cols = [
        "strict",
        "complete",
        "fact_score",
        "coverage",
        "calls",
        "tools",
        "errors",
        "repeat",
        "hints",
        "input_tokens",
    ]
    lab = [
        "Успех",
        "Завершение",
        "Поля",
        "Покрытие",
        "Решения",
        "Вызовы",
        "Ошибки",
        "Повторы",
        "Подсказки",
        "Входные токены",
    ]
    v = a[cols].corr("spearman")
    save(v.reset_index(), "spearman")
    fig, ax = plt.subplots(figsize=(10, 7))
    heat(
        ax,
        v.values,
        lab,
        lab,
        "Ранговая корреляция Спирмена по 11 520 эпизодам",
        1,
        ".2f",
    )
    ax.tick_params(axis="x", labelrotation=47)
    finish(fig, "correlation")
    t = read("timing", TAB)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, c in enumerate(ARMS):
        axes[0].barh(j, t.standard_s[j] - t.tcin_w05[j], color="#bac7d6")
        axes[0].barh(j, t.tcin_w05[j], left=t.standard_s[j] - t.tcin_w05[j], color=C[j])
        axes[0].text(t.standard_s[j] + 0.5, j, f"{t.standard_s[j]:.2f}", va="center")
        if j:
            w = read("local_seconds")
            w = w[w.condition == c].seconds
            axes[1].plot(
                np.sort(w),
                np.arange(1, len(w) + 1) / len(w),
                color=C[j],
                label=names[j],
                lw=2,
            )
    axes[0].set_yticks(range(4), names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 50)
    axes[0].set_title("Оценка на эпизод, с")
    axes[0].set_xlabel("Серым показано время решений агента")
    axes[1].set_xlim(0, 1.15)
    axes[1].set_title("Доля предсказаний за время ≤ t")
    axes[1].set_xlabel("Время предиктора t, с")
    axes[1].legend(frameon=False, loc="lower right")
    finish(fig, "timing")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    metrics = [
        "strict",
        "four_verbs",
        "without_action",
        "without_proof",
        "state",
        "complete",
    ]
    if "consensus" in a:
        metrics.insert(2, "consensus")
    captions = {
        "strict": "Строго",
        "four_verbs": "4 глагола",
        "consensus": "Словарь",
        "without_action": "Без action",
        "without_proof": "Без условия\nчтения",
        "state": "Состояние",
        "complete": "Завершение",
    }
    for j, c in enumerate(ARMS):
        ax.bar(
            np.arange(len(metrics)) + (j - 1.5) * 0.2,
            100 * a[a.condition == c][metrics].mean(),
            0.18,
            color=C[j],
            label=names[j],
        )
    ax.set_xticks(range(len(metrics)), [captions[k] for k in metrics])
    ax.legend(frameon=False, ncol=2)
    ax.set_ylabel("Доля эпизодов, %")
    ax.set_title("Чувствительность к критерию и отдельные компоненты проверки")
    ax.grid(axis="y", alpha=0.2)
    finish(fig, "criteria")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, group in enumerate(["Qwen", "other"]):
        g = p[(p.population == group) & (p.condition == ARMS[-1])]
        for j, k in enumerate(["aligned", "different", "silent"]):
            v = g[g.prefix == k].delta
            axes[i].barh(j, -(v == -1).sum(), color="#c46247")
            axes[i].barh(j, (v == 1).sum(), color="#138678")
            for n in [-(v == -1).sum(), (v == 1).sum()]:
                if n:
                    axes[i].text(
                        n + np.sign(n) * 2,
                        j,
                        str(abs(n)),
                        ha="left" if n > 0 else "right",
                        va="center",
                    )
        axes[i].set_xlim(-50, 50)
        axes[i].axvline(0, color="#88939d", lw=0.8)
        axes[i].set_yticks(
            range(3), ["Совпали", "Разошлись", "Без подсказки"] if i == 0 else [""] * 3
        )
        axes[i].invert_yaxis()
        axes[i].set_title(["Агенты Qwen", "Остальные агенты"][i])
        axes[i].set_xlabel("Потери слева, выигрыши справа (эпизоды)")
    finish(fig, "prefix")


if __name__ == "__main__":
    main()
