"""Plot the precomputed paired success differences from a complete Variant A prefix."""

import argparse
import itertools
import json
import math
from pathlib import Path

ACTORS = {
    "qwen/qwen3-14b": "Qwen3 14B",
    "qwen/qwen3-32b": "Qwen3 32B",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "openai/gpt-6-luna": "GPT-6 Luna",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
}
HARNESSES = {"native": "Native", "langgraph": "LangGraph", "codex-cli": "Codex CLI"}
ADVISORS = {"harrier-0.6b": "Harrier 0.6B", "qwen3-8b": "Qwen3 8B"}
COLORS = ("#006788", "#ba542b")
MARKERS = ("o", "s")
NO_DATA = "Нет данных для эффекта."


def _lookup(report, field, arms):
    rows = report[field]
    lookup = {(r["actor"], r["harness"], r["condition"]): r for r in rows}
    keys = set(itertools.product(ACTORS, HARNESSES, arms))
    if len(lookup) != len(rows) or set(lookup) != keys:
        raise ValueError(f"Incomplete or duplicated {field} in the registered matrix")
    return lookup


def _validate(report):
    """Reject partial, inconsistent or non-finite values in a purported complete prefix."""
    n = report["paired_cases_per_contrast"]
    prefix = report["complete_prefix_blocks"]
    if (
        report["quality_status"] != "available"
        or type(n) is not int
        or n < 1
        or prefix < 1
    ):
        raise ValueError("Invalid quality coverage")
    blocks = report["blocks"][:prefix]
    if (
        len(blocks) != prefix
        or not all(b["complete"] for b in blocks)
        or n != sum(len(b["registered_cases"]) for b in blocks)
    ):
        raise ValueError("The included cases do not match the complete block prefix")
    contrasts = _lookup(report, "contrasts", ADVISORS)
    if sum(r["primary"] is True for r in contrasts.values()) != 1:
        raise ValueError("The report must identify exactly one primary contrast")
    cells = _lookup(report, "cells", ["silence", *ADVISORS])
    for (actor, harness, arm), r in contrasts.items():
        numbers = [
            r[k]
            for k in (
                "paired",
                "control_passed",
                "treatment_passed",
                "rescued",
                "harmed",
                "tied",
            )
        ]
        if (
            r["control"] != "silence"
            or r["paired"] != n
            or any(type(v) is not int or not 0 <= v <= n for v in numbers)
        ):
            raise ValueError("Invalid count in a registered paired contrast")
        rescue = r["rescued"] - r["harmed"]
        if (
            rescue != r["treatment_passed"] - r["control_passed"]
            or sum(numbers[3:]) != n
            or not math.isclose(rescue / n, r["delta"], abs_tol=1e-10)
        ):
            raise ValueError("Discordances disagree with the reported effect")
        ci = r["family_ci95"]
        if not isinstance(ci, list) or len(ci) != 2 or not -1 <= ci[0] <= ci[1] <= 1:
            raise ValueError(
                "The full-block report lacks a finite family-cluster interval"
            )
        controls = {contrasts[actor, harness, c]["control_passed"] for c in ADVISORS}
        if len(controls) != 1 or any(
            cells[actor, harness, c]["prefix_observed"]["recorded_episodes"] != n
            for c in ("silence", arm)
        ):
            raise ValueError("Coverage or common-control mismatch")
    return contrasts, cells


def _timings(report):
    """Keep per-state service times separate from episode scheduling intervals."""
    scheduling = report.get("prefix_observed", {}).get("scheduling")
    if not scheduling:
        return []
    rows = [
        "",
        "## Время расчёта и ожидания в завершённых блоках",
        "",
        "| Наблюдение | Число измерений | p50, с | p95, с |",
        "| --- | ---: | ---: | ---: |",
    ]

    def add(label, stats):
        if stats and stats["n"]:
            rows.append(
                f"| {label} | {stats['n']} | {stats['p50']:.3f} | {stats['p95']:.3f} |"
            )

    for platform, group in sorted(
        scheduling.get("state_origins_by_platform", {}).items()
    ):
        for field, label in (
            ("enqueue_to_claim_seconds", "До начала обработки"),
            ("predictor_seconds", "Расчёт TCIN"),
            ("enqueue_to_visible_seconds", "От постановки до доступности результата"),
        ):
            add(f"{platform.upper()} · {label}", group.get(field))
    for field, label in (
        ("wave_active_episode_seconds", "Работа исполнителя за эпизод"),
        ("closed_park_episode_seconds", "Суммарная пауза до возобновления эпизода"),
        ("wave_active_plus_park_episode_seconds", "Работа и паузы за эпизод"),
    ):
        add(label, scheduling.get(field))
    rows.extend(
        [
            "",
            (
                "Для устройства единицей наблюдения служит уникальное состояние. "
                "Для диспетчера учитываются эпизоды с соответствующими измерениями. "
                "В паузы входит ожидание возобновления работы. Некоторые состояния перешли "
                "из очереди Kaggle на Mac. Время ожидания зависит от расписания и переноса. "
                "Интервалы пересекаются, поэтому складывать строки нельзя."
            ),
        ]
    )
    return rows


def _table(report, contrasts, cells):
    n = report["paired_cases_per_contrast"]
    parts = [
        "# Успешность, стоимость и время выполнения",
        "",
        (
            f"Общий префикс включает {report['complete_prefix_blocks']} блоков. В каждой ячейке сопоставлены {n} эпизодов. "
            "Столбцы содержат тройки значений в порядке без TCIN / Harrier 0.6B / Qwen3 8B."
        ),
        "",
        "| Актор | Среда | Успех, % | Подтверждённый расход, USD/эпизод | Сохранённый запуск хода p50, с |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    notes = []
    for actor, harness in itertools.product(ACTORS, HARNESSES):
        arms = ["silence", *ADVISORS]
        cs = [contrasts[actor, harness, k] for k in ADVISORS]
        passed = [cs[0]["control_passed"], *[c["treatment_passed"] for c in cs]]
        quality = [f"{100 * k / n:.1f}" for k in passed]
        costs = []
        times = []
        for arm in arms:
            rec = cells[actor, harness, arm]
            billing = rec["prefix_billing"]
            timing = rec["prefix_observed"]["turn_wall_seconds"]
            count = timing["n"]
            times.append(
                f"{timing['p50']:.2f} ({count})"
                if count and timing["p50"] is not None
                else "н/д"
            )
            if not report["ledger_present"] or not billing["dispatched_requests"]:
                costs.append("н/д")
                continue
            cost = billing["incurred_usd"]
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("Invalid confirmed prefix charge")
            value = f"{cost / n:.6f}"
            reserve = billing["reserved_unsettled_usd"]
            if reserve:
                value += "*"
                notes.append(
                    f"{ACTORS[actor]}, {HARNESSES[harness]}, {ADVISORS.get(arm, 'без TCIN')}: USD {reserve:.6f}."
                )
            costs.append(value)
        parts.append(
            "| "
            + " | ".join(
                (
                    ACTORS[actor],
                    HARNESSES[harness],
                    " / ".join(quality),
                    " / ".join(costs),
                    " / ".join(times),
                )
            )
            + " |"
        )
    parts.extend(
        [
            "",
            (
                "Успех означает выполнение обоих заданий диалога по зафиксированному оценщику. "
                "Расход взят из платёжного журнала для эпизодов этого префикса и включает все физические попытки, относящиеся к ним. "
                "Медиана времени берётся по полю `elapsed_seconds` сохранённых запусков хода. "
                "При возобновлении эпизода это поле может пропускать предыдущие попытки и паузы. "
                "В скобках указано число ходов с измерением. Обозначение н/д означает отсутствие измерения."
            ),
        ]
    )
    if notes:
        parts.extend(
            [
                "",
                "\u002a Для этих ячеек в журнале дополнительно зарезервированы суммы с неустановленным расходом для всего префикса.",
                "",
                *["- " + v for v in notes],
            ]
        )
    parts.extend(_timings(report))
    return "\n".join(parts) + "\n"


def _figure(report, contrasts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.75), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.18, right=0.975, bottom=0.225, top=0.75, wspace=0.10)
    fig.suptitle(
        "Влияние TCIN на успешность двухходовых задач",
        x=0.046,
        y=0.965,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.046,
        0.888,
        f"Завершено {report['complete_prefix_blocks']} из {report['registered_blocks']} общих блоков. "
        f"Каждое сравнение включает {report['paired_cases_per_contrast']} пар задач.",
        fontsize=10,
        color="#394652",
    )
    highest = max(
        abs(value * 100)
        for c in contrasts.values()
        for value in [*c["family_ci95"], c["delta"]]
    )
    limit = max(5, math.ceil(highest / 5) * 5)
    for axis, (harness, label) in zip(axes, HARNESSES.items(), strict=True):
        axis.set_title(label, fontsize=12, fontweight="bold", pad=13)
        for i in range(len(ACTORS)):
            if i % 2 == 0:
                axis.axhspan(i - 0.47, i + 0.47, color="#eff3f5", zorder=0)
        axis.axvline(0, color="#505c63", lw=1, ls=(0, (3, 3)), zorder=1)
        for i, actor in enumerate(ACTORS):
            for j, arm in enumerate(ADVISORS):
                r = contrasts[actor, harness, arm]
                y = i + (-0.155, 0.155)[j]
                low, high = [100 * v for v in r["family_ci95"]]
                center = r["delta"] * 100
                axis.hlines(y, low, high, color=COLORS[j], lw=2, zorder=2)
                axis.vlines(
                    [low, high], y - 0.050, y + 0.050, color=COLORS[j], lw=1.1, zorder=2
                )
                axis.plot(
                    center,
                    y,
                    marker="*" if r["primary"] else MARKERS[j],
                    markersize=13 if r["primary"] else 5.6,
                    lw=0,
                    color=COLORS[j],
                    markeredgecolor="#162c3a" if r["primary"] else "white",
                    markeredgewidth=0.65,
                    zorder=3,
                )
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#bac5ca")
        axis.tick_params(axis="both", length=0, labelsize=9.7, pad=7)
        axis.set_xlim(-limit * 1.10, limit * 1.10)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True, integer=True))
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda x, pos: f"{x:+g}".replace("-", "−") if x else "0")
        )
        axis.set_ylim(len(ACTORS) - 0.48, -0.48)
    axes[0].set_yticks(range(len(ACTORS)), labels=ACTORS.values())
    fig.text(
        0.575,
        0.116,
        "Разница успешности относительно режима без TCIN, п.п.",
        ha="center",
        fontsize=10.4,
    )
    handles = [
        Line2D([], [], color=color, marker=marker, lw=1.8, markersize=6, label=label)
        for color, marker, label in zip(COLORS, MARKERS, ADVISORS.values(), strict=True)
    ]
    handles.append(
        Line2D(
            [],
            [],
            color="#28333c",
            marker="*",
            lw=0,
            markersize=11,
            label="Основной контраст",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.017),
        frameon=False,
        ncol=3,
        fontsize=9.5,
    )
    fig.text(
        0.046,
        0.825,
        "Отрезки показывают 95% интервалы парного бутстрэпа по семействам задач.",
        color="#394652",
        fontsize=9.6,
    )
    return fig


def render(report, output):
    """Write matched publication assets; zero common blocks produce no figure or table."""
    if report["complete_prefix_blocks"] == 0:
        return []
    contrasts, cells = _validate(report)
    table = _table(report, contrasts, cells)
    output = Path(output)
    if output.suffix.lower() in {".png", ".svg"}:
        images = [output]
        table_path = output.with_suffix(".md")
    else:
        images = [output / "variant-a-effects.png", output / "variant-a-effects.svg"]
        table_path = output / "variant-a-table.md"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    fig = _figure(report, contrasts)
    import matplotlib.pyplot as plt

    try:
        for path in images:
            fig.savefig(
                path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.18
            )
    finally:
        plt.close(fig)
    table_path.write_text(table, encoding="utf-8")
    return [*images, table_path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", required=True, type=Path, help="Independent report JSON."
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Directory for PNG, SVG and table, or a .png or .svg filename.",
    )
    args = parser.parse_args()
    outputs = render(json.loads(args.report.read_bytes()), args.output)
    print("\n".join(str(p) for p in outputs) if outputs else NO_DATA)


if __name__ == "__main__":
    main()
