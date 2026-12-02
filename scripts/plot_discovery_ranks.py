"""Replot verified per-state 8B ranks on the two original external discovery panels."""

import argparse
import collections
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "testing/bench/results"
STATES = RESULTS / "ranker-diagnosis-v1/states.jsonl"
STATE_SHA = "f9541e72be165fe9425b8236e5819be2ee4e10c0074e2bf5c4fc50155df50a9b"
METHODS = {
    "original_cosine": ("Косинус до LoRA", "#006557", "-", "o"),
    "adapted_cosine": ("Косинус после LoRA", "#4F6DB5", "-", "s"),
    "head": ("Голова TCIN", "#BC5017", "-", "D"),
    "head_zero_context": (
        "Та же голова, нулевой контекст",
        "#333741",
        (0, (3, 3)),
        "x",
    ),
}


def records(file):
    """Read archived predictions without importing project model code."""
    return [json.loads(line) for line in file.read_bytes().splitlines()]


def read_sources():
    """Verify matched IDs, reference sets, candidate widths and independent replay ranks."""
    if hashlib.sha256(STATES.read_bytes()).hexdigest() != STATE_SHA:
        raise ValueError("The archived discovery diagnostic changed")
    raw = records(STATES)
    cosine = {
        r["id"]: r for r in records(RESULTS / "qwen-representation-v1/ranks.jsonl")
    }
    head = {r["id"]: r for r in records(RESULTS / "qwen-capacity-v1/qwen3-8b.jsonl")}
    panels = {}
    for source, expected in (("API-Bank", 24), ("ToolACE", 35)):
        rows = [r for r in raw if r["source"] == source and r["gold"]]
        ids = {r["id"] for r in rows}
        if (
            len(rows) != len(ids)
            or len(ids) != expected
            or ids
            != {k for k, r in head.items() if r["source"] == source and r["gold"]}
        ):
            raise ValueError(f"Unmatched discovery states in {source}")
        for r in rows:
            a, b = cosine[r["id"]], head[r["id"]]
            if not (a["gold"] == b["gold"] == r["gold"] and len(r["gold"]) == 1):
                raise ValueError("References differ across computations")
            if not (
                set(a["original"]["scores"]) == set(a["adapted"]["scores"])
                and len(a["original"]["scores"])
                == b["catalogue_size"]
                == r["catalogue_size"]
            ):
                raise ValueError("Catalogue sizes or original candidate names disagree")
            for method, ref in [
                ("original_cosine", a["original"]),
                ("adapted_cosine", a["adapted"]),
                ("head", b["marginal"]),
            ]:
                if [r["stages"][method]["rank"]] != ref["rank_gold"]:
                    raise ValueError(f"Replayed rank differs for {r['id']} / {method}")
            if any(
                not 1 <= r["stages"][m]["rank"] <= r["catalogue_size"] for m in METHODS
            ):
                raise ValueError("Rank outside the real catalogue")
        panels[source] = rows
    return panels


def hits(rows, method, k):
    """Count recorded calls with the observed target in the top k real tools."""
    return sum(r["stages"][method]["rank"] <= k for r in rows)


def draw(panels, output):
    """Draw discrete empirical rank CDFs with the actual denominators."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.6), dpi=160)
    fig.subplots_adjust(left=0.095, right=0.970, top=0.744, bottom=0.30, wspace=0.27)

    def label(x, y, text, size, bold=False):
        fig.text(
            x,
            y,
            text,
            fontsize=size,
            weight="bold" if bold else "normal",
            color="#263341" if bold else "#45515C",
        )

    label(0.067, 0.942, "Где находится фактически вызванный инструмент?", 21, True)
    label(
        0.068,
        0.895,
        "Qwen3-Embedding-8B  ·  исходная исследовательская выборка  ·  только состояния со следующим вызовом",
        11.2,
    )
    all_handles = []
    for ax, (source, rows) in zip(axes, panels.items()):
        n = len(rows)
        widths = collections.Counter(r["catalogue_size"] for r in rows)
        max_k = max(widths)
        ks = list(range(1, max_k + 1))
        if source == "API-Bank":
            ax.set_xscale("log")
            ticks = [1, 3, 5, 10, 20, 35, 53]
            subtitle = "24 вызова, 23 диалога, 53 API"
        else:
            ticks = ks
            subtitle = "35 вызовов, 35 диалогов, 3–5 API"
        ax.set_title(
            source + "   |   " + subtitle,
            loc="left",
            fontsize=11.8,
            pad=11,
            weight="bold",
            color="#263341",
        )
        ax.axvline(3, color="#B6BDC4", lw=1, linestyle=(0, (2, 3)), zorder=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E0E5E8", lw=0.8)
        ax.tick_params(
            axis="both", length=0, pad=7, labelcolor="#45515C", labelsize=9.8
        )
        ax.set_ylim(-0.024, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlim(
            (0.96, max_k * 1.03) if source == "API-Bank" else (0.94, max_k + 0.08)
        )
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(
            "Первые k инструментов (лог. шкала)"
            if source == "API-Bank"
            else "Число первых инструментов, k",
            fontsize=10,
            color="#45515C",
            labelpad=7,
        )
        for method, (name, color, style, marker) in METHODS.items():
            curve = [hits(rows, method, k) / n for k in ks]
            (line,) = ax.step(
                ks,
                curve,
                where="post",
                label=name,
                color=color,
                ls=style,
                lw=2.1 if method != "head_zero_context" else 1.65,
            )
            ax.scatter(
                [1, 3],
                [curve[0], curve[2]],
                marker=marker,
                s=25,
                color=color,
                linewidths=1.1,
                zorder=4,
            )
            if source == "API-Bank":
                all_handles.append(line)
    axes[0].set_ylabel(
        "Доля вызовов с верным API среди первых k",
        fontsize=10,
        color="#45515C",
        labelpad=8,
    )
    fig.legend(
        handles=all_handles,
        loc="upper left",
        bbox_to_anchor=(0.062, 0.865),
        ncol=4,
        frameon=False,
        handlelength=2.3,
        columnspacing=2,
        fontsize=10.6,
    )
    api, ace = panels.values()
    counts = [hits(api, m, 3) for m in ("original_cosine", "adapted_cosine", "head")]
    label(0.092, 0.183, "Попадания в первую тройку", 11, True)
    label(
        0.092,
        0.129,
        f"{counts[0]}/{len(api)}  →  {counts[1]}/{len(api)}  →  {counts[2]}/{len(api)}",
        17,
        True,
    )
    label(0.092, 0.090, "Косинус до LoRA, косинус после LoRA, голова TCIN.", 9.6)
    head3, zero3 = hits(ace, "head", 3), hits(ace, "head_zero_context", 3)
    auto = sum(r["catalogue_size"] <= 3 for r in ace)
    label(0.585, 0.183, "Голова TCIN с контекстом и с нулевым вектором", 11, True)
    label(
        0.585,
        0.129,
        f"{head3}/{len(ace)}  и  {zero3}/{len(ace)} в первой тройке",
        16,
        True,
    )
    label(
        0.585,
        0.090,
        f"В {auto} из {len(ace)} каталогов тройка включает все инструменты.",
        9.6,
    )
    label(
        0.585,
        0.065,
        f"На первом месте: {hits(ace, 'head', 1)}/{len(ace)} и {hits(ace, 'head_zero_context', 1)}/{len(ace)} соответственно.",
        9.6,
    )
    label(
        0.067,
        0.025,
        "Нулевой вектор подставлен перед проекцией контекста. Исходные схемы и веса головы сохранены.",
        9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=180,
        facecolor="white",
        metadata={"Title": "Qwen 8B discovery rank distributions"},
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/qwen-discovery-ranks.png"
    )
    draw(read_sources(), parser.parse_args().output)
