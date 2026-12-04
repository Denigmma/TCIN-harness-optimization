"""Publish a descriptive DeepSeek route-by-predictor table from a sealed block ZIP.

The adjacent SHA-256 file must come from the trusted study archive. The ZIP is
expanded privately and deleted after verification. No live study path is used.
Only the pre-registered common prefix enters the counts. Each comparison reuses
its matched silence control, so counts must not be summed across advisors.
"""

import argparse
import hashlib
import itertools
import json
import re
import shutil
import sqlite3
import stat
import sys
import tempfile
import zipfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tcin_harness import paid_route_change as routes
from testing.bench import variant_a_report as report
from testing.bench import variant_a_store as store
from testing.bench import variant_a_wave_report as waves
from testing.bench.variant_a_runner import episode_key

PROVIDERS = {routes.ORIGINAL: "Baidu", **{k: v[0] for k, v in routes.OPTIONS.items()}}
MEASURES = (
    "paired",
    "rescued",
    "harmed",
    "tied",
    "control_passed",
    "treatment_passed",
    "both_passed",
    "both_failed",
)
PLATFORM = {
    "cuda": "CUDA",
    "mps": "Metal",
    "mixed": "CUDA и Metal",
    "no_advisor": "Без вызова",
    "unknown": "Неизвестно",
}


def require(ok, message):
    """Reject inconsistent archives even when Python assertions are disabled."""
    if not ok:
        raise ValueError(message)


def unpack(archive, folder):
    """Verify the exact ZIP bytes and extract unique ordinary files under a private root."""
    match = re.fullmatch(r"block-([0-9]{2})\.zip", archive.name)
    require(match is not None, "Expected a numbered block archive")
    expected = archive.with_suffix(".sha256").read_text(encoding="ascii").strip()
    with archive.open("rb") as source:
        require(
            hashlib.file_digest(source, "sha256").hexdigest() == expected,
            "Archive checksum mismatch",
        )
        source.seek(0)
        with zipfile.ZipFile(source) as z:
            for member in z.infolist():
                name = Path(member.filename)
                require(
                    not name.is_absolute()
                    and ".." not in name.parts
                    and not member.is_dir()
                    and stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG),
                    "Unexpected archive entry",
                )
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out)
    return int(match[1])


def closed(summary, index):
    """Require the exact closed prefix and no ordinary work beyond its boundary."""
    blocks = summary["blocks"]
    require(
        0 < index <= len(blocks)
        and summary["complete_prefix_blocks"] == index
        and summary["ledger_present"]
        and summary["known_episodes"]
        == summary["recorded_episodes"]
        == sum(b["expected"] for b in blocks[:index])
        and all(b["complete"] and b["logged_complete"] for b in blocks[:index]),
        "Not a complete acknowledged block snapshot",
    )


def pair_route(left, right):
    """Use all physical attempts. Require a verified settlement on each arm."""
    attempted = set()
    for arm in (left, right):
        settled = False
        for row in arm:
            tag = row["route_tag"]
            attempted.add(tag)
            if row["status"] == "settled":
                if (
                    tag not in PROVIDERS
                    or (row["actual_provider"] or "").casefold()
                    != PROVIDERS[tag].casefold()
                ):
                    return "unclassified"
                settled = True
        if not settled:
            return "unclassified"
    return next(iter(attempted)) if len(attempted) == 1 else "mixed"


def device(receipt, states):
    """Count actual retained advisor calls, including abstentions and cache hits."""
    seen = set()
    for turn in receipt["turns"]:
        ids = [
            remote["id"]
            for event in turn["trace"]
            if (remote := event.get("advisor", {}).get("remote_advisor", {})).get("id")
        ]
        n = turn["metrics"].get("advisor_calls")
        if type(n) is not int or n != len(ids):
            return "unknown"
        seen.update(states.get(i, {}).get("platform", "unknown") for i in ids)
    if not seen:
        return "no_advisor"
    if not seen <= {"cuda", "mps"}:
        return "unknown"
    return next(iter(seen)) if len(seen) == 1 else "mixed"


def count(pairs):
    """Compute the four disjoint paired outcomes and the descriptive difference."""
    both = sum(a and b for a, b in pairs)
    neither = sum(not a and not b for a, b in pairs)
    rescued = sum(not a and b for a, b in pairs)
    harmed = sum(a and not b for a, b in pairs)
    return {
        "paired": len(pairs),
        "rescued": rescued,
        "harmed": harmed,
        "tied": both + neither,
        "control_passed": both + harmed,
        "treatment_passed": both + rescued,
        "both_passed": both,
        "both_failed": neither,
        "delta": (rescued - harmed) / len(pairs) if pairs else None,
    }


def compare(pairs, reference):
    """Reconcile all published denominators, directions and ties, including empty cells."""
    actual = count(pairs)
    require(
        all(actual[k] == reference[k] for k in (*MEASURES, "delta")),
        "Independent contrast mismatch",
    )


def table(observations, reference):
    """Cross-tabulate one matched comparison and check both independent margins."""
    by_route = defaultdict(list)
    by_device = defaultdict(list)
    joint = defaultdict(list)
    total = []
    for tag, platform, left, right in observations:
        require(
            tag in (*PROVIDERS, "mixed", "unclassified")
            and platform in PLATFORM
            and type(left) is bool
            and type(right) is bool,
            "Invalid stratum",
        )
        pair = left, right
        by_route[tag].append(pair)
        by_device[platform].append(pair)
        joint[tag, platform].append(pair)
        total.append(pair)
    compare(total, reference)
    p = reference["provider_sensitivity"]
    d = reference["inference_sensitivity"]
    require(
        len(total) == p["registered_pairs"] == d["registered_pairs"],
        "Pair coverage differs",
    )
    require(set(d["by_platform"]) == set(PLATFORM), "Unexpected platform")
    for key, group in d["by_platform"].items():
        compare(by_device[key], group)
    compare(by_device["cuda"] + by_device["no_advisor"], d["without_mps_or_unknown"])
    compare(by_route[routes.ORIGINAL], p["original_only"])
    tags = {k for k in routes.OPTIONS if by_route[k]}
    require(
        {"alternate:" + tag for tag in tags} == set(p["alternate_only"]),
        "Provider coverage differs",
    )
    for tag in tags:
        compare(by_route[tag], p["alternate_only"]["alternate:" + tag])
    # The independent report provides denominators only for these two categories.
    for tag in ("mixed", "unclassified"):
        require(
            len(by_route[tag]) == p[tag + "_excluded"],
            "Unresolved provider count differs",
        )
    rows = [
        {"route": tag, "platform": platform, **count(joint[tag, platform])}
        for tag in (
            routes.ORIGINAL,
            *sorted(tags | {"coreweave/fp8"}),
            "mixed",
            "unclassified",
        )
        for platform in PLATFORM
    ]
    counts = count(total)
    require(
        all(sum(row[k] for row in rows) == counts[k] for k in MEASURES),
        "Incomplete cross-table",
    )
    return {"total": counts, "strata": rows}


def data(study, design, cases):
    """Read only terminal DeepSeek outcomes and the fields needed for attribution."""
    receipts = {}
    outcomes = {}
    cfg = design["config"]
    harnesses = [h["id"] for h in cfg["harnesses"]]
    for h, arm, case in itertools.product(harnesses, cfg["conditions"], cases):
        key = routes.ACTOR, h, arm, case
        path = report.arm_path(study, *key[:3]) / (case + ".json")
        raw = report.read(path)
        outcomes[key] = report.outcome(raw, case)
        receipts[key] = {
            "turns": [report._telemetry_turn(t) for t in raw["turns"]],
            "wave": waves.project(raw),
        }
    states = waves.origins(study, receipts)
    devices = {k: device(r, states) for k, r in receipts.items()}
    attempts = defaultdict(list)
    keys = {episode_key("ordinary", *k): k for k in receipts}
    uri = (study / "billing.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(
            """SELECT episode_id,route_tag,status,actual_provider FROM paid_requests
                               WHERE phase='ordinary' AND actor_id=?""",
            (routes.ACTOR,),
        ):
            require(row["episode_id"] in keys, "Unmatched ordinary DeepSeek attempt")
            attempts[keys[row["episode_id"]]].append(row)
    return outcomes, devices, attempts


def build(archive):
    """Re-grade and reconcile the temporary copy. Return aggregate allowlisted fields only."""
    with tempfile.TemporaryDirectory(prefix="tcin-strata-") as tmp:
        study = Path(tmp)
        index = unpack(Path(archive), study)
        design = report.read(report.FROZEN)
        require(store.check(study, design)["ok"], "Outcome index differs from receipts")
        summary = report.build(study)
        closed(summary, index)
        cases = [c for block in design["blocks"][:index] for c in block]
        outcomes, devices, attempts = data(study, design, cases)
        cfg = design["config"]
        expected = {
            (h["id"], arm)
            for h in cfg["harnesses"]
            for arm in cfg["conditions"]
            if arm != "silence"
        }
        tables = []
        for ref in summary["contrasts"]:
            if ref["actor"] != routes.ACTOR:
                continue
            harness, arm = ref["harness"], ref["condition"]
            require((harness, arm) in expected, "Unexpected comparison")
            expected.remove((harness, arm))
            observations = []
            for case in cases:
                control = routes.ACTOR, harness, "silence", case
                treated = routes.ACTOR, harness, arm, case
                platform = (
                    devices[treated] if devices[control] == "no_advisor" else "unknown"
                )
                observations.append(
                    (
                        pair_route(attempts[control], attempts[treated]),
                        platform,
                        outcomes[control],
                        outcomes[treated],
                    )
                )
            tables.append(
                {"harness": harness, "condition": arm, **table(observations, ref)}
            )
        require(not expected, "Missing comparison")
        return {
            "actor": routes.ACTOR,
            "complete_prefix_blocks": index,
            "paired_cases_per_contrast": len(cases),
            "descriptive_only": True,
            "margins_verified": True,
            "comparisons": tables,
        }


def render(result):
    """Print nonempty cells, with explicit instructions for interpreting absent cells."""
    lines = [
        "# DeepSeek. Провайдер и устройство TCIN",
        "",
        f"Закрыто блоков {result['complete_prefix_blocks']}. На каждое сравнение приходится {result['paired_cases_per_contrast']} пар.",
        (
            "Одна пара соответствует одной задаче с TCIN и без него. У двух версий TCIN общий контроль. "
            "Для успеха нужны оба хода. Выигрыш означает успех только с TCIN, проигрыш означает успех только без него."
        ),
        "",
        (
            "Маршрут учитывает все физические попытки обеих ветвей. Для однородной группы нужен один маршрут и подтверждённый провайдер в каждой ветви. "
            "Смешанные и неподтверждённые маршруты показаны отдельно. Устройство определяется по фактически использованным решениям TCIN, включая кеш и воздержания."
        ),
        "",
        (
            "Состав задач, время запуска и ход диалога могут влиять на попадание в группу. По этой таблице нельзя определить причинный эффект смены провайдера или устройства. "
            "Суммы сверены с независимым отчётом. Пустые ячейки сохранены в JSON."
        ),
        "",
        "| Среда | TCIN | Маршрут | Устройство | Пар | Выигрыши | Проигрыши | Ничьи | Разница, п.п. |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    labels = {"mixed": "Смешанный", "unclassified": "Не подтверждён"}
    for item in result["comparisons"]:
        for row in item["strata"]:
            if not row["paired"]:
                continue
            route = labels.get(row["route"], row["route"])
            platform = PLATFORM[row["platform"]]
            lines.append(
                f"| {item['harness']} | {item['condition']} | {route} | {platform} | "
                f"{row['paired']} | {row['rescued']} | {row['harmed']} | {row['tied']} | {100 * row['delta']:+.1f} |"
            )
    return "\n".join(lines) + "\n"


def main():
    """Write only publishable summaries outside the temporary private archive copy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        required=True,
        help="Sealed block-NN.zip with adjacent block-NN.sha256",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Publication directory"
    )
    args = parser.parse_args()
    try:
        result = build(args.archive)
        markdown = render(result)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        sqlite3.Error,
        zipfile.BadZipFile,
    ):
        parser.exit(1, "Archive or marginal verification failed. No report written.\n")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "deepseek-strata.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output / "deepseek-strata.md").write_text(markdown, encoding="utf-8")
    print(
        f"Verified {len(result['comparisons'])} comparisons, {result['paired_cases_per_contrast']} pairs each."
    )


if __name__ == "__main__":
    main()
