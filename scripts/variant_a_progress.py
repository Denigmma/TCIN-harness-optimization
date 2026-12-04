"""Refresh a local aggregate progress page from committed Variant A records."""

import argparse
import fcntl
import sqlite3
import sys
import time
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from testing.bench import journal
from testing.bench.variant_a_design import FROZEN, STUDY

MOSCOW = ZoneInfo("Europe/Moscow")


def stamp(seconds):
    """Render the observation time in the study owner's time zone."""
    return datetime.fromtimestamp(seconds, MOSCOW).strftime("%d.%m.%Y %H:%M:%S")


def running(study):
    """Check the process lease without trusting a possibly stale PID file."""
    path = study / "dispatcher/.run.lock"
    if not path.exists():
        return False
    with path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def read_db(path):
    """Use a short read transaction and release it before rendering."""
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    db.execute("BEGIN")
    return db


def render(study, design):
    """Count definitive outcomes and physical API attempts independently."""
    cfg = design["config"]
    actors = [a["id"] for a in cfg["actors"]]
    factor = len(cfg["harnesses"]) * len(cfg["conditions"])
    per_block = design["jobs_per_block"]
    blocks = design["blocks"]
    case_block = {case: i for i, cases in enumerate(blocks) for case in cases}
    total = per_block * len(blocks)
    with closing(read_db(study / "outcomes.sqlite3")) as db:
        episodes = db.execute(
            "SELECT case_id,actor,harness,condition,status FROM episodes"
        ).fetchall()
    counts = Counter()
    finished = Counter()
    coverage = Counter()
    for case, actor, harness, condition, status in episodes:
        counts[actor, status] += 1
        if status in {"completed", "actor_failure"}:
            finished[case_block[case]] += 1
            coverage[actor, harness, condition] += 1
    known = sum(finished.values())
    prefix = next(
        (i for i in range(len(blocks)) if finished[i] != per_block), len(blocks)
    )
    with closing(read_db(study / "billing.sqlite3")) as db:
        money = db.execute(
            """SELECT count(*) AS attempts, sum(status='settled') AS settled,
            sum(phase='qualification') AS qualification, sum(cost_pico) AS paid,
            sum(CASE WHEN status NOT IN ('settled','rejected')
                THEN max(0,reserved_pico-coalesce(cost_pico,0)) ELSE 0 END) AS held,
            sum(error_code IN ('unexpected_http_429','http_429')) AS limited,
            sum(input_tokens) AS inputs, sum(output_tokens) AS outputs,
            max(CASE WHEN status='settled' THEN ended_utc END) AS last_settled
            FROM paid_requests"""
        ).fetchone()
        last = db.execute(
            "SELECT id,actor_id,status,error_code,created_utc FROM paid_requests ORDER BY id DESC LIMIT 1"
        ).fetchone()
    with closing(read_db(study / "advisor/remote.sqlite3")) as db:
        ready, pending, errors = db.execute(
            """SELECT count(result), count(*) FILTER (WHERE result IS NULL AND error IS NULL),
            count(error) FROM jobs"""
        ).fetchone()
    gpu = journal.read_json(study / "advisor/current.json")
    supervisor = journal.read_json(study / "advisor/wave-supervisor.json")["state"]
    budget = cfg["limits"]["ordinary_usd"]
    paid = (money["paid"] or 0) / 1e12
    held = (money["held"] or 0) / 1e12
    now = time.time()
    lines = [
        "# TCIN · ход эксперимента",
        "",
        f"Снимок на {stamp(now)} мск. Диспетчер {'активен' if running(study) else 'освободил очередь'}.",
        "",
        (
            f"**Готово {known} из {total} ({known / total:.2%}). Осталось {total - known}.** "
            f"Полных последовательных блоков {prefix} из {len(blocks)}."
        ),
        "",
        (
            "Один эпизод соответствует одному сценарию, актору, харнесу и режиму TCIN. "
            "В готовые входят проверенные ответы и конечные ошибки модели. Доля готовности показывает объём работы."
        ),
        "",
        "| Блок | Общих сценариев | Готово | Осталось |",
        "| --- | ---: | ---: | ---: |",
    ]
    for i, cases in enumerate(blocks):
        lines.append(
            f"| {i + 1} | {len(cases)} | {finished[i]} | {per_block - finished[i]} |"
        )
    lines.extend(
        [
            "",
            "| Модель | Готово | Из них остановки модели | На этапе TCIN | Технические | Осталось всего |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for actor in actors:
        stops = counts[actor, "actor_failure"]
        done = counts[actor, "completed"] + stops
        left = len(case_block) * factor - done
        lines.append(
            f"| {actor} | {done} | {stops} | {counts[actor, 'awaiting_gpu']} | "
            f"{counts[actor, 'infrastructure_error']} | {left} |"
        )
    lines.extend(
        [
            "",
            "## OpenRouter",
            "",
            (
                f"Подтверждено ${paid:.8f}. Зарезервировано ${held:.8f}. "
                f"До рабочего предела ${budget} с учётом резервов остаётся ${budget - paid - held:.4f}. "
                "В резерв входят максимальные оценки по отказам и текущим запросам."
            ),
            "",
            (
                f"Зарегистрировано {money['attempts']} физических попыток, включая {money['qualification'] or 0} "
                f"на проверку совместимости. Сверено {money['settled'] or 0}. "
                f"Всего отказов HTTP 429 за период {money['limited'] or 0}."
            ),
            "",
            f"По квитанциям учтено {money['inputs'] or 0:,} входных и {money['outputs'] or 0:,} выходных токенов.",
        ]
    )
    if last:
        lines.extend(
            [
                "",
                f"Последняя попытка №{last['id']} от {stamp(last['created_utc'])} мск, "
                f"{last['actor_id']}, {last['status']} {last['error_code'] or ''}.".replace(
                    " .", "."
                ),
            ]
        )
    if money["last_settled"]:
        lines.extend(
            [
                "",
                f"Последняя подтверждённая квитанция получена {stamp(money['last_settled'])} мск.",
            ]
        )
    lines.extend(
        [
            "",
            "## Kaggle",
            "",
            (
                f"Последняя версия {gpu.get('version', '?')}, состояние {gpu['phase']}. "
                f"Состояние очереди {supervisor['status']}, отметка от {stamp(supervisor['heartbeat'])} мск. "
                f"Записано результатов с контрольными проверками {ready}. "
                f"В очереди {pending}, ошибок {errors}."
            ),
            "",
            (
                "Эпизод на этапе TCIN может уже иметь расчёт и ждать продолжения. "
                "Счётчики обновляются после записи в соответствующий журнал."
            ),
        ]
    )
    quota = supervisor.get("quota", {})
    if quota.get("reported_unreserved_seconds") is not None:
        hours = quota["reported_unreserved_seconds"] / 3600
        observed = stamp(quota.get("observed_at", supervisor["heartbeat"]))
        lines.extend(
            ["", f"Свободная квота GPU на {observed} мск составляла {hours:.2f} ч."]
        )
    lines.extend(
        [
            "",
            "## Покрытие по харнесам",
            "",
            f"Число окончательных оценок. План на каждую ячейку составляет {len(case_block)}.",
            "",
            "| Модель | Харнес | Без TCIN | Harrier 0.6B | Qwen 8B |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for actor in actors:
        for item in cfg["harnesses"]:
            harness = item["id"]
            values = [
                str(coverage[actor, harness, condition])
                for condition in ("silence", "harrier-0.6b", "qwen3-8b")
            ]
            lines.append(f"| {actor} | {harness} | " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    design = journal.read_json(FROZEN)
    while True:
        try:
            journal.atomic_write(args.study / "progress.md", render(args.study, design))
        except sqlite3.OperationalError as exc:
            if not args.watch or "locked" not in str(exc).lower():
                raise
        if not args.watch:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
