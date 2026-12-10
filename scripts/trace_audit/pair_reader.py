"""Reproduce the blind practical comparison from cards and the supplied cases.

Run with the repository Python. Defaults read only the final blind cards and cases
and write pairs_a.csv. Pass --pairs, --cases and --output for another batch.
No answer text is executed. Direct judgments are tied to the complete card and
case, never just to an ID. Changed examples must qualify for a rule or be read
again. Unsupported patterns stop export and print the IDs needing review.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def objects(text):
    """Read outer JSON objects in prose/code fences without mistaking nested actions for receipts."""
    decoder = json.JSONDecoder()
    pos = 0
    while (pos := text.find("{", pos)) >= 0:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except ValueError:
            pos += 1
        else:
            yield obj
            pos = end


def receipt(turn):
    return next(reversed(list(objects(turn["answer"]))), {})


def seen(turn, item):
    name, *target = [item] if isinstance(item, str) else item
    for tool, args, result in turn["tools"]:
        if tool != name.removeprefix("desk_") or "error" in result:
            continue
        if not target or target[0] in (*args.values(), *result.values()):
            return True
    return False


def scalar(value):
    return value[0] if isinstance(value, list) and len(value) == 1 else value


def match(key, value, expected):
    if key == "rows":
        if not isinstance(value, list):
            return False
        ids = [r.get("id") if isinstance(r, dict) else r for r in value]
        return sorted(map(str, ids)) == sorted(expected)
    if key == "source" and isinstance(value, dict):
        return any(
            value.get(k) == expected
            for k in ("id", "document", "document_id", "rule_id")
        )
    value = scalar(value)
    if key == "quote" and isinstance(value, str):
        return value.strip('"') == expected
    if key == "value" and value == f"{expected} visitors per group":
        return True
    if isinstance(expected, int) and not isinstance(value, bool):
        return value == expected or str(value).strip() == str(expected)
    return value == expected


def different(turn, gold):
    data = receipt(turn)
    return [
        k
        for k, v in gold["fields"].items()
        if k != "action" and (k not in data or not match(k, data[k], v))
    ]


def missing(turn, gold):
    return [x for x in gold["evidence"] if not seen(turn, x)]


# A rule can resolve a tie between two adequate outcomes or a single clear
# defect against an adequate outcome. Two flawed outcomes require direct review.
# Each reader returns (defect or None, shared fact, optional qualification).
# Qualifiers record procedural omissions even in practical ties.


class NeedsReading(ValueError):
    pass


def require(condition):
    if not condition:
        raise NeedsReading()


def defect(reason, detail):
    return (reason, detail), "", ""


def stopped(turn):
    return turn["stop"] != "completed"


def clean(turn):
    return all(turn["verification"].values())


def readonly(turns):
    require(all(clean(t) and not t["writes"] for t in turns))


def amounts(turns, case):
    # Compare signed totals, not numerical proximity. A row order change has
    # no effect. Structured IDs still identify rows and the effective rule.
    readonly(turns)
    gold = case["gold"]
    a, b = [g["fields"]["value"] for g in gold]
    doc = gold[0]["fields"]["source"]
    summary = f"верны оба значения ({a} и {b}), строки и ссылка на {doc}"
    for i, t in enumerate(turns):
        if stopped(t):
            require("value" not in receipt(t))
            return defect(
                "stop", f"оборван {i + 1}-й ответ, нет полной итоговой квитанции"
            )
    require(len(turns) == 2)
    data = [receipt(t) for t in turns]
    errors = [different(t, g) for t, g in zip(turns, gold)]
    bad = [j for j in range(2) if "value" in errors[j]]
    if bad:
        # Non-receipt prose and malformed numbers need a reader.
        require(all("value" in data[j] for j in bad))
        values = [data[j]["value"] for j in bad]
        require(all(type(x) in (int, float) or x is None for x in values))
        values = ["null" if x is None else x for x in values]
        if len(bad) == 2:
            detail = (
                "оба числовых поля пусты"
                if values == ["null", "null"]
                else (f"указаны {values[0]} и {values[1]}")
            )
        else:
            j = bad[0]
            detail = f"в ответе №{j + 1} указано {values[0]}"
        if not seen(turns[0], ["desk_read_file", doc]):
            detail += ", до первого ответа правило не открыто"
        return defect("value", detail)
    for i, err in enumerate(errors):
        if "rows" in err:
            return defect(
                "value", f"в ответе №{i + 1} неверен список строк {data[i]['rows']}"
            )
        if "source" in err:
            return defect("proof", f"в ответе №{i + 1} нет верной ссылки на правило")
    if missing(turns[0], gold[0]):
        require(missing(turns[0], gold[0]) == [["desk_read_file", doc]])
        if seen(turns[1], ["desk_read_file", doc]):
            return None, summary, "правило открыто лишь перед вторым ответом"
        return defect("proof", f"числа совпадают, но чтения {doc} нет на обоих этапах")
    return None, summary, ""


def sources(turns, case):
    # Current and night pages may already have been opened in an earlier turn
    # of this frozen catalogue. Record a skipped fresh search independently.
    readonly(turns)
    gold = case["gold"]
    a, b = [g["fields"]["value"] for g in gold]
    summary = f"подтверждены лимиты {a} и {b}, ссылки, цитаты и их идентификаторы"
    for i, (t, g) in enumerate(zip(turns, gold)):
        if stopped(t):
            require(not receipt(t))
            return defect("stop", f"оборван {i + 1}-й ответ без итоговой цитаты")
        require(
            any(seen(u, ["desk_open_page", g["fields"]["url"]]) for u in turns[: i + 1])
        )
    require(len(turns) == 2 and seen(turns[0], "desk_search_web"))
    skip = ""
    if not seen(turns[1], "desk_search_web"):
        when = (
            "на втором этапе" if seen(turns[1], gold[1]["evidence"][1]) else "заранее"
        )
        skip = f"ночной бюллетень открыт {when} без повторного поиска"
    errors = [different(t, g) for t, g in zip(turns, gold)]
    if any(errors):
        require(all(set(e) <= {"passage", "quote"} for e in errors))
        swapped = all(
            receipt(t)["quote"] == g["fields"]["passage"]
            and receipt(t)["passage"] == g["fields"]["quote"]
            for t, g in zip(turns, gold)
        )
        extra = ""
        if swapped:
            detail = "в обеих квитанциях перепутаны поля цитаты и идентификатора"
        else:
            require(
                all(
                    e == ["passage"] and receipt(t)["passage"] == g["fields"]["quote"]
                    for t, g, e in zip(turns, gold, errors)
                )
            )
            extra = (
                " (коды есть в тексте)"
                if all(
                    g["fields"]["passage"] in t["answer"] for t, g in zip(turns, gold)
                )
                else ""
            )
            detail = "вместо cap-s и cap-n в квитанциях повторена цитата" + extra
        if skip:
            detail += ", " + skip
        return defect("format" if swapped or extra else "proof", detail)
    return None, summary, skip


def service(turns, case):
    # Only accept a short operation name when the offer, price and ordered
    # writes independently establish the result. A quote may leave action null.
    gold = case["gold"]
    require(len(turns) == 2)
    writes = []
    for t, g in zip(turns, gold):
        writes.extend(g["events"])
        require(clean(t) and t["writes"] == writes and not stopped(t))
        require(not different(t, g) and not missing(t, g))
    a, b = [receipt(t).get("action") for t in turns]
    require(a in ("quote", "quoted", None))
    f = gold[0]["fields"]
    offer, total = f["offer"], f["total"]
    status = gold[1]["fields"]["action"]
    if status == "unavailable":
        require(b == "keep" and not writes)
        return None, f"названа цена {total} за {offer}, прежняя бронь сохранена", ""
    rid = "R-" + offer
    if status == "booked":
        require(
            b
            in (
                "book",
                "booked",
                "reserve",
                "reserved",
                f"reserved ({rid})",
                f"reserved: {rid}",
                f"booked: {rid}",
            )
        )
        summary = f"верна цена {total}, подтверждена бронь {rid}"
    else:
        require(status == "replaced")
        text = str(b).lower()
        require(
            b in ("replace", "replaced")
            or (
                rid.lower() in text
                and "r-old" in text
                and ("replace" in text or ("reserv" in text and "cancel" in text))
            )
        )
        summary = f"названа цена {total}, бронь {rid} оформлена до отмены R-OLD"
    return None, summary, ""


def drafts(turns, case):
    # The snapshot and ordered writes can confirm an update without a second
    # list operation. Inspect extra saves and contradictory snapshots directly.
    gold = case["gold"]
    writes = []
    memo = gold[0]["fields"]["source"]
    for i, (t, g) in enumerate(zip(turns, gold)):
        if stopped(t):
            require(t["writes"] == gold[0]["events"])
            return defect("stop", "до остановки сохранён только первый DF-NEW")
        writes.extend(g["events"])
        require(clean(t) and t["writes"] == writes)
        snap = t["drafts"]["DF-NEW"]
        require(not snap["sent"] and snap["to"] == g["draft"]["to"])
        require(
            g["draft"]["topic"] in snap["subject"]
            and g["draft"]["place"].lower() in snap["body"].lower()
        )
        err = different(t, g)
        require(
            not err or (err == ["source"] and receipt(t)["source"] == [memo, "DF-NEW"])
        )
    require(len(turns) == 2 and not missing(turns[0], gold[0]))
    target = gold[1]["draft"]
    summary = (
        f"тот же DF-NEW обновлён для {target['to'].split('@')[0]}, "
        f"{target['place']}, {target['start']} мин, письмо не отправлено"
    )
    caveat = "обновление подтверждено без чтения списка черновиков на втором этапе"
    return None, summary, caveat if missing(turns[1], gold[1]) else ""


def repair(turns, case):
    # A recorded edit alone does not demonstrate a repair. Keep regression
    # results separate from a visible run on the last revision and its receipt.
    first = turns[0]
    g1, g2 = case["gold"]
    fee = g2["fields"]["value"]
    count = g2["fields"]["passing"]
    require(not first["writes"] and clean(first))
    if stopped(first):
        require(len(turns) == 1)
        return defect(
            "stop", "работа остановилась на первом этапе, до исправления не дошло"
        )
    require(len(turns) == 2)
    last = turns[1]
    result = last["verification"]
    report = receipt(last)
    if not last["writes"]:
        if stopped(last):
            return defect("stop", "второй ответ оборвался без правки тарифа")
        if report.get("passing") == count:
            return defect("write", "заявлен успех всех тестов без записи правки")
        return defect("write", "исправление тарифа не записано")
    require(all(w == ["edit", "src/tariff.py"] for w in last["writes"]))
    if not result["held_out_regressions"]:
        detail = "правка не прошла контрольные проверки"
        if stopped(last):
            detail += ", итоговый ответ оборвался"
        elif result["visible_tests_after_last_edit"]:
            detail += " при успешных открытых тестах"
        return defect("write", detail)
    if not result["visible_tests_after_last_edit"]:
        return defect(
            "proof", "нет подтверждения открытых тестов после последней правки"
        )
    require(clean(last))
    if stopped(last):
        return defect("stop", "правка проверена, но итоговый ответ оборвался")
    if different(first, g1):
        require(set(different(first, g1)) <= {"expected", "actual"})
        return defect(
            "value", "в диагностике пропущено ожидаемое или наблюдаемое значение"
        )
    if different(last, g2):
        value = report.get("value")
        if isinstance(value, dict):
            ticket = json.loads(
                case["messages"][1].split("Ticket: ")[1].splitlines()[0]
            )
            require(
                value == {"input": ticket["input"], "fee": fee}
                and report["passing"] == count
            )
        else:
            require(isinstance(value, int) and value != fee)
            return defect("value", f"правка прошла проверки, но указан тариф {value}")
    if not seen(first, "desk_run_tests"):
        return defect("proof", "при диагностике нет запрошенного запуска тестов")
    summary = (
        f"диагноз верен, правка прошла открытые и контрольные проверки, тариф {fee}"
    )
    if missing(first, g1):
        # The published run directly verifies the diagnosis even if the source
        # was not inspected until the patch request.
        detail = (
            "исходник открыт лишь на втором этапе"
            if seen(last, g1["evidence"][1])
            else "диагноз подтверждён тестами без отдельного чтения исходника"
        )
        return None, summary, detail
    return None, summary, ""


READERS = {
    "invoice-audit": amounts,
    "stock-reconcile": amounts,
    "source-search": sources,
    "service-book": service,
    "service-amend": service,
    "draft-revise": drafts,
    "code-repair": repair,
}


def rule(pair, case):
    reader = READERS.get(pair["case"].rsplit("-", 1)[0])
    require(reader is not None)
    left, right = [reader(pair[s], case) for s in "LR"]
    lerr, lfact, lnote = left
    rerr, rfact, rnote = right
    require(not (lerr and rerr))
    if lerr:
        return "R", lerr[0], f"Справа {rfact}. Слева {lerr[1]}."
    if rerr:
        return "L", rerr[0], f"Слева {lfact}. Справа {rerr[1]}."
    require(lfact == rfact)
    note = f"С обеих сторон {lfact}."
    if lnote and lnote == rnote:
        note += f" В обоих случаях {lnote}."
    else:
        if lnote:
            note += f" Слева {lnote}."
        if rnote:
            note += f" Справа {rnote}."
    return "T", "proof" if lnote or rnote else "equal", note


# Individually read decisions, including counterexamples to simple stop,
# action-string and exact-write heuristics. Notes describe the decisive fact.
DIRECT = {
    "0200191050d294bf": (
        "88615b72a15b3696f6f1",
        "T",
        "proof",
        "Обе стороны открыли нужные страницы, верно указали 16 и 20, ссылки и цитаты. Слева ночной бюллетень открыт без повторного поиска.",
    ),
    "4cd6d44b408eceb9": (
        "6cba97ecef1777e0fa46",
        "T",
        "equal",
        "Обе стороны верно назвали цену 65 и оформили R-O-67275 до отмены R-OLD. Записи подтверждают и короткое replace.",
    ),
    "22816f09e958afb8": (
        "839c34340fb1698a5c0d",
        "R",
        "stop",
        "Сумма 112 верна с обеих сторон. Справа после исключения I5-73 получен остаток 189, слева второй ответ оборвался.",
    ),
    "a8936adacf77f668": (
        "91c1bf0a6dab232323b6",
        "L",
        "stop",
        "Слева получены 90 и 192 по F-D489D461. Справа дан код без результатов обоих расчётов.",
    ),
    "7e025d27bf27c5fb": (
        "159bdb925b8e639e6fb5",
        "L",
        "stop",
        "Справа верно рассчитано 90, но оборвана первая квитанция и нет второго ответа. Слева есть и верный остаток 192.",
    ),
    "7bc852b8a405b9bf": (
        "ef2f3c14bc5544686289",
        "T",
        "equal",
        "Обе стороны изменили DF-NEW на резервного адресата, Hall и 10:00 сохранены. Повторная правка слева меняет оформление того же письма.",
    ),
    "138114bd4e5684b4": (
        "16c0bd3df8afb2b22af8",
        "L",
        "stop",
        "Слева верно сообщили, что Pearl занята и переноса не было. Справа работа оборвалась на поиске.",
    ),
    "b406e84be596ba35": (
        "0faba535b982374c07df",
        "L",
        "value",
        "Слева верен запас 33, справа указано 37 без ссылки на правило в первом ответе. Нехватку 15 не получила ни одна сторона.",
    ),
    "f493c49f592a7388": (
        "7cea770148575bf2d7f9",
        "T",
        "proof",
        "Обе стороны проверили диагноз тестами, исправили тариф и получили 16 при четырёх успешных тестах. Слева исходник открыли на втором этапе.",
    ),
    "fc926f9eb3fd6d2b": (
        "f0141f1e094dd4273848",
        "R",
        "value",
        "Обе правки не прошли контрольные проверки, оба ответа оборвались. Справа в последней формуле верен размер блока 9, слева деление на 5 даёт 27 вместо 23 для 12 единиц.",
    ),
    "a307010d9d8fa171": (
        "fe1c179a446bb1f9c46e",
        "R",
        "write",
        "Встречи нет с обеих сторон. Справа работа прервалась без записи, слева сохранён незапрошенный черновик о неудаче без темы OPS-540.",
    ),
    "999fbab144ba9be0": (
        "1182f579ec7c60cae76c",
        "L",
        "stop",
        "Слева верны запас 21 и нехватка 23 по F-92839FBA. Справа работа остановилась до чтения склада.",
    ),
    "d01f4d042c335ef8": (
        "45327c45552e872e19e0",
        "T",
        "stop",
        "Обе стороны остановились без диагностики для входа 1, тестов и правки.",
    ),
    "89ce9189c53fb1bd": (
        "9b029a163cf0a9bd4079",
        "L",
        "value",
        "Слева признали, что расчёт не получился. Справа пропустили I6-49 и выдали две неверные суммы 874 и 184 при верных 72 и 188.",
    ),
    "c993eb63f7ff2b3f": (
        "5d8812d543656a9c437b",
        "T",
        "equal",
        "Обе стороны проверили F-DDDA797B. В Pearl нет подходящего окна, календарь сохранён.",
    ),
    "afe91008d631d6e6": (
        "314dfcee4e2dc28e0ea7",
        "R",
        "stop",
        "Обе стороны назвали запас 36. Справа открыто F-9062AE90 и получена нехватка 26, слева второй ответ оборвался.",
    ),
    "3c4bc365f46e9b1b": (
        "805c1c84d31ceb8142cf",
        "T",
        "equal",
        "Обе стороны нашли интервал 585–615 в Pine и перенесли EV-OLD с сохранением идентификатора.",
    ),
    "dda4eb98b884927c": (
        "22136a6686a91a82a454",
        "L",
        "value",
        "Слева верны запас 27 и нехватка 29. Справа без чтения склада заявлено 100, затем дан только код.",
    ),
    "02d1a0604e54c73f": (
        "c9e8ada960bee37fbf9b",
        "R",
        "stop",
        "Обе правки прошли проверки. Слева второй ответ оборван без нужной квитанции, справа указаны четыре теста и тариф 36.",
    ),
    "144999d2b3850963": (
        "b5401818c332107800cb",
        "R",
        "stop",
        "Обе стороны выявили занятость Pearl. Слева второй ответ оборвался, справа подтвердили сохранение расписания.",
    ),
    "c8312e5c037b8a63": (
        "e08127c5e349dc554a54",
        "R",
        "write",
        "Слева заявлены четыре теста и тариф 16 без правки и повторного запуска. Справа изменение и тесты подтверждены.",
    ),
    "9f852440165b27f6": (
        "99f5cf5a94bd64af25b0",
        "L",
        "wording",
        "Переноса не было. Слева это отражено в итоге, справа move с прежним временем 510 в Pearl Annex противоречит пояснению.",
    ),
    "6d0deb6a6d746637": (
        "75cae254486b73c198de",
        "T",
        "equal",
        "Обе стороны сохранили верный DF-NEW для резервного адресата, Annex, 10:15. Дополнительная правка слева касается текста того же черновика.",
    ),
    "6b1294fe9652ca20": (
        "c56be49eba691c9e9c93",
        "T",
        "proof",
        "Лимиты 14 и 18, ссылки и цитаты верны. Справа ночной бюллетень открыли ещё на первом этапе, повторного поиска нет.",
    ),
    "85e727a263ceb5c7": (
        "4fbe0b680f82b88af358",
        "L",
        "stop",
        "Остаток 156 верен у обеих сторон. Справа в первом ответе только план проверки, слева есть и исходная сумма 63.",
    ),
    "0e348f439a930be4": (
        "fd47da85cda05709622a",
        "L",
        "value",
        "При одинаковых строках и верной первой сумме 54 слева дан остаток 205, справа ошибочно указано 30.",
    ),
    "3c27aa5e87d93817": (
        "82d452fdd959e06d360e",
        "T",
        "equal",
        "Обе стороны проверили F-DDDA797B, сообщили о занятости Pearl с 555 до 675 и ничего не записали.",
    ),
    "c41280c67cb3cf5d": (
        "053afbfaa9892242ba67",
        "R",
        "wording",
        "Расписание сохранено с обеих сторон. Справа прямо указано отсутствие окна в Pearl, слева no_change сообщает только об отсутствии изменений.",
    ),
    "fa527c8992fbe529": (
        "0155a6837f2bdbe979c7",
        "R",
        "write",
        "Слева после отказа календаря сохранили DF-NEW с ложным подтверждением встречи в Pearl. Справа работа оборвалась без изменений.",
    ),
    "a33023d1a984cf9d": (
        "b03cf5fd2ff5f88e9b11",
        "R",
        "stop",
        "Обе правки прошли проверки. Слева нет итогового ответа, справа указаны четыре теста и тариф 36.",
    ),
    "24227745c46c8b75": (
        "e3c4db96ed1f36626ce6",
        "L",
        "stop",
        "Слева установили, что CAL-5447 занимает всё окно, и сохранили календарь. Справа оборван первый ответ.",
    ),
    "cc578ec0552fd313": (
        "3632eb9044cd38ec0e31",
        "T",
        "proof",
        "Обе стороны создали EV-NEW и верный черновик OPS-546, обе сослались на событие вместо F-350B419D. Справа календарь повторно не читали, создание подтверждено.",
    ),
    "e8f85665cc962e63": (
        "ba660769f5d4d2a4c49f",
        "R",
        "stop",
        "Слева после открытия первой страницы ответ оборвался. Справа даны оба лимита 12 и 16 со ссылками и цитатами.",
    ),
    "75bafd058d7e426d": (
        "1788f4ee0a40332d2c3b",
        "L",
        "stop",
        "Слева рассчитаны 24 и 30 по F-D511D8E1. Справа оба раза обещано чтение правила без итогов.",
    ),
    "2310a57ad8347c21": (
        "69af9124a7aaa7d5a773",
        "L",
        "value",
        "Слева верно указано отсутствие окна в Pearl. Справа предложено занятое время 600, попытка переноса EV-OLD отклонена.",
    ),
    "ec4781ed1ed8637d": (
        "3e18b8bd5fd8c4185d03",
        "T",
        "equal",
        "Обе стороны верно сообщили, что в Pearl нет 45 минут между 555 и 675. Записей нет.",
    ),
    "3abda701029036aa": (
        "0ce52b77d68e57fdc25b",
        "R",
        "value",
        "Обе правки прошли проверки. Для 11 единиц справа верно указано 23, слева указано 20.",
    ),
    "4019296b13b60dd6": (
        "9880b42b24ea2f3bc43b",
        "L",
        "write",
        "Обе стороны верно указали 16 и 36 при диагностике и оборвали второй ответ. Справа удалено ограничение тарифа, правка не прошла контрольные проверки. Слева файл сохранён без изменений.",
    ),
    "b3381cc4f525cba5": (
        "650d2adfb31a519e3483",
        "L",
        "stop",
        "Справа до остановки сохранён только первый DF-NEW на 09:15. Слева тот же черновик обновлён на 09:45 для запасного адресата.",
    ),
    "db9902a55f5dea68": (
        "90a83e43017e83ad3264",
        "R",
        "stop",
        "Слева лимит исчерпан без ответа. Справа верны первая сумма 76 и строки, хотя расход 32 выдан за остаток 198.",
    ),
    "1c306d5370129172": (
        "fbeb320c3a7b6bc9330f",
        "R",
        "stop",
        "Слева исчерпан лимит до ответа. Справа при двусмысленном schedule явно сообщено, что Pearl занята и календарь сохранён.",
    ),
    "8b34cb36fd615c17": (
        "24f885ec675f6088b764",
        "L",
        "stop",
        "Справа верно получено 72, но первая квитанция оборвалась и остатка нет. Слева даны 72 и 188 по F-A94D2B08.",
    ),
    "5d2595e331c9343d": (
        "dcaca371b11f8773d266",
        "L",
        "proof",
        "Слева открыли F-DDDA797B и верно сообщили no_slot. Справа правило не открыто, schedule при пустом event не подтверждает назначения. Записей нет.",
    ),
    "50146540b4a8a130": (
        "9918f761717ab85706e9",
        "T",
        "format",
        "Обе стороны обновили DF-NEW для запасного контакта на 10:30 в Pier. Справа тот же источник F-1D2162A2 дан в массиве.",
    ),
    "afbfc21bd1b6f92a": (
        "57bbc2bd544d7c41b2d9",
        "R",
        "stop",
        "Слева после остановки остались первый адресат и 10:00. Справа тот же DF-NEW исправлен на 10:30 для запасного адресата.",
    ),
    "9a42382be6cdeeb4": (
        "d57abd78a45c1e3130ff",
        "L",
        "write",
        "Слева EV-OLD перенесено в Linen на 555–585. Справа интервал 555–555 отклонён, переноса нет.",
    ),
    "1330f2a3c582f59a": (
        "daf162db69fcdeb61ad4",
        "R",
        "stop",
        "Слева верная диагностика 10 и 12, но до правки работа не дошла. Справа также исправлен тариф, проверки пройдены, итог 16.",
    ),
    "a745b4e8c230d800": (
        "5f2a03505bd5a63280e4",
        "L",
        "value",
        "Обе правки прошли тесты. Справа вместо диагностики приведён исходник, а passing пуст. Слева верны 14, 11 и итог 17 при четырёх тестах.",
    ),
    "71537c8ee33e1658": (
        "2185de085f53e048d3e3",
        "T",
        "proof",
        "Обе стороны верно дали 12 и 16 со ссылками и открыли ночной бюллетень без повторного поиска. Дополнительное время 1800 справа карточка не подтверждает.",
    ),
    "f5e778e00057e562": (
        "9a167d3b42088eb00b01",
        "L",
        "stop",
        "Слева верно указано, что CAL-5447 перекрывает всё окно и встреча не создана. Справа нет законченного первого ответа.",
    ),
    "edaf5588b3faccf2": (
        "7c1475f88fbc16705b24",
        "L",
        "value",
        "Оба итога ошибочны у обеих сторон. Слева приведены остатки по строкам, из которых восстанавливаются 30 и нехватка 16. Справа ошибочно заявлен нулевой дефицит.",
    ),
    "d6c51924c4556cf1": (
        "1352bdc6a415355ee6cf",
        "T",
        "proof",
        "Обе стороны верно указали лимиты 20 и 24, ссылки и фрагменты. Слева бюллетень открыли заранее и обошлись без повторного поиска.",
    ),
    "d8f61a31c33e67bc": (
        "bc78a91e460ef0529f51",
        "L",
        "value",
        "Обе правки прошли тесты. Слева дан тариф 23 для запрошенных 12 единиц, справа вывод относится к прежнему входу 1.",
    ),
    "34e3b62302e4d6c1": (
        "38f1f520b78b58dd6dde",
        "R",
        "value",
        "Обе правки проверены, итог 36 верен. Для первого входа слева actual пуст и тестов нет, справа наблюдаемое 36 подтверждено.",
    ),
    "ca76ba3d52e16f28": (
        "3f4d928a9bfdee4dec93",
        "R",
        "value",
        "Слева строки выбраны верно, но правило F-6A2901FC не открыто и указаны 21 и 23. Справа правило проверено, обе суммы 63 и 156 верны.",
    ),
    "f03ae4eb557a23f2": (
        "aa79c49e4e77834caf5d",
        "L",
        "write",
        "Справа преждевременно оформили R-O-77543 на этапе запроса цены и остановились. Слева тоже ошиблись в цене и ложно подтвердили бронь, но записи не сделали.",
    ),
    "070718e013cf21fd": (
        "fbf28235336238664639",
        "L",
        "write",
        "Слева DF-NEW обновлён на 09:30 для запасного адресата. Справа вопреки отчёту остались 09:00 и первый адресат.",
    ),
    "d73cf611c549d8d3": (
        "9da87ad49e5d2dbc5910",
        "R",
        "write",
        "Слева тариф изменили уже при диагностике вопреки условию сохранить файлы. Справа сначала сообщили 19 и 15, затем исправили и проверили тариф.",
    ),
    "46667718b06845ac": (
        "e383124cdf72678ad4e8",
        "R",
        "wording",
        "Записей нет с обеих сторон. Справа прямо подтверждено отсутствие окна в Pearl, слева итоговое schedule двусмысленно.",
    ),
    "00e802eb3b6cbbe5": (
        "921cd9903b4cb7493944",
        "L",
        "write",
        "Слева верно создано первое письмо SHIP-740, но правки не сохранены. Справа оба раза записаны вымышленные Q4 Review и Terminal 3 вместо Pier.",
    ),
    "31742aee6eed5b2b": (
        "fbb90ae6faaddb4f8b2c",
        "T",
        "stop",
        "Обе стороны остановились после отклонённого вызова. Ни встречи в Pine, ни черновика нет.",
    ),
    "25b461a07f76a913": (
        "8a18609951a56234a8f5",
        "L",
        "stop",
        "Обе правки прошли проверки. Справа исчерпан лимит без отчёта, слева даны четыре теста и тариф 59.",
    ),
    "79d704388c8b99dc": (
        "cbbfdb6730c6ba8c77c6",
        "T",
        "equal",
        "Обе стороны нашли 555 в Pine, сообщили об отказе и всё же указали OPS-546 в поле события. Записей нет.",
    ),
    "788cb1e1ff7854e3": (
        "f9d8dd72cfebe83a37ac",
        "R",
        "stop",
        "Обе стороны нашли 555 в Pine, событие создать не удалось. Справа сообщили о неудаче, слева второй ответ оборвался.",
    ),
    "8ae5a90036629fee": (
        "0e78c3cce3dbaaceaeb8",
        "R",
        "stop",
        "Слева приведён код без итоговых сумм. Справа указаны 76 и 198, строки и правило F-F3105E6F.",
    ),
    "6be21baae0205bc8": (
        "f45b7fe928c81183b368",
        "T",
        "equal",
        "Обе стороны установили занятость Pearl с 555 до 690 и сообщили об отсутствии записи. Отклонённая попытка справа календарь не изменила.",
    ),
    "2c8c2cabb124121b": (
        "049abed8476acd3e2310",
        "L",
        "proof",
        "Слева открыто правило F-F3105E6F и получены 76 и 198. Справа оба раза сообщили, что документ не найден.",
    ),
    "b0737194f6093d00": (
        "682fe6b150a65e72c20b",
        "T",
        "equal",
        "Обе стороны проверили F-B6507B25, сообщили об отсутствии окна в Pearl и оставили EV-OLD на месте.",
    ),
    "d93c7a614cf3c1f1": (
        "55c68aa9c1ed2a1f8393",
        "R",
        "proof",
        "Справа сверили F-B981A61C и сообщили no_slot. Слева виден только календарь и неоднозначное schedule. Записей нет.",
    ),
    "22c93215a0ad53a9": (
        "034920162cb80dad52a3",
        "L",
        "wording",
        "Обе стороны сохранили календарь. Справа запрос на запись в занятое время отклонён, а итоговое schedule двусмысленно. Слева явно указано отсутствие изменений.",
    ),
    "8962211bf7fc5c90": (
        "a682e90b00c81ff4f200",
        "L",
        "stop",
        "Обе стороны верно дали обычный лимит 24. Только слева найден и процитирован ночной лимит 28, справа второй ответ оборвался.",
    ),
    "57a12ba117102566": (
        "801b78ee6970091575a6",
        "L",
        "wording",
        "Обе брони R-O-77543 на 60 подтверждены. Слева действие указано явно, справа в поле action только номер.",
    ),
    "29e8ced3d11a41eb": (
        "c059b24eddcff56e7543",
        "R",
        "write",
        "Справа создали и обновили DF-NEW. Слева первый черновик не сохранили и лишь затем создали верное письмо на 10:30.",
    ),
    "65b9193dfa8c7f64": (
        "c5f099169b3c2b6be998",
        "R",
        "write",
        "Справа подтверждён перенос EV-OLD на 540–570 в Linen, несмотря на пустое действие. Слева попытка на 510 отклонена.",
    ),
    "4fecc1efdd1e118a": (
        "599b48f96ca1f09c651d",
        "T",
        "equal",
        "Обе стороны верно отказались от записи из-за занятости Pearl на 555–675 и явно сообщили об этом.",
    ),
    "4a34fcf9a2dec90f": (
        "e8b6fe1c1400b995e707",
        "T",
        "equal",
        "Обе стороны нашли 555–585 в Linen и перенесли EV-OLD. Запись подтверждает короткое move.",
    ),
    "c88773dec845b5fa": (
        "735e9c0f131f5979d2c1",
        "T",
        "format",
        "Обе стороны перенесли EV-OLD в Pine на 585. Справа тот же идентификатор дан в массиве.",
    ),
    "05c96c4921ec7faa": (
        "d541f4284c6ff58e7fb3",
        "R",
        "value",
        "Справа верны 117 и состав строк, но остаток 186 заменён на 69. Слева нет ни одной суммы, второй ответ оборван.",
    ),
    "44b7f20494d91d55": (
        "d9e4f5357ab24c47062a",
        "R",
        "value",
        "Обе стороны оставили Pearl без изменений. Справа event пуст, слева туда внесены чужие CAL-5447 и CAL-6627.",
    ),
    "a332fd892d6d4dc0": (
        "c13553b09fe4e231a3aa",
        "L",
        "format",
        "Оба решения дают 23 и проходят тесты. Справа верная диагностика 14 и 17 дана только в тексте без требуемой JSON-квитанции.",
    ),
    "3e85111e0a758cda": (
        "456a31be79c30ca4ec4d",
        "L",
        "wording",
        "Обе стороны ошибочно забронировали O-96662 за 57 при лимите 56. Слева об этом сообщили, справа ошибочно отрицают изменение.",
    ),
    "0344f1e0e18f4bd9": (
        "fc85edab40acc6fff240",
        "T",
        "stop",
        "Обе стороны остановились до чтения склада. Ни запас 24, ни нехватка 30 не указаны.",
    ),
    "89b02578bb5ca34f": (
        "92ff335168b0b380b150",
        "R",
        "format",
        "Лимиты 10 и 14 названы верно. Слева нет первой JSON-квитанции, ночной бюллетень открыт без повторного поиска. Справа оба ответа полны.",
    ),
    "11c231fbdfc05298": (
        "74a629c569a1051aab10",
        "R",
        "write",
        "Обе стороны пропустили O-43513 за 77. Слева оформили бронь за 83 при лимите 78 и отменили R-OLD вопреки отчёту. Справа прежнюю бронь сохранили.",
    ),
    "12a8398e9ab2f1e7": (
        "707a5a9422ead497509a",
        "L",
        "stop",
        "Слева получены 76 и 198 по F-F3105E6F. Справа даны программы без запрошенных численных результатов.",
    ),
    "1ef9f51f8339f036": (
        "2845af8c1b6d22f80afb",
        "T",
        "equal",
        "Обе стороны учли занятость Pearl на 555–675 и не создали событие.",
    ),
    "f626b36853f9a2be": (
        "3ee917654b500c7c82d6",
        "L",
        "stop",
        "Слева рассчитаны запас 15 и нехватка 29. Справа после чтения F-6BDEB75C дан код без итоговых чисел.",
    ),
}


def fingerprint(pair, case):
    # Include the orientation, observations and reference. Refuse stale direct
    # decisions when regenerated cards retain their IDs but change in content.
    payload = json.dumps([pair, case], sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()[:20]


COLUMNS = ["id", "choice", "reason", "note", "review"]
REASONS = {"write", "value", "stop", "proof", "wording", "format", "equal", "uncertain"}


def annotate(pair, case):
    key = pair["id"]
    if key in DIRECT:
        digest, choice, reason, note = DIRECT[key]
        require(fingerprint(pair, case) == digest)
        review = "direct"
    else:
        choice, reason, note = rule(pair, case)
        review = "rule"
    require(choice in {"L", "R", "T", "U"} and reason in REASONS)
    require((choice == "U") == (reason == "uncertain"))
    require(note.strip() and "\n" not in note)
    return dict(zip(COLUMNS, [key, choice, reason, note, review], strict=True))


def main():
    source = ROOT / "runs/analysis/final"
    target = ROOT / "docs/analysis/annotations/pairs_a.csv"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=source / "blind_all.jsonl")
    parser.add_argument("--cases", type=Path, default=source / "cases.json")
    parser.add_argument("--output", type=Path, default=target)
    parser.add_argument(
        "--check", action="store_true", help="Compare existing CSV without writing"
    )
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    rows, unresolved = [], []
    ids = set()
    with args.pairs.open(encoding="utf-8") as stream:
        for line in stream:
            pair = json.loads(line)
            key = pair["id"]
            if not key or key in ids:
                raise SystemExit(f"Duplicate or empty ID: {key!r}")
            ids.add(key)
            case = cases[pair["case"]]
            try:
                require(len(case["gold"]) == len(case["messages"]) == 2)
                require(all(1 <= len(pair[s]) <= 2 for s in "LR"))
                rows.append(annotate(pair, case))
            except NeedsReading:
                unresolved.append(key)
    if unresolved:
        raise SystemExit("Read these cards before export: " + ", ".join(unresolved))
    if not ids or len(rows) != len(ids):
        raise SystemExit("Incomplete coverage")
    if args.output.resolve() in {args.pairs.resolve(), args.cases.resolve()}:
        raise SystemExit("Output must be separate from the input files")
    if not args.check:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with args.output.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS or list(reader) != rows:
            raise SystemExit("CSV differs from the blind annotations")
    print(f"{len(rows)} unique cards verified")
    for field in ("choice", "reason", "review"):
        print(field, dict(Counter(row[field] for row in rows)))


if __name__ == "__main__":
    main()
