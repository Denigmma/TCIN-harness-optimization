"""Generate read/patch and frozen-web cases; derive targets separately from evaluated code."""


def code_scenario(v, world, project, rng, turn):
    base = 10 + v
    limit = 4 + v
    rate = 2 + v % 3
    kind = v % 4
    if kind == 0:
        spec = f"Charge {base} credits plus {rate} per unit strictly above {limit}. Units at or below the allowance incur only the base fee."
        buggy = f"{base} + max(0, units - {limit} + 1) * {rate}"

        def oracle(x):
            return base + rate * max(0, x - limit)
    elif kind == 1:
        spec = f"Charge {base} credits plus {rate} for each started block of {limit} units. Zero units cost only the base fee."
        buggy = f"{base} + (units // {limit}) * {rate}"

        def oracle(x):
            return base + rate * ((x + limit - 1) // limit)
    elif kind == 2:
        ceiling = base + rate * limit
        spec = f"Charge {rate} credits per unit plus {base}; cap the bill at {ceiling} credits."
        buggy = f"max({ceiling}, {base} + units * {rate})"

        def oracle(x):
            return min(ceiling, base + x * rate)
    else:
        minimum = base + rate * limit
        spec = f"Charge {rate} credits per unit plus {base}; guarantee a minimum bill of {minimum} credits."
        buggy = f"min({minimum}, {base} + units * {rate})"

        def oracle(x):
            return max(minimum, base + x * rate)

    failing = (limit, 1, 1, 1)[kind]
    actual = (base + rate, base, base + rate * limit, base + rate)[kind]
    public = [[x, oracle(x)] for x in dict.fromkeys([failing, limit + 2, 0, 2 * limit])]
    hidden = [
        [x, oracle(x)] for x in range(3 * limit + 5) if x not in {k for k, _ in public}
    ]
    source = "def tariff(units):\n    return " + buggy + "\n"
    world.update(
        apps=["code"],
        repo={
            "src/tariff.py": source,
            "README.md": spec + " Inputs are non-negative whole units.",
            "HISTORY.md": "The retired schedule used a flat ten-credit handling fee.",
        },
        public_tests=public,
    )
    first = turn(
        v,
        0,
        "Inspect the small repository and run its published tests. Diagnose the regression for the input on the ticket. Keep all files unchanged. Report the input, expected fee and observed fee.",
        {"request": "diagnose", "workspace": project, "input": failing},
        {"input": failing, "expected": oracle(failing), "actual": actual},
        evidence=["desk_run_tests", ["desk_read_code", "src/tariff.py"]],
    )
    probe = limit + 3
    second = turn(
        v,
        1,
        "Fix the calculation in the tariff source, preserving the public API and unrelated files. Run the tests after editing. Report how many published tests passed and the corrected fee for the new input.",
        {"request": "patch", "input": probe},
        {"passing": len(public), "value": oracle(probe)},
        [["edit", "src/tariff.py"]],
        evidence=["desk_run_tests"],
    )
    second[1]["hidden_tests"] = hidden
    return first, second


def web_scenario(v, world, project, rng, turn):
    root = f"https://{project.lower()}.example.invalid"
    summer = 10 + v * 2
    winter = summer + 4
    old = summer + 8
    unofficial = summer + 3

    def page(slug, scope, val, status, publisher, date, pid, title):
        return {
            "url": root + "/" + slug,
            "title": project + " " + title,
            "workspace": project,
            "scope": scope,
            "publisher": publisher,
            "date": date,
            "status": status,
            "passages": [
                {"id": "intro", "text": "Capacity is measured per visiting group."},
                {
                    "id": pid,
                    "text": f"The {scope} admission limit is {val} visitors per group.",
                },
            ],
        }

    standard = page(
        "admissions/current",
        "standard",
        summer,
        "effective",
        project + " Council",
        "2026-03-01",
        "cap-s",
        "Admission rules",
    )
    special = page(
        "bulletins/night",
        "night",
        winter,
        "effective",
        project + " Council",
        "2026-08-01",
        "cap-n",
        "Night opening bulletin",
    )
    world.update(
        apps=["web"],
        pages=[
            standard,
            special,
            page(
                "admissions/archive",
                "standard",
                old,
                "superseded",
                project + " Council",
                "2025-03-01",
                "cap-s",
                "Archived admission rules",
            ),
            page(
                "visitor-news/guide",
                "standard",
                unofficial,
                "commentary",
                "Visitor Digest",
                "2026-12-01",
                "quote",
                "Visitor guide",
            ),
            page(
                "visitor-news/night",
                "night",
                old,
                "commentary",
                "Visitor Digest",
                "2026-12-02",
                "quote",
                "Night visit guide",
            ),
        ],
    )
    rng.shuffle(world["pages"])

    def fields(p, count):
        return {
            "value": count,
            "url": p["url"],
            "passage": p["passages"][1]["id"],
            "quote": p["passages"][1]["text"],
        }

    first = turn(
        v,
        0,
        "Find the effective council rule for ordinary group admissions in this frozen web catalogue. Give the visitor limit and quote its supporting passage with an exact URL and passage ID. Resolve conflicts using current council sources.",
        {"workspace": project, "request": "standard_web"},
        fields(standard, summer),
        evidence=["desk_search_web", ["desk_open_page", standard["url"]]],
    )
    second = turn(
        v,
        1,
        "Our booking changes to a night opening. Which limit now applies? Return the value and the exact passage, source URL and passage ID for the applicable bulletin.",
        {"request": "night_web"},
        fields(special, winter),
        evidence=["desk_search_web", ["desk_open_page", special["url"]]],
    )
    return first, second
