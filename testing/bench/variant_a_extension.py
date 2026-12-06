"""An additive, post-registration coverage amendment for the original Workbench panel."""

import csv
import io
import itertools
import sqlite3
from contextlib import closing
from pathlib import Path

from scripts import variant_a_retry_once as history
from tcin_harness import paid_transport as paid
from testing.bench import journal
from testing.bench import variant_a_runner as runner
from testing.bench import variant_a_store as store
from testing.bench.run_v2 import DATA, ROOT, corpus
from testing.bench.variant_a_design import FROZEN, STUDY

CONFIG = ROOT / "configs/variant-a-extension.json"
ROUTES = ROOT / "configs/variant_a_extension_routes.json"
CLAUDE = "claude-agent-sdk"
FOUR = "qwen3-4b"
FINAL = {"completed", "actor_failure"}
KEYS = ("actor", "harness", "condition", "case_id")
GROUPS = ("original", "old_4b", "old_claude", "new_legacy", "new_4b", "new_claude")


def require(ok, message):
    """Reject drift even when Python assertions are disabled."""
    if not ok:
        raise ValueError(message)


def design():
    """Preserve every original case, block, hypothesis, seed and limit."""
    amendment = journal.read_json(CONFIG)
    require(history.sha(FROZEN) == amendment["parent_design_sha256"], "Parent changed")
    base = journal.read_json(FROZEN)
    cfg = base["config"]
    routes = journal.read_json(ROUTES)
    old = [a["id"] for a in cfg["actors"]]
    actors = routes["actors"]
    require([a["id"] for a in actors] == old + amendment["extra_actors"], "Actor drift")
    manifest, cases, _ = corpus(DATA)
    require(manifest["sha256"] == base["cases_sha256"], "Workbench changed")
    panel = list(itertools.chain.from_iterable(base["blocks"]))
    require(sorted(panel) == sorted(cases) and len(panel) == 80, "Panel mismatch")
    return {
        "amendment": amendment,
        "routes_sha256": history.sha(ROUTES),
        "original_actors": old,
        "blocks": base["blocks"],
        "config": {
            **cfg,
            "actors": actors,
            "harnesses": cfg["harnesses"] + [amendment["extra_harness"]],
            "conditions": [*cfg["conditions"], amendment["extra_condition"]],
        },
    }


def route(actor):
    """Translate a checked catalogue entry to the financial transport contract."""
    require(actor["service_tier"] in (None, "flex"), "Unsupported service tier")
    require(
        (actor["service_tier"] == "flex")
        == (
            actor["id"] == "meta-llama/llama-4-scout"
            and actor["route"] == "deepinfra/fp8/flex"
        ),
        "Unexpected tier",
    )
    return paid.Route(
        actor["route"],
        actor["provider_name"],
        actor["canonical_slug"],
        *(
            str(actor[k + "_usd_per_million"])
            for k in ("input", "output", "max_input", "max_output")
        ),
        actor["context_length"],
    )


def register(d, ledger, *, moved=False):
    """Add routes in the dedicated dispatcher only. Keep historical DeepSeek tariffs."""
    from decimal import Decimal

    with history.db(ledger) as db:
        for a in d["config"]["actors"]:
            from scripts import variant_a_glm_transition as glm

            model = a["id"]
            if moved and model == glm.ACTOR:
                a = glm.quote()
            r = route(a)
            if model in d["original_actors"]:
                old = paid.tariff.active_route(db, model)
                require(
                    (old.tag, old.provider, old.canonical, old.context_limit)
                    == (r.tag, r.provider, r.canonical, r.context_limit)
                    and all(
                        Decimal(getattr(old, k)) == Decimal(getattr(r, k))
                        for k in (
                            "input_rate",
                            "output_rate",
                            "max_input_rate",
                            "max_output_rate",
                        )
                    ),
                    "Legacy route changed",
                )
            else:
                require(paid.ROUTES.setdefault(model, r) == r, "Conflicting route")


def group(d, actor, harness, condition):
    """Return a disjoint accounting category even for three-way intersections."""
    old = actor in d["original_actors"]
    if harness == CLAUDE:
        return "old_claude" if old else "new_claude"
    if condition == FOUR:
        return "old_4b" if old else "new_4b"
    return "original" if old else "new_legacy"


def cells(d):
    cfg = d["config"]
    return itertools.product(
        [a["id"] for a in cfg["actors"]],
        [h["id"] for h in cfg["harnesses"]],
        cfg["conditions"],
    )


def jobs(d):
    """Finish old-actor coverage first, with the same ten families in every block."""
    panels = list(cells(d))
    for old in (True, False):
        for block, cases in enumerate(d["blocks"], 1):
            for case in cases:
                for cell in sorted(
                    panels, key=lambda c: journal.digest([10000, case, c])
                ):
                    if (cell[0] in d["original_actors"]) == old:
                        yield block, group(d, *cell), (*cell, case)


def probes(d):
    """Only previously unseen actor/harness pairs need a two-turn transport test."""
    return sorted(
        {(a, h) for a, h, _ in cells(d) if a not in d["original_actors"] or h == CLAUDE}
    )


def billing_id(job, original=False):
    """Preserve public case IDs. Namespace new financial scopes past sealed blocks."""
    a, h, c, k = job
    return runner.episode_key("ordinary", a, h, c, k if original else "extend-" + k)


def scopes(d):
    tags = {a["id"]: a["route"] for a in d["config"]["actors"]}
    for a, h in probes(d):
        ident = f"qualification-stock-{d['amendment']['qualification_attempt']:02}"
        yield (
            runner.episode_key("qualification", a, h, "qualification", ident),
            a,
            h,
            "qualification",
            "qualification",
            tags[a],
        )
    for _, category, job in jobs(d):
        if category != "original":
            yield (billing_id(job), *job[:3], "ordinary", tags[job[0]])


def first_probe(d, actor, harness):
    """Require fresh evidence after changing Claude replay or Scout wire formatting."""
    if harness == CLAUDE or actor == "meta-llama/llama-4-scout":
        return 94
    return d["amendment"]["qualification_attempt"]


def diagnostic_scopes(d, attempt=92):
    """Allow only two distinct transport diagnostics outside ordinary data."""
    require(attempt in range(92, 97), "Unknown transport diagnostic")
    tags = {a["id"]: a["route"] for a in d["config"]["actors"]}
    for a, h in probes(d):
        if attempt >= 94 and first_probe(d, a, h) != 94:
            continue
        yield (
            runner.episode_key(
                "qualification", a, h, "qualification", f"qualification-stock-{attempt}"
            ),
            a,
            h,
            "qualification",
            "qualification",
            tags[a],
        )


def verify_original(study, d):
    """Check all original hashes, including the links to selected repeats."""
    index = history.child_of(study) / "paired-files.csv"
    require(history.sha(index) == d["amendment"]["parent_index_sha256"], "Index drift")
    with index.open() as f:
        rows = {tuple(r[k] for k in KEYS): r for r in csv.DictReader(f)}
    expected = {j for _, g, j in jobs(d) if g == "original"}
    require(rows.keys() == expected and len(rows) == 3600, "Incomplete original panel")
    require(
        sum(bool(r["retry_receipt"]) for r in rows.values()) == 653, "Repeat mismatch"
    )
    with store._database(study, readonly=True) as db:
        for row in db.execute("SELECT * FROM episodes"):
            key = tuple(row[k] for k in KEYS)
            if key not in rows:
                continue
            old = rows[key]
            require(
                old["primary_id"] == row["episode_id"]
                and old["billing_id"] == billing_id(key, True)
                and old["status"] == row["status"]
                and old["sha256"] == row["receipt_sha256"]
                and study / row["receipt_path"] == study.parent / old["receipt"],
                "Original identity drift",
            )
            for prefix in ("", "retry_"):
                if old[prefix + "receipt"]:
                    require(
                        history.sha(study.parent / old[prefix + "receipt"])
                        == old[prefix + "sha256"],
                        "Changed observation",
                    )
            old["verified"] = True
    require(all(r.get("verified") for r in rows.values()), "Missing original row")
    return rows


def snapshot(source, target):
    """Take a consistent private SQLite backup before changing any live schema."""
    require(not target.exists(), "Backup already exists")
    tmp = target.with_suffix(".pending")
    require(not tmp.exists(), "Inspect interrupted backup")
    with history.db(source) as src, closing(sqlite3.connect(tmp)) as dest:
        src.backup(dest)
        require(
            dest.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            and not dest.execute("PRAGMA foreign_key_check").fetchall(),
            "Invalid backup",
        )
    tmp.chmod(0o600)
    tmp.replace(target)
    journal.sync_directory(target.parent)


def install_panel(study, d, old):
    """Append planning metadata in the original database without changing a score."""
    planned = []
    for block, category, j in jobs(d):
        past = old.get(j, {})
        planned.append(
            (
                *j,
                block,
                category,
                billing_id(j, category == "original"),
                past.get("retry_receipt") or None,
                past.get("retry_billing_id") or None,
            )
        )
    require(
        len(planned) == 11520 and len({p[:4] for p in planned}) == 11520,
        "Duplicate panel",
    )
    with store._database(study) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS extension_plan(
          actor TEXT, harness TEXT, condition TEXT, case_id TEXT, block INTEGER,
          coverage_group TEXT, billing_id TEXT UNIQUE, retry_receipt TEXT, retry_billing_id TEXT,
          PRIMARY KEY(actor,harness,condition,case_id))""")
        if not db.execute("SELECT count(*) FROM extension_plan").fetchone()[0]:
            db.executemany(
                "INSERT INTO extension_plan VALUES(?,?,?,?,?,?,?,?,?)", planned
            )
        require(
            set(map(tuple, db.execute("SELECT * FROM extension_plan"))) == set(planned),
            "Plan drift",
        )
        require(
            not db.execute("""SELECT 1 FROM episodes LEFT JOIN extension_plan
            USING(actor,harness,condition,case_id) WHERE billing_id IS NULL""").fetchone(),
            "Unexpected observation",
        )
        db.execute("""CREATE VIEW IF NOT EXISTS combined_panel AS SELECT p.*,
          coalesce(e.status,'pending') AS status,e.episode_id,e.family,e.scored_success,
          e.receipt_path,e.receipt_sha256,e.turn_count,e.model_calls,e.input_tokens,
          e.output_tokens,e.feedback_messages,e.tool_calls,e.elapsed_seconds,e.advisor_seconds
          FROM extension_plan p LEFT JOIN episodes e USING(actor,harness,condition,case_id)""")
        for table in ("episodes", "turns"):
            for op in ("UPDATE", "DELETE"):
                db.execute(f"""CREATE TRIGGER IF NOT EXISTS protect_original_{table}_{op}
                    BEFORE {op} ON {table} WHEN EXISTS(SELECT 1 FROM episodes e JOIN extension_plan p
                    USING(actor,harness,condition,case_id) WHERE e.episode_id=OLD.episode_id
                    AND p.coverage_group='original') BEGIN SELECT RAISE(ABORT,'Sealed observation'); END""")
        db.execute("""CREATE TRIGGER IF NOT EXISTS protect_original_turn_insert BEFORE INSERT ON turns
            WHEN EXISTS(SELECT 1 FROM episodes e JOIN extension_plan p USING(actor,harness,condition,case_id)
            WHERE e.episode_id=NEW.episode_id AND p.coverage_group='original')
            BEGIN SELECT RAISE(ABORT,'Sealed observation'); END""")


def export(study):
    """Publish a single joined, resumable matrix with explicit missingness."""
    from scripts.variant_a_collection import charges, dollars
    from scripts.variant_a_diagnostics import METRICS, score

    _, _, gold = corpus(DATA)
    with history.db(study / history.LEDGER) as db:
        billing = charges(db)
        delivered = {}
        for episode, route in db.execute(
            "SELECT DISTINCT episode_id, route_tag FROM paid_requests WHERE phase='ordinary' AND status IN ('settled','quarantined_incomplete')"
        ):
            delivered.setdefault(episode, set()).add(route)
    with store._database(study, readonly=True) as db:
        rows = db.execute(
            "SELECT * FROM combined_panel ORDER BY block,case_id,actor,harness,condition"
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [c[0] for c in rows.description]
            + [
                "requests",
                "paid_usd",
                "held_usd",
                "routes",
                "delivered_routes",
                *METRICS,
            ]
        )
        counts = {}
        for row in rows:
            metrics = {}
            if row["status"] in FINAL:
                path = study / row["receipt_path"]
                require(
                    history.sha(path) == row["receipt_sha256"],
                    "Receipt changed before export",
                )
                metrics, _ = score(
                    journal.read_json(path), gold[row["case_id"]]["turns"]
                )
                require(
                    metrics["strict"] == row["scored_success"],
                    "Derived score disagrees with original",
                )
            money = billing.get(row["billing_id"])
            require(money or not metrics, "Missing payment scope")
            prices = (
                [
                    money["requests"],
                    dollars(money["paid"]),
                    dollars(money["held"]),
                    "|".join(sorted(k[6:] for k in money if k.startswith("route_"))),
                    "|".join(sorted(delivered.get(row["billing_id"], ()))),
                ]
                if money
                else [None] * 5
            )
            writer.writerow(
                [
                    *row,
                    *prices,
                    *(int(metrics[k]) if metrics else None for k in METRICS),
                ]
            )
            counts[row["status"]] = counts.get(row["status"], 0) + 1
    journal.atomic_write(study / "combined-panel.csv", buf.getvalue())
    return counts


GUARD = """CREATE TRIGGER extension_scope_guard BEFORE INSERT ON paid_requests
WHEN NEW.turn NOT IN (1,2) OR NEW.endpoint <> CASE WHEN NEW.harness_id='codex-cli'
 THEN 'responses' ELSE 'chat/completions' END OR NOT EXISTS (
 SELECT 1 FROM extension_scopes WHERE episode=NEW.episode_id AND actor=NEW.actor_id
 AND harness=NEW.harness_id AND arm=NEW.condition AND route=NEW.route_tag
 AND phase=NEW.phase AND opened=1)
BEGIN SELECT RAISE(ABORT,'Unregistered or closed extension scope'); END"""


def set_guard(db, d):
    """Replace the repeat-only allowlist on a staging copy, atomically, with all sends closed."""
    require(
        db.execute(
            "SELECT sql FROM sqlite_master WHERE name='retry_scope_guard'"
        ).fetchone()[0]
        == history.GUARD,
        "Unexpected historical admission policy",
    )
    db.execute(
        "CREATE TABLE extension_scopes(episode TEXT PRIMARY KEY,actor TEXT,harness TEXT,arm TEXT,phase TEXT,route TEXT,opened INTEGER NOT NULL DEFAULT 0)"
    )
    db.executemany(
        "INSERT INTO extension_scopes(episode,actor,harness,arm,phase,route) VALUES(?,?,?,?,?,?)",
        scopes(d),
    )
    db.execute(GUARD)
    db.execute("DROP TRIGGER retry_scope_guard")


def verify_ledger(path, d):
    """Verify every historical debit and all allowed future identities before resuming."""
    with history.db(path) as db:
        cut = d["amendment"]["financial_prefix"]
        require(history.prefix(db, cut) == cut, "Financial prefix changed")
        require(
            db.execute(
                "SELECT sql FROM sqlite_master WHERE name='extension_scope_guard'"
            ).fetchone()[0]
            == GUARD,
            "Missing admission guard",
        )
        admitted = set(
            map(
                tuple,
                db.execute(
                    "SELECT episode,actor,harness,arm,phase,route FROM extension_scopes"
                ),
            )
        )
        from scripts import variant_a_glm_transition as glm

        required = set(scopes(d))
        optional = {row for n in range(92, 97) for row in diagnostic_scopes(d, n)}
        final = glm.final_record(path.parent, db)
        boundary_final = final["after_request"] if final else 9223372036854775807
        if glm.active(path.parent):
            required = set(glm.final_scope_rows(glm.adjusted(required), final))
            optional.update(row for n in range(97, 100) for row in glm.probes(d, n))
            boundary = journal.read_json(path.parent / "extension" / glm.MARKER)[
                "after_request"
            ]
            require(
                not db.execute(
                    "SELECT 1 FROM paid_requests WHERE actor_id=? AND route_tag<>CASE WHEN id<=? OR (phase='ordinary' AND episode_id LIKE ? AND id<=?) THEN ? ELSE ? END",
                    (
                        glm.ACTOR,
                        boundary,
                        "%/extend-" + glm.FIRST,
                        boundary_final,
                        glm.ORIGINAL,
                        glm.TARGET,
                    ),
                ).fetchone(),
                "GLM epoch mismatch",
            )
        require(required <= admitted <= required | optional, "Changed admissions")
        require(
            not db.execute(
                """SELECT 1 FROM paid_requests r LEFT JOIN extension_scopes s ON
          r.episode_id=s.episode AND r.actor_id=s.actor AND r.harness_id=s.harness
          AND r.condition=s.arm AND r.phase=s.phase
          AND (r.route_tag=s.route OR
               (r.id<=? AND r.route_tag=? AND s.route=? AND r.episode_id IN
                (SELECT value FROM json_each(?))))
          WHERE r.id>? AND s.episode IS NULL""",
                (
                    boundary_final,
                    glm.ORIGINAL,
                    glm.TARGET,
                    paid._json(final["episodes"] if final else []),
                    cut["requests"],
                ),
            ).fetchone(),
            "Unknown new purchase",
        )
        if final:
            require(
                not db.execute(
                    """SELECT 1 FROM paid_requests WHERE id>? AND
                (actor_id<>? OR phase<>'ordinary' OR route_tag<>? OR
                 episode_id NOT IN (SELECT value FROM json_each(?)))""",
                    (
                        boundary_final,
                        glm.ACTOR,
                        glm.TARGET,
                        paid._json(final["episodes"]),
                    ),
                ).fetchone(),
                "Purchase outside the final migration",
            )
        offsets = tuple(
            db.execute(
                """SELECT sum(exposure),sum(CASE WHEN phase='qualification' THEN exposure ELSE 0 END)
            FROM (SELECT phase,CASE WHEN status IN ('settled','rejected') THEN coalesce(cost_pico,0)
            ELSE max(reserved_pico,coalesce(cost_pico,0)) END AS exposure FROM paid_requests WHERE id<=?)""",
                (cut["requests"],),
            ).fetchone()
        )
        require(
            cut["requests"] == 22930 and offsets == paid.study_offsets(db),
            "Unexpected budget boundary",
        )
        return history.finance(db, cut["requests"])


def stage_ledger(study, d):
    """Rehearse promotion of the latest complete ledger without touching either original."""
    folder = study / "extension"
    active = study / history.LEDGER
    latest = history.child_of(study) / history.LEDGER
    candidate = folder / "staged.sqlite3"
    with history.db(active) as primary, history.db(latest) as child:
        cut = history.prefix(primary)
        require(
            cut["requests"] == 19667 and history.prefix(child, cut) == cut,
            "Original ledger mismatch",
        )
        require(
            history.prefix(child) == d["amendment"]["financial_prefix"],
            "Unexpected repeat suffix",
        )
    if not candidate.exists():
        snapshot(latest, candidate)
        with closing(sqlite3.connect(candidate)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            set_guard(db, d)
    money = verify_ledger(candidate, d)
    require(
        not money["additional_physical"] and not money["unresolved"],
        "Staging contains purchases",
    )
    return candidate


def promote(study, d):
    """Only after approval, atomically install the verified superset at the original path."""
    ledger = study / history.LEDGER
    with paid._exclusive(ledger):
        with history.db(ledger) as db:
            active = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='extension_scope_guard'"
            ).fetchone()
        if not active:
            candidate = stage_ledger(study, d)
            backup = study / "extension" / "billing-original.sqlite3"
            if not backup.exists():
                snapshot(ledger, backup)
            with history.db(backup) as before, history.db(ledger) as now:
                require(
                    history.prefix(before, include_mutable=True)
                    == history.prefix(now, include_mutable=True),
                    "Backup changed",
                )
            require(
                not any(
                    Path(str(ledger) + k).exists() for k in ("-wal", "-shm", "-journal")
                ),
                "Open SQLite sidecars",
            )
            candidate.replace(ledger)
            journal.sync_directory(study)
        money = verify_ledger(ledger, d)
        require(not money["unresolved"], "Resolve outstanding charges before dispatch")
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("UPDATE extension_scopes SET opened=0 WHERE opened<>0")
    return money


def prepare(study=STUDY):
    """Build the shared coverage table, verify sealed observations and rehearse finance offline."""
    d = design()
    folder = study / "extension"
    journal.durable_directory(folder)
    with (
        journal.run_lock(study / "dispatcher"),
        journal.run_lock(history.child_of(study) / "dispatcher"),
    ):
        old = verify_original(study, d)
        register(d, history.child_of(study) / history.LEDGER)
        backup = folder / "outcomes-original.sqlite3"
        if not backup.exists():
            snapshot(study / store.DATABASE, backup)
        stage_ledger(study, d)
        install_panel(study, d, old)
        journal.save(folder / "design.json", d)
        journal.save(folder / "registry.json", d["config"])
        return export(study)
