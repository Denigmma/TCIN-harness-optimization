"""Plan or run one separate technical repeat per terminal Variant A actor failure.

The default is offline and read-only. Production requires the complete eighth
block, the canonical primary directory and --live. See docs/variant-a-retry-once.md.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from pathlib import Path
from zipfile import ZipFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from local_inference import evidence
from scripts.report_variant_a_strata import closed, unpack
from tcin_harness import paid_tariff
from tcin_harness import paid_transport as paid
from testing.bench import journal
from testing.bench import variant_a_report as report
from testing.bench import variant_a_runner as runner
from testing.bench import variant_a_store as store
from testing.bench import variant_a_study as main_study
from testing.bench import variant_a_waves as waves
from testing.bench.run_v2 import DATA, corpus
from testing.bench.variant_a_design import CONFIG, FROZEN, STUDY, ordered_jobs, plan
from testing.bench.variant_a_drain import DispatcherControl, OperatorDrain
from testing.bench.variant_a_gate import scoped_requests

VERSION = "variant-a-actor-retry-once-v1"
PREFIX = "retry1-"
LEDGER = "billing.sqlite3"
MARKER = "retry-once-handoff.json"
PICO = 10**12
FINAL = {"completed", "actor_failure"}
ISOLATED = {
    "quarantined_incomplete",
    "quarantined_429",
    "quarantined_price_refusal",
    "quarantined_undelivered_504",
    "quarantined_undelivered_responses",
}
TABLES = {
    "paid_requests": "id",
    "paid_audits": "id",
    "paid_request_tariffs": "request_id",
    "paid_response_errors": "request_id",
    "paid_metadata": "key",
}
MUTABLE = {"429_dispatch_limit_pico", "429_not_before"}
GUARD = """CREATE TRIGGER retry_scope_guard BEFORE INSERT ON paid_requests
WHEN NEW.phase <> 'ordinary' OR NEW.turn NOT IN (1,2) OR NOT EXISTS (
 SELECT 1 FROM retry_scopes WHERE episode=NEW.episode_id AND actor=NEW.actor_id
 AND harness=NEW.harness_id AND arm=NEW.condition AND route=NEW.route_tag AND opened=1
)
BEGIN SELECT RAISE(ABORT,'Unregistered or closed supplementary scope'); END"""
read = journal.read_json
sha = main_study.file_hash
digest = journal.digest


class Stop(RuntimeError):
    """A fixed, content-free diagnostic suitable for a private operator console."""


def require(ok, message):
    if not ok:
        raise Stop(message)


def child_of(primary):
    return primary.with_name(primary.name + "-retry-once")


def receipt_path(study, job):
    return report.arm_path(study, *job[:3]) / (job[3] + ".json")


def scope(job):
    return runner.episode_key("ordinary", *job)


@contextmanager
def db(path):
    """Read a consistent database snapshot without creating a missing ledger."""
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    ) as con:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only=ON")
        con.execute("BEGIN")
        yield con


def prefix(con, cut=None, *, include_mutable=False):
    """Hash complete logical records in key order, independent of SQLite page layout."""
    tables = {
        r[0]
        for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    tables.difference_update({"retry_owner", "retry_scopes"})
    if cut is not None:
        # The extension checks its new admission table separately. A historical
        # prefix digest covers only the original finance records up to that cut.
        tables.discard("extension_scopes")
    require(
        {"paid_requests", "paid_audits", "paid_metadata"} <= tables <= TABLES.keys(),
        "Unexpected ledger schema",
    )
    if cut is None:
        cut = {
            k: con.execute(f"SELECT coalesce(max(id),0) FROM paid_{k}").fetchone()[0]
            for k in ("requests", "audits")
        }
    excluded = set(MUTABLE)
    # This later amendment has its own immutable audit event. Reconstruct
    # only prefixes that predate the event without projecting its metadata
    # backwards into those historical digests.
    if (
        cut["requests"] in (22930, 71142)
        and con.execute(
            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='extension_scope_guard'"
        ).fetchone()
        and con.execute(
            "SELECT 1 FROM paid_audits WHERE id>? AND event='glm_final_transition'",
            (cut["audits"],),
        ).fetchone()
    ):
        excluded.add("glm_final_transition")
    h = hashlib.sha256()
    for table in sorted(tables):
        field = TABLES[table]
        if field == "key":
            clause, params = (
                ("", ())
                if include_mutable
                else (
                    " WHERE key NOT IN (" + ",".join("?" for _ in excluded) + ")",
                    tuple(sorted(excluded)),
                )
            )
        else:
            clause, params = (
                f" WHERE {field}<=?",
                (cut["audits" if table == "paid_audits" else "requests"],),
            )
        rows = con.execute(f"SELECT * FROM {table}{clause} ORDER BY {field}", params)
        for row in rows:
            values = [
                {"blob": hashlib.sha256(x).hexdigest()} if isinstance(x, bytes) else x
                for x in row
            ]
            h.update(
                json.dumps(
                    [table, values],
                    ensure_ascii=True,
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
                + b"\n"
            )
    return {
        "requests": cut["requests"],
        "audits": cut["audits"],
        "sha256": h.hexdigest(),
    }


def finance(con, after=0):
    """Keep all primary and secondary costs and open reserves in integer picodollars."""
    paid_total = held = extra = extra_held = qual = physical = 0
    unresolved = []
    for r in con.execute(
        "SELECT id,phase,status,cost_pico,reserved_pico FROM paid_requests"
    ):
        cost = r["cost_pico"] or 0
        require(
            cost >= 0
            and r["reserved_pico"] >= 0
            and r["phase"] in {"ordinary", "qualification"}
            and (r["status"] != "settled" or r["cost_pico"] is not None),
            "Invalid billing amounts",
        )
        reserve = (
            0
            if r["status"] in {"settled", "rejected"}
            else max(0, r["reserved_pico"] - cost)
        )
        paid_total += cost
        held += reserve
        if r["phase"] == "qualification":
            qual += cost + reserve
        if r["id"] > after:
            extra += cost
            extra_held += reserve
            physical += 1
        if r["status"] not in ISOLATED | {"settled", "rejected"}:
            unresolved.append(r["id"])
    past, past_qual = paid.study_offsets(con)
    require(
        qual <= PICO + past_qual and paid_total + held <= 36 * PICO + past,
        "Registered spending ceiling exceeded",
    )
    require(
        not con.execute(
            "SELECT 1 FROM paid_metadata WHERE key='provider_transfer_hold'"
        ).fetchone(),
        "Provider transfer unresolved",
    )
    return {
        "confirmed_pico": paid_total,
        "held_pico": held,
        "remaining_pico": 36 * PICO + past - paid_total - held,
        "additional_confirmed_pico": extra,
        "additional_held_pico": extra_held,
        "additional_physical": physical,
        "unresolved": unresolved,
    }


def ordered(failures, seed):
    """Round-robin cells. Fix cell and within-cell order before observing any repeats."""
    groups = defaultdict(list)
    for job in failures:
        groups[job[:3]].append(job)
    ranked = []
    for cell, jobs in groups.items():
        jobs.sort(key=lambda j: digest([VERSION, seed, "case", j]))
        ranked.extend(
            (i, digest([VERSION, seed, "cell", i, cell]), job)
            for i, job in enumerate(jobs)
        )
    return [job for _, _, job in sorted(ranked)]


def assignments(failures, seed):
    """Mint a fresh billing and filesystem identity, preserving all scientific inputs."""
    return [
        {
            "source": list(j),
            "job": [*j[:3], PREFIX + j[3]],
            "receipt_sha256": failures[j],
        }
        for j in ordered(failures, seed)
    ]


def public_inputs(entry, cases, gold):
    """The case identifier is used for persistence only. Prompts, family and world stay fixed."""
    old, new = entry["source"][3], entry["job"][3]
    require(
        new == PREFIX + old
        and new not in cases
        and entry["source"][:3] == entry["job"][:3],
        "Case alias collision",
    )
    return {new: {**copy.deepcopy(cases[old]), "id": new}}, {
        new: copy.deepcopy(gold[old])
    }


def inventory(study, design, index):
    """Re-grade the sealed primary, verify migration evidence and select only terminal failures."""
    result = report.build(study)
    closed(result, index)
    require(
        result["design_sha256"] == digest(design) and store.check(study, design)["ok"],
        "Primary outcome index mismatch",
    )
    epoch = main_study.verify_provider_record(study, design, reporting=True)
    boundary = (epoch["approval"]["after_block"] if epoch else 0) or 0
    copies = {
        str(p.relative_to(study)): sha(p)
        for mask in ("protocol/*.json", "qualification/**/*.json")
        for p in study.glob(mask)
    }
    failures = {}
    receipts = {}
    scopes = set()
    for block in range(1, index + 1):
        for job in ordered_jobs(design, block):
            file = receipt_path(study, job)
            rel = str(file.relative_to(study))
            receipts[rel] = sha(file)
            scopes.add(scope(job))
            if block <= boundary:
                copies[rel] = receipts[rel]
            if read(file)["status"] == "actor_failure":
                failures[job] = receipts[rel]
    with db(study / LEDGER) as con:
        require(
            con.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "Damaged primary ledger",
        )
        require(
            {
                r[0]
                for r in con.execute(
                    "SELECT DISTINCT episode_id FROM paid_requests WHERE phase='ordinary'"
                )
            }
            == scopes,
            "Primary billing coverage differs",
        )
        # The per-turn gate checks physical replacements and explicitly verifies
        # delivered responses whose final provider charge remains quarantined.
        for block in range(1, index + 1):
            for job in ordered_jobs(design, block):
                actor, harness, arm, _ = job
                for turn, item in enumerate(read(receipt_path(study, job))["turns"], 1):
                    effective = scoped_requests(
                        con, (scope(job), turn, harness, arm, actor, "ordinary")
                    )
                    require(
                        len(effective) == item["metrics"]["model_calls"]
                        and all(r["status"] == "settled" for r in effective.values()),
                        "Primary turn lacks a complete delivered payment prefix",
                    )
        history = prefix(con)
        full = prefix(con, include_mutable=True)
        money = finance(con, history["requests"])
        require(not money["unresolved"], "Primary billing is unresolved")
        routes = {
            a["id"]: paid_tariff.active_route(con, a["id"]).tag
            for a in design["config"]["actors"]
        }
    return {
        "protocol": VERSION,
        "design_sha256": digest(design),
        "blocks": index,
        "history": history,
        "initial_ledger": full,
        "initial_finance": money,
        "primary_receipts_sha256": digest(receipts),
        "copy_files": copies,
        "routes": routes,
        "activation_sha256": evidence.activation(study / "advisor", design),
        "jobs": assignments(failures, design["config"]["seed"]),
    }


def archive_path(primary, index):
    return primary / "backups" / f"block-{index:02}.zip"


def frozen(primary, design, index, *, preview=False):
    """Always derive the population from a private extraction of a checksummed closed ZIP."""
    require(1 <= index <= len(design["blocks"]), "Invalid archive index")
    require(
        preview or index == len(design["blocks"]) == 8,
        "Only the complete eighth archive can be continued",
    )
    archives = {}
    for n in range(1, index + 1):
        path = archive_path(primary, n)
        require(
            path.is_file() and path.with_suffix(".sha256").is_file(),
            "Required closed block archive is absent",
        )
        archives[path.name] = sha(path)
        require(
            archives[path.name] == path.with_suffix(".sha256").read_text().strip(),
            "Block checksum mismatch",
        )
    with tempfile.TemporaryDirectory(prefix="tcin-retry-check-") as tmp:
        study = Path(tmp)
        require(
            unpack(archive_path(primary, index), study) == index,
            "Archive index differs",
        )
        spec = inventory(study, design, index)
    spec["archives"] = archives
    if preview:
        return spec
    require(
        not primary.is_symlink() and not (primary / "advisor").is_symlink(),
        "Unexpected primary alias",
    )
    with db(primary / LEDGER) as con:
        require(
            prefix(con, include_mutable=True) == spec["initial_ledger"],
            "Primary ledger changed after closure",
        )
    receipts = {
        str(p.relative_to(primary)): sha(p)
        for p in primary.glob("arms/*/*/*/receipts/*.json")
    }
    require(
        digest(receipts) == spec["primary_receipts_sha256"]
        and store.check(primary, design)["ok"],
        "Primary receipts changed after closure",
    )
    require(
        evidence.activation(primary / "advisor", design) == spec["activation_sha256"],
        "Different advisor activation",
    )
    check_files(primary, spec)
    main_study.verify_provider_record(primary, design)
    return spec


def check_files(study, spec):
    """Verify the qualification, runtime lineage and receipts needed for provider epoch checks."""
    for name, expected in spec["copy_files"].items():
        path = study / name
        require(
            not path.is_symlink() and sha(path) == expected,
            "An inherited protocol input changed",
        )


def file_id(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def marker(primary):
    return primary / MARKER


def claims(primary):
    return primary / "retry-once-claims"


def token(primary, job):
    return claims(primary) / (digest(job) + ".json")


def ensure_unique_path(primary):
    """Never point a new study at a clone, an alternate wallet or an existing unrelated run."""
    child = child_of(primary)
    require(
        not child.is_symlink()
        and not marker(primary).is_symlink()
        and not claims(primary).is_symlink(),
        "Refusing aliased continuation",
    )
    return child


def permissions(spec):
    """Only the new identities and current pinned routes can reserve more funds."""
    return sorted(
        (scope(j), j[0], j[1], j[2], spec["routes"][j[0]]) for j in registered(spec)
    )


def admission(child, job, opened):
    """Keep the SQL admission gate closed outside a registered runner invocation."""
    with closing(sqlite3.connect(child / LEDGER, timeout=30)) as con, con:
        result = con.execute(
            "UPDATE retry_scopes SET opened=? WHERE episode=?",
            (int(opened), scope(job)),
        )
        require(result.rowcount == 1, "Unregistered continuation scope")


def bootstrap(primary, spec, runtime):
    """Copy SQLite once while holding the primary leases. Arm the handoff last."""
    child = ensure_unique_path(primary)
    require(
        not child.exists()
        and not marker(primary).exists()
        and not claims(primary).exists(),
        "Orphaned or existing handoff. Do not clone another ledger",
    )
    journal.durable_directory(child)
    identity = uuid.uuid4().hex
    manifest = {"id": identity, "source": spec, "runtime": runtime}
    journal.save(child / "manifest.json", manifest)
    for name in spec["copy_files"]:
        target = child / name
        journal.durable_directory(target.parent)
        shutil.copyfile(primary / name, target)
    (child / "advisor").symlink_to(primary / "advisor", target_is_directory=True)
    with db(primary / LEDGER) as old, closing(sqlite3.connect(child / LEDGER)) as new:
        old.backup(new)
        new.execute("PRAGMA synchronous=FULL")
        require(
            prefix(new, include_mutable=True) == spec["initial_ledger"],
            "Initial ledger copy differs",
        )
        new.execute(
            "CREATE TABLE retry_owner (id TEXT PRIMARY KEY, manifest_sha256 TEXT NOT NULL)"
        )
        new.execute("INSERT INTO retry_owner VALUES(?,?)", (identity, digest(manifest)))
        new.execute("""CREATE TABLE retry_scopes(episode TEXT PRIMARY KEY, actor TEXT, harness TEXT,
                     arm TEXT, route TEXT, opened INTEGER NOT NULL DEFAULT 0)""")
        new.executemany(
            "INSERT INTO retry_scopes(episode,actor,harness,arm,route) VALUES(?,?,?,?,?)",
            permissions(spec),
        )
        new.execute(GUARD)
        new.commit()
    journal.durable_directory(claims(primary))
    journal.sync_directory(child)
    journal.save(
        marker(primary),
        {
            "manifest_sha256": digest(manifest),
            "id": identity,
            "directory": child.name,
            "ledger_file": file_id(child / LEDGER),
            "active": False,
            "last": spec["initial_ledger"],
            "floor": spec["history"],
            "records": {},
        },
    )
    return child


def receipt_record(path, job):
    """Validate the terminal form under its original family, keeping the new receipt intact."""
    record = read(path)
    original = job[-1].removeprefix(PREFIX)
    require(
        record["id"] == job[-1] and record["family"] == original.rsplit("-", 1)[0],
        "Wrong secondary receipt identity",
    )
    normalized = {**record, "id": original}
    report.outcome(normalized, original)
    turns = record.get("turns", [])
    require(
        record["status"] != "ready"
        or (len(turns) == 1 and turns[0]["status"] == "completed"),
        "Empty restart has no verified prefix",
    )
    return {
        "status": record["status"],
        "sha256": sha(path),
        "finished_calls": [
            t["metrics"]["model_calls"]
            for t in turns
            if t["status"] == "completed" or record["status"] in FINAL
        ],
    }


def registered(spec):
    """Use the immutable manifest as the sole authority for new episode identities."""
    jobs = [tuple(x["job"]) for x in spec["jobs"]]
    require(len(set(jobs)) == len(jobs), "Duplicate retry assignment")
    return jobs


def immutable_attempts(child, job, through=None):
    """Bind completed callbacks to every physical reservation without freezing mutable charges."""
    with db(child / LEDGER) as con:
        sql = """SELECT id,turn,ordinal,endpoint,route_tag,payload_sha256,created_utc FROM paid_requests
               WHERE episode_id=? AND (? IS NULL OR id<=?) ORDER BY id"""
        rows = [tuple(r) for r in con.execute(sql, (scope(job), through, through))]
    return {"through": rows[-1][0] if rows else 0, "sha256": digest(rows)}


def publication(primary, job, owner, *, admit=False):
    """Fence blank restarts outside the child. A missing admitted receipt is ambiguous."""
    path = token(primary, job)
    file = receipt_path(child_of(primary), job)
    tag = {"owner": owner, "scope": scope(job)}
    if path.exists():
        saved = read(path)
        require(
            all(saved.get(k) == v for k, v in tag.items()) and file.is_file(),
            "Admitted scope lost its receipt. No blank retry",
        )
        rec = receipt_record(file, job)
        if "attempts" in saved:
            past = saved["attempts"]
            require(
                immutable_attempts(child_of(primary), job, past["through"]) == past,
                "A previously observed payment disappeared",
            )
        if saved.get("terminal"):
            require(rec == saved["terminal"], "Final repeat receipt changed")
        return rec
    require(not file.exists(), "Secondary receipt without an admission")
    if admit:
        journal.save(path, tag)
    return None


def records(primary, spec, owner):
    """Reconcile the independent admission fences and child-side episode files."""
    jobs = registered(spec)
    child = child_of(primary)
    expected = {token(primary, job) for job in jobs}
    require(set(claims(primary).glob("*.json")) <= expected, "Unknown admission")
    inherited = {child / k for k in spec["copy_files"] if k.startswith("arms/")}
    allowed = {receipt_path(child, j) for j in jobs} | inherited
    require(
        set(child.glob("arms/*/*/*/receipts/*.json")) <= allowed, "Unregistered receipt"
    )
    return {
        scope(j): r for j in jobs if (r := publication(primary, j, owner)) is not None
    }


def check_suffix(con, spec, seen):
    """Reject cross-study charges and billed scopes with missing local state."""
    assigned = {scope(j): j for j in registered(spec)}
    funded = defaultdict(set)
    sql = """SELECT id,payload_sha256,episode_id,actor_id,harness_id,condition,phase,route_tag,turn
           FROM paid_requests WHERE id>?"""
    for row in con.execute(sql, (spec["history"]["requests"],)):
        key = row["episode_id"]
        require(
            key in assigned
            and key in seen
            and row["phase"] == "ordinary"
            and row["turn"] in (1, 2)
            and tuple(row[k] for k in ("actor_id", "harness_id", "condition"))
            == assigned[key][:3]
            and row["route_tag"] == spec["routes"][row["actor_id"]],
            "Unexpected secondary charge or missing receipt",
        )
        route, _ = paid_tariff.historical(con, row)
        require(
            route.tag == row["route_tag"], "New charge differs from its tariff evidence"
        )
        funded[key].add(row["turn"])
    require(
        all(key in funded for key, r in seen.items() if r["status"] in FINAL),
        "Terminal repeat has no charge record",
    )
    for key, receipt in seen.items():
        actor, harness, arm, _ = assigned[key]
        counts = receipt["finished_calls"]
        if receipt["status"] in FINAL:
            require(
                funded[key] == set(range(1, len(counts) + 1)),
                "Wrong set of terminal turns",
            )
        for turn, count in enumerate(counts, 1):
            effective = scoped_requests(
                con, (key, turn, harness, arm, actor, "ordinary")
            )
            require(
                count > 0
                and len(effective) == count
                and all(r["status"] == "settled" for r in effective.values()),
                "Completed turn differs from delivered logical decisions",
            )


def check_directory(primary, spec, runtime):
    """Reject replacement databases, foreign credentials or stale protocol documents."""
    child = ensure_unique_path(primary)
    mark = read(marker(primary))
    manifest = read(child / "manifest.json")
    require(
        manifest == {"id": mark["id"], "source": spec, "runtime": runtime}
        and digest(manifest) == mark["manifest_sha256"]
        and mark["directory"] == child.name
        and claims(primary).is_dir(),
        "Continuation lineage changed",
    )
    ledger = child / LEDGER
    require(
        not ledger.is_symlink()
        and ledger.stat().st_nlink == 1
        and file_id(ledger) == mark["ledger_file"],
        "The authoritative continuation ledger was replaced",
    )
    link = child / "advisor"
    require(
        link.is_symlink()
        and link.readlink() == primary / "advisor"
        and link.resolve(strict=True) == (primary / "advisor").resolve(strict=True)
        and evidence.activation(link) == spec["activation_sha256"],
        "Unverified advisor alias",
    )
    require(
        not any(p.is_symlink() for p in child.rglob("*") if p != link),
        "Unexpected secondary symlink",
    )
    check_files(child, spec)
    with db(ledger) as con:
        require(
            [
                tuple(r)
                for r in con.execute("SELECT id,manifest_sha256 FROM retry_owner")
            ]
            == [(mark["id"], mark["manifest_sha256"])],
            "Ledger belongs to a different continuation",
        )
        guard = con.execute(
            "SELECT sql FROM sqlite_master WHERE name='retry_scope_guard'"
        ).fetchone()
        assigned = [
            tuple(r)
            for r in con.execute(
                "SELECT episode,actor,harness,arm,route FROM retry_scopes ORDER BY episode"
            )
        ]
        require(
            guard and guard[0] == GUARD and assigned == permissions(spec),
            "Secondary SQL admission policy changed",
        )
        require(
            prefix(con, spec["history"]) == spec["history"],
            "Inherited ledger prefix changed",
        )
    return mark


def inspect(primary, spec, runtime, design, *, recover=False):
    """Check exact clean checkpoints. A crashed process can only extend its durable floor."""
    child = child_of(primary)
    mark = check_directory(primary, spec, runtime)
    main_study.verify_provider_record(child, design)
    seen = records(primary, spec, mark["id"])
    with db(child / LEDGER) as con:
        require(
            con.execute("PRAGMA integrity_check").fetchone()[0] == "ok",
            "Damaged continuation ledger",
        )
        check_suffix(con, spec, seen)
        budget = finance(con, spec["history"]["requests"])
        if mark["active"]:
            require(
                recover,
                "Unclean interruption. Inspect original files before --resume-interrupted",
            )
            require(
                prefix(con, mark["floor"]) == mark["floor"],
                "Interrupted ledger regressed or changed its prior prefix",
            )
            require(
                all(
                    k in seen and (v["status"] not in FINAL or seen[k] == v)
                    for k, v in mark["records"].items()
                ),
                "An earlier receipt disappeared or changed",
            )
        else:
            require(
                prefix(con, include_mutable=True) == mark["last"]
                and seen == mark["records"],
                "Clean checkpoint differs from the handoff",
            )
    require(
        not any(r["status"] in {"in_flight", "unknown_outcome"} for r in seen.values()),
        "Interrupted turn has no safe automatic continuation",
    )
    return mark, seen, budget


def technical(spec, seen, money):
    """Only report coverage, terminal types and money. Do not publish any answer or grade."""
    statuses = Counter(r["status"] for r in seen.values())
    finished = sum(statuses[s] for s in FINAL)
    return {
        "eligible": len(spec["jobs"]),
        "terminal": finished,
        "not_started": len(spec["jobs"]) - len(seen),
        "status_counts": dict(sorted(statuses.items())),
        "confirmed_usd": money["confirmed_pico"] / PICO,
        "held_usd": money["held_pico"] / PICO,
        "remaining_usd": money["remaining_pico"] / PICO,
        "additional_confirmed_usd": money["additional_confirmed_pico"] / PICO,
        "additional_held_usd": money["additional_held_pico"] / PICO,
        "additional_physical": money["additional_physical"],
        "unresolved": len(money["unresolved"]),
    }


def checkpoint(primary, spec, mark, *, active):
    """Seal receipts and exact financial rows between batches, after all futures have joined."""
    child = child_of(primary)
    seen = records(primary, spec, mark["id"])
    with db(child / LEDGER) as con:
        check_suffix(con, spec, seen)
        money = finance(con, spec["history"]["requests"])
        # A pending provider observation can change row state during repair.
        # Keep the prior final floor until the active segment is fully settled.
        if not money["unresolved"]:
            mark["floor"] = prefix(con)
        mark["last"] = prefix(con, include_mutable=True)
    mark.update(active=active, records=seen)
    stats = technical(spec, seen, money)
    cells = defaultdict(Counter)
    for job in registered(spec):
        cells[job[:3]][seen.get(scope(job), {}).get("status", "not_started")] += 1
    journal.save(
        child / "coverage.json",
        [
            {
                "actor": k[0],
                "harness": k[1],
                "condition": k[2],
                "counts": dict(cells[k]),
            }
            for k in sorted(cells)
        ],
    )
    journal.save(
        child / "admissions.json",
        {p.stem: read(p) for p in claims(primary).glob("*.json")},
    )
    journal.save(child / "status.json", stats)
    journal.save(child / "continuation.json", mark)
    journal.save(marker(primary), mark)
    return stats


def seal_backup(primary):
    """Use the main atomic SQLite and signed advisor snapshot format, with a new label."""
    child = child_of(primary)
    tag = f"retry-once-{time.time_ns()}"
    main_study.snapshot(child, tag)
    path = child / "backups" / (tag + ".zip")
    require(
        sha(path) == path.with_suffix(".sha256").read_text().strip(),
        "Secondary backup hash differs",
    )
    with ZipFile(path) as bundle:
        names = set(bundle.namelist())
        require(
            {
                LEDGER,
                "manifest.json",
                "continuation.json",
                "status.json",
                "advisor/local/activation.json",
                "advisor/remote.sqlite3",
            }
            <= names,
            "Incomplete continuation backup",
        )


class Repeat:
    """Use the registered runner and wave replay checks with exactly one additional scope."""

    def __init__(self, primary, spec, mark, design, cases, gold):
        self.primary = primary
        self.child = child_of(primary)
        self.spec = spec
        self.owner = mark["id"]
        self.design = design
        self.cases = cases
        self.gold = gold
        self.entries = {tuple(e["job"]): e for e in spec["jobs"]}

    def execute(self, job):
        cases, gold = public_inputs(self.entries[job], self.cases, self.gold)
        evidence.verify_live(self.child / "advisor", self.design)
        previous = publication(self.primary, job, self.owner, admit=True)
        if previous and previous["status"] in FINAL:
            return read(receipt_path(self.child, job))
        require(
            not previous or previous["status"] not in {"in_flight", "unknown_outcome"},
            "Unsafe interrupted turn",
        )
        admission(self.child, job, True)
        try:
            return runner.run_job(
                self.child,
                job,
                cases,
                gold,
                self.design["config"]["seed"],
                retry_rejected_429=True,
                wave_design=self.design,
            )
        finally:
            admission(self.child, job, False)

    def indexed(self, study, job, record):
        """Persist an external terminal hash as soon as a future is consumed."""
        require(study == self.child and job in self.entries, "Unexpected callback")
        rec = publication(self.primary, job, self.owner)
        require(
            rec is not None and rec["status"] == record["status"],
            "Missing durable callback",
        )
        proof = {
            "owner": self.owner,
            "scope": scope(job),
            "attempts": immutable_attempts(self.child, job),
        }
        if rec["status"] in FINAL:
            proof["terminal"] = rec
        journal.save(token(self.primary, job), proof)
        main_study.announce(
            study, "repeat_receipt", scope_sha256=digest(job), status=rec["status"]
        )

    def execute_batch(self, jobs, workers, control):
        """Recover only using the registered no-send, verified replay and bounded 429 rules."""
        ledger = self.child / LEDGER
        previous = None
        while True:
            control.checkpoint()
            main_study.wait_for_provider(self.child)
            count, holds = waves.schedule(
                self.child,
                self.design,
                0,
                workers,
                jobs,
                self.execute,
                self.indexed,
                main_study.announce,
                control=control,
                monitor_gpu=True,
                route_breaks=True,
                billing_delay=lambda job, r: runner.pending_rate_limit(
                    self.child, job, r, allow_429=True
                ),
            )
            control.checkpoint(0, count, holds)
            if not holds:
                require(count == len(jobs), "Incomplete secondary batch")
                return
            require(
                all(
                    item[-1]
                    in {"PaidError", "AwaitingOtherBilling", "ProviderCooldown"}
                    for item in holds
                ),
                "Secondary technical interruption",
            )
            main_study.wait_for_provider(self.child)
            with db(ledger) as con:
                last = con.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
            require(
                last != previous,
                "No verified recovery progressed. No further admission",
            )
            previous = last


def software(primary, design):
    """Require the final registered runtime and a passing offline preflight."""
    main_study.use_registry(CONFIG)
    current = main_study.check_preflight(primary, design)["software"]
    versions = main_study.provider_runtimes(primary, design)
    require(
        versions[-1]["software_sha256"] == digest(current),
        "Runtime differs from the final registered revision",
    )
    return {"primary": digest(current), "continuation": sha(Path(__file__))}


def execute(primary, design, spec, runtime, *, workers, in_flight, limit, recover):
    """Caller holds both primary locks continuously, including during backup and drain."""
    child = ensure_unique_path(primary)
    require(not (child / "dispatcher").is_symlink(), "Unexpected dispatcher alias")
    if not marker(primary).exists():
        bootstrap(primary, spec, runtime)
    with journal.run_lock(child / "dispatcher"):
        mark, seen, money = inspect(primary, spec, runtime, design, recover=recover)
        remaining = [
            j
            for j in registered(spec)
            if seen.get(scope(j), {}).get("status") not in FINAL
        ]
        with closing(sqlite3.connect(child / LEDGER)) as con, con:
            con.execute("UPDATE retry_scopes SET opened=0 WHERE opened<>0")
        if not remaining:
            require(not money["unresolved"], "Unresolved cost at close")
            stats = checkpoint(primary, spec, mark, active=False)
            if not list((child / "backups").glob("retry-once-*.zip")) or mark.get(
                "backup_pending"
            ):
                seal_backup(primary)
                mark["backup_pending"] = False
                journal.save(marker(primary), mark)
            return stats
        require(money["remaining_pico"] > 0, "No remaining common budget")
        evidence.verify_live(child / "advisor", design)
        require(
            not (child / "advisor/wave-frontier.json").exists(),
            "A primary remote wave frontier is still present",
        )
        _, cases, gold = corpus(DATA)
        repeat = Repeat(primary, spec, mark, design, cases, gold)
        os.environ["TCIN_ENABLE_LIVE"] = "1"
        os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"
        mark["active"] = True
        mark["backup_pending"] = True
        journal.save(marker(primary), mark)
        try:
            paid.initialize_ledger(child / LEDGER)
            with (
                paid.parallel_dispatch(child / LEDGER, in_flight),
                DispatcherControl(child, design) as control,
            ):
                main_study.announce(
                    child,
                    "repeat_dispatcher",
                    identity=control.identity,
                    workers=workers,
                    max_in_flight=in_flight,
                )
                selected = remaining[:limit]
                for start in range(0, len(selected), 64):
                    repeat.execute_batch(selected[start : start + 64], workers, control)
                    checkpoint(primary, spec, mark, active=True)
                control.close_admissions()
        except OperatorDrain as stop:
            require(not stop.holds, "Operator drain with unresolved technical holds")
        finally:
            try:
                stats = checkpoint(primary, spec, mark, active=False)
            except BaseException:
                # Preserve even an inconsistent state for inspection. Never
                # advance the primary handoff anchor on this path.
                journal.save(child / "status.json", {"requires_manual_audit": True})
                journal.save(child / "continuation.json", read(marker(primary)))
                journal.save(
                    child / "admissions.json",
                    {p.stem: read(p) for p in claims(primary).glob("*.json")},
                )
                seal_backup(primary)
                raise
            seal_backup(primary)
            mark["backup_pending"] = False
            journal.save(marker(primary), mark)
        require(not stats["unresolved"], "Unresolved secondary billing")
        return stats


def live(args):
    """Use exactly the canonical sibling. Never enter this branch for an offline preview."""
    primary = STUDY.resolve(strict=True)
    require(not STUDY.is_symlink(), "Aliased primary directory")
    design = plan()
    require(
        design["config"]["limits"]["ordinary_usd"] == 36
        and design["config"]["limits"]["absolute_usd"] == 40
        and paid.ORDINARY == 36 * PICO
        and paid.HARD == 40 * PICO,
        "Different registered limits",
    )
    with journal.run_lock(primary / "dispatcher"), paid._exclusive(primary / LEDGER):
        spec = frozen(primary, design, 8)
        runtime = software(primary, design)
        evidence.verify_live(primary / "advisor", design)
        return execute(
            primary,
            design,
            spec,
            runtime,
            workers=args.workers,
            in_flight=args.max_in_flight,
            limit=args.limit,
            recover=args.resume_interrupted,
        )


def preview(index=None):
    """A partial archive is allowed only for sizing. It never authorizes a continuation."""
    design = read(FROZEN)
    primary = STUDY.resolve(strict=True)
    spec = frozen(primary, design, index or 8, preview=index is not None)
    seen = {}
    money = spec["initial_finance"]
    if index is None and marker(primary).is_file():
        child = child_of(primary)
        runtime = read(child / "manifest.json")["runtime"]
        _, seen, money = inspect(primary, spec, runtime, design, recover=True)
    return {
        "offline": True,
        "blocks": spec["blocks"],
        "provisional": index is not None,
        "routes": spec["routes"],
        **technical(spec, seen, money),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preview-block",
        type=int,
        choices=range(1, 9),
        help="Offline sizing from a prior sealed archive",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly continue the shared paid budget after block 08",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 31), default=1)
    parser.add_argument("--max-in-flight", type=int, choices=range(1, 31), default=1)
    parser.add_argument(
        "--limit",
        type=int,
        help="Admit at most N remaining logical repeats this invocation",
    )
    parser.add_argument(
        "--resume-interrupted",
        action="store_true",
        help="Inspect and resume the original in-place files after an unclean exit",
    )
    args = parser.parse_args(argv)
    if (
        args.live
        and args.preview_block is not None
        or args.resume_interrupted
        and not args.live
    ):
        parser.error("Preview, recovery and live flags are incompatible")
    if args.max_in_flight > args.workers or args.limit is not None and args.limit < 1:
        parser.error("Require 1 <= max-in-flight <= workers and a positive limit")
    if args.live:
        os.umask(0o077)
    try:
        result = live(args) if args.live else preview(args.preview_block)
    except Stop as error:
        parser.exit(2, f"{error}\n")
    except Exception as error:  # noqa: BLE001 - keep credentials and raw provider errors private.
        parser.exit(
            2,
            f"Stopped safely ({type(error).__name__}). Inspect private checkpoints.\n",
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
