"""Prepare, inspect or explicitly dispatch the supplemental cells of Variant A."""

import argparse
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from itertools import groupby

from scripts import variant_a_glm_transition as glm
from scripts.variant_a_replay_clock import resume_clock
from testing.bench import journal
from testing.bench import variant_a_extension as x
from testing.bench import variant_a_runner as runner
from testing.bench import variant_a_store as store
from testing.bench.run_v2 import DATA, corpus, execute, protocol_fingerprint
from testing.bench.variant_a_study import announce

paid = x.paid
require = x.require
STUDY = x.STUDY


class LocalAdvice:
    """One resident Metal owner. Persist exact predictions independently of actor billing."""

    def __init__(self, folder, engine):
        self.folder = folder / "advice"
        self.engine = engine
        self.lock = threading.Lock()

    def advise(self, tier, record):
        from local_inference.evidence import validate_value
        from local_inference.extension import INVENTORY, job

        start = time.monotonic()
        item = job(tier, record)
        key = item["id"]
        path = self.folder / key[:2] / (key + ".json")
        with self.lock:
            queued = time.monotonic() - start
            hit = path.is_file()
            if not hit:
                value, seconds = self.engine.predict(item)
                data = {
                    "item": item,
                    "inventory": INVENTORY[tier],
                    "value": value,
                    "seconds": seconds,
                }
                journal.durable_directory(path.parent)
                journal.save(path, {"data": data, "sha256": journal.digest(data)})
            saved = journal.read_json(path)
            data = saved["data"]
            require(
                saved["sha256"] == journal.digest(data)
                and data["item"] == item
                and data["inventory"] == INVENTORY[tier],
                "Local prediction cache drift",
            )
            validate_value(item, data["value"])
        return dict(
            data["value"],
            remote_advisor={
                "id": key,
                "tier": tier,
                "cache_hit": hit,
                "gpu": "Apple Metal",
                "gpu_seconds": 0.0 if hit else data["seconds"],
                "origin_gpu_seconds": data["seconds"],
                "queue_seconds": queued,
                "wait_seconds": time.monotonic() - start,
            },
        )


@contextmanager
def admit(study, scope):
    """Open exactly one registered scope, then close it even on interruption."""

    def update(before, after):
        with closing(sqlite3.connect(study / x.history.LEDGER, timeout=90)) as db, db:
            cur = db.execute(
                "UPDATE extension_scopes SET opened=? WHERE episode=? AND opened=?",
                (after, scope, before),
            )
            require(cur.rowcount == 1, "Unregistered, duplicate or stale admission")

    update(0, 1)
    try:
        yield
    finally:
        update(1, 0)


def qualify(study, d, a, h, *, recover=False):
    """Gate each unseen pair on a real tool result, feedback and a second user turn."""
    moved = a == glm.ACTOR and paid.ROUTES[a].tag == glm.TARGET
    attempt = 97 if moved else x.first_probe(d, a, h)
    extra_scopes = glm.probes if moved else x.diagnostic_scopes
    ident = f"qualification-stock-{attempt:02}"
    scope = runner.episode_key("qualification", a, h, "qualification", ident)
    if attempt in (94, 97):
        extra = next(row for row in extra_scopes(d, attempt) if row[1:3] == (a, h))
        with closing(sqlite3.connect(study / x.history.LEDGER)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO extension_scopes VALUES(?,?,?,?,?,?,0)", extra
            )
    with admit(study, scope):
        r = runner.qualify(study, a, h, attempt=attempt, retry_rejected_429=recover)
    for diagnostic in (attempt + 1, attempt + 2):
        if r.get("passed") and r.get("answers_match"):
            break
        if r.get("status") not in {
            "completed",
            "actor_output_stopped",
            "actor_output_limited",
        }:
            break
        verify_calls(study, scope, r)
        extra = next(row for row in extra_scopes(d, diagnostic) if row[1:3] == (a, h))
        scope = extra[0]
        with closing(sqlite3.connect(study / x.history.LEDGER)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO extension_scopes VALUES(?,?,?,?,?,?,0)", extra
            )
        with admit(study, scope):
            r = runner.qualify(
                study, a, h, attempt=diagnostic, retry_rejected_429=recover
            )
    if not (r.get("passed") and r.get("answers_match")):
        announce(
            study, "extension_probe_review", actor=a, harness=h, status=r.get("status")
        )
        return False
    with x.history.db(study / x.history.LEDGER) as db:
        counts = dict(
            db.execute(
                "SELECT turn,count(*) FROM paid_requests WHERE episode_id=? AND status='settled' GROUP BY turn",
                (scope,),
            )
        )
        require(
            counts
            == {i: t["metrics"]["model_calls"] for i, t in enumerate(r["turns"], 1)},
            "Qualification wire counts differ",
        )
    announce(study, "extension_qualified", actor=a, harness=h, probe=r["id"])
    return True


def verify_calls(study, scope, receipt):
    """Reconcile terminal traces with actual logical decisions, including truncated outputs."""
    with x.history.db(study / x.history.LEDGER) as db:
        rows = db.execute(
            "SELECT * FROM paid_requests WHERE episode_id=? ORDER BY id", (scope,)
        ).fetchall()
    counts = {}
    for turn, group in groupby(
        sorted(rows, key=lambda r: r["turn"]), key=lambda r: r["turn"]
    ):
        records = paid.effective_rows([dict(r) for r in group])
        require(
            all(r["status"] in ("settled", paid.INCOMPLETE) for r in records.values())
            and sorted(records) == list(range(1, len(records) + 1)),
            "Unsettled extension episode",
        )
        counts[turn] = len(records)
    require(
        counts
        == {i: t["metrics"]["model_calls"] for i, t in enumerate(receipt["turns"], 1)},
        "Billed and observed calls differ",
    )


def recovery_event(study, scope, turn):
    """Allow only a byte-identical replay or a documented, bounded transport retry."""
    ledger = study / x.history.LEDGER
    with x.history.db(ledger) as db:
        rows = list(
            db.execute(
                "SELECT * FROM paid_requests WHERE episode_id=? AND turn=? ORDER BY id",
                (scope, turn),
            )
        )
        require(
            not db.execute(
                "SELECT 1 FROM paid_requests WHERE episode_id=? AND turn>? ",
                (scope, turn),
            ).fetchone(),
            "Later decisions require review",
        )
        effective = paid.effective_rows(rows)
        require(
            sorted(effective) == list(range(1, len(effective) + 1)),
            "Missing logical decision",
        )
        event = {"turn": turn, "last_ordinal": len(effective)}
        for ordinal, row in effective.items():
            if row["status"] == "settled":
                continue
            require(ordinal == len(effective), "Nonterminal interruption")
            if paid._retryable(db, row):
                policy = "retry_rejected_429"
            elif row[
                "status"
            ] == paid.undelivered.STATUS and paid.undelivered.can_retry(db, row):
                policy = "retry_undelivered_504"
            elif row[
                "status"
            ] == paid.responses_failure.STATUS and paid.responses_failure.can_retry(
                db, row
            ):
                policy = "retry_undelivered_responses"
            else:
                raise ValueError("Ambiguous charge requires individual review")
            event.update(retry_policy=policy, last_request_id=row["id"])
        return event


def one(study, job, cases, gold, advice, *, recover=False):
    """Continue at the last durable boundary. A settled decision can only replay byte-for-byte."""
    a, h, c, k = job
    scope = x.billing_id(job)
    path = study / store._path(job)
    folder = path.parent.parent
    journal.durable_directory(path.parent)
    with journal.run_lock(folder / "locks" / k):
        prior = journal.read_json(path) if path.exists() else None
        if prior and prior["status"] in x.FINAL:
            verify_calls(study, scope, prior)
            return store.index_episode(study, job, prior)
        if prior and prior["status"] != "ready":
            require(recover, "Inspect the interrupted receipt before explicit recovery")
            previous = []
            for t in prior.get("turns", []):
                if t["status"] != "completed":
                    break
                previous.append(t)
            require(len(previous) < 2, "Review completed turns manually")
            event = recovery_event(study, scope, len(previous) + 1)
            event["archive_sha256"] = journal.digest(prior)
            journal.save(
                path.with_suffix(f".{event['archive_sha256']}.interrupted"), prior
            )
            prior = {
                "recovery": [*prior.get("recovery", []), event],
                "id": k,
                "family": cases[k]["family"],
                "status": "ready",
                "turns": previous,
            }
            journal.save(path, prior)
        completed = prior["turns"] if prior else []
        recovery = prior.get("recovery", []) if prior else []
        retry_turn = (
            recovery[-1]["turn"]
            if recovery and recovery[-1].get("retry_policy")
            else None
        )
        identity = {
            "actor": a,
            "harness": h,
            "seed": 10000,
            "context_mode": runner.DEFAULT_MODE,
        }
        advisor = None if c == "silence" else lambda record: advice.advise(c, record)
        with (
            admit(study, scope),
            runner.options_factory(
                study,
                a,
                h,
                c,
                "extend-" + k,
                "ordinary",
                recovery=recovery,
                wave=resume_clock(study, job) if prior and h == "codex-cli" else None,
                retry_turn=retry_turn,
                completed=completed,
                prompts=cases[k]["messages"],
                initial_state=cases[k]["world"],
                seed=10000,
            ) as options,
        ):
            result = execute(
                cases[k],
                gold[k]["turns"],
                identity,
                advisor,
                folder,
                prior,
                turn_options=options,
            )
        if result["status"] in x.FINAL:
            verify_calls(study, scope, result)
        indexed = store.index_episode(study, job, result)
        require(result["status"] in x.FINAL, f"Review {scope} ({result['status']})")
        return indexed


def pending(study, d):
    """Never buy a second observation for an already terminal cell."""
    with store._database(study, readonly=True) as db:
        saved = {
            tuple(row[k] for k in x.KEYS): row
            for row in db.execute("SELECT * FROM episodes")
        }
    for block, g, job in x.jobs(d):
        if g == "original":
            continue
        row = saved.get(job)
        if row and row["status"] in x.FINAL:
            require(
                x.history.sha(study / store._path(job)) == row["receipt_sha256"],
                "Changed terminal receipt",
            )
            verify_calls(
                study, x.billing_id(job), journal.read_json(study / store._path(job))
            )
            continue
        yield ("old" if job[0] in d["original_actors"] else "new", block), job


def next_available(queue, active, cli_workers, deadlines=None):
    """Keep the registered order among jobs that have capacity to start."""
    cli = {x.CLAUDE, "codex-cli"}
    busy = sum(j[1] in cli for j in active)
    # Avoid a burst when backfilling only the recovered shared Qwen endpoint.
    limited = "qwen/qwen3-14b"
    saturated = sum(j[0] == limited for j in active) >= 6
    glm_busy = sum(j[0] == glm.ACTOR for j in active) >= 4
    for i, job in enumerate(queue):
        if deadlines and deadlines.get(job, 0) > time.time():
            continue
        if glm_busy and job[0] == glm.ACTOR:
            continue
        if saturated and job[0] == limited:
            continue
        if job[1] not in cli or busy < cli_workers:
            return queue.pop(i)
    return None


def cooldowns(study, jobs):
    """Delay opening a CLI until its interrupted decision can actually be retried."""
    by_scope = {x.billing_id(j): j for j in jobs if (study / store._path(j)).exists()}
    deadlines = {}
    if not by_scope:
        return deadlines
    with x.history.db(study / x.history.LEDGER) as db:
        for scope, job in by_scope.items():
            row = db.execute(
                "SELECT * FROM paid_requests WHERE episode_id=? ORDER BY id DESC LIMIT 1",
                (scope,),
            ).fetchone()
            if not row or row["status"] in {"settled", paid.INCOMPLETE}:
                continue
            if row["status"] in {
                paid.undelivered.STATUS,
                paid.responses_failure.STATUS,
            }:
                policy = (
                    paid.responses_failure
                    if row["status"] == paid.responses_failure.STATUS
                    else None
                )
                gate = paid.undelivered.deadline(db, row, policy=policy)
            else:
                gate = paid._deadline(db, row)
            if gate > time.time():
                deadlines[job] = gate
    return deadlines


def batch(study, jobs, run, workers, *, cli_workers=4):
    """Continuously refill bounded slots. Drain all submitted work on the first anomaly."""
    queue = list(jobs)
    deadlines = (
        {} if (study / "extension" / "STOP").exists() else cooldowns(study, queue)
    )
    errors = []
    completed = 0
    with (
        paid.parallel_dispatch(study / x.history.LEDGER, workers),
        ThreadPoolExecutor(workers) as pool,
    ):
        active = {}
        while True:
            while (
                not errors
                and len(active) < workers
                and not (study / "extension" / "STOP").exists()
            ):
                job = next_available(queue, active.values(), cli_workers, deadlines)
                if job is None:
                    break
                active[pool.submit(run, job)] = job
            if not active:
                if queue and not errors and not (study / "extension" / "STOP").exists():
                    gate = min(deadlines[j] for j in queue)
                    announce(
                        study,
                        "extension_cooldown",
                        earliest_utc=gate,
                        queued=len(queue),
                    )
                    time.sleep(min(30, max(0, gate - time.time())))
                    continue
                break
            for future in wait(
                active, timeout=15 if deadlines else None, return_when=FIRST_COMPLETED
            ).done:
                job = active.pop(future)
                try:
                    indexed = future.result()
                    announce(study, "extension_receipt", job=job, **indexed)
                    completed += 1
                except Exception as exc:  # noqa: BLE001 - drain all outstanding jobs before surfacing a failure
                    announce(
                        study, "extension_hold", job=job, problem=type(exc).__name__
                    )
                    errors.append(exc)
    if errors:
        raise RuntimeError(
            "Admissions stopped. All active workers drained."
        ) from errors[0]
    return completed


def isolated_rate_limit(study, d, jobs):
    """Admit automatic reconciliation only for one identified, output-free upstream refusal."""
    ledger = study / x.history.LEDGER
    unresolved = x.verify_ledger(ledger, d)["unresolved"]
    if len(unresolved) != 1:
        return None
    rid = unresolved[0]
    with x.history.db(ledger) as db:
        if db.execute("SELECT 1 FROM extension_scopes WHERE opened=1").fetchone():
            return None
        row = db.execute("SELECT * FROM paid_requests WHERE id=?", (rid,)).fetchone()
        if (
            row["status"] != "unknown"
            or row["phase"] != "ordinary"
            or row["error_code"] != "unexpected_http_429"
            or not row["generation_id"]
            or any(
                row[k] is not None
                for k in ("cost_pico", "response_json", "usage_json", "output_tokens")
            )
        ):
            return None
        audit = db.execute(
            "SELECT details_json FROM paid_audits WHERE request_id=? AND event='unknown' ORDER BY id DESC LIMIT 1",
            (rid,),
        ).fetchone()
        if not audit:
            return None
        wire = json.loads(audit[0]).get("wire", {})
        if not (
            wire.get("http_status") == wire.get("error_code") == 429
            and wire.get("has_output") is False
            and wire.get("generation_id") == row["generation_id"]
            and wire.get("limit_source") == "upstream_provider_shared_pool"
        ):
            return None
    affected = set()
    for job in jobs:
        path = study / store._path(job)
        if not path.exists():
            continue
        receipt = journal.read_json(path)
        if receipt["status"] in x.FINAL:
            continue
        if receipt["status"] != "infrastructure_error" or receipt.get(
            "problem"
        ) not in {"PaidError", "AwaitingOtherBilling", "ProviderCooldown"}:
            return None
        affected.add(x.billing_id(job))
    return rid if row["episode_id"] in affected else None


def known_delivery_error(actor, route, code):
    """Only refer documented actor, route and error combinations for full review."""
    return (actor, route, code) in {
        (glm.ACTOR, glm.TARGET, "unexpected_http_200"),
        (glm.ACTOR, glm.TARGET, "unexpected_http_503"),
        ("mistralai/ministral-14b-2512", "mistral/zdr", "unexpected_http_520"),
    }


def review_delivery(study, d, jobs):
    """Verify drained interruptions against wire evidence and remote records."""
    from scripts import variant_a_extension_undelivered as missing

    ledger = study / x.history.LEDGER
    if (
        not ledger.exists()
        or paid.ROUTES.get(glm.ACTOR) is None
        or paid.ROUTES[glm.ACTOR].tag != glm.TARGET
    ):
        return False
    ids = x.verify_ledger(ledger, d)["unresolved"]
    if not 1 <= len(ids) <= 4:
        return False
    interrupted = set()
    for job in jobs:
        path = study / store._path(job)
        if not path.exists():
            continue
        receipt = journal.read_json(path)
        if receipt["status"] in x.FINAL:
            continue
        if receipt["status"] != "infrastructure_error" or receipt.get(
            "problem"
        ) not in {"PaidError", "AwaitingOtherBilling", "ProviderCooldown"}:
            return False
        interrupted.add(x.billing_id(job))
    with x.history.db(ledger) as db:
        for rid in ids:
            r = db.execute("SELECT * FROM paid_requests WHERE id=?", (rid,)).fetchone()
            if r["episode_id"] not in interrupted or not known_delivery_error(
                r["actor_id"], r["route_tag"], r["error_code"]
            ):
                return False
    announce(study, "extension_delivery_review", request_ids=ids)
    result = missing.reconcile_drained(study, ids=ids)
    require(result["status"] == "quarantined", "Delivery review incomplete")
    announce(study, "extension_delivery_verified", request_ids=ids)
    return True


def run_block(study, d, label, jobs, run, args):
    """Drain and checkpoint before any financial repair. Never resample a terminal outcome."""
    from scripts.variant_a_extension_budget import next_block

    ledger = study / x.history.LEDGER
    for cycle in range(5):
        capacity(ledger, serial_near=args.near_only)
        jobs.sort(key=lambda j: not (study / store._path(j)).exists())
        forecast = next_block(study, d, jobs)
        announce(study, "extension_block_budget", label=label, cycle=cycle, **forecast)
        require(forecast["admit"], "Insufficient margin to start the next block")
        try:
            batch(study, jobs, run, args.workers, cli_workers=args.cli_workers)
        except RuntimeError:
            checkpoint(study, label)
            if (
                not args.recover
                or cycle == 4
                or (study / "extension" / "STOP").exists()
            ):
                raise
            rid = isolated_rate_limit(study, d, jobs)
            if rid is None:
                if not review_delivery(study, d, jobs):
                    raise
                outstanding = {job for _, job in pending(study, d)}
                jobs = [job for job in jobs if job in outstanding]
                require(jobs, "Missing interrupted episode")
                continue
            announce(study, "extension_rate_review", request_id=rid)
            result = paid.reconcile_pending_429(ledger)
            require(
                result.get("request_id") == rid and paid.retryable_429(ledger, rid),
                "Rate refusal requires individual review",
            )
            require(not x.verify_ledger(ledger, d)["unresolved"], "Other payment hold")
            outstanding = {job for _, job in pending(study, d)}
            jobs = [job for job in jobs if job in outstanding]
            require(jobs, "Missing interrupted episode")
            announce(
                study, "extension_rate_recovery", request_id=rid, remaining=len(jobs)
            )
            continue
        except BaseException:
            checkpoint(study, label)
            raise
        checkpoint(study, label)
        require(
            not x.verify_ledger(ledger, d)["unresolved"], "Review unsettled payments"
        )
        return


def checkpoint(study, label):
    """Preserve both databases, all existing immutable receipts and their join keys."""
    folder = study / "extension" / "backups" / (label + "-" + str(time.time_ns()))
    journal.durable_directory(folder)
    counts = x.export(study)
    hashes = {}
    for name in (store.DATABASE, x.history.LEDGER):
        target = folder / name
        x.snapshot(study / name, target)
        hashes[name] = x.history.sha(target)
    # Store each new receipt once across checkpoints. Original receipts are sealed in block 08.
    receipts = {}
    with store._database(study, readonly=True) as db:
        for row in db.execute(
            "SELECT receipt_path,receipt_sha256 FROM combined_panel WHERE coverage_group<>'original' AND receipt_path IS NOT NULL"
        ):
            key = row["receipt_sha256"]
            target = folder.parent / "receipts" / key[:2] / key
            if not target.exists():
                journal.durable_directory(target.parent)
                journal.atomic_write(target, (study / row["receipt_path"]).read_text())
            require(x.history.sha(target) == key, "Backup receipt mismatch")
            receipts[row["receipt_path"]] = key
    for path in [
        *(study / "qualification").glob("*/*/qualification-stock-9[1-9].json"),
        *(study / "extension" / "advice").glob("*/*.json"),
        *(study / "arms").glob("*/*/*/attempts/extend-*/*.json"),
        *(study / "arms").glob("*/*/*/receipts/*.interrupted"),
        *(study / "extension").glob("*.json"),
    ]:
        key = x.history.sha(path)
        target = folder.parent / "receipts" / key[:2] / key
        if not target.exists():
            journal.durable_directory(target.parent)
            journal.atomic_write(target, path.read_text())
        require(x.history.sha(target) == key, "Backup metadata mismatch")
        receipts[str(path.relative_to(study))] = key
    journal.save(
        folder / "index.json",
        {"databases": hashes, "receipts": receipts, "counts": counts},
    )
    announce(
        study,
        "extension_checkpoint",
        label=label,
        counts=counts,
        finance=paid.totals(study / x.history.LEDGER)["incurred_usd"],
    )


def capacity(ledger, *, serial_near=False):
    """Refresh wallet headroom while retaining every original and current reserve."""
    key = paid._key()
    status = paid.read_key_status(key)
    wallet = paid.read_credit_status(key)
    require(
        wallet.get("available") and wallet.get("remaining") is not None,
        "Wallet unavailable",
    )
    limits = [wallet["remaining"]]
    if status.get("limit") is not None:
        require(status.get("limit_remaining") is not None, "Key headroom unavailable")
        limits.append(status["limit_remaining"])
    with closing(sqlite3.connect(ledger)) as db, db:
        db.row_factory = sqlite3.Row
        require(
            json.loads(
                db.execute(
                    "SELECT value FROM paid_metadata WHERE key='baseline'"
                ).fetchone()[0]
            )["binding"]
            == paid._binding(key),
            "Changed study key",
        )
        money = x.history.finance(db)
        require(not money["unresolved"], "Unresolved charge")
        base = json.loads(
            db.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()[0]
        )
        delta = paid._money(status["usage"]) - base["key_usage"]
        require(
            delta <= money["confirmed_pico"] + money["held_pico"] + 10**6,
            "Key spend exceeds all recorded exposure. Reconcile before dispatch.",
        )
        remaining = paid._money(min(limits))
        offset = paid.historical_wallet_offset(db, delta) if serial_near else 0
        require(
            remaining > 0 and remaining + offset > money["held_pico"],
            "Insufficient remaining funds",
        )
        db.execute(
            "INSERT OR REPLACE INTO paid_metadata VALUES('429_dispatch_limit_pico',?)",
            (str(money["confirmed_pico"] + remaining),),
        )


def route_holds(study, fetch):
    """Only admit a recently available endpoint with unchanged identity and prices."""
    quotes = fetch(
        defer_unavailable=True,
        replacement=glm.quote()
        if glm.active(study)
        and (
            paid.ROUTES[glm.ACTOR].tag == glm.TARGET
            or (study / "extension/glm-final-transition.json").exists()
        )
        else None,
    )
    folder = study / "extension"
    journal.save(folder / f"quotes-{time.time_ns()}.json", quotes)
    journal.save(folder / "quotes.json", quotes)
    held = {r["id"] for r in quotes["actors"] if r["status"] != 0}
    announce(study, "extension_route_holds", actors=sorted(held))
    return held


def available_block(remaining, held):
    """Backfill the earliest incomplete block when its route returns."""
    key = next((block for block, job in remaining if job[0] not in held), None)
    jobs = [job for block, job in remaining if block == key and job[0] not in held]
    return key, jobs


def live(args):
    """Require the reviewed plan digest, fresh public quotes, private balances and local weights."""
    from local_inference.extension import INVENTORY, MetalPredictors
    from scripts.check_variant_a_extension_routes import check_live

    d = x.design()
    folder = STUDY / "extension"
    require(
        args.approved == journal.digest(d) and os.getenv("TCIN_ENABLE_LIVE") == "1",
        "Explicit approval required",
    )
    require(
        journal.read_json(folder / "design.json") == d
        and journal.read_json(folder / "registry.json") == d["config"],
        "Prepared manifest changed",
    )
    require(not (folder / "STOP").exists(), "Operator stop is active")
    runner.use_registry(folder / "registry.json")
    ledger = STUDY / x.history.LEDGER
    with (
        journal.run_lock(STUDY / "dispatcher"),
        journal.run_lock(x.history.child_of(STUDY) / "dispatcher"),
    ):
        old = x.verify_original(STUDY, d)
        x.install_panel(STUDY, d, old)
        x.register(
            d,
            x.history.child_of(STUDY) / x.history.LEDGER,
            moved=glm.active(STUDY) and not args.near_only,
        )
        if (folder / "glm-final-transition.json").exists():
            require(
                args.near_only and args.workers == 1,
                "Use the serial recovery dispatcher after the final transition",
            )
            with x.history.db(ledger) as db:
                require(glm.final_record(STUDY, db), "Missing final route registration")
        held = route_holds(STUDY, check_live)
        runtime = protocol_fingerprint(d["config"])
        runtime.pop("inference_device", None)
        runtime.update(design=journal.digest(d), weights=INVENTORY)
        for src in (
            "local_inference/extension.py",
            "testing/bench/variant_a_runner.py",
            "testing/bench/variant_a_extension.py",
            "scripts/variant_a_extend.py",
            "scripts/check_variant_a_extension_routes.py",
            "scripts/variant_a_glm_transition.py",
            "scripts/variant_a_retry_once.py",
            "scripts/variant_a_extension_budget.py",
            "scripts/variant_a_replay_clock.py",
            "scripts/variant_a_extension_undelivered.py",
            "scripts/variant_a_extension_rate_limits.py",
            "configs/variant_a_glm_route.json",
        ):
            runtime[src] = x.history.sha(x.ROOT / src)
        stamp = folder / "runtime.json"
        if stamp.exists():
            require(
                journal.read_json(stamp) == runtime, "Runtime changed since activation"
            )
        else:
            journal.save(stamp, runtime)
        if args.recover:
            paid.reconcile_pending_429(ledger)
        x.promote(STUDY, d)
        capacity(ledger, serial_near=args.near_only)
        try:
            failed = []
            unverified = held.copy()
            for a, h in x.probes(d):
                require(not (folder / "STOP").exists(), "Operator stop")
                if a in held:
                    continue
                if not qualify(STUDY, d, a, h, recover=args.recover):
                    failed.append((a, h))
                    require(
                        not x.verify_ledger(ledger, d)["unresolved"],
                        "Review unsettled qualification",
                    )
            if failed:
                announce(STUDY, "extension_excluded_until_qualified", pairs=failed)
                require(args.qualified_only, f"Review qualifications {failed}")
        finally:
            checkpoint(STUDY, "qualification")
        if args.qualify_only:
            return
        remaining = [
            (block, job) for block, job in pending(STUDY, d) if job[:2] not in failed
        ]
        if args.near_only:
            require(
                glm.active(STUDY) and args.workers == 1,
                "Near recovery requires one worker",
            )
            remaining = [
                (b, j) for b, j in remaining if j[0] == glm.ACTOR and j[3] == glm.FIRST
            ]
        elif glm.active(STUDY):
            remaining = [
                (b, j) for b, j in remaining if j[0] != glm.ACTOR or j[3] != glm.FIRST
            ]
        if args.actor or args.case:
            remaining = [
                (block, job)
                for block, job in remaining
                if (not args.actor or job[0] == args.actor)
                and (not args.case or job[3] == args.case)
            ]
            require(remaining, "No registered pending job matches this restriction")
        if args.limit:
            remaining = remaining[: args.limit]
        if not remaining:
            return
        _, cases, gold = corpus(DATA)
        engine = MetalPredictors()
        journal.save(folder / f"metal-{time.time_ns()}.json", engine.runtime)
        advice = LocalAdvice(folder, engine)

        announce(
            STUDY,
            "extension_concurrency",
            workers=args.workers,
            cli_workers=args.cli_workers,
        )

        def run(job):
            return one(STUDY, job, cases, gold, advice, recover=args.recover)

        while remaining and not (folder / "STOP").exists():
            key, jobs = available_block(remaining, held)
            if key is None:
                break
            wave, block = key
            for actor in unverified & {job[0] for job in jobs}:
                for a, h in x.probes(d):
                    if a == actor:
                        require(
                            qualify(STUDY, d, a, h, recover=args.recover),
                            "Restored route requires review",
                        )
                unverified.remove(actor)
            label = f"{wave}-{block:02}"
            run_block(STUDY, d, label, jobs, run, args)
            finished = set(jobs)
            remaining = [(k, j) for k, j in remaining if j not in finished]
            if remaining and not (folder / "STOP").exists():
                held = route_holds(STUDY, check_live)
        remaining = list(pending(STUDY, d))
        announce(
            STUDY,
            "extension_paused" if remaining else "extension_complete",
            remaining=len(remaining),
        )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--approved", help="Reviewed amendment digest")
    parser.add_argument("--qualify-only", action="store_true")
    parser.add_argument(
        "--qualified-only",
        action="store_true",
        help="Defer unsupported pairs and keep them pending in the full panel",
    )
    parser.add_argument("--recover", action="store_true")
    parser.add_argument(
        "--near-only",
        action="store_true",
        help="Finish only the original GLM scenario on its original endpoint",
    )
    parser.add_argument("--workers", type=int, choices=range(1, 31), default=3)
    parser.add_argument("--cli-workers", type=int, choices=range(1, 17), default=4)
    parser.add_argument(
        "--actor", help="Restrict dispatch to an existing registered actor"
    )
    parser.add_argument("--case", help="Restrict dispatch to an existing case ID")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.live:
        live(args)
    elif args.prepare:
        print(x.prepare())
    else:
        d = x.design()
        print(
            json.dumps(
                {
                    "digest": journal.digest(d),
                    "pending": len(list(pending(STUDY, d))),
                    "probes": len(x.probes(d)),
                    "paid_dispatch": False,
                }
            )
        )


if __name__ == "__main__":
    main()
