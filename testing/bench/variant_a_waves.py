"""Park independent episodes at verified post-tool boundaries of a registered block."""

import copy
import hashlib
import heapq
import re
import sqlite3
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tcin_harness import paid_transport as billing
from tcin_harness.remote_advisor import AdvisorQueue, RemoteAdvisor, request
from testing.bench import journal

PROTOCOL = "variant-a-gpu-waves-v1"
FILE_TRANSPORT = "kaggle-private-files-v1"
DATE = re.compile(r"(<current_date>)(\d{4}-\d{2}-\d{2})(</current_date>)")


def check_supervisor(queue_dir, design, wait=False, *, poll=10.0, stopping=None):
    """Wait only for a temporary quota/heartbeat hold; propagate authenticity failures."""
    from scripts.remote_advisor_supervisor import WaveWaiting, verify_supervisor

    while True:
        if stopping and stopping():
            return None
        if (Path(queue_dir) / "local/activation.json").is_file():
            from local_inference.evidence import TRANSPORT, verify_live

            active = verify_live(Path(queue_dir), design)
            if active.get("transport") != TRANSPORT:
                raise ValueError("Unexpected local inference provider")
            return active
        try:
            active = verify_supervisor(queue_dir, design)
            # The most recent completed result may predate migration. Only
            # the current signed supervisor must use the registered file path.
            if active.get("transport") != FILE_TRANSPORT:
                raise ValueError("Expected the private Kaggle file supervisor")
            return active
        except WaveWaiting:
            if not wait:
                raise
            time.sleep(poll)


class AdvisorDeferred(Exception):
    """The queue has durably accepted the state; the current turn can be released."""


def payment_prefix(rows):
    """Bind the physical settled requests, including a successfully retried logical ordinal."""
    if not rows or any(r["status"] != "settled" for r in rows):
        raise ValueError("A parked GPU state requires settled actor decisions")
    return [
        [
            r["id"],
            billing.logical_ordinal(r["ordinal"]),
            r["endpoint"],
            r["payload_sha256"],
        ]
        for r in rows
    ]


class EpisodeClock:
    """Preserve the actual original Codex UTC date across separate app-server processes."""

    def __init__(self, path):
        self.path = path
        self.date = journal.read_json(path)["date"] if path.is_file() else None

    def apply(self, body, model, cap, row):
        fields = []
        for i, item in enumerate(body.get("input", [])):
            if item.get("type") != "message" or item.get("role") != "user":
                continue
            for j, part in enumerate(item["content"]):
                text = part.get("text", "")
                if (
                    part.get("type") == "input_text"
                    and text.startswith("<environment_context>\n")
                    and text.rstrip().endswith("</environment_context>")
                    and "<cwd>/workbench</cwd>" in text
                    and "<timezone>GMT</timezone>" in text
                ):
                    match = DATE.search(text)
                    if match and len(DATE.findall(text)) == 1:
                        fields.append((i, j, match.group(2)))
        if not fields:
            raise ValueError("Cannot attest native Codex environment date")
        candidates = [self.date] if self.date else [fields[0][2]]
        if row:
            # Older arms can predate capture of a durable clock. Only a paid SHA can
            # validate a historical substitution; adjacent dates cover a midnight send.
            created = datetime.fromtimestamp(row["created_utc"], UTC).date()
            candidates.extend(
                (created + timedelta(days=n)).isoformat() for n in (0, -1, 1)
            )
        for candidate in dict.fromkeys(candidates):
            datetime.strptime(candidate, "%Y-%m-%d")
            result = body
            if any(raw != candidate for _, _, raw in fields):
                result = copy.deepcopy(body)
                for i, j, _raw in fields:
                    part = result["input"][i]["content"][j]
                    part["text"] = DATE.sub(
                        lambda m, date=candidate: m[1] + date + m[3],
                        part["text"],
                        count=1,
                    )
            if row:
                raw, *_ = billing._prepared(
                    result, model, billing.ROUTES[model], "responses", cap
                )
                if hashlib.sha256(raw).hexdigest() != row["payload_sha256"]:
                    continue
            if self.date is None:
                self.date = candidate
                journal.durable_directory(self.path.parent)
                journal.save(self.path, {"protocol": PROTOCOL, "date": candidate})
            return result
        raise ValueError("Historical Codex body differs from its paid receipt")


class WaveClient:
    """Check all sealed ordinals and require an authenticated edge before any new POST."""

    def __init__(self, client, wave, turn, rows, clock=None, *, warming=False):
        self.client = client
        self.wave = wave
        self.turn = turn
        self.rows = rows
        self.clock = clock
        self.warming = warming
        self.count = 0
        self.max_output_tokens = client.max_output_tokens

    def _post(self, body, api):
        i = self.count
        row = self.rows[i] if i < len(self.rows) else None
        if not self.warming and self.wave.sealed and i >= len(self.wave.sealed):
            raise ValueError("A new actor decision precedes the original parked state")
        if self.clock and api == "responses":
            body = self.clock.apply(body, self.wave.job[0], self.max_output_tokens, row)
        if row and row["status"] == "settled":
            raw, *_ = billing._prepared(
                body,
                self.wave.job[0],
                billing.ROUTES[self.wave.job[0]],
                api,
                self.max_output_tokens,
            )
            if (
                row["endpoint"] != api
                or hashlib.sha256(raw).hexdigest() != row["payload_sha256"]
            ):
                raise ValueError("GPU resume does not reproduce the paid decision")
        if not self.warming and (row is None or row["status"] != "settled"):
            self.wave.verify_supervisor()
        out = (
            self.client.post_chat(body)
            if api == "chat/completions"
            else self.client.post_responses(body)
        )
        self.count += 1
        return out

    def post_chat(self, body):
        return self._post(body, "chat/completions")

    def post_responses(self, body):
        return self._post(body, "responses")


class WaveEpisode:
    """Keep enough evidence to restart a pending tool batch from the last completed user turn."""

    def __init__(self, study, job, scope_rows, verify_supervisor, folder):
        self.study = study
        self.receipt_path = folder / "receipts" / (job[-1] + ".json")
        self.boundary_path = folder / "attempts" / job[-1] / "wave-boundary.json"
        self.job = job
        self.rows = scope_rows
        self.verify_supervisor = verify_supervisor
        self.queue_dir = study / "advisor"
        self.tier = job[2]
        self.remote = (
            RemoteAdvisor(self.tier, self.queue_dir, timeout=0)
            if self.tier != "silence"
            else None
        )
        self.client = None
        self.sealed = []
        self.expected = deque()
        self.seen = []
        self.pending = None
        self.started = time.time()
        self.active_before = 0.0
        self.resumed_before = 0.0
        self.resumed_segment = False
        self.admission = {"mode": "fresh", "utc": self.started}
        self.wait_before = 0.0
        self.rehydrating = False

    def verified(self, ident):
        from scripts.remote_advisor_supervisor import verify_result

        return verify_result(self.queue_dir, ident, self.tier)

    def restore(self, receipt, folder):
        """Check all financial rows and the exact result before reopening the archived turn."""
        self.active_before = receipt.get("wave_active_seconds", 0.0)
        self.resumed_before = receipt.get("wave_resumed_active_seconds", 0.0)
        self.admission = receipt.get(
            "wave_admission", {"mode": "continued-existing", "utc": self.started}
        )
        self.wait_before = receipt.get("wave_parked_seconds", 0.0)
        if (
            receipt["status"] == "infrastructure_error"
            and receipt.get("problem") == "AdvisorTimeout"
            and receipt.get("advisor_request_id")
            and receipt["turns"]
            and receipt["turns"][-1].get("error_class") == "AdvisorTimeout"
        ):
            # A pre-wave worker could time out after it durably enqueued this exact
            # state. Only promote a fully settled prefix and verified earlier states.
            turn = len(receipt["turns"])
            failed = receipt["turns"][-1]
            prefix = payment_prefix(self.rows(turn))
            if len(prefix) != failed["metrics"]["model_calls"]:
                raise ValueError(
                    "Earlier advisor timeout differs from the billing prefix"
                )
            prior = []
            for event in failed["trace"]:
                if event.get("event") == "tool":
                    ident = event["advisor"]["remote_advisor"]["id"]
                    verified = self.verified(ident)
                    if verified is None:
                        raise ValueError("Previously delivered advice is missing")
                    prior.append([ident, verified["result_sha256"]])
            key = receipt["advisor_request_id"]
            self.verified(key)  # Reject missing or corrupted registrations.
            archive = folder / "attempts" / self.job[-1]
            journal.durable_directory(archive)
            digest = journal.digest(receipt)
            journal.save(archive / (digest + ".json"), receipt)
            cp = {
                "protocol": PROTOCOL,
                "job": list(self.job),
                "turn": turn,
                "prefix": prefix,
                "request_id": key,
                "earlier_states": prior,
                "parked_utc": self.started,
            }
            receipt = {
                **receipt,
                "status": "awaiting_gpu",
                "problem": "AdvisorDeferred",
                "wave_checkpoint": cp,
                "wave_admission": self.admission,
                "turns": [
                    *receipt["turns"][:-1],
                    {
                        **failed,
                        "error_class": "AdvisorDeferred",
                        "grade": {
                            "checks": {},
                            "receipt": None,
                            "response_format": "unscored",
                            "success": False,
                        },
                    },
                ],
                "recovery": [
                    *receipt.get("recovery", []),
                    {"turn": turn, "migrated_advisor_timeout": digest},
                ],
            }
            journal.save(self.receipt_path, receipt)
        if receipt["status"] == "in_flight" and self.boundary_path.exists():
            boundary = journal.read_json(self.boundary_path)
            cp = boundary["checkpoint"]
            prefix = self.rows(cp["turn"])
            if (
                cp["job"] == list(self.job)
                and cp["turn"] == receipt.get("active_turn")
                and boundary["completed_prefix_sha256"]
                == journal.digest(receipt["turns"])
                and len(prefix) == len(cp["prefix"])
                and all(r["status"] == "settled" for r in prefix)
                and payment_prefix(prefix) == cp["prefix"]
            ):
                # The most recent positive proof is a deferred callback after every
                # confirmed actor send. A later unknown reservation invalidates it.
                receipt = {
                    **receipt,
                    "status": "awaiting_gpu",
                    "problem": "AdvisorDeferred",
                    "wave_checkpoint": cp,
                    "turns": [
                        *receipt["turns"],
                        {
                            "status": "infrastructure_error",
                            "error_class": "AdvisorDeferred",
                            "metrics": boundary["active_metrics"],
                            "grade": {
                                "checks": {},
                                "receipt": None,
                                "response_format": "unscored",
                                "success": False,
                            },
                        },
                    ],
                }
                for key in (
                    "wave_active_seconds",
                    "wave_resumed_active_seconds",
                    "wave_parked_seconds",
                    "wave_admission",
                ):
                    receipt[key] = boundary[key]
                self.active_before = boundary["wave_active_seconds"]
                self.resumed_before = boundary["wave_resumed_active_seconds"]
                self.wait_before = boundary["wave_parked_seconds"]
                self.admission = boundary["wave_admission"]
                receipt.pop("active_turn", None)
                receipt.pop("active_turn_metrics", None)
                journal.save(self.receipt_path, receipt)
        if receipt["status"] != "awaiting_gpu":
            return receipt
        cp = receipt["wave_checkpoint"]
        if (
            cp["protocol"] != PROTOCOL
            or cp["job"] != list(self.job)
            or cp["turn"] != len(receipt["turns"])
            or receipt["turns"][-1].get("error_class") != "AdvisorDeferred"
            or cp["prefix"] != payment_prefix(self.rows(cp["turn"]))
            or len(cp["prefix"]) != receipt["turns"][-1]["metrics"]["model_calls"]
        ):
            raise ValueError(
                "Parked Workbench prefix differs from paid or episode state"
            )
        self.verify_supervisor()
        if self.verified(cp["request_id"]) is None:
            return receipt
        self.sealed = cp["prefix"]
        self.expected = deque([*cp["earlier_states"], [cp["request_id"], None]])
        self.rehydrating = True
        self.resumed_segment = True
        archive = folder / "attempts" / self.job[-1]
        journal.durable_directory(archive)
        digest = journal.digest(receipt)
        journal.save(archive / (digest + ".json"), receipt)
        self.wait_before += max(0, self.started - cp["parked_utc"])
        record = {
            k: v
            for k, v in receipt.items()
            if k not in {"wave_checkpoint", "problem", "metrics"}
        }
        record.update(
            turns=receipt["turns"][:-1],
            status="ready",
            success=False,
            recovery=[
                *receipt.get("recovery", []),
                {
                    "turn": cp["turn"],
                    "archived_gpu_checkpoint": digest,
                    "request_id": cp["request_id"],
                    "parked_seconds": max(0, self.started - cp["parked_utc"]),
                },
            ],
        )
        return record

    def bind(self, client, turn, clock, *, warming=False):
        bound = WaveClient(client, self, turn, self.rows(turn), clock, warming=warming)
        if not warming:
            self.client = bound
            self.seen = []
        return bound

    def __call__(self, record):
        called_at = time.monotonic()
        item = request(self.tier, record)
        ident = item["id"]
        if self.expected and self.expected[0][0] != ident:
            raise ValueError("Different observable tool prefix on GPU replay")
        self.verify_supervisor()
        local = (self.queue_dir / "local/activation.json").is_file()
        cached = (
            bool((self.remote.queue.read([ident]).get(ident) or (None,))[0])
            if local
            else False
        )
        self.remote.queue.submit([item])
        proof = self.verified(ident)
        if proof is None and local:
            # Metal shares this host. A short wait normally avoids replaying a
            # whole Codex turn. A longer queue uses the durable checkpoint below.
            deadline = time.monotonic() + 15
            while proof is None and time.monotonic() < deadline:
                time.sleep(0.05)
                proof = self.verified(ident)
        if proof is None:
            if self.expected or not self.client:
                raise ValueError("Lost a verified GPU result during sealed replay")
            rows = self.rows(self.client.turn)
            prefix = payment_prefix(rows)
            if len(prefix) != self.client.count or not self.client.count:
                raise ValueError("Cannot park a partially funded actor response")
            self.pending = {
                "protocol": PROTOCOL,
                "job": list(self.job),
                "turn": self.client.turn,
                "prefix": prefix,
                "request_id": ident,
                "earlier_states": self.seen[:],
                "parked_utc": time.time(),
            }
            current = journal.read_json(self.receipt_path)
            if (
                current.get("active_turn") != self.client.turn
                or current["status"] != "in_flight"
            ):
                raise ValueError(
                    "Missing write-ahead episode receipt at the GPU boundary"
                )
            active = current["active_turn_metrics"]
            if active["model_calls"] != len(prefix):
                raise ValueError("Cached receipt does not identify this actor decision")
            journal.durable_directory(self.boundary_path.parent)
            journal.save(
                self.boundary_path,
                {
                    "checkpoint": self.pending,
                    "active_metrics": active,
                    **self._times(),
                    "completed_prefix_sha256": journal.digest(current["turns"]),
                },
            )
            raise AdvisorDeferred("Waiting for the registered post-tool prediction")
        result = self.remote(record)
        info = result["remote_advisor"]
        if info["id"] != ident or info["tier"] != self.tier:
            raise ValueError(
                "Verified result no longer identifies the requested GPU state"
            )
        info["wave_provenance"] = proof
        if local:
            # The inner cache read occurs *after* waiting for Metal. Report
            # availability at entry and the actual caller-visible latency.
            info.update(
                wait_seconds=time.monotonic() - called_at,
                cache_hit=cached,
                gpu_seconds=0.0 if cached else proof["gpu_seconds"],
                queue_seconds=0.0 if cached else proof["queue_seconds"],
            )
            raw, error = self.remote.queue.read([ident])[ident]
            if (
                error
                or hashlib.sha256(raw.encode()).hexdigest() != proof["result_sha256"]
            ):
                raise ValueError("Advisor changed between verification and consumption")
        if self.expected:
            _, old_result = self.expected.popleft()
            if old_result is not None and old_result != proof["result_sha256"]:
                raise ValueError(
                    "An earlier authenticated GPU result changed since parking"
                )
            if not self.expected:
                if self.client.count != len(self.sealed):
                    raise ValueError("GPU state reached at the wrong paid ordinal")
                self.sealed = []
                self.rehydrating = False
        self.seen.append([ident, proof["result_sha256"]])
        return result

    def _times(self):
        elapsed = max(0, time.time() - self.started)
        return {
            "wave_active_seconds": self.active_before + elapsed,
            "wave_resumed_active_seconds": self.resumed_before
            + (elapsed if self.resumed_segment else 0.0),
            "wave_parked_seconds": self.wait_before,
            "wave_first_started_utc": self.admission["utc"],
            "wave_admission": self.admission,
        }

    def checkpoint(self, entry, turn):
        """Return transient status before publication and account waiting separately from execution."""
        if turn.get("error_class") == "AdvisorDeferred":
            if self.pending is None or self.pending["turn"] != len(entry["turns"]):
                raise ValueError("Unregistered deferred callback")
            entry.update(status="awaiting_gpu", wave_checkpoint=self.pending)
        elif self.rehydrating and turn["status"] == "completed":
            raise ValueError(
                "Episode completed without reaching the parked tool result"
            )
        entry.update(self._times())


class PriceParking:
    """Keep immutable actor/case assignments visible while the registered route is blocked."""

    def __init__(self, study, block, inspect, announce):
        self.path = study / "price-parking.json"
        self.study, self.block = study, block
        self.inspect, self.announce = inspect, announce
        self.jobs = {}
        self.gpu = set()
        self.next_heartbeat = 0.0
        self.last_phase = None
        if inspect and self.path.is_file():
            self._release_prior_hold()

    def _release_prior_hold(self):
        """Retain the previous waiting list when the billing authority reopens its route."""
        previous = journal.read_json(self.path)
        held = previous.get("held", [])
        if not held or previous.get("block") != self.block:
            return
        # Query only the route guard, independently of a prior case's success or state.
        by_actor = {item["job"][0]: tuple(item["job"]) for item in held}
        if any(self.inspect(job, {}) for job in by_actor.values()):
            return
        digest = journal.digest(previous)
        journal.save(self.study / f"price-parking-before-{digest}.json", previous)
        journal.save(
            self.path,
            {
                "protocol": previous["protocol"],
                "block": self.block,
                "phase": "released",
                "utc": time.time(),
                "previous_sha256": digest,
                "held": [],
                "pending_gpu_states": [],
            },
        )
        self.announce(
            self.study,
            "route_price_released",
            block=self.block,
            previous_sha256=digest,
            released=len(held),
        )

    def defer(self, job, receipt=None):
        info = self.inspect(job, receipt) if self.inspect else None
        if not info:
            return False
        self.jobs[job] = info
        if info["gpu_state_id"]:
            self.gpu.add(info["gpu_state_id"])
        return True

    def pending_gpu(self, queue):
        if self.gpu:
            statuses = queue.read(sorted(self.gpu))
            if set(statuses) != self.gpu or any(v[1] for v in statuses.values()):
                raise ValueError("A price-held GPU state is missing or failed")
            self.gpu = {key for key, (result, _) in statuses.items() if not result}
        return self.gpu

    def heartbeat(self, phase, done, queue):
        now = time.time()
        if not self.jobs or (phase == self.last_phase and now < self.next_heartbeat):
            return
        self.pending_gpu(queue)
        journal.save(
            self.path,
            {
                "protocol": "variant-a-route-parking-v1",
                "block": self.block,
                "phase": phase,
                "utc": now,
                "known_episodes": done,
                "pending_gpu_states": sorted(self.gpu),
                "held": [
                    {"job": list(job), **item}
                    for job, item in sorted(self.jobs.items())
                ],
            },
        )
        if phase != self.last_phase:
            self.announce(
                self.study,
                "route_price_parking",
                block=self.block,
                phase=phase,
                held=len(self.jobs),
                completed=done,
            )
        self.next_heartbeat = now + 60
        self.last_phase = phase


def _restore_retry_queue(study, jobs, billing_delay, prices):
    """Recover local queue candidates; eligibility and timing always come from the billing gate."""
    path = study / "billing.sqlite3"
    if not billing_delay or not path.is_file():
        return {}
    from testing.bench.variant_a_runner import arm_dir, episode_key

    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        candidates = {
            r[0]
            for r in db.execute(
                """SELECT DISTINCT episode_id FROM paid_requests WHERE phase='ordinary'
                   AND status IN ('rejected','quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal')"""
            )
        }
    restored = {}
    for job in jobs:
        if episode_key("ordinary", *job) not in candidates:
            continue
        receipt_path = arm_dir(study, *job[:3]) / "receipts" / (job[3] + ".json")
        if not receipt_path.is_file():
            continue
        receipt = journal.read_json(receipt_path)
        if receipt.get("status") != "infrastructure_error" or prices.defer(
            job, receipt
        ):
            continue
        retry = billing_delay(job, receipt)
        if retry:
            restored[job] = retry[:2]
    return restored


def route_backoff(study):
    """Reconstruct short admission pauses from closed ordinary decisions only.

    Each registered actor has one pinned provider. A settled request resets its
    streak. The existing financial gate remains authoritative for every send.
    """
    path = study / "billing.sqlite3"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("""
            WITH successful AS (
              SELECT actor_id, max(id) AS last_id FROM paid_requests
              WHERE phase='ordinary' AND status='settled' GROUP BY actor_id
            ), streak AS (
              SELECT r.actor_id, max(r.id) AS source, count(*) AS n
              FROM paid_requests r LEFT JOIN successful s ON s.actor_id=r.actor_id
              WHERE r.phase='ordinary' AND r.id>coalesce(s.last_id,0)
                AND ((r.status='quarantined_429' AND r.error_code='unexpected_http_429')
                  OR (r.status='rejected' AND r.error_code='http_429'))
              GROUP BY r.actor_id HAVING count(*)>=2
            )
            SELECT streak.actor_id,source,n,coalesce(
                (SELECT min(created_utc) FROM paid_audits
                 WHERE request_id=source AND event IN ('unknown','rejected')),r.ended_utc)
            FROM streak JOIN paid_requests r ON r.id=source
        """).fetchall()
    return {
        actor: (source, at + (180, 360, 720, 900)[min(count, 5) - 2], count)
        for actor, source, count, at in rows
    }


def _waiting_route_case(study, job):
    """Identify local terminal receipts and queued GPU work without resuming the actor."""
    from testing.bench.variant_a_runner import arm_dir

    path = arm_dir(study, *job[:3]) / "receipts" / (job[-1] + ".json")
    receipt = journal.read_json(path) if path.is_file() else {}
    if receipt.get("status") == "awaiting_gpu":
        cp = receipt["wave_checkpoint"]
        if cp["job"] != list(job):
            raise ValueError("Route pause does not match queued GPU receipt")
        return False, cp["request_id"]
    return receipt.get("status") in {"completed", "actor_failure"}, None


def schedule(
    study,
    design,
    block,
    workers,
    jobs,
    run,
    index,
    announce,
    *,
    poll=2.0,
    wait_for_supervisor=False,
    billing_delay=None,
    price_gate=None,
    monitor_gpu=True,
    route_breaks=False,
    control=None,
):
    """Use one worker only while an episode can make progress under its current condition."""
    from scripts.remote_advisor_supervisor import (
        clear_frontier,
        publish_frontier,
    )

    queue_dir = study / "advisor"
    queue = AdvisorQueue(queue_dir)
    order = {job: i for i, job in enumerate(jobs)}
    prices = PriceParking(study, block, price_gate, announce)
    rate_limited = _restore_retry_queue(study, order, billing_delay, prices)
    remaining = deque(
        job for job in order if job not in rate_limited and job not in prices.jobs
    )
    mature = []
    parked = {}
    deferred = {}
    announced = set()
    released_sources = {}
    active = {}
    holds = []
    done = 0
    frontier = False

    def release_due():
        now = time.time()
        for job, (source, deadline) in list(rate_limited.items()):
            if deadline <= now:
                released_sources[job] = source
                heapq.heappush(mature, (order[job], job))
                del rate_limited[job]

    def tick():
        if monitor_gpu:
            check_supervisor(
                queue_dir,
                design,
                wait_for_supervisor,
                **({"stopping": control.requested} if control else {}),
            )

    tick()
    clear_frontier(queue_dir)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while (
                mature
                or remaining
                or active
                or parked
                or rate_limited
                or prices.jobs
                or deferred
            ):
                draining = bool(control and control.requested())
                if not holds and not draining:
                    if (
                        mature
                        or remaining
                        or active
                        or parked
                        or rate_limited
                        or prices.gpu
                        or deferred
                    ):
                        tick()
                    release_due()
                    if parked:
                        statuses = queue.read(list({key for key in parked.values()}))
                        for job, key in list(parked.items()):
                            found = statuses.get(key)
                            if found is None or found[1]:
                                raise ValueError(
                                    "Missing or failed registered GPU state"
                                )
                            if found[0]:
                                remaining.append(job)
                                del parked[job]
                    routes = route_backoff(study) if route_breaks else {}
                    for job, (priority, _) in list(deferred.items()):
                        if job[0] in routes and (
                            time.time() < routes[job[0]][1]
                            or any(j[0] == job[0] for j in active.values())
                        ):
                            continue
                        del deferred[job]
                        if priority:
                            heapq.heappush(mature, (order[job], job))
                        else:
                            remaining.append(job)
                    if frontier and (mature or remaining or active):
                        clear_frontier(queue_dir)
                        frontier = False
                    while (mature or remaining) and len(active) < workers:
                        release_due()
                        priority = bool(mature)
                        job = (
                            heapq.heappop(mature)[1]
                            if priority
                            else remaining.popleft()
                        )
                        if prices.defer(job):
                            continue
                        if job[0] in routes:
                            source, deadline, streak = routes[job[0]]
                            known, pending_key = _waiting_route_case(study, job)
                            if not known and (
                                time.time() < deadline
                                or any(j[0] == job[0] for j in active.values())
                            ):
                                deferred[job] = priority, pending_key
                                if source not in announced:
                                    announce(
                                        study,
                                        "route_backoff",
                                        actor=job[0],
                                        source_request_id=source,
                                        not_before_utc=deadline,
                                        consecutive_429=streak,
                                    )
                                    announced.add(source)
                                continue
                        handle = (
                            control.submit(pool, run, job)
                            if control
                            else pool.submit(run, job)
                        )
                        if handle is None:
                            draining = True
                            break
                        active[handle] = job
                        if priority:
                            announce(
                                study,
                                "billing_retry_admitted",
                                cell=job,
                                source_request_id=released_sources[job],
                                registered_position=order[job] + 1,
                            )
                    if active:
                        prices.heartbeat("running_independent_jobs", done, queue)
                if not active:
                    if control and control.requested():
                        break
                    if (
                        draining
                        or holds
                        or not (parked or rate_limited or prices.jobs or deferred)
                    ):
                        break
                    pending = set(parked.values()) | prices.pending_gpu(queue)
                    gpu_ids = {key for _, key in deferred.values() if key}
                    if gpu_ids and monitor_gpu:
                        states = queue.read(sorted(gpu_ids))
                        if set(states) != gpu_ids or any(
                            error for _, error in states.values()
                        ):
                            raise ValueError(
                                "A route-paused GPU state is missing or failed"
                            )
                        pending.update(
                            key for key, (result, _) in states.items() if not result
                        )
                    if (
                        pending
                        and monitor_gpu
                        and not (queue_dir / "local/activation.json").is_file()
                    ):
                        publish_frontier(queue_dir, block, sorted(pending))
                        frontier = True
                    elif frontier:
                        clear_frontier(queue_dir)
                        frontier = False
                    waiting = not (pending or parked or rate_limited or deferred)
                    prices.heartbeat(
                        "waiting_for_route" if waiting else "draining", done, queue
                    )
                    # A price authorization change requires a registered restart.
                    # When only the route is parked, there is no actor or GPU work.
                    time.sleep(60 if waiting else poll)
                    continue
                ready, _ = wait(active, timeout=poll, return_when=FIRST_COMPLETED)
                for handle in ready:
                    job = active.pop(handle)
                    try:
                        record = handle.result()
                        index(study, job, record)
                        status = record["status"]
                        reason = record.get("problem")
                        draining = bool(control and control.requested())
                        if (
                            not draining
                            and status
                            not in {
                                "completed",
                                "actor_failure",
                            }
                            and prices.defer(job, record)
                        ):
                            continue
                        if status == "awaiting_gpu":
                            parked[job] = record["wave_checkpoint"]["request_id"]
                            continue
                        if (
                            not draining
                            and status == "infrastructure_error"
                            and billing_delay
                        ):
                            retry = billing_delay(job, record)
                            if retry and (
                                released_sources.get(job) != retry[0]
                                or retry[1] > time.time()
                            ):
                                rate_limited[job] = retry[:2]
                                announce(
                                    study,
                                    retry[2]
                                    if len(retry) > 2
                                    else "rate_limit_deferred",
                                    cell=job,
                                    source_request_id=retry[0],
                                    not_before_utc=retry[1],
                                )
                                continue
                    except Exception as error:  # noqa: BLE001 - return a durable infrastructure hold
                        status, reason = "infrastructure_error", type(error).__name__
                    if status in {"completed", "actor_failure"}:
                        done += 1
                        if done % 25 == 0:
                            announce(
                                study, "block_progress", block=block, episodes=done
                            )
                    else:
                        holds.append([*job, status, reason])
                        announce(
                            study,
                            "episode_hold",
                            cell=job,
                            status=status,
                            reason=reason,
                        )
    finally:
        try:
            prices.heartbeat("dispatcher_stopped", done, queue)
        finally:
            clear_frontier(queue_dir)
    if control:
        control.checkpoint(block, done, holds)
    return done, holds
