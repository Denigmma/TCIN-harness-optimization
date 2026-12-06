"""Budgeted, crash-durable OpenRouter transport for the approved paid comparison."""

import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path

import httpx
from dotenv import dotenv_values

from . import paid_glm as glm
from . import paid_price_refusal as price_refusal
from . import paid_provider_trial as trial
from . import paid_responses as responses_failure
from . import paid_route_change as change
from . import paid_tariff as tariff
from . import paid_undelivered as undelivered

BASE = "https://openrouter.ai/api/v1"
KEY_URL = BASE + "/key"
INCOMPLETE = "quarantined_incomplete"


class PaidError(RuntimeError):
    """Report a sanitized billing or dispatch failure without exposing provider bodies."""


class RoutePriceHold(PaidError):
    """No reservation or POST is permitted on a route with a documented price change."""


class AwaitingOtherBilling(PaidError):
    """No POST occurred for this decision because a separate charge is unresolved."""


class ProviderCooldown(PaidError):
    """A local pre-reservation gate; no external request has been sent."""

    def __init__(self, not_before_utc):
        self.not_before_utc = float(not_before_utc)
        super().__init__("The provider rate-limit cooldown is still active")


def _key(value=None):
    """Read the secret from the environment or local project dotenv."""
    value = value or os.environ.get("OPENROUTER_API_KEY")
    if not value:
        env = Path(__file__).resolve().parents[2] / ".env"
        value = dotenv_values(env, interpolate=False).get("OPENROUTER_API_KEY")
    if not isinstance(value, str) or not value.startswith("sk-or-"):
        raise PaidError("The study OpenRouter key is unavailable")
    return value


def read_key_status(api_key=None):
    """Read the authorized key's numeric financial metadata from its fixed HTTPS origin."""
    key = _key(api_key)
    try:
        with httpx.Client(
            timeout=15, follow_redirects=False, trust_env=False
        ) as client:
            response = client.get(KEY_URL, headers={"Authorization": "Bearer " + key})
            if response.status_code != 200:
                raise PaidError(f"OpenRouter key status HTTP {response.status_code}")
            data = response.json()["data"]
        result = {
            k: data.get(k)
            for k in (
                "usage",
                "limit",
                "limit_remaining",
                "limit_reset",
                "is_free_tier",
                "include_byok_in_limit",
            )
        }
        if not isinstance(result["usage"], (int, float)):
            raise TypeError("Invalid response")
        return result
    except PaidError:
        raise
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        raise PaidError("OpenRouter key metadata is unavailable") from None


def read_credit_status(api_key=None):
    """Return only public billing totals for this authorized account, when available."""
    key = _key(api_key)
    try:
        with httpx.Client(
            timeout=15, follow_redirects=False, trust_env=False
        ) as client:
            response = client.get(
                BASE + "/credits", headers={"Authorization": "Bearer " + key}
            )
            if response.status_code != 200:
                return {"available": False, "status": response.status_code}
            source = response.json()["data"]
            total = float(source["total_credits"])
            used = float(source["total_usage"])
            return {
                "available": True,
                "total_credits": total,
                "total_usage": used,
                "remaining": round(total - used, 12),
            }
    except (httpx.HTTPError, ValueError, TypeError, KeyError, OverflowError):
        return {"available": False, "status": "unavailable"}


def _activity_status(key, day):
    """Fetch one UTC date, retaining only its availability and coarse row count."""
    try:
        with httpx.Client(
            timeout=12, trust_env=False, follow_redirects=False
        ) as client:
            response = client.get(
                BASE + "/activity",
                params={"date": day},
                headers={"Authorization": "Bearer " + key},
            )
            out = {"status": response.status_code}
            if response.status_code == 200:
                rows = response.json()["data"]
                if isinstance(rows, list):
                    out["aggregate_groups"] = len(rows)
            return out
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        return {"status": "unavailable"}


SCALE = 10**12
QUAL = SCALE
ORDINARY = 36 * SCALE
HARD = 40 * SCALE
MAX_BODY = 100_000
MAX_REPLY = 4_000_000
MAX_COMPLETION = 1536


ORDINAL_STRIDE = 1_000_000
MAX_RATE_ATTEMPTS = 4
MAX_PHYSICAL_ATTEMPTS = (
    5  # Only the audited one-time provider transition may use slot five.
)
SCOPE_FIELDS = ("episode_id", "turn", "harness_id", "condition", "actor_id", "phase")


def physical_ordinal(logical, attempt):
    """Keep the original positive ordinal and its historical negative first retry."""
    if type(logical) is not int or not 1 <= logical < ORDINAL_STRIDE:
        raise ValueError("Invalid logical decision ordinal")
    if type(attempt) is not int or not 1 <= attempt <= MAX_PHYSICAL_ATTEMPTS:
        raise ValueError("Invalid physical attempt number")
    return logical if attempt == 1 else -((attempt - 2) * ORDINAL_STRIDE + logical)


def logical_ordinal(physical):
    """Decode a stored ordinal without conflating retries of different decisions."""
    if (
        type(physical) is not int
        or physical >= ORDINAL_STRIDE
        or physical <= -(MAX_PHYSICAL_ATTEMPTS - 1) * ORDINAL_STRIDE
        or not abs(physical) % ORDINAL_STRIDE
    ):
        raise ValueError("Invalid physical decision ordinal")
    return abs(physical) % ORDINAL_STRIDE


def attempt_number(physical):
    """Return one-based physical attempt number for an encoded decision."""
    logical_ordinal(physical)
    return 1 if physical > 0 else 2 + abs(physical) // ORDINAL_STRIDE


def effective_rows(rows):
    """Project physical rows of one scope to final attempts, validating predecessor linkage fields."""
    latest = {}
    final_replacements = set()
    for value in sorted(rows, key=lambda x: x["id"]):
        row = dict(value)
        physical = row["ordinal"]
        n = logical_ordinal(physical)
        attempt = attempt_number(physical)
        previous = latest.get(n)
        if (
            n in final_replacements
            or previous is None
            and attempt != 1
            or previous is not None
            and (
                attempt != attempt_number(previous["ordinal"]) + 1
                or previous["status"]
                not in {
                    "quarantined_429",
                    "rejected",
                    undelivered.STATUS,
                    responses_failure.STATUS,
                    price_refusal.STATUS,
                }
                or previous["status"] == price_refusal.STATUS
                and (
                    previous["id"] != tariff.SOURCE
                    or attempt != 2
                    or previous.get("error_code") != "unexpected_http_404"
                )
                or previous["status"] == responses_failure.STATUS
                and (
                    attempt not in (2, 3)
                    or previous.get("error_code") != "unexpected_http_200"
                )
                or previous["status"] == undelivered.STATUS
                and (
                    attempt != 2
                    or previous.get("error_code")
                    not in {
                        "unexpected_http_200",
                        "unexpected_http_520",
                        "unexpected_http_503",
                    }
                )
                or previous["status"] == "rejected"
                and previous.get("cost_pico") not in (0, None)
                or previous["status"]
                not in (
                    undelivered.STATUS,
                    responses_failure.STATUS,
                    price_refusal.STATUS,
                )
                and previous.get("error_code")
                not in {None, "http_429", "unexpected_http_429"}
                or (
                    row.get("route_tag") != previous.get("route_tag")
                    or attempt == MAX_PHYSICAL_ATTEMPTS
                )
                and not (
                    glm.link_shape(previous, row)
                    or previous.get("route_tag") == change.ORIGINAL
                    and row.get("route_tag") in change.OPTIONS
                    and previous["status"] == "quarantined_429"
                )
                or any(
                    row.get(k) != previous.get(k)
                    for k in ("payload_sha256", "endpoint", *SCOPE_FIELDS)
                )
            )
        ):
            raise ValueError("Invalid physical retry chain")
        if previous and previous["status"] in (
            responses_failure.STATUS,
            undelivered.STATUS,
        ):
            final_replacements.add(n)
        latest[n] = row
    return latest


@dataclass(frozen=True)
class Route:
    tag: str
    provider: str
    canonical: str
    input_rate: str
    output_rate: str
    max_input_rate: str
    max_output_rate: str
    context_limit: int


ROUTES = {
    "qwen/qwen3-14b": Route(
        "deepinfra/fp8",
        "DeepInfra",
        "qwen/qwen3-14b-04-28",
        ".12",
        ".24",
        ".12",
        ".24",
        40960,
    ),
    "qwen/qwen3-32b": Route(
        "deepinfra/fp8",
        "DeepInfra",
        "qwen/qwen3-32b-04-28",
        ".08",
        ".28",
        ".08",
        ".28",
        40960,
    ),
    "deepseek/deepseek-v4.1-flash": Route(
        "baidu/fp8",
        "Baidu",
        "deepseek/deepseek-v4.1-flash-20260910",
        ".0507",
        ".2028",
        ".0507",
        ".2028",
        1048576,
    ),
    "openai/gpt-6-luna": Route(
        "openai",
        "OpenAI",
        "openai/gpt-6-luna-20260922",
        ".10",
        ".50",
        ".25",
        ".75",
        1050000,
    ),
    "anthropic/claude-haiku-5.5": Route(
        "anthropic",
        "Anthropic",
        "anthropic/claude-haiku-5.5-20261007",
        ".10",
        ".50",
        "1.00",
        "2.50",
        1000000,
    ),
}


def study_offsets(con):
    """Exclude the sealed first collection from the separately approved extension caps.

    The wallet check separately reconciles witnessed historical rate refusals.
    The dispatcher authenticates the complete prefix before opening any scope.
    """
    if not con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='extension_scope_guard'"
    ).fetchone():
        return 0, 0
    # Fixed through physical request 22930. Never advance this boundary on restart.
    return 12_554_951_885_064, 16_562_881_560


def recent_unposted(con, confirmed, key_delta):
    """Recognize only an exact recent settled suffix missing from the key counter.

    Subtract the full suffix again from liquid funds until the counter catches
    up. An unexplained discrepancy never qualifies for the wallet adjustment.
    """
    if abs(key_delta - confirmed) <= 10**6:
        return 0
    if key_delta > confirmed:
        return None
    pending = 0
    for state, amount, ended in con.execute(
        "SELECT status,cost_pico,ended_utc FROM paid_requests WHERE id>71142 ORDER BY id DESC"
    ):
        if (
            state != "settled"
            or amount is None
            or not ended
            or not 0 <= time.time() - ended <= 900
        ):
            break
        pending += amount
        if abs(key_delta + pending - confirmed) <= 10**6:
            return pending
    return None


def historical_wallet_offset(con, key_delta):
    """Avoid double provisioning verified old refusals against today's cash.

    The full historical amounts remain in the ledger and all study exposure
    checks. Only a reconciled, serial final block can use this wallet adjustment.
    OpenRouter excludes failed model tokens from billing. Keep every ambiguous
    receipt and an additional cash buffer for auxiliary charges or late changes.
    """
    if not study_offsets(con)[0]:
        return 0
    confirmed = con.execute(
        "SELECT coalesce(sum(cost_pico),0) FROM paid_requests"
    ).fetchone()[0]
    lag = recent_unposted(con, confirmed, key_delta)
    if lag is None:
        return 0
    total = 0
    for rid, gen, reserve in con.execute(
        """
        SELECT id,generation_id,reserved_pico FROM paid_requests
        WHERE id<=71131 AND status='quarantined_429' AND error_code='unexpected_http_429'
        AND cost_pico IS NULL AND response_json IS NULL AND usage_json IS NULL
        AND generation_id IS NOT NULL AND created_utc < CASE WHEN id<=22930 THEN ? ELSE ? END""",
        (time.time() - 86400, time.time() - 6 * 3600),
    ):
        events = list(
            con.execute(
                """SELECT event,details_json,created_utc FROM paid_audits
            WHERE request_id=? AND event IN ('unknown','429_generation_get','serial_cash_generation_get') ORDER BY id""",
                (rid,),
            )
        )
        wires = [
            json.loads(raw).get("wire", {})
            for kind, raw, _ in events
            if kind == "unknown"
        ]
        gets = [
            (json.loads(raw), at)
            for kind, raw, at in events
            if kind == "429_generation_get"
        ]
        if len(wires) != 1 or len(gets) < 2 or gets[-1][1] - gets[0][1] < 60:
            continue
        extra = [
            (json.loads(raw), at)
            for kind, raw, at in events
            if kind == "serial_cash_generation_get"
        ]
        if rid > 22930 and (not extra or extra[-1][1] - gets[-1][1] < 5 * 3600):
            continue
        gets.extend(extra)
        wire = wires[0]
        if (
            wire.get("http_status") == wire.get("error_code") == 429
            and wire.get("has_output") is False
            and wire.get("limit_source") == "upstream_provider_shared_pool"
            and wire.get("generation_id") == gen
            and all(
                v.get("http_status") == 404 and v.get("generation_id") == gen
                for v, _ in gets
            )
        ):
            total += reserve
    return max(0, total - _money("0.15")) - lag


def serial_wallet(con, key, baseline):
    """Read live cash and the key counter again before every last-block send."""
    confirmed = con.execute(
        "SELECT coalesce(sum(cost_pico),0) FROM paid_requests"
    ).fetchone()[0]
    for pause in (0, 10, 20, 30, 30):
        if pause:
            time.sleep(pause)
        status = read_key_status(key)
        delta = _money(status["usage"]) - baseline["key_usage"]
        lag = recent_unposted(con, confirmed, delta)
        if lag is not None or delta > confirmed:
            break
    if lag is None:
        print(
            "Serial wallet hold: key counter and ledger not yet reconciled", flush=True
        )
        raise PaidError("Serial key counter mismatch")
    balance = read_credit_status(key)
    if (
        status.get("limit_remaining") is None
        or not balance.get("available")
        or balance.get("remaining") is None
        or balance["remaining"] <= 0
    ):
        raise PaidError("Final serial dispatch requires a positive verified balance")
    remaining = _money(min(status["limit_remaining"], balance["remaining"]))
    offset = historical_wallet_offset(con, delta)
    return confirmed + remaining + offset, {
        "recent_unposted_reserved_pico": lag,
        "cash_pico": remaining,
        "historical_wallet_offset_pico": offset,
        "key_delta_pico": delta,
        "confirmed_pico": confirmed,
    }


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _money(value):
    """Use integer picodollars, rounding every financial exposure upward."""
    try:
        d = Decimal(str(value))
        if not d.is_finite() or d < 0 or d > 10**6:
            raise ValueError
        return int((d * SCALE).to_integral_value(rounding=ROUND_CEILING))
    except (ValueError, TypeError, InvalidOperation):
        raise PaidError("Invalid financial amount received") from None


def _json(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


@contextlib.contextmanager
def _exclusive(db, *, shared=False):
    """Exclude maintenance during dispatch. Parallel senders share only the file lock."""
    p = Path(db)
    p.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd = os.open(str(p) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield


class _WaitForSettlement(Exception):
    """Transient capacity pressure from other, still live, fully reserved requests."""


class _Window:
    """Only the owning process may recognize its exact set of outstanding sends."""

    def __init__(self, path, limit):
        self.path = Path(path).resolve()
        self.pid = os.getpid()
        self.limit = limit
        self.cv = threading.Condition()
        self.active = {}
        self.waiters = []

    @contextlib.contextmanager
    def slot(self, client, args):
        # A FIFO ticket resolves ties between continuations. The scheduler gives
        # resumed episodes priority over new ones before they enter this queue.
        ticket = object()
        episode = client.scope[0]
        while True:
            deadline = None
            with self.cv:
                self.waiters.append(ticket)
                try:
                    while True:
                        if (
                            self.waiters[0] is not ticket
                            or len(self.active) >= self.limit
                            or episode in self.active.values()
                        ):
                            self.cv.wait()
                            continue
                        try:
                            pending = client._begin(*args, window=self)
                        except _WaitForSettlement:
                            self.cv.wait()
                            continue
                        except ProviderCooldown as exc:
                            deadline = exc.not_before_utc
                            break
                        rid, replay = pending[:2]
                        if replay is None:
                            self.active[rid] = episode
                        break
                finally:
                    self.waiters.remove(ticket)
                    self.cv.notify_all()
            if deadline is None:
                break
            time.sleep(min(30, max(0, deadline - time.time())))
        try:
            yield pending
        finally:
            if replay is None:
                with self.cv:
                    del self.active[rid]
                    self.cv.notify_all()


_WINDOWS = {}
_WINDOW_LOCK = threading.Lock()


@contextlib.contextmanager
def parallel_dispatch(db, limit):
    """Opt in for one dispatcher lifetime. No persisted row confers live ownership."""
    if type(limit) is not int or not 1 <= limit <= 30:
        raise ValueError("Invalid physical concurrency limit")
    window = _Window(db, limit)
    with _WINDOW_LOCK:
        if window.path in _WINDOWS:
            raise PaidError("Duplicate dispatcher window")
        _WINDOWS[window.path] = window
    try:
        yield window
    finally:
        with _WINDOW_LOCK:
            del _WINDOWS[window.path]
        if window.active or window.waiters:
            raise PaidError("Dispatcher closed before all requests drained")


@contextlib.contextmanager
def _conn(db):
    con = sqlite3.connect(str(db), timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA synchronous=FULL")
        con.execute("PRAGMA foreign_keys=ON")
        with con:
            yield con
    finally:
        con.close()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS paid_metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS paid_requests(
 id INTEGER PRIMARY KEY, episode_id TEXT NOT NULL, turn INTEGER NOT NULL,
 harness_id TEXT NOT NULL, condition TEXT NOT NULL, actor_id TEXT NOT NULL,
 phase TEXT NOT NULL, ordinal INTEGER NOT NULL, endpoint TEXT NOT NULL,
 route_tag TEXT NOT NULL, payload_sha256 TEXT NOT NULL, request_bytes INTEGER NOT NULL,
 input_bound INTEGER NOT NULL, output_bound INTEGER NOT NULL, reserved_pico INTEGER NOT NULL,
 status TEXT NOT NULL, cost_pico INTEGER, generation_id TEXT, actual_provider TEXT,
 input_tokens INTEGER, output_tokens INTEGER, usage_json TEXT, response_json TEXT,
 error_code TEXT, created_utc REAL NOT NULL, ended_utc REAL,
 UNIQUE(episode_id, turn, harness_id, condition, actor_id, phase, ordinal));
CREATE INDEX IF NOT EXISTS paid_status ON paid_requests(status);
CREATE INDEX IF NOT EXISTS paid_exposure ON paid_requests(status,phase,reserved_pico,cost_pico);
CREATE INDEX IF NOT EXISTS paid_reply_order ON paid_requests(phase,status,actor_id,error_code,ended_utc);
CREATE UNIQUE INDEX IF NOT EXISTS paid_generation ON paid_requests(generation_id) WHERE generation_id IS NOT NULL;
CREATE TABLE IF NOT EXISTS paid_audits(id INTEGER PRIMARY KEY, request_id INTEGER REFERENCES paid_requests(id),
 event TEXT NOT NULL, details_json TEXT NOT NULL, created_utc REAL NOT NULL);
"""


def _audit(con, req, event, details):
    con.execute(
        "INSERT INTO paid_audits(request_id,event,details_json,created_utc) VALUES (?,?,?,?)",
        (req, event, _json(details), time.time()),
    )


def _rejection_message(error):
    """Keep useful routing diagnostics without copying free text, echoed prompts or IDs."""
    message = str(error.get("message", "")).casefold()[:1500]
    categories = (
        (r"tool.?choice", "Requested tool-choice mode is unsupported."),
        (
            r"tool (?:use|calling)|support.{0,30}tools",
            "No matching endpoint supports the requested tools.",
        ),
        (
            r"parameter|unsupported param",
            "Requested parameters are unsupported on the route.",
        ),
        (r"price|pricing", "The requested price bound does not match an endpoint."),
        (
            r"data policy|privacy|retention",
            "No matching endpoint satisfies the data policy.",
        ),
        (
            r"context length|context window|maximum context",
            "The model context limit was exceeded.",
        ),
        (r"rate limit|too many requests", "The provider reported a rate limit."),
        (r"credit|insufficient balance", "The provider reported insufficient credit."),
        (
            r"no endpoints?|unavailable|not available|offline|no allowed providers",
            "No matching provider endpoint is available.",
        ),
        (r"model.{0,20}not found", "The provider could not find the requested model."),
        (r"provider returned error", "The upstream provider rejected the request."),
    )
    sanitized = next(
        (short for pattern, short in categories if re.search(pattern, message)),
        "Provider rejection without a recognized safe diagnostic.",
    )
    details = {"sanitized_message": sanitized}
    meta = error.get("metadata")
    if isinstance(meta, dict):
        source = meta.get("provider_name")
        for route in [
            *ROUTES.values(),
            glm.target(),
            *(change.target(tag) for tag in change.OPTIONS),
        ]:
            if (
                isinstance(source, str)
                and source.casefold() == route.provider.casefold()
            ):
                details["provider_name"] = route.provider
                break
    return details


def _binding(key):
    return hashlib.sha256(
        ("TCIN-Variant-A-v1/account-binding/" + key).encode()
    ).hexdigest()


def initialize_ledger(db_path, *, api_key=None):
    """Pin initial key/account allowances once. This issues read-only billing GETs."""
    key = _key(api_key)
    with _exclusive(db_path):
        os.close(os.open(db_path, os.O_CREAT | os.O_RDWR, 0o600))
        with _conn(db_path) as con:
            con.executescript(_SCHEMA)
            con.execute("BEGIN IMMEDIATE")
            prior = con.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()
            if prior:
                if json.loads(prior[0])["binding"] != _binding(key):
                    raise PaidError("The study ledger belongs to a different key")
            else:
                status = read_key_status(key)
                credit = read_credit_status(key)
                baseline = {
                    "binding": _binding(key),
                    "key_usage": _money(status["usage"]),
                    "key_limit": _money(status["limit"])
                    if status["limit"] is not None
                    else None,
                    "key_remaining": _money(status["limit_remaining"])
                    if status["limit_remaining"] is not None
                    else None,
                    "credit_remaining": _money(credit["remaining"])
                    if credit["available"]
                    else None,
                    "at_utc": time.time(),
                }
                if (
                    baseline["key_remaining"] is None
                    and baseline["credit_remaining"] is None
                ):
                    raise PaidError("Cannot establish a finite account allowance")
                con.execute(
                    "INSERT INTO paid_metadata VALUES ('baseline',?)",
                    (_json(baseline),),
                )
                _audit(
                    con,
                    None,
                    "initialized",
                    {
                        "key_usage_usd": status["usage"],
                        "key_remaining_usd": status["limit_remaining"],
                        "credit_remaining_usd": credit.get("remaining"),
                        "key_limit_usd": status["limit"],
                    },
                )
    return totals(db_path)


def totals(db_path):
    """Report confirmed cost apart from the amount provisionally reserved for unresolved calls."""
    if not Path(db_path).is_file():
        raise PaidError("Initialize the shared study billing ledger first")
    with _conn(db_path) as con:
        con.execute("BEGIN")
        baseline_row = con.execute(
            "SELECT value FROM paid_metadata WHERE key='baseline'"
        ).fetchone()
        if not baseline_row:
            raise PaidError("Incomplete billing ledger")
        b = json.loads(baseline_row[0])
        rows = con.execute("""SELECT phase,status,count(*) AS n, sum(coalesce(cost_pico,0)) AS actual,
          sum(max(reserved_pico-coalesce(cost_pico,0),0)) AS potential FROM paid_requests GROUP BY phase,status""").fetchall()
        pause = con.execute(
            "SELECT value FROM paid_metadata WHERE key='429_not_before'"
        ).fetchone()
        exhausted = con.execute(
            "SELECT count(DISTINCT request_id) FROM paid_audits WHERE event='bounded_429_hold'"
        ).fetchone()[0]
        transfer_hold = con.execute(
            "SELECT value FROM paid_metadata WHERE key='provider_transfer_hold'"
        ).fetchone()
        migration = change.epoch(con)
    costs = {"qualification": 0, "ordinary": 0}
    reserved = uncertain = 0
    counts = {}
    for r in rows:
        costs[r["phase"]] += r["actual"]
        counts[r["status"]] = counts.get(r["status"], 0) + r["n"]
        if r["status"] not in ("settled", "rejected"):
            reserved += r["potential"]
            uncertain += r["n"]
    return {
        "provider_transfer_hold_request_id": int(transfer_hold[0])
        if transfer_hold
        else None,
        "provider_amendment": None
        if not migration
        else {
            "route": migration["approval"]["new_route"],
            "through_request_id": migration["through_request_id"],
        },
        "incurred_usd": sum(costs.values()) / SCALE,
        "reserved_usd": reserved / SCALE,
        "uncertain": uncertain,
        "blocking_uncertain": uncertain
        - counts.get(INCOMPLETE, 0)
        - counts.get("quarantined_429", 0)
        - counts.get(undelivered.STATUS, 0)
        - counts.get(responses_failure.STATUS, 0)
        - counts.get(price_refusal.STATUS, 0),
        INCOMPLETE: counts.get(INCOMPLETE, 0),
        price_refusal.STATUS: counts.get(price_refusal.STATUS, 0),
        undelivered.STATUS: counts.get(undelivered.STATUS, 0),
        responses_failure.STATUS: counts.get(responses_failure.STATUS, 0),
        "decisions_held_after_four_rate_limits": exhausted,
        "quarantined_429": counts.get("quarantined_429", 0),
        "not_before_utc": float(pause[0]) if pause else 0,
        "qualification_usd": costs["qualification"] / SCALE,
        "ordinary_usd": costs["ordinary"] / SCALE,
        "baseline_key_usage_usd": b["key_usage"] / SCALE,
        "baseline_key_remaining_usd": None
        if b["key_remaining"] is None
        else b["key_remaining"] / SCALE,
        "baseline_credit_balance_usd": None
        if b["credit_remaining"] is None
        else b["credit_remaining"] / SCALE,
        "status_counts": counts,
        "hard_limit_usd": 40,
        "ordinary_including_qualification_limit_usd": 36,
        "qualification_limit_usd": 1,
    }


def _check_shapes(obj):
    """Reject inputs that may fetch remote information or execute provider-hosted tools."""
    if isinstance(obj, dict):
        if obj.get("type") in {
            "image_url",
            "input_image",
            "image",
            "input_file",
            "file",
            "input_audio",
            "audio",
            "computer_call",
            "item_reference",
            "video",
            "video_url",
        }:
            raise PaidError("Only self-contained text and local tools are budgeted")
        for value in obj.values():
            _check_shapes(value)
    elif isinstance(obj, list):
        for value in obj:
            _check_shapes(value)


def _prepared(body, actor, route, api, cap):
    if (
        not isinstance(body, dict)
        or body.get("model", actor) != actor
        or body.get("stream")
        or body.get("store")
    ):
        raise PaidError("Paid actor, storage or streaming does not match approval")
    allowed = {
        "model",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "reasoning",
        "reasoning_effort",
        "temperature",
        "seed",
        "stream",
        "store",
        "text",
        "response_format",
        "include",
        "verbosity",
        "top_p",
        "messages",
        "input",
        "instructions",
        "prompt_cache_key",
        "prompt_cache_retention",
        "service_tier",
        "metadata",
        "truncation",
        "stop",
    }
    if set(body) - allowed:
        raise PaidError("Unapproved OpenRouter request option")
    for t in body.get("tools", []):
        if not isinstance(t, dict) or t.get("type") not in {"function", "custom"}:
            raise PaidError("Only client-side function tools are budgeted")
    field = "messages" if api == "chat/completions" else "input"
    if not isinstance(body.get(field), (list, str)) or not body[field]:
        raise PaidError("Missing complete actor input")
    if body.get("include") and any(
        k not in {"reasoning.encrypted_content"} for k in body["include"]
    ):
        raise PaidError("Unapproved response expansion")
    _check_shapes(body)
    req = dict(body)
    # Both wire formats use the same provider sampling defaults and no extra service tier.
    for key in (
        "seed",
        "temperature",
        "top_p",
        "reasoning",
        "reasoning_effort",
        "verbosity",
        "prompt_cache_key",
        "prompt_cache_retention",
        "service_tier",
    ):
        req.pop(key, None)
    if isinstance(req.get("text"), dict):
        req["text"] = {k: v for k, v in req["text"].items() if k != "verbosity"}
        if not req["text"]:
            req.pop("text")
    if req.get("tools"):
        req["tool_choice"] = "auto"
    else:
        req.pop("tool_choice", None)
    capnames = ("max_output_tokens", "max_tokens", "max_completion_tokens")
    specified = [req.pop(k) for k in capnames if k in req]
    if any(not _integer(k) or not k or k > cap for k in specified):
        raise PaidError("Requested completion exceeds the agreed bound")
    limit = min(specified, default=cap)
    req.update(model=actor, stream=False)
    req["max_output_tokens" if api == "responses" else "max_tokens"] = limit
    if api == "responses":
        req["store"] = False
    req["provider"] = {
        "only": [route.tag],
        "allow_fallbacks": False,
        "max_price": {
            "prompt": float(route.input_rate),
            "completion": float(route.output_rate),
            "request": 0,
        },
        "require_parameters": True,
    }
    # Only the registered Scout endpoint needs a nonstandard service tier.
    # Derive it from the pinned route, never from model or CLI input.
    if actor == "meta-llama/llama-4-scout" and route.tag == "deepinfra/fp8/flex":
        req["service_tier"] = "flex"
        # Meta specifies a bracketed function list. Keep tool choice automatic.
        # Only provider-parsed structured calls can reach the local tools.
        syntax = (
            "Function call format: when using tools, return only a bracketed list "
            "such as [function_name(arg='value')] or [function_name()] for no arguments. "
            "Use the exact advertised names, without markdown. For a final answer, "
            "reply normally."
        )
        if api == "responses":
            req["instructions"] = (req.get("instructions") or "") + "\n\n" + syntax
        else:
            messages = list(req["messages"])
            if messages[0].get("role") == "system":
                first = messages[0]
                messages[0] = {**first, "content": first["content"] + "\n\n" + syntax}
            else:
                messages.insert(0, {"role": "system", "content": syntax})
            req["messages"] = messages
    blob = _json(req).encode()
    # Stateless Responses can accumulate opaque reasoning from prior turns.
    # Count its bytes for cost, but allow a bounded transport overhead without
    # dropping prior context or expanding the visible input allowance.
    opaque = 0
    if (
        api == "responses"
        and actor == "openai/gpt-6-luna"
        and isinstance(req.get("input"), list)
    ):
        opaque = sum(
            len(item["encrypted_content"].encode())
            for item in req["input"]
            if isinstance(item, dict)
            and item.get("type") == "reasoning"
            and isinstance(item.get("encrypted_content"), str)
        )
    prompt, ceiling = _wire_bounds(blob, route, limit, opaque=opaque)
    return blob, prompt, limit, ceiling


def _wire_bounds(blob, route, limit, *, opaque=0):
    if len(blob) > MAX_BODY + min(opaque, 900_000):
        raise PaidError("Paid payload exceeds the approved byte envelope")
    # UTF-8 bytes overbound ordinary text token counts. Leave room for chat templates
    # and schema translation; the pinned endpoint's context window is a harder ceiling.
    prompt = min(route.context_limit, len(blob) * 2 + 8192)
    ceiling = _money(
        (
            Decimal(route.max_input_rate) * prompt
            + Decimal(route.max_output_rate) * limit
        )
        / 1_000_000
    )
    return prompt, ceiling


def _wire_id(value, pattern):
    """Keep only recognized bounded wire identifier forms."""
    return (
        value
        if isinstance(value, str)
        and "sk-" not in value.lower()
        and re.fullmatch(pattern, value)
        else None
    )


def _wire_evidence(headers, raw, body, status):
    """Copy allowlisted diagnostic fields only. Raw errors can echo user data."""
    media = headers.get("content-type", "").split(";")[0].strip().lower()
    error = body.get("error") if isinstance(body, dict) else None
    kind = (
        "json_error"
        if isinstance(error, dict)
        else "json"
        if body is not None
        else "empty"
        if not raw
        else "html"
        if media == "text/html"
        or bytes(raw[:80]).lstrip().lower().startswith((b"<!doctype html", b"<html"))
        else "unparsed"
    )
    info = {
        "http_status": status,
        "response_type": kind,
        "content_type": media
        if media
        in {"application/json", "text/html", "text/plain", "application/problem+json"}
        else "other",
        "bytes": len(raw),
        "body_sha256": hashlib.sha256(raw).hexdigest(),
    }
    gen = _wire_id(
        headers.get("x-openrouter-generation-id") or headers.get("x-generation-id"),
        r"gen-[A-Za-z0-9._:-]{1,140}",
    )
    if not gen and isinstance(body, dict):
        gen = _wire_id(
            body.get("generation_id") or body.get("id"), r"gen-[A-Za-z0-9._:-]{1,140}"
        )
    req = _wire_id(
        headers.get("x-openrouter-request-id") or headers.get("x-request-id"),
        r"(?:req[-_][A-Za-z0-9_-]{1,100}|[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12})",
    )
    if req:
        info["request_id"] = req
    if gen:
        info["generation_id"] = gen
    if isinstance(error, dict):
        info.update(_rejection_message(error))
        if type(error.get("code")) is int and 100 <= error["code"] <= 599:
            info["error_code"] = error["code"]
        meta = error.get("metadata")
        if (
            isinstance(meta, dict)
            and isinstance(meta.get("limit_source"), str)
            and meta.get("limit_source")
            in {
                "openrouter_free_tier_per_minute",
                "openrouter_free_tier_daily",
                "upstream_provider_shared_pool",
                "openrouter_in_flight_budget",
                "openrouter_key_limit",
                "openrouter_credits",
            }
        ):
            info["limit_source"] = meta["limit_source"]
    timeout = status == 200 and isinstance(error, dict) and error.get("code") == 504
    price_error = (
        status == 404
        and isinstance(error, dict)
        and error.get("code") == 404
        and bool(
            re.search(
                r"(?:no (?:allowed )?(?:endpoints?|providers?).{0,180}(?:price|pricing)|(?:price|pricing).{0,140}(?:exceed|does not match|no matching|higher than)|(?:cannot|could not|unable to) (?:find|match).{0,140}(?:price|pricing))",
                str(error.get("message", ""))[:800],
                re.IGNORECASE,
            )
        )
    )
    upstream = (
        status in (503, 520) and isinstance(error, dict) and error.get("code") == status
    )
    if timeout or price_error or upstream:
        ids = {
            x
            for x in (
                headers.get("x-openrouter-generation-id"),
                headers.get("x-generation-id"),
                body.get("generation_id"),
                body.get("id"),
            )
            if isinstance(x, str) and x
        }
        metadata = (
            error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        )
        for label, value, allowed in (
            (
                "reported_model",
                body.get("model"),
                {name for ident, r in ROUTES.items() for name in (ident, r.canonical)},
            ),
            (
                "reported_provider",
                body.get("provider"),
                {r.provider for r in ROUTES.values()}
                | {v[0] for v in change.OPTIONS.values()}
                | {"SiliconFlow"},
            ),
            ("reported_error_type", metadata.get("error_type"), {"timeout"}),
        ):
            if value is not None:
                info[label] = (
                    value if isinstance(value, str) and value in allowed else "other"
                )
        info.update(
            **(
                {f"upstream_{status}_receipt_version": 1}
                if upstream
                else {"timeout_receipt_version": 1}
                if timeout
                else {"price_refusal_receipt_version": 1}
            ),
            usable_actor_output=bool(
                any(
                    body.get(k)
                    for k in (
                        "choices",
                        "output",
                        "output_text",
                        "content",
                        "tool_calls",
                        "message",
                        "reasoning",
                        "reasoning_content",
                    )
                )
            ),
            usage_present=body.get("usage") is not None,
            conflicting_generation_ids=len(ids) != 1,
        )
    if (
        status == 429
        or timeout
        or upstream
        or price_error
        or (status == 200 and isinstance(error, dict))
    ):
        # Some gateways reflect upstream timing guidance inside error.metadata.headers.
        # Keep only timing hints; arbitrary metadata and header values must stay private.
        upstream_headers = (
            error.get("metadata", {}).get("headers")
            if isinstance(error, dict) and isinstance(error.get("metadata"), dict)
            else None
        )
        timing = (
            {
                k.lower(): str(v)
                for k, v in (upstream_headers or {}).items()
                if isinstance(k, str)
                and k.lower() in {"retry-after", "x-ratelimit-reset"}
                and isinstance(v, (str, int))
            }
            if isinstance(upstream_headers, dict)
            else {}
        )
        info["explicit_wait_header_present"] = any(
            k in headers or k in timing for k in ("retry-after", "x-ratelimit-reset")
        )
        info["has_output"] = bool(
            isinstance(body, dict)
            and (
                any(body.get(k) for k in ("output", "output_text", "choices"))
                or isinstance(body.get("usage"), dict)
                and any(
                    body["usage"].get(k) for k in ("completion_tokens", "output_tokens")
                )
            )
        )
        for hints in (headers, timing):
            reset = str(hints.get("x-ratelimit-reset", "")).strip()
            if re.fullmatch(r"[0-9]{12,15}", reset):
                info["rate_limit_reset_utc"] = max(
                    info.get("rate_limit_reset_utc", 0), int(reset) / 1000
                )
            delay = str(hints.get("retry-after", "")).strip()
            try:
                seconds = (
                    int(delay)
                    if re.fullmatch(r"[0-9]{1,9}", delay)
                    else int(parsedate_to_datetime(delay).timestamp() - time.time()) + 1
                )
                if seconds >= 0:
                    info["retry_after_seconds"] = max(
                        info.get("retry_after_seconds", 0), seconds
                    )
            except (ValueError, TypeError, OverflowError):
                continue
    return info


_NEAR_LOCK = threading.Lock()
_NEAR_NEXT = 0.0


def _pace_near():
    """Space actual Near sends across harnesses in the single recovery dispatcher."""
    global _NEAR_NEXT
    with _NEAR_LOCK:
        delay = _NEAR_NEXT - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        _NEAR_NEXT = time.monotonic() + 35.0


def _http_post(key, api, payload):
    """Perform exactly one non-streaming POST; never retry and never follow redirects."""
    headers = {
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "X-OpenRouter-Metadata": "enabled",
    }
    with (
        httpx.Client(
            timeout=httpx.Timeout(180, connect=15),
            follow_redirects=False,
            trust_env=False,
        ) as client,
        client.stream("POST", BASE + "/" + api, headers=headers, content=payload) as r,
    ):
        raw = bytearray()
        for chunk in r.iter_bytes():
            if len(raw) + len(chunk) > MAX_REPLY:
                raise PaidError("Provider response exceeded study byte bound")
            raw.extend(chunk)
        try:
            result = json.loads(raw)
        except ValueError:
            result = None
        evidence = _wire_evidence(r.headers, raw, result, r.status_code)
        if (
            api == "responses"
            and r.status_code == 200
            and isinstance(result, dict)
            and (result.get("error") or result.get("status") == "failed")
        ):
            evidence["_private_error"] = responses_failure.capture(
                key, r.headers, raw, result, evidence
            )
        return r.status_code, result, evidence


def _early_no_send(con):
    """Only raise the local no-send signal early for verified header-free upstream throttling."""
    rows = con.execute("""SELECT * FROM paid_requests
        WHERE status NOT IN ('settled','rejected','quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') ORDER BY id LIMIT 2""").fetchall()
    if len(rows) != 1:
        return False
    row = rows[0]
    if (
        row["status"] != "unknown"
        or row["error_code"] != "unexpected_http_429"
        or row["cost_pico"] is not None
        or not row["generation_id"]
    ):
        return False
    item = con.execute(
        "SELECT details_json FROM paid_audits WHERE event='unknown' AND request_id=? ORDER BY id DESC LIMIT 1",
        (row["id"],),
    ).fetchone()
    detail = json.loads(item[0]) if item else {}
    wire = detail.get("wire", {})
    return bool(
        wire.get("explicit_wait_header_present") is False
        and not detail.get("malformed_cost")
        and wire.get("has_output") is False
        and wire.get("generation_id") == row["generation_id"]
        and wire.get("http_status") == wire.get("error_code") == 429
        and wire.get("response_type") == "json_error"
        and wire.get("provider_name") == tariff.historical(con, row)[0].provider
        and wire.get("limit_source") == "upstream_provider_shared_pool"
    )


def _generation(key, gen):
    """Read the exact generation audit, retrying only this GET while records propagate."""
    with httpx.Client(timeout=12, follow_redirects=False, trust_env=False) as client:
        for pause in (0, 0.8, 2, 4, 8, 15, 25):
            if pause:
                time.sleep(pause)
            response = client.get(
                BASE + "/generation",
                params={"id": gen},
                headers={"Authorization": "Bearer " + key},
            )
            if response.status_code == 200:
                data = response.json()["data"]
                if data.get("id") != gen:
                    raise PaidError("Generation audit identifier mismatch")
                return data
            if response.status_code not in (404, 429, 502, 503):
                break
    raise PaidError("Generation audit is not yet available")


def redact_for_report(reply):
    """Remove private deliberation and opaque payloads from externally displayed reports."""
    if isinstance(reply, list):
        return [
            redact_for_report(x)
            for x in reply
            if not isinstance(x, dict) or x.get("type") != "reasoning"
        ]
    if isinstance(reply, dict):
        out = {
            k: redact_for_report(v)
            for k, v in reply.items()
            if k not in {"reasoning_content", "reasoning_details", "encrypted_content"}
            and not (k == "reasoning" and isinstance(v, str))
        }
        if out.get("type") == "reasoning":
            out.pop("content", None)
        return out
    return reply


class PaidClient:
    """Bind the pair/turn identity before any request in a harness decision loop."""

    def __init__(
        self,
        db_path,
        *,
        actor_id,
        phase,
        episode_id,
        turn,
        harness_id,
        condition,
        max_output_tokens=MAX_COMPLETION,
        api_key=None,
        retry_rejected_429=False,
        retry_undelivered_504=False,
        retry_undelivered_responses=False,
        retry_price_refusal=False,
    ):
        self.retry_price_refusal = retry_price_refusal is True
        self.retry_undelivered_504 = retry_undelivered_504 is True
        self.retry_undelivered_responses = retry_undelivered_responses is True
        self.retry_rejected_429 = retry_rejected_429 is True
        if (
            actor_id not in ROUTES
            or phase not in {"qualification", "ordinary"}
            or not _integer(turn)
        ):
            raise PaidError("Unapproved actor, phase or turn")
        if (
            not _integer(max_output_tokens)
            or not 1 <= max_output_tokens <= MAX_COMPLETION
        ):
            raise PaidError("Invalid study output bound")
        if any(
            not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9._:/@+-]{1,200}", s)
            for s in (episode_id, harness_id, condition)
        ):
            raise PaidError("Invalid study episode metadata")
        self.db_path = Path(db_path)
        self.actor_id = actor_id
        self.phase = phase
        self.route = ROUTES[actor_id]
        self.scope = (episode_id, turn, harness_id, condition, actor_id, phase)
        self.max_output_tokens = max_output_tokens
        self._key = _key(api_key)
        self._ordinal = 0
        self._mutex = threading.Lock()

    def post_chat(self, body):
        """Submit one bounded OpenAI-compatible chat decision."""
        return self._post("chat/completions", body)

    def post_responses(self, body):
        """Submit one bounded OpenRouter Responses API decision."""
        return self._post("responses", body)

    @contextlib.contextmanager
    def _dispatch_slot(self, api, payload, prompt, cap, reserve, ordinal):
        """Serialize by default. Only an explicit ordinary dispatcher may overlap sends."""
        window = _WINDOWS.get(self.db_path.resolve())
        if window and window.pid == os.getpid() and self.phase == "ordinary":
            args = (api, payload, prompt, cap, reserve, ordinal)
            with (
                _exclusive(self.db_path, shared=True),
                window.slot(self, args) as pending,
            ):
                yield pending
            return
        while True:
            with _exclusive(self.db_path):
                try:
                    pending = self._begin(api, payload, prompt, cap, reserve, ordinal)
                except ProviderCooldown as exc:
                    deadline = exc.not_before_utc
                else:
                    yield pending
                    return
            time.sleep(min(30, max(0, deadline - time.time())))

    def _begin(self, api, payload, n_input, n_output, reserve, ordinal, *, window=None):
        with _conn(self.db_path) as con:
            con.execute("BEGIN IMMEDIATE")
            baseline = con.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()
            if not baseline or json.loads(baseline[0])["binding"] != _binding(
                self._key
            ):
                raise PaidError("Study baseline is missing or bound to another key")
            b = json.loads(baseline[0])
            digest = hashlib.sha256(payload).hexdigest()
            scope_key = hashlib.sha256(
                _json([*self.scope, ordinal]).encode()
            ).hexdigest()
            no_send = con.execute(
                """SELECT details_json FROM paid_audits WHERE event='scope_no_send'
                AND json_extract(details_json,'$.scope_key')=? ORDER BY id DESC LIMIT 1""",
                (scope_key,),
            ).fetchone()
            if no_send:
                proof = json.loads(no_send[0])
                if proof["payload_sha256"] != digest or proof["endpoint"] != api:
                    raise PaidError("Mutation of a previously blocked no-send ordinal")
            chain = _decision_rows(con, self.scope, ordinal)
            row = chain[-1] if chain else None
            physical = ordinal
            if row:
                if row["payload_sha256"] != digest or row["endpoint"] != api:
                    raise PaidError("Mutation of a previously reserved ordinal")
                if self.actor_id in (price_refusal.ACTOR, glm.ACTOR):
                    tariff.verify_row(con, row, payload)
                if row["status"] == INCOMPLETE and not incomplete_proof(con, row):
                    raise PaidError("Missing terminal response evidence")
                if row["status"] in {"settled", INCOMPLETE}:
                    _audit(con, row["id"], "replay", {})
                    return (
                        row["id"],
                        json.loads(row["response_json"]),
                        payload,
                        n_input,
                        reserve,
                    )
            if self.phase == "ordinary":
                amendment = change.epoch(con)
                boundary = amendment and amendment["boundary"]
                if boundary and self.scope[0].rsplit("/", 1)[-1] in boundary["cases"]:
                    raise PaidError(
                        "Cannot buy a new decision in the sealed provider prefix"
                    )
            if self.actor_id == price_refusal.ACTOR:
                prior_price = con.execute(
                    """SELECT details_json FROM paid_audits WHERE event='scope_price_no_send'
                    AND json_extract(details_json,'$.scope_key')=? ORDER BY id DESC LIMIT 1""",
                    (scope_key,),
                ).fetchone()
                if prior_price:
                    proof = json.loads(prior_price[0])
                    if proof["payload_sha256"] != digest or proof["endpoint"] != api:
                        raise PaidError(
                            "Mutation of a previously blocked route-price ordinal"
                        )
            if con.execute(
                "SELECT 1 FROM paid_metadata WHERE key='provider_transfer_hold'"
            ).fetchone():
                raise PaidError("Provider transfer evidence requires financial review")
            route_hold = price_refusal.hold(con, self.actor_id)
            if route_hold:
                data = {
                    **dict(zip(SCOPE_FIELDS, self.scope, strict=True)),
                    "scope_key": scope_key,
                    "ordinal": ordinal,
                    "endpoint": api,
                    "payload_sha256": digest,
                    "source_request_id": route_hold["source_request_id"],
                }
                if prior_price and json.loads(prior_price[0]) != data:
                    raise PaidError(
                        "Mutation of a previously blocked route-price ordinal"
                    )
                if not prior_price:
                    _audit(con, None, "scope_price_no_send", data)
                    con.commit()
                raise RoutePriceHold(
                    "Registered Baidu route exceeds its agreed price ceiling"
                )
            transfer_policy = glm if self.actor_id == glm.ACTOR else change
            handoff = bool(row and transfer_policy.crossing(con, chain))
            if (
                row
                and self.actor_id == change.ACTOR
                and change.epoch(con)
                and row["route_tag"] == change.ORIGINAL
                and not handoff
            ):
                raise PaidError("Prior decision does not permit migration")
            if row:
                if not (
                    (self.retry_rejected_429 and _retryable(con, row, chain))
                    or (self.retry_price_refusal and tariff.can_retry(con, row, chain))
                    or (
                        self.retry_undelivered_504
                        and undelivered.can_retry(con, row, chain)
                    )
                    or (
                        self.retry_undelivered_responses
                        and responses_failure.can_retry(con, row, chain)
                    )
                ):
                    raise PaidError(
                        "Previously issued ordinal is terminal or unresolved"
                    )
                physical = physical_ordinal(ordinal, len(chain) + 1)
            policy = (
                {
                    responses_failure.STATUS: responses_failure,
                    price_refusal.STATUS: price_refusal,
                }.get(row["status"])
                if row
                else None
            )
            deadline = (
                undelivered.deadline(con, row, policy=policy)
                if row and (policy or row["status"] == undelivered.STATUS)
                else _deadline(con, row if chain else None)
            )
            if time.time() < deadline and not _early_no_send(con):
                raise ProviderCooldown(deadline)
            # Keep charge accounting and admission in one BEGIN IMMEDIATE.
            # All outstanding sends consume their full envelope. In particular,
            # a partially acknowledged response never frees a second slot.
            n = con.execute("""SELECT count(*),
                coalesce(sum(exposure),0),
                coalesce(sum(CASE WHEN phase='qualification' THEN exposure ELSE 0 END),0)
                FROM (SELECT phase, CASE WHEN status IN ('settled','rejected')
                    THEN coalesce(cost_pico,0)
                    ELSE max(reserved_pico,coalesce(cost_pico,0)) END AS exposure
                    FROM paid_requests)""").fetchone()
            outstanding = con.execute("""SELECT id,episode_id,status,reserved_pico
                FROM paid_requests INDEXED BY paid_status WHERE status NOT IN
                ('settled','rejected','quarantined_429','quarantined_undelivered_504',
                 'quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete')
                ORDER BY id""").fetchall()
            blockers = [
                r["id"]
                for r in outstanding
                if not (
                    window is not None
                    and window.active.get(r["id"]) == r["episode_id"]
                    and r["status"] in {"in_flight", "received"}
                    and r["reserved_pico"] > 0
                )
            ]
            if blockers:
                no_send_details = dict(
                    zip(
                        (
                            "episode_id",
                            "turn",
                            "harness_id",
                            "condition",
                            "actor_id",
                            "phase",
                        ),
                        self.scope,
                        strict=True,
                    )
                )
                no_send_details.update(
                    scope_key=scope_key,
                    ordinal=ordinal,
                    endpoint=api,
                    payload_sha256=digest,
                    blocking_request_ids=blockers,
                )
                con.execute("""CREATE INDEX IF NOT EXISTS paid_no_send_lookup ON paid_audits(
                    json_extract(details_json,'$.scope_key')) WHERE event='scope_no_send'""")
                if not no_send or json.loads(no_send[0]) != no_send_details:
                    _audit(con, None, "scope_no_send", no_send_details)
                con.commit()
                raise AwaitingOtherBilling(
                    "Unresolved earlier provider request blocks all new paid dispatch"
                )
            # Even early local reporting can never open the POST gate.
            if time.time() < deadline:
                raise ProviderCooldown(deadline)
            past, past_qual = study_offsets(con)
            limits = [ORDINARY + past, HARD + past] + [
                b[k] for k in ("key_remaining", "credit_remaining") if b[k] is not None
            ]
            observed_allowance = con.execute(
                "SELECT value FROM paid_metadata WHERE key='429_dispatch_limit_pico'"
            ).fetchone()
            serial = (
                past
                and self.actor_id == "z-ai/glm-5.3-flash"
                and self.route.provider == "Near AI"
                and self.phase == "ordinary"
                and self.scope[0].endswith("/extend-calendar-book-07")
                and not outstanding
            )
            wallet_evidence = {}
            if serial:
                if not glm.epoch(con):
                    _pace_near()
                live_limit, wallet_evidence = serial_wallet(con, self._key, b)
                limits.append(live_limit)
            elif observed_allowance is not None:
                limits.append(int(observed_allowance[0]))
            candidate = trial.selection(con, self.scope, ordinal=physical, api=api)
            wire_payload, route, basis = tariff.prepare(
                con, self.actor_id, payload, candidate=candidate, episode=self.scope[0]
            )
            if basis:
                if (
                    self.phase != "ordinary"
                    and not candidate
                    and not (
                        self.scope[0]
                        in {
                            "variant-a-v1/qualification/deepseek/deepseek-v4.1-flash/"
                            f"claude-agent-sdk/qualification/qualification-stock-{attempt}"
                            for attempt in (91, 94, 95, 96)
                        }
                        and self.scope[1] in (1, 2)
                        and self.scope[2:4] == ("claude-agent-sdk", "qualification")
                        and route.tag == "coreweave/fp8"
                        and api == "chat/completions"
                        and con.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='trigger' AND name='extension_scope_guard'"
                        ).fetchone()
                    )
                ):
                    raise PaidError(
                        "The tariff amendment covers only ordinary study decisions"
                    )
                n_input, reserve = _wire_bounds(wire_payload, route, n_output)
                if (
                    row
                    and not handoff
                    and policy is not price_refusal
                    and tariff.historical(con, row)[1] != basis["wire_sha256"]
                ):
                    raise PaidError("A non-price retry must keep identical wire bytes")
            full_reserve = max(reserve, _route_ceiling(route, n_output))
            escrow = full_reserve if basis or window is not None else reserve
            required = full_reserve if row else escrow
            if (
                n[1] + full_reserve > HARD + past
                or n[1] + required > min(limits)
                or self.phase == "qualification"
                and n[2] + required > QUAL + past_qual
            ):
                if window is not None and window.active:
                    raise _WaitForSettlement
                if serial:
                    print(
                        "Serial wallet hold: insufficient unreserved allowance",
                        flush=True,
                    )
                raise PaidError("Insufficient unreserved study allowance")
            account_evidence = dict(wallet_evidence)
            if window is not None:
                account_evidence["parallel"] = {
                    "limit": window.limit,
                    "other_open": len(outstanding),
                    "exposure_before_pico": n[1],
                    "request_bound_pico": reserve,
                }
                if row and window.active:
                    # Recovery reads an account snapshot. Let existing sends settle first.
                    raise _WaitForSettlement
            if candidate:
                # Qualification retains the same study and key ceilings. Require a
                # fresh wallet check before the first paid decision of either turn.
                if ordinal == 1:
                    current = read_key_status(self._key)
                    wallet = read_credit_status(self._key)
                    if current.get("limit_remaining") is None or not wallet.get(
                        "available"
                    ):
                        raise PaidError("Current trial capacity is unavailable")
                    headroom = min(
                        _money(current["limit_remaining"]), _money(wallet["remaining"])
                    )
                    held = con.execute(
                        "SELECT coalesce(sum(reserved_pico),0) FROM paid_requests WHERE status NOT IN ('settled','rejected')"
                    ).fetchone()[0]
                    if headroom < held + full_reserve:
                        raise PaidError("Insufficient current account allowance")
                    con.execute(
                        "INSERT OR REPLACE INTO paid_metadata VALUES('429_dispatch_limit_pico',?)",
                        (str(n[1] - held + headroom),),
                    )
                    account_evidence["available_account_headroom_pico"] = headroom
                account_evidence["provider_trial"] = route.tag
            if row:
                # The account and key are shared. Retry reservations require a fresh
                # capacity check. Ordinary decisions use the latest durable ceiling.
                key_status = read_key_status(self._key)
                balance = read_credit_status(self._key)
                remaining = []
                if (
                    b["key_remaining"] is not None
                    or key_status.get("limit") is not None
                ):
                    if key_status.get("limit_remaining") is None:
                        raise PaidError("Current key allowance is unavailable")
                    remaining.append(_money(key_status["limit_remaining"]))
                if not balance.get("available") or balance.get("remaining") is None:
                    raise PaidError("Current wallet allowance is unavailable")
                remaining.append(_money(max(0, balance["remaining"])))
                held = con.execute(
                    "SELECT coalesce(sum(reserved_pico),0) FROM paid_requests WHERE status IN ('quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete')"
                ).fetchone()[0]
                headroom = min(remaining)
                ceiling = n[1] - held + headroom
                con.execute(
                    """INSERT INTO paid_metadata(key,value) VALUES ('429_dispatch_limit_pico',?)
                    ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                    (str(ceiling),),
                )
                liquid_offset = (
                    historical_wallet_offset(
                        con, _money(key_status["usage"]) - b["key_usage"]
                    )
                    if serial
                    else 0
                )
                if not headroom or held + full_reserve > headroom + liquid_offset:
                    _audit(
                        con,
                        row["id"],
                        "retry_capacity_hold",
                        {
                            "headroom_pico": headroom,
                            "reserved_pico": held,
                            "required_pico": full_reserve,
                        },
                    )
                    con.commit()
                    raise PaidError("Insufficient current account allowance")
                if chain[0]["status"] == price_refusal.STATUS:
                    quote = tariff.check_market(con, row)
                    if row["id"] != chain[0]["id"]:
                        undelivered.revalidate_before_send(
                            con,
                            self._key,
                            chain[0],
                            policy=price_refusal,
                            event="price_refusal_followup_check",
                        )
                if policy or row["status"] == undelivered.STATUS:
                    undelivered.revalidate_before_send(
                        con, self._key, row, policy=policy
                    )
                if chain[0]["status"] == price_refusal.STATUS:
                    tariff._check_quote(quote, route, fresh=True)
                account_evidence["available_account_headroom_pico"] = headroom
            transfer = (
                transfer_policy.recheck(con, self._key, chain, route, basis)
                if handoff
                else None
            )
            quote_proof = (
                glm.preflight(con, self.scope[0], route, basis)
                if self.actor_id == glm.ACTOR
                else None
            )
            rid = con.execute(
                """INSERT INTO paid_requests(episode_id,turn,harness_id,condition,actor_id,phase,ordinal,
              endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,created_utc)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,'in_flight',?)""",
                (
                    *self.scope,
                    physical,
                    api,
                    route.tag,
                    digest,
                    len(wire_payload),
                    n_input,
                    n_output,
                    escrow,
                    time.time(),
                ),
            ).lastrowid
            if quote_proof:
                _audit(con, rid, "glm_route_quote", quote_proof)
            if transfer:
                _audit(con, rid, "provider_transfer", transfer)
            if basis:
                tariff.record(con, rid, basis)
                account_evidence["tariff"] = basis
            _audit(
                con,
                rid,
                "reserve",
                {
                    "input_bound": n_input,
                    "output_bound": n_output,
                    "reserved_pico": escrow,
                    **account_evidence,
                },
            )
            if row:
                _audit(
                    con,
                    rid,
                    _retry_event(row),
                    {
                        "source_request_id": row["id"],
                        "logical_ordinal": ordinal,
                        "attempt": len(chain) + 1,
                        "not_before_utc": deadline,
                    },
                )
            return rid, None, wire_payload, n_input, reserve

    def _outcome(
        self,
        rid,
        status,
        reason=None,
        *,
        audit_details=None,
        reconciliation=None,
        private_error=None,
        **values,
    ):
        with _conn(self.db_path) as con:
            con.execute("BEGIN IMMEDIATE")
            rate_limited = reason in {"http_429", "unexpected_http_429"}
            typed_timeout = (audit_details or {}).get("wire", {}).get(
                "timeout_receipt_version"
            ) == 1
            typed_upstream = any(
                (audit_details or {})
                .get("wire", {})
                .get(f"upstream_{code}_receipt_version")
                == 1
                for code in (503, 520)
            )
            typed_responses = (audit_details or {}).get("wire", {}).get(
                "responses_receipt_version"
            ) == 1
            if private_error is not None:
                responses_failure.persist(con, rid, private_error)
            if (
                rate_limited or typed_timeout or typed_responses or typed_upstream
            ) and values.get("generation_id"):
                other = con.execute(
                    "SELECT id FROM paid_requests WHERE generation_id=? AND id<>?",
                    (values["generation_id"], rid),
                ).fetchone()
                if other:
                    # One upstream reference cannot attest to two physical sends.
                    # Retain both write-ahead reservations and the conflicting evidence.
                    values.pop("generation_id")
                    reason = (
                        "conflicting_rate_limit_generation"
                        if rate_limited
                        else "conflicting_responses_generation"
                        if typed_responses
                        else "conflicting_upstream_generation"
                        if typed_upstream
                        else "conflicting_timeout_generation"
                    )
                    audit_details = {
                        **(audit_details or {}),
                        "reference_already_on_request": other[0],
                    }
            updates = {
                "status": status,
                "error_code": reason,
                "ended_utc": time.time(),
                **values,
            }
            con.execute(
                "UPDATE paid_requests SET "
                + ",".join(f"{k}=?" for k in updates)
                + " WHERE id=?",
                (*updates.values(), rid),
            )
            _audit(con, rid, status, {"reason": reason, **(audit_details or {})})
            if reconciliation is not None and status == "settled":
                _audit(con, rid, "reconciled_received", reconciliation)
            if (
                typed_timeout
                or typed_upstream
                or typed_responses
                or (audit_details or {})
                .get("wire", {})
                .get("price_refusal_receipt_version")
                == 1
            ) and status == "unknown":
                row = con.execute(
                    "SELECT * FROM paid_requests WHERE id=?", (rid,)
                ).fetchone()
                con.execute(
                    "UPDATE paid_requests SET reserved_pico=max(reserved_pico,?) WHERE id=?",
                    (_record_ceiling(con, row), rid),
                )
            if rate_limited:
                row = con.execute(
                    "SELECT * FROM paid_requests WHERE id=?", (rid,)
                ).fetchone()
                if status == "unknown":
                    full = _record_ceiling(con, row)
                    con.execute(
                        "UPDATE paid_requests SET reserved_pico=max(reserved_pico, ?) WHERE id=?",
                        (full, rid),
                    )
                if attempt_number(row["ordinal"]) == MAX_PHYSICAL_ATTEMPTS:
                    _audit(
                        con,
                        rid,
                        "bounded_provider_transfer_hold",
                        {"reason": "No sixth send after provider transfer"},
                    )
                if attempt_number(row["ordinal"]) == MAX_RATE_ATTEMPTS:
                    _audit(
                        con,
                        rid,
                        "bounded_429_hold",
                        {
                            "attempts": MAX_RATE_ATTEMPTS,
                            "logical_ordinal": logical_ordinal(row["ordinal"]),
                            "reason": "HTTP 429 on the fourth physical attempt of this decision",
                            "http_status": 429,
                            "limit_source": (audit_details or {})
                            .get("wire", {})
                            .get("limit_source"),
                        },
                    )
                seconds = (
                    (audit_details or {}).get("wire", {}).get("retry_after_seconds", 60)
                )
                now = time.time()
                reset = (
                    (audit_details or {}).get("wire", {}).get("rate_limit_reset_utc", 0)
                )
                not_before = max(now + max(60, seconds), reset)
                con.execute(
                    """INSERT INTO paid_metadata(key,value) VALUES ('429_not_before',?)
                    ON CONFLICT(key) DO UPDATE SET value=CAST(max(CAST(value AS REAL),CAST(excluded.value AS REAL)) AS TEXT)""",
                    (str(not_before),),
                )

    def _post(self, api, body):
        if os.environ.get("TCIN_ENABLE_LIVE") != "1":
            raise PaidError("Paid dispatch is disabled")
        payload, prompt, cap, reserve = _prepared(
            body, self.actor_id, self.route, api, self.max_output_tokens
        )
        if self._key.encode() in payload or not self.db_path.is_file():
            raise PaidError("Invalid study ledger or input")
        with (
            self._mutex,
            self._dispatch_slot(
                api, payload, prompt, cap, reserve, self._ordinal + 1
            ) as (rid, replay, wire_payload, prompt, reserve),
        ):
            ordinal = self._ordinal + 1
            if replay is not None:
                self._ordinal = ordinal
                return replay
            try:
                status, body, received = _http_post(self._key, api, wire_payload)
                wire = dict(received) if isinstance(received, dict) else {}
                private_error = wire.pop("_private_error", None)
                if self._key in _json(wire):
                    wire = {"diagnostic_redacted": True}
                    private_error = None
                header_id = (
                    wire.get("generation_id")
                    if isinstance(received, dict)
                    else received
                )
            except BaseException as exc:
                self._outcome(rid, "unknown", "transport_interrupted")
                if not isinstance(exc, Exception):
                    raise
                raise PaidError(
                    "Provider transport interrupted; possible charge retained"
                ) from None
            detail = {"wire": wire} if wire else {}
            usage = body.get("usage") if isinstance(body, dict) else None
            err = body.get("error") if isinstance(body, dict) else None
            # A bare edge 429 or upstream failure cannot settle a financial record.
            # Only explicit zero cost or a structured pre-routing OpenRouter limit qualifies.
            explicit_zero = (
                isinstance(usage, dict)
                and type(usage.get("cost")) in (float, int)
                and usage["cost"] == 0
            )
            gateway_rejection = (
                isinstance(err, dict)
                and err.get("code") == 429
                and wire.get("limit_source")
                in {"openrouter_free_tier_per_minute", "openrouter_free_tier_daily"}
            )
            if (
                status == 429
                and isinstance(err, dict)
                and not header_id
                and not body.get("id")
                and not any(body.get(k) for k in ("choices", "output", "output_text"))
                and not (
                    isinstance(usage, dict)
                    and any(
                        usage.get(k) for k in ("completion_tokens", "output_tokens")
                    )
                )
                and (explicit_zero or gateway_rejection and not usage)
            ):
                self._outcome(
                    rid,
                    "rejected",
                    "http_429",
                    cost_pico=0,
                    audit_details={**detail, **_rejection_message(err)},
                )
                raise PaidError(
                    "OpenRouter rejected the request (HTTP 429); ordinal closed"
                )
            if (
                status in {400, 401, 402, 403, 404, 405, 413, 422}
                and isinstance(body, dict)
                and isinstance(body.get("error"), dict)
                and not (header_id or body.get("id") or body.get("usage"))
            ):
                self._outcome(
                    rid,
                    "rejected",
                    f"http_{status}",
                    cost_pico=0,
                    audit_details={**detail, **_rejection_message(body["error"])},
                )
                raise PaidError(
                    f"OpenRouter rejected the request (HTTP {status}); ordinal closed"
                )
            if (
                status != 200
                or not isinstance(body, dict)
                or body.get("error")
                or (api == "responses" and body.get("status") == "failed")
                or self._key in _json(body)
            ):
                values = {"generation_id": header_id}
                if isinstance(usage, dict) and usage.get("cost") is not None:
                    try:
                        values["cost_pico"] = _money(usage["cost"])
                    except PaidError:
                        detail["malformed_cost"] = True
                self._outcome(
                    rid,
                    "unknown",
                    f"unexpected_http_{status}",
                    audit_details=detail,
                    private_error=private_error,
                    **values,
                )
                raise PaidError("Ambiguous provider response; possible charge retained")
            response = self._settle(rid, api, body, header_id, prompt, cap, reserve)
            self._ordinal = ordinal
            return response

    def _settle(
        self, rid, api, body, header_id, prompt, cap, reserve, *, reconcile_digest=None
    ):
        gen = header_id or body.get("generation_id") or body.get("id")
        if not _wire_id(gen, r"(?:gen-|resp[-_])[A-Za-z0-9_.:-]{1,140}"):
            self._outcome(rid, "unknown", "missing_generation_identifier")
            raise PaidError("Missing provider generation identifier")
        try:
            visible = dict(body)  # Kept private for exact multi-turn protocol replay.
            usage = visible.get("usage") or {}
            if not isinstance(usage, dict):
                raise PaidError("Invalid usage metadata")
            # Persist the received answer and available charge before any second network action.
            initial = {
                "generation_id": gen,
                "response_json": _json(visible),
                "usage_json": _json(usage),
            }
            if usage.get("cost") is not None:
                initial["cost_pico"] = _money(usage["cost"])
            self._outcome(rid, "received", **initial)
            provider = body.get("provider")
            model = body.get("model")
            routing = body.get("openrouter_metadata")
            endpoints = routing.get("endpoints") if isinstance(routing, dict) else None
            available = (
                endpoints.get("available") if isinstance(endpoints, dict) else None
            )
            selected = (
                [
                    e
                    for e in available
                    if isinstance(e, dict) and e.get("selected") is True
                ]
                if isinstance(available, list)
                else []
            )
            selected_provider = (
                selected[0].get("provider") if len(selected) == 1 else None
            )
            route_conflict = bool(
                provider
                and selected_provider
                and provider.casefold() != selected_provider.casefold()
            )
            provider = provider or selected_provider
            if api == "responses" and _terminal_limit(body, gen, self.actor_id, cap):
                return self._retain_incomplete(rid, body, gen, reconcile_digest)
            audit_conflict = False
            n_in = usage.get("prompt_tokens", usage.get("input_tokens"))
            n_out = usage.get("completion_tokens", usage.get("output_tokens"))
            cost = usage.get("cost")
            if (
                reconcile_digest is not None
                or provider is None
                or model is None
                or not _integer(n_in)
                or not _integer(n_out)
                or cost is None
            ):
                audit = _generation(self._key, gen)
                with _conn(self.db_path) as con:
                    _audit(
                        con,
                        rid,
                        "generation_get",
                        {
                            k: audit[k]
                            for k in (
                                "id",
                                "provider_name",
                                "model",
                                "native_tokens_prompt",
                                "native_tokens_completion",
                                "total_cost",
                            )
                            if k in audit
                        },
                    )
                audit_conflict = (
                    cost is not None
                    and audit.get("total_cost") is not None
                    and _money(cost) != _money(audit["total_cost"])
                    or provider
                    and audit.get("provider_name")
                    and provider.casefold() != audit["provider_name"].casefold()
                )
                provider = audit.get("provider_name") or provider
                model = audit.get("model") or model
                n_in = n_in if _integer(n_in) else audit.get("native_tokens_prompt")
                n_out = (
                    n_out if _integer(n_out) else audit.get("native_tokens_completion")
                )
                if audit.get("total_cost") is not None:
                    cost = audit["total_cost"]
            if (
                not _integer(n_in)
                or not _integer(n_out)
                or not isinstance(provider, str)
            ):
                raise PaidError("Incomplete generation usage or provider")
            charged = _money(cost)
            if not n_in:
                raise PaidError("Missing billed prompt token count")
            usage.update(cost=charged / SCALE)
            usage["input_tokens" if api == "responses" else "prompt_tokens"] = n_in
            usage["output_tokens" if api == "responses" else "completion_tokens"] = (
                n_out
            )
            visible.update(usage=usage, provider=provider, generation_id=gen)
            rate_ok = True
            expected_route = self.route
            if self.actor_id in (price_refusal.ACTOR, glm.ACTOR):
                with _conn(self.db_path) as con:
                    physical = con.execute(
                        "SELECT * FROM paid_requests WHERE id=?", (rid,)
                    ).fetchone()
                    expected_route = tariff.historical(con, physical)[0]
                    rate_ok = tariff.verify_charge(con, rid, n_in, n_out, charged)
            mismatch = (
                not rate_ok
                or (
                    expected_route.tag == "deepinfra/fp8/flex"
                    and body.get("service_tier") not in (None, "flex")
                )
                or route_conflict
                or audit_conflict
                or provider.casefold() != expected_route.provider.casefold()
                or model not in {self.actor_id, expected_route.canonical}
                or n_in > prompt
                or n_out > cap
                or charged > reserve
            )
            self._outcome(
                rid,
                "audit_hold" if mismatch else "settled",
                "unexpected_route_cost_or_tokens" if mismatch else None,
                reconciliation={
                    "generation_id": gen,
                    "payload_sha256": reconcile_digest,
                }
                if reconcile_digest is not None
                else None,
                cost_pico=charged,
                generation_id=gen,
                actual_provider=provider,
                input_tokens=n_in,
                output_tokens=n_out,
                response_json=_json(visible),
                usage_json=_json(usage),
            )
        except Exception:  # noqa: BLE001 - prevent provider exceptions from exposing private data.
            self._outcome(rid, "unknown", "incomplete_or_conflicting_audit")
            raise PaidError(
                "Generation requires read-only billing reconciliation"
            ) from None
        if mismatch:
            raise PaidError(
                "Observed provider, model or charge violated the study envelope"
            )
        return visible

    def _retain_incomplete(self, rid, body, gen, reconcile_digest):
        """A delivered length stop is replayable. Preserve the full unresolved charge."""
        with _conn(self.db_path) as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT * FROM paid_requests WHERE id=?", (rid,)
            ).fetchone()
            if not (
                row["generation_id"] == gen
                and row["phase"] == "ordinary"
                and row["endpoint"] == "responses"
                and row["harness_id"] == "codex-cli"
                and row["route_tag"] == "openai"
                and row["status"] == "received"
                and row["response_json"] == _json(body)
                and row["cost_pico"] == 0
                and (
                    reconcile_digest is None
                    or reconcile_digest == row["payload_sha256"]
                )
            ):
                raise PaidError("Inconsistent terminal response evidence")
            # Preserve the exact received JSON and its contradictory usage fields.
            # Resolve provider attribution separately from payment confirmation.
            full = max(row["reserved_pico"], _record_ceiling(con, row))
            con.execute(
                """UPDATE paid_requests SET status=?,actual_provider='OpenAI',
                error_code='length_usage_unverified',reserved_pico=?,ended_utc=? WHERE id=?""",
                (INCOMPLETE, full, time.time(), rid),
            )
            proof = {
                "generation_id": gen,
                "payload_sha256": row["payload_sha256"],
                "response_sha256": hashlib.sha256(
                    row["response_json"].encode()
                ).hexdigest(),
                "full_context_reserve_pico": full,
                "payment_verified": False,
            }
            _audit(con, rid, INCOMPLETE, proof)
            if reconcile_digest is not None:
                _audit(con, rid, "reconciled_received", proof)
        return body


def _terminal_limit(body, gen, actor, cap):
    """Recognize a pinned, exhausted Responses turn with no text or executable calls."""
    if actor != "openai/gpt-6-luna":
        return False
    usage = body.get("usage") or {}
    output = body.get("output")
    selected = [
        e
        for e in body.get("openrouter_metadata", {})
        .get("endpoints", {})
        .get("available", [])
        if e.get("selected") is True
    ]
    return (
        body.get("id") == gen
        and body.get("object") == "response"
        and body.get("model") in {actor, ROUTES[actor].canonical}
        and body.get("provider") in (None, "OpenAI")
        and len(selected) == 1
        and selected[0].get("provider") == "OpenAI"
        and selected[0].get("model") == ROUTES[actor].canonical
        and body.get("status") == "incomplete"
        and body.get("incomplete_details") == {"reason": "max_output_tokens"}
        and body.get("max_output_tokens") == cap
        and body.get("error") is None
        and isinstance(output, list)
        and bool(output)
        and all(i.get("type") == "reasoning" for i in output)
        and not body.get("output_text")
        and all(
            type(usage.get(k)) in (int, float) and usage[k] == 0
            for k in ("cost", "input_tokens", "output_tokens", "total_tokens")
        )
    )


def incomplete_proof(con, row):
    """Verify a retained model stop before permitting local replay or lifting a denial."""
    if row is None or row["status"] != INCOMPLETE or row["cost_pico"] != 0:
        return False
    item = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id=? AND event=?",
        (row["id"], INCOMPLETE),
    ).fetchone()
    if not item or not row["response_json"]:
        return False
    proof = json.loads(item[0])
    return (
        row["endpoint"] == "responses"
        and row["route_tag"] == "openai"
        and row["actual_provider"] == "OpenAI"
        and row["harness_id"] == "codex-cli"
        and row["phase"] == "ordinary"
        and proof.get("payment_verified") is False
        and proof.get("generation_id") == row["generation_id"]
        and proof.get("payload_sha256") == row["payload_sha256"]
        and proof.get("response_sha256")
        == hashlib.sha256(row["response_json"].encode()).hexdigest()
        and proof.get("full_context_reserve_pico")
        == row["reserved_pico"]
        >= _record_ceiling(con, row)
        and _terminal_limit(
            json.loads(row["response_json"]),
            row["generation_id"],
            row["actor_id"],
            row["output_bound"],
        )
    )


def reconcile_received(db_path, *, api_key=None, request_id=None):
    """Settle received, identifiable responses by reading generation metadata only.

    An interrupted send without an acknowledged response stays reserved and blocks dispatch.
    A route or tariff mismatch requires operator investigation and is never auto-released.
    """
    key = _key(api_key)
    with _exclusive(db_path):
        with _conn(db_path) as con:
            b = con.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()
            if not b or json.loads(b[0])["binding"] != _binding(key):
                raise PaidError("Study baseline has a different key")
            rows = con.execute(
                """SELECT * FROM paid_requests WHERE status IN ('received','unknown')
                                AND error_code IS NOT 'ambiguous_provider_failure' AND generation_id IS NOT NULL AND response_json IS NOT NULL
                                AND (? IS NULL OR id=?)""",
                (request_id, request_id),
            ).fetchall()
        for row in rows:
            with _conn(db_path) as con:
                audit = con.execute(
                    "SELECT details_json FROM paid_audits WHERE event='reserve' AND request_id=?",
                    (row["id"],),
                ).fetchone()
            details = json.loads(audit[0]) if audit else {}
            bound = details.get("parallel", {}).get(
                "request_bound_pico", row["reserved_pico"]
            )
            client = PaidClient(
                db_path,
                actor_id=row["actor_id"],
                phase=row["phase"],
                episode_id=row["episode_id"],
                turn=row["turn"],
                harness_id=row["harness_id"],
                condition=row["condition"],
                api_key=key,
            )
            client._settle(
                row["id"],
                row["endpoint"],
                json.loads(row["response_json"]),
                row["generation_id"],
                row["input_bound"],
                row["output_bound"],
                min(row["reserved_pico"], bound),
                reconcile_digest=row["payload_sha256"],
            )
    return totals(db_path)


def _record_ceiling(con, row):
    route, _ = tariff.historical(con, row)
    return _route_ceiling(route, row["output_bound"])


def _route_ceiling(route, cap):
    """Bound even an unattributable charge at the entire pinned input context."""
    return _money(
        (
            Decimal(route.max_input_rate) * route.context_limit
            + Decimal(route.max_output_rate) * cap
        )
        / 1_000_000
    )


def _exact_generation_status(key, gen):
    """GET once; a 404 is provisional absence and never proves a zero charge."""
    with httpx.Client(timeout=12, trust_env=False, follow_redirects=False) as client:
        try:
            response = client.get(
                BASE + "/generation",
                params={"id": gen},
                headers={"Authorization": "Bearer " + key},
            )
            status = response.status_code
            if status != 200:
                return {"http_status": status}
            source = response.json()["data"]
            if source.get("id") != gen:
                raise PaidError("The generation lookup returned a different identifier")
            record = {"http_status": 200, "generation_id": gen}
            for k in (
                "provider_name",
                "model",
                "native_tokens_prompt",
                "native_tokens_completion",
                "total_cost",
            ):
                if source.get(k) is not None:
                    record[k] = source[k]
            if source.get("finish_reason") in (
                "stop",
                "length",
                "tool_calls",
                "content_filter",
            ):
                record["completed_generation"] = True
            return record
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            raise PaidError("The exact generation lookup is unavailable") from None


def _identified_rate_limit(con, row, key):
    """Check structured upstream provenance before releasing the global hold on a 429."""
    evidence = con.execute(
        """SELECT details_json FROM paid_audits WHERE
        request_id=? AND event='unknown' ORDER BY id DESC LIMIT 1""",
        (row["id"],),
    ).fetchone()
    detail = json.loads(evidence[0]) if evidence else {}
    wire = detail.get("wire", {})
    route = tariff.historical(con, row)[0]
    if (
        wire.get("generation_id") != row["generation_id"]
        or wire.get("limit_source") != "upstream_provider_shared_pool"
        or wire.get("provider_name") != route.provider
        or wire.get("response_type") != "json_error"
        or wire.get("error_code") != 429
        or wire.get("http_status") != 429
        or wire.get("has_output") is not False
        or detail.get("malformed_cost") is True
    ):
        raise PaidError(
            "A generation-bearing error lacks verifiable upstream rate-limit evidence"
        )
    audit = _exact_generation_status(key, row["generation_id"])
    code = audit["http_status"]
    _audit(
        con,
        row["id"],
        "429_generation_get",
        {"generation_id": row["generation_id"], **audit},
    )
    if code == 404:
        return None
    if code != 200 or "total_cost" not in audit:
        return {"status": "generation_unavailable", "lookup_http_status": code}
    charge = _money(audit["total_cost"])
    provider = audit.get("provider_name")
    model = audit.get("model")
    n_in = audit.get("native_tokens_prompt")
    n_out = audit.get("native_tokens_completion")
    mismatch = (
        provider not in {None, route.provider}
        or model not in {None, row["actor_id"], route.canonical}
        or charge > 0
        and (provider is None or model is None)
        or charge > row["reserved_pico"]
        or n_in is not None
        and (not _integer(n_in) or n_in > row["input_bound"])
        or n_out is not None
        and (not _integer(n_out) or n_out > row["output_bound"])
    )
    state = "audit_hold" if mismatch else "rejected"
    reason = (
        "unexpected_route_cost_or_tokens"
        if mismatch
        else "http_429_charged"
        if charge
        else "http_429_generation_observed"
        if n_out or audit.get("completed_generation") is True
        else "http_429"
    )
    con.execute(
        """UPDATE paid_requests SET status=?,error_code=?,cost_pico=?,actual_provider=?,
        input_tokens=?,output_tokens=? WHERE id=?""",
        (state, reason, charge, provider, n_in, n_out, row["id"]),
    )
    _audit(
        con,
        row["id"],
        state,
        {"reason": reason, "exact_generation_receipt": True, "charge_pico": charge},
    )
    return {"status": state, "receipted_cost_usd": charge / SCALE, "error_code": reason}


def reconcile_429(db_path, request_id, *, api_key=None):
    """Take a read-only account snapshot; two stable snapshots quarantine one 429.

    The external API is read only. The local ledger retains the full potential charge.
    Aggregate agreement is evidence for a controlled retry, not a financial receipt.
    """
    key = _key(api_key)
    with _exclusive(db_path), _conn(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        if not row:
            raise PaidError("Unknown ledger request")
        b = json.loads(
            con.execute(
                "SELECT value FROM paid_metadata WHERE key='baseline'"
            ).fetchone()[0]
        )
        if _binding(key) != b["binding"]:
            raise PaidError("The study ledger belongs to a different key")
        if row["status"] == "rejected" and row["error_code"] in {
            "http_429",
            "http_429_charged",
            "http_429_generation_observed",
        }:
            return {
                "status": "rejected",
                "error_code": row["error_code"],
                "receipted_cost_usd": row["cost_pico"] / SCALE,
            }
        if row["status"] == "quarantined_429":
            return {
                "status": "quarantined_429",
                "reserve_usd": row["reserved_pico"] / SCALE,
            }
        if (
            row["status"] != "unknown"
            or row["error_code"] != "unexpected_http_429"
            or row["cost_pico"] is not None
            or row["route_tag"] != tariff.historical(con, row)[0].tag
        ):
            raise PaidError(
                "Only a recorded HTTP 429 without attributable usage qualifies"
            )
        primary = con.execute(
            "SELECT details_json FROM paid_audits WHERE event='unknown' AND request_id=? ORDER BY id DESC LIMIT 1",
            (request_id,),
        ).fetchone()
        info = json.loads(primary[0]) if primary else {}
        wire = info.get("wire", {})
        if (
            wire.get("explicit_wait_header_present") is True
            or "rate_limit_reset_utc" in wire
            or "retry_after_seconds" in wire
        ):
            # Apply explicit server guidance also to all read-only authentication/billing endpoints.
            gate = _deadline(con)
            if time.time() < gate:
                return {"status": "awaiting_provider_deadline", "not_before_utc": gate}
        if info.get("malformed_cost") or info.get("wire", {}).get("has_output"):
            raise PaidError("Rate-limit error contains output or ambiguous cost")
        now = time.time()
        previous = con.execute(
            "SELECT details_json,created_utc FROM paid_audits WHERE event='429_account_snapshot' AND request_id=? ORDER BY id DESC LIMIT 1",
            (request_id,),
        ).fetchone()
        if previous and now - previous["created_utc"] < 60:
            return {
                "status": "awaiting_second_snapshot",
                "after_seconds": 60 - (now - previous["created_utc"]),
            }
        if row["generation_id"] is not None:
            exact = _identified_rate_limit(con, row, key)
            if exact is not None:
                return exact
        n_other = con.execute(
            "SELECT count(*) FROM paid_requests WHERE id != ? AND status NOT IN ('settled','rejected','quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete')",
            (request_id,),
        ).fetchone()[0]
        if n_other:
            raise PaidError("Other unbounded charges prevent isolated reconciliation")
        observed = con.execute(
            "SELECT coalesce(sum(cost_pico),0) FROM paid_requests"
        ).fetchone()[0]
        status = read_key_status(key)
        credits = read_credit_status(key)
        date = datetime.fromtimestamp(row["created_utc"], UTC).date().isoformat()
        activity = _activity_status(key, date)
        delta_key = _money(status["usage"]) - b["key_usage"]
        delta_credit = (
            b["credit_remaining"] - _money(credits["remaining"])
            if credits["available"] and b["credit_remaining"] is not None
            else None
        )
        dispatch_set = hashlib.sha256()
        for item in con.execute(
            "SELECT id,payload_sha256,endpoint,status,cost_pico FROM paid_requests ORDER BY id"
        ):
            dispatch_set.update((_json(list(item)) + "\n").encode())
        key_remaining = (
            _money(status["limit_remaining"])
            if status.get("limit_remaining") is not None
            else None
        )
        credit_remaining = (
            _money(credits["remaining"])
            if credits["available"] and credits["remaining"] >= 0
            else 0
            if credits["available"]
            else None
        )
        snapshot = {
            "key_delta_pico": delta_key,
            "dispatch_sha256": dispatch_set.hexdigest(),
            "key_remaining_pico": key_remaining,
            "credit_remaining_pico": credit_remaining,
            "credit_delta_pico": delta_credit,
            "confirmed_pico": observed,
            "activity": activity,
            "utc_date": date,
            "exact_generation_http_status": 404 if row["generation_id"] else None,
        }
        now = time.time()
        _audit(con, request_id, "429_account_snapshot", snapshot)
        matched = observed == delta_key == delta_credit
        prior = json.loads(previous["details_json"]) if previous else {}
        # Exact identity, absence of output and the full financial provision establish
        # eligibility. A shared account or cumulative rounding cannot settle one request.
        identified = row["generation_id"] is not None
        identified_stable = (
            identified
            and prior.get("exact_generation_http_status") == 404
            and prior.get("dispatch_sha256") == snapshot["dispatch_sha256"]
            and prior.get("confirmed_pico") == observed
        )
        comparable = all(
            prior.get(k) == snapshot[k]
            for k in (
                "key_delta_pico",
                "credit_delta_pico",
                "confirmed_pico",
                "exact_generation_http_status",
            )
        )
        if not (identified_stable if identified else matched and comparable):
            return {
                "status": "awaiting_second_snapshot"
                if matched or identified
                else "account_difference",
                "snapshot": snapshot,
                "after_seconds": 60,
            }
        reserve = max(
            row["reserved_pico"],
            _record_ceiling(con, row),
        )
        if identified:
            key_required = (
                b["key_remaining"] is not None or status.get("limit") is not None
            )
            if credit_remaining is None or (key_required and key_remaining is None):
                _audit(con, request_id, "429_capacity_unverified", {})
                return {"status": "capacity_unverified"}
            funds = [credit_remaining] + (
                [key_remaining] if key_remaining is not None else []
            )
            current_limit = observed + min(funds)
            con.execute(
                """INSERT INTO paid_metadata(key,value) VALUES ('429_dispatch_limit_pico',?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                (str(current_limit),),
            )
            sums = con.execute(
                """SELECT coalesce(sum(CASE WHEN status IN ('quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') THEN reserved_pico ELSE 0 END),0),
                            coalesce(sum(CASE WHEN phase='qualification' THEN
                                CASE WHEN status IN ('quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') THEN reserved_pico ELSE coalesce(cost_pico,0) END ELSE 0 END),0)
                            FROM paid_requests WHERE id!=?""",
                (request_id,),
            ).fetchone()
            past, past_qual = study_offsets(con)
            offset = 0
            if (
                row["actor_id"] == "z-ai/glm-5.3-flash"
                and row["route_tag"] in {"near-ai/fp8", "siliconflow/fp8"}
                and row["episode_id"].endswith("/extend-calendar-book-07")
                and min(funds) > 0
            ):
                offset = historical_wallet_offset(con, delta_key)
            capacity_ok = observed + sums[0] + reserve <= min(
                HARD + past, ORDINARY + past, current_limit + offset
            ) and (
                row["phase"] != "qualification" or sums[1] + reserve <= QUAL + past_qual
            )
            if not capacity_ok:
                # The unresolved exposure is still held even when available funds cannot cover another send.
                con.execute(
                    "UPDATE paid_requests SET reserved_pico=? WHERE id=?",
                    (reserve, request_id),
                )
                _audit(
                    con,
                    request_id,
                    "429_capacity_hold",
                    {"full_context_reserve_pico": reserve},
                )
                return {
                    "status": "insufficient_headroom",
                    "reserve_usd": reserve / SCALE,
                }
        con.execute(
            "UPDATE paid_requests SET status='quarantined_429',reserved_pico=? WHERE id=?",
            (reserve, request_id),
        )
        _audit(
            con,
            request_id,
            "quarantined_429",
            {
                "original_reserve_pico": row["reserved_pico"],
                "full_context_reserve_pico": reserve,
                "generation_identified": row["generation_id"] is not None,
                "delay_seconds": now - previous["created_utc"],
                "receipted_cost_pico": None,
                "reconciliation_rule": "two_exact_404s_unchanged_dispatch_set_and_full_reserve"
                if identified_stable
                else "two_matching_key_and_account_snapshots",
                "key_residual_pico": delta_key - observed,
                "key_change_between_snapshots_pico": delta_key
                - prior["key_delta_pico"],
                "key_increased_over_1e-8_usd_with_unchanged_dispatches": bool(
                    identified_stable and delta_key - prior["key_delta_pico"] > 10000
                ),
                "dispatch_sha256": snapshot["dispatch_sha256"],
                "account_residual_pico": None
                if delta_credit is None
                else delta_credit - observed,
            },
        )
        return {"status": "quarantined_429", "reserve_usd": reserve / SCALE}


def reconcile_pending_429(db_path, *, api_key=None, wait=True):
    """Reconcile a single pending identified upstream 429. This method sends GETs only.

    At most one timed second snapshot is requested; other blocking states are left alone.
    The registered runner can then resume its single eligible same-payload retry.
    """
    with _conn(db_path) as con:
        rows = con.execute("""SELECT id,status,error_code,generation_id,cost_pico FROM paid_requests
            WHERE status NOT IN ('settled','rejected','quarantined_429','quarantined_undelivered_504','quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') ORDER BY id""").fetchall()
    if not rows:
        return {"status": "no_blocking_request"}
    if (
        len(rows) != 1
        or rows[0]["status"] != "unknown"
        or rows[0]["error_code"] != "unexpected_http_429"
        or not rows[0]["generation_id"]
        or rows[0]["cost_pico"] is not None
    ):
        return {"status": "ineligible_blocking_request"}
    ident = rows[0]["id"]
    result = reconcile_429(db_path, ident, api_key=api_key)
    while wait and result["status"] == "awaiting_provider_deadline":
        while time.time() < result["not_before_utc"]:
            time.sleep(min(30, max(0, result["not_before_utc"] - time.time())))
        result = reconcile_429(db_path, ident, api_key=api_key)
    if wait and result["status"] == "awaiting_second_snapshot":
        time.sleep(max(0, min(60, result["after_seconds"])) + 0.05)
        result = reconcile_429(db_path, ident, api_key=api_key)
    return {"request_id": ident, **result}


def _retry_event(row):
    return {
        undelivered.STATUS: undelivered.RETRY,
        responses_failure.STATUS: responses_failure.RETRY,
        price_refusal.STATUS: tariff.RETRY,
    }.get(row["status"], "retry_429")


def _decision_rows(con, scope, ordinal):
    physical = [
        physical_ordinal(ordinal, i) for i in range(1, MAX_PHYSICAL_ATTEMPTS + 1)
    ]
    rows = con.execute(
        """SELECT * FROM paid_requests WHERE (episode_id,turn,harness_id,condition,actor_id,phase)=(?,?,?,?,?,?)
        AND ordinal IN (?,?,?,?,?) ORDER BY id""",
        (*scope, *physical),
    ).fetchall()
    try:
        effective_rows(rows)
    except ValueError:
        raise PaidError("Invalid physical billing history") from None
    for old, new in itertools.pairwise(rows):
        audit = con.execute(
            "SELECT details_json,event FROM paid_audits WHERE event IN ('retry_429','retry_undelivered_504','retry_undelivered_responses','retry_price_refusal') AND request_id=?",
            (new["id"],),
        ).fetchall()
        expected_event = _retry_event(old)
        if (
            rows[0]["status"] == price_refusal.STATUS
            and old["id"] != rows[0]["id"]
            and not _strong_negative(con, old)
        ):
            raise PaidError("Missing verified rate refusal after price recovery")
        if old["route_tag"] != new["route_tag"]:
            verifier = glm if old["actor_id"] == glm.ACTOR else change
            verifier.verify_link(con, rows[: attempt_number(old["ordinal"])], new)
        elif old["status"] == price_refusal.STATUS:
            tariff.verify_price_link(con, old, new)
        elif (
            old["actor_id"] in (price_refusal.ACTOR, glm.ACTOR)
            and tariff.historical(con, old)[1] != tariff.historical(con, new)[1]
        ):
            raise PaidError("Physical retry changed the registered wire")
        if old["status"] == responses_failure.STATUS and (
            not isolated_undelivered_responses(con, old)
            or not responses_failure.verified_recheck(con, old, new)
            or not responses_failure.valid_prefix(
                con, rows[: attempt_number(old["ordinal"])]
            )
        ):
            raise PaidError("Invalid Responses replacement evidence")
        if (
            len(audit) != 1
            or audit[0][1] != expected_event
            or (
                old["status"] == undelivered.STATUS
                and not undelivered.isolated(con, old)
            )
        ):
            raise PaidError(
                "Missing or inconsistent source record for a physical retry"
            )
        ev = json.loads(audit[0][0])
        if (
            ev.get("source_request_id") != old["id"]
            or ev.get("logical_ordinal") != ordinal
            or ev.get("attempt", attempt_number(new["ordinal"]))
            != attempt_number(new["ordinal"])
        ):
            raise PaidError("Physical retry belongs to a different source request")
    return rows


def _strong_negative(con, row):
    """Require provider-side rate limiting, two spaced exact lookups and unchanged dispatches."""
    if (
        not row["generation_id"]
        or row["response_json"]
        or row["output_tokens"]
        or row["cost_pico"] not in (0, None)
    ):
        return False
    events = con.execute(
        "SELECT event, details_json, created_utc FROM paid_audits WHERE request_id=? ORDER BY id",
        (row["id"],),
    )
    by = {}
    for kind, raw, at in events:
        by.setdefault(kind, []).append((json.loads(raw), at))
    details = by.get("unknown", [({}, 0)])[-1][0]
    wire = details.get("wire", {})
    if not (
        wire.get("limit_source") == "upstream_provider_shared_pool"
        and wire.get("provider_name") == tariff.historical(con, row)[0].provider
        and wire.get("http_status") == wire.get("error_code") == 429
        and wire.get("generation_id") == row["generation_id"]
        and wire.get("response_type") == "json_error"
        and wire.get("has_output") is False
        and details.get("malformed_cost") is not True
    ):
        return False
    checks = by.get("429_generation_get", [])
    snaps = by.get("429_account_snapshot", [])
    if row["status"] == "quarantined_429" and len(checks) >= 2 and len(snaps) >= 2:
        first, last = snaps[-2:]
        seal = by.get("quarantined_429", [({}, 0)])[-1][0]
        return bool(
            checks[-2][0].get("http_status") == checks[-1][0].get("http_status") == 404
            and checks[-1][1] - checks[-2][1] >= 60
            and first[0].get("exact_generation_http_status")
            == last[0].get("exact_generation_http_status")
            == 404
            and last[1] - first[1] >= 60
            and first[0].get("dispatch_sha256")
            == last[0].get("dispatch_sha256")
            == seal.get("dispatch_sha256")
            and seal.get("reconciliation_rule")
            == "two_exact_404s_unchanged_dispatch_set_and_full_reserve"
            and row["reserved_pico"] >= _record_ceiling(con, row)
        )
    return False


def _retryable(con, row, chain=None):
    if (
        row
        and row["phase"] == "qualification"
        and row["episode_id"].rsplit("/", 1)[-1].startswith(trial.PREFIX)
    ):
        return False
    if not row or not (
        row["status"] == "quarantined_429"
        and row["error_code"] == "unexpected_http_429"
        or row["status"] == "rejected"
        and row["error_code"] == "http_429"
        and row["cost_pico"] == 0
    ):
        return False
    if row["response_json"] or row["output_tokens"]:
        return False
    chain = (
        chain
        if chain is not None
        else _decision_rows(
            con, tuple(row[k] for k in SCOPE_FIELDS), logical_ordinal(row["ordinal"])
        )
    )
    if row["id"] != chain[-1]["id"]:
        return False
    if (
        row["actor_id"] == change.ACTOR
        and row["route_tag"] == change.ORIGINAL
        and change.epoch(con)
    ):
        return change.crossing(con, chain)
    if (
        row["actor_id"] == glm.ACTOR
        and row["route_tag"] == "near-ai/fp8"
        and glm.epoch(con)
    ):
        return glm.crossing(con, chain)
    if len(chain) >= MAX_RATE_ATTEMPTS:
        return False
    if len(chain) == 1:
        return True
    # A single isolated price refusal can precede strict rate-limit retries.
    negatives = chain[1:] if chain[0]["status"] == price_refusal.STATUS else chain
    return len({r["generation_id"] for r in chain}) == len(chain) and all(
        _strong_negative(con, r) for r in negatives
    )


def _deadline(con, row=None):
    global_pause = con.execute(
        "SELECT value FROM paid_metadata WHERE key='429_not_before'"
    ).fetchone()
    earliest = float(global_pause[0]) if global_pause else 0.0
    return _individual_deadline(con, row, earliest)


def _individual_deadline(con, row, earliest):
    if row is None or attempt_number(row["ordinal"]) < 2:
        return earliest
    attempt = attempt_number(row["ordinal"])
    if attempt >= MAX_RATE_ATTEMPTS and not (
        attempt == MAX_RATE_ATTEMPTS
        and (
            (
                row["actor_id"] == change.ACTOR
                and row["route_tag"] == change.ORIGINAL
                and change.epoch(con)
            )
            or (
                row["actor_id"] == glm.ACTOR
                and row["route_tag"] == "near-ai/fp8"
                and glm.epoch(con)
            )
        )
    ):
        return earliest
    record = con.execute(
        "SELECT created_utc, details_json FROM paid_audits WHERE request_id=? AND event IN ('unknown','rejected') ORDER BY id LIMIT 1",
        (row["id"],),
    ).fetchone()
    if not record:
        raise PaidError("Missing original timestamp for a repeated rate limit")
    at, info = record
    wire = json.loads(info).get("wire", {})
    # A stable positive jitter makes the same immutable ledger reconstructible after restart.
    slot = hashlib.sha256(f"{row['id']}:{row['payload_sha256']}".encode()).digest()[0]
    jitter = 1.0 + 4.0 * slot / 255
    return (
        max(
            earliest,
            at + (900 if attempt == 2 else 3600),
            at + wire.get("retry_after_seconds", 0),
            wire.get("rate_limit_reset_utc", 0),
        )
        + jitter
    )


def retryable_429(db_path, request_id):
    """Test safe eligibility independent of the earliest permitted dispatch time."""
    with _conn(db_path) as con:
        con.execute("BEGIN")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        return _retryable(con, row)


def retry_not_before_utc(db_path, request_id):
    """Read the fixed UTC deadline of an eligible retry, or None for a terminal/unsafe chain."""
    with _conn(db_path) as con:
        con.execute("BEGIN")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        return _deadline(con, row) if _retryable(con, row) else None


def isolated_undelivered_504(con, row):
    return undelivered.isolated(con, row)


def retryable_undelivered_504(db_path, request_id):
    with _conn(db_path) as con:
        con.execute("BEGIN")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        return undelivered.can_retry(con, row)


def retry_undelivered_504_not_before_utc(db_path, request_id):
    with _conn(db_path) as con:
        con.execute("BEGIN")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        return (
            undelivered.deadline(con, row) if undelivered.can_retry(con, row) else None
        )


def reconcile_pending_undelivered_504(db_path, *, api_key=None, wait=True):
    return undelivered.reconcile_pending(db_path, api_key=api_key, wait=wait)


def isolated_undelivered_responses(con, row):
    return undelivered.isolated(con, row, policy=responses_failure)


def retryable_undelivered_responses(db_path, request_id):
    return retry_undelivered_responses_not_before_utc(db_path, request_id) is not None


def retry_undelivered_responses_not_before_utc(db_path, request_id):
    with _conn(db_path) as con:
        con.execute("BEGIN")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        if responses_failure.can_retry(con, row):
            return undelivered.deadline(con, row, policy=responses_failure)
        return None


def reconcile_pending_undelivered_responses(db_path, *, api_key=None, wait=True):
    return undelivered.reconcile_pending(
        db_path, api_key=api_key, wait=wait, policy=responses_failure
    )


price_approval_document = tariff.approval_document
authorize_price_recovery = tariff.authorize
active_route = tariff.active_route
projected_cost_pico = tariff.projected_cost_pico
verify_replay_payload = tariff.verify_replay_payload


def retryable_price_refusal(db_path, request_id):
    return retry_price_refusal_not_before_utc(db_path, request_id) is not None


def retry_price_refusal_not_before_utc(db_path, request_id):
    with _conn(db_path) as con:
        con.execute("BEGIN")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (request_id,)
        ).fetchone()
        return (
            undelivered.deadline(con, row, policy=price_refusal)
            if tariff.can_retry(con, row)
            else None
        )


def price_hold(db_path, actor_id):
    """Read the persistent registered route hold without a catalog lookup."""
    with _conn(db_path) as con:
        con.execute("BEGIN")
        return price_refusal.hold(con, actor_id)


def isolated_price_refusal(con, row):
    return price_refusal.isolated(con, row)


def reconcile_pending_price_refusal(db_path, *, api_key=None, wait=True):
    return price_refusal.reconcile_pending(db_path, api_key=api_key, wait=wait)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reconcile a recorded 429 using read-only OpenRouter endpoints."
    )
    parser.add_argument("command", choices=["reconcile-429", "reconcile-received"])
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--request-id", type=int, required=True)
    args = parser.parse_args()
    if args.command == "reconcile-429":
        result = reconcile_429(args.ledger, args.request_id)
    else:
        summary = reconcile_received(args.ledger, request_id=args.request_id)
        result = {
            k: summary[k]
            for k in ("incurred_usd", "reserved_usd", "blocking_uncertain")
        }
    print(json.dumps(result, indent=2))
