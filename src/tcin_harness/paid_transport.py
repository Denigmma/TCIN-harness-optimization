"""Serialized, crash-durable OpenRouter transport for the approved paid comparison."""

import contextlib
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from pathlib import Path

import httpx
from dotenv import dotenv_values

BASE = "https://openrouter.ai/api/v1"
KEY_URL = BASE + "/key"


class PaidError(RuntimeError):
    """Report a sanitized billing or dispatch failure without exposing provider bodies."""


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
            raise ValueError("Invalid response")
        return result
    except PaidError:
        raise
    except Exception:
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
    except Exception:
        return {"available": False, "status": "unavailable"}


SCALE = 10**12
QUAL = SCALE
ORDINARY = 36 * SCALE
HARD = 40 * SCALE
MAX_BODY = 100_000
MAX_REPLY = 4_000_000
MAX_COMPLETION = 1536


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
def _exclusive(db):
    """A cross-process lock covers fetch, POST, acknowledgement and settlement."""
    p = Path(db)
    p.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd = os.open(str(p) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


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
        for route in ROUTES.values():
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
        "incurred_usd": sum(costs.values()) / SCALE,
        "reserved_usd": reserved / SCALE,
        "uncertain": uncertain,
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
    blob = _json(req).encode()
    if len(blob) > MAX_BODY:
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
    return blob, prompt, limit, ceiling


def _http_post(key, api, payload):
    """Perform exactly one non-streaming POST; never retry and never follow redirects."""
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    with httpx.Client(
        timeout=httpx.Timeout(180, connect=15), follow_redirects=False, trust_env=False
    ) as client:
        with client.stream(
            "POST", BASE + "/" + api, headers=headers, content=payload
        ) as r:
            raw = bytearray()
            for chunk in r.iter_bytes():
                if len(raw) + len(chunk) > MAX_REPLY:
                    raise PaidError("Provider response exceeded study byte bound")
                raw.extend(chunk)
            try:
                result = json.loads(raw)
            except ValueError:
                result = None
            return (
                r.status_code,
                result,
                r.headers.get("x-openrouter-generation-id")
                or r.headers.get("x-generation-id"),
            )


def _generation(key, gen):
    """Read the exact generation audit, retrying only this GET while records propagate."""
    with httpx.Client(timeout=12, follow_redirects=False, trust_env=False) as client:
        for pause in (0, 0.4, 1.3, 2.4):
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
    ):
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

    def _begin(self, api, payload, n_input, n_output, reserve, ordinal):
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
            row = con.execute(
                """SELECT * FROM paid_requests WHERE (episode_id,turn,harness_id,condition,actor_id,phase,ordinal)=(?,?,?,?,?,?,?)""",
                (*self.scope, ordinal),
            ).fetchone()
            if row:
                if row["payload_sha256"] != digest or row["endpoint"] != api:
                    raise PaidError("Mutation of a previously reserved ordinal")
                if row["status"] == "settled":
                    _audit(con, row["id"], "replay", {})
                    return row["id"], json.loads(row["response_json"])
                raise PaidError("Previously issued ordinal is terminal or unresolved")
            n = con.execute("""SELECT sum(CASE WHEN status NOT IN ('settled','rejected') THEN 1 ELSE 0 END),
                         coalesce(sum(cost_pico),0),coalesce(sum(CASE WHEN phase='qualification' THEN cost_pico ELSE 0 END),0)
                         FROM paid_requests""").fetchone()
            if n[0]:
                raise PaidError(
                    "Unresolved earlier provider request blocks all new paid dispatch"
                )
            limits = [ORDINARY, HARD] + [
                b[k] for k in ("key_remaining", "credit_remaining") if b[k] is not None
            ]
            if (
                n[1]
                + _money(
                    (
                        Decimal(self.route.max_input_rate) * self.route.context_limit
                        + Decimal(self.route.max_output_rate) * n_output
                    )
                    / 1_000_000
                )
                > HARD
                or n[1] + reserve > min(limits)
                or self.phase == "qualification"
                and n[2] + reserve > QUAL
            ):
                raise PaidError("Insufficient unreserved study allowance")
            rid = con.execute(
                """INSERT INTO paid_requests(episode_id,turn,harness_id,condition,actor_id,phase,ordinal,
              endpoint,route_tag,payload_sha256,request_bytes,input_bound,output_bound,reserved_pico,status,created_utc)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,'in_flight',?)""",
                (
                    *self.scope,
                    ordinal,
                    api,
                    self.route.tag,
                    digest,
                    len(payload),
                    n_input,
                    n_output,
                    reserve,
                    time.time(),
                ),
            ).lastrowid
            _audit(
                con,
                rid,
                "reserve",
                {
                    "input_bound": n_input,
                    "output_bound": n_output,
                    "reserved_pico": reserve,
                },
            )
            return rid, None

    def _outcome(self, rid, status, reason=None, *, audit_details=None, **values):
        with _conn(self.db_path) as con:
            con.execute("BEGIN IMMEDIATE")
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

    def _post(self, api, body):
        if os.environ.get("TCIN_ENABLE_LIVE") != "1":
            raise PaidError("Paid dispatch is disabled")
        payload, prompt, cap, reserve = _prepared(
            body, self.actor_id, self.route, api, self.max_output_tokens
        )
        if self._key.encode() in payload or not self.db_path.is_file():
            raise PaidError("Invalid study ledger or input")
        with self._mutex, _exclusive(self.db_path):
            self._ordinal += 1
            rid, replay = self._begin(api, payload, prompt, cap, reserve, self._ordinal)
            if replay is not None:
                return replay
            try:
                status, body, header_id = _http_post(self._key, api, payload)
            except BaseException as exc:
                self._outcome(rid, "unknown", "transport_interrupted")
                if not isinstance(exc, Exception):
                    raise
                raise PaidError(
                    "Provider transport interrupted; possible charge retained"
                ) from None
            if (
                status in {400, 401, 402, 403, 404, 405, 413, 422, 429}
                and isinstance(body, dict)
                and isinstance(body.get("error"), dict)
                and not (header_id or body.get("id") or body.get("usage"))
            ):
                self._outcome(
                    rid,
                    "rejected",
                    f"http_{status}",
                    cost_pico=0,
                    audit_details=_rejection_message(body["error"]),
                )
                raise PaidError(
                    f"OpenRouter rejected the request (HTTP {status}); ordinal closed"
                )
            if (
                status != 200
                or not isinstance(body, dict)
                or body.get("error")
                or self._key in _json(body)
            ):
                self._outcome(rid, "unknown", f"unexpected_http_{status}")
                raise PaidError("Ambiguous provider response; possible charge retained")
            return self._settle(rid, api, body, header_id, prompt, cap, reserve)

    def _settle(
        self, rid, api, body, header_id, prompt, cap, reserve, *, force_generation=False
    ):
        gen = header_id or body.get("generation_id") or body.get("id")
        if not isinstance(gen, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{3,160}", gen):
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
            n_in = usage.get("prompt_tokens", usage.get("input_tokens"))
            n_out = usage.get("completion_tokens", usage.get("output_tokens"))
            cost = usage.get("cost")
            if (
                force_generation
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
            mismatch = (
                provider.casefold() != self.route.provider.casefold()
                or model not in {self.actor_id, self.route.canonical}
                or n_in > prompt
                or n_out > cap
                or charged > reserve
            )
            self._outcome(
                rid,
                "audit_hold" if mismatch else "settled",
                "unexpected_route_cost_or_tokens" if mismatch else None,
                cost_pico=charged,
                generation_id=gen,
                actual_provider=provider,
                input_tokens=n_in,
                output_tokens=n_out,
                response_json=_json(visible),
                usage_json=_json(usage),
            )
        except Exception:
            self._outcome(rid, "unknown", "incomplete_or_conflicting_audit")
            raise PaidError(
                "Generation requires read-only billing reconciliation"
            ) from None
        if mismatch:
            raise PaidError(
                "Observed provider, model or charge violated the study envelope"
            )
        return visible


def reconcile_received(db_path, *, api_key=None):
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
            rows = con.execute("""SELECT * FROM paid_requests WHERE status IN ('received','unknown')
                                AND error_code IS NOT 'ambiguous_provider_failure' AND generation_id IS NOT NULL AND response_json IS NOT NULL""").fetchall()
        for row in rows:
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
                row["reserved_pico"],
                force_generation=True,
            )
    return totals(db_path)
