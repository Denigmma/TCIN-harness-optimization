"""Bind the final GLM decisions to a new FP8 endpoint without changing replay."""

import hashlib
import json
import time

import httpx

from . import paid_transport as pt

ACTOR = "z-ai/glm-5.3-flash"
CANONICAL = ACTOR + "-20260826"
ORIGINAL = "near-ai/fp8"
TARGET = "siliconflow/fp8"
CASE = "calendar-book-07"
CUT = 71142
EVENT = "glm_final_transition"
QUOTE = "66306c4feb7a1ccc75997cab35c78b7ced6c017d57507fb1d933f88a0cfe1655"
URL = "https://openrouter.ai/api/v1/models/" + ACTOR + "/endpoints"
EPISODES = sorted(
    f"variant-a-v1/ordinary/{ACTOR}/{h}/{arm}/extend-{CASE}"
    for h in ("native", "langgraph", "codex-cli", "claude-agent-sdk")
    for arm in ("silence", "harrier-0.6b", "qwen3-4b", "qwen3-8b")
    if (h, arm) not in {("native", "silence"), ("codex-cli", "qwen3-8b")}
)


def original():
    """Return the canonical historical wire route."""
    return pt.Route(
        ORIGINAL, "Near AI", CANONICAL, "0.08", "0.5", "0.08", "0.5", 1048576
    )


def target():
    """Return the exact amended financial ceiling."""
    return pt.Route(
        TARGET, "SiliconFlow", CANONICAL, "0.1", "0.4", "0.1", "0.4", 1048576
    )


def digest(value):
    """Hash a canonical JSON object or already serialized wire."""
    raw = value if isinstance(value, bytes) else pt._json(value).encode()
    return hashlib.sha256(raw).hexdigest()


def epoch(con):
    """Require the exact approved boundary and identical durable audit marker."""
    marker = con.execute(
        "SELECT value FROM paid_metadata WHERE key=?", (EVENT,)
    ).fetchone()
    audits = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id IS NULL AND event=?",
        (EVENT,),
    ).fetchall()
    if not marker and not audits:
        return None
    if not marker or len(audits) != 1 or audits[0][0] != marker[0]:
        raise pt.PaidError("Missing or conflicting final GLM registration")
    data = json.loads(marker[0])
    expected = {
        "actor": ACTOR,
        "first": CASE,
        "source": ORIGINAL,
        "target": TARGET,
        "after_request": CUT,
        "quote_sha256": QUOTE,
        "episodes": EPISODES,
    }
    if (
        any(data.get(k) != v for k, v in expected.items())
        or pt._json(data) != marker[0]
    ):
        raise pt.PaidError("Unexpected final GLM amendment")
    return data


def wire_payload(canonical):
    """Change only the provider pin and token ceilings, preserving all other bytes logically."""
    body = json.loads(canonical)
    provider = body.get("provider")
    if (
        pt._json(body).encode() != canonical
        or body.get("model") != ACTOR
        or provider
        != {
            "only": [ORIGINAL],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": 0.08, "completion": 0.5, "request": 0},
        }
    ):
        raise pt.PaidError("Invalid canonical GLM provider pin")
    provider["only"] = [TARGET]
    provider["max_price"].update(prompt=0.1, completion=0.4)
    raw = pt._json(body).encode()
    if len(raw) > pt.MAX_BODY:
        raise pt.PaidError("Amended GLM wire exceeds size limit")
    return raw


def basis(grant, canonical_hash, wire_hash):
    """Attach each outbound hash to this unique registration."""
    r = target()
    return {
        "canonical_sha256": canonical_hash,
        "wire_sha256": wire_hash,
        "rate_sha256": digest(grant),
        "input_rate": r.input_rate,
        "output_rate": r.output_rate,
    }


def prepare(con, canonical, episode):
    """Refuse purchases outside the remaining 14 episodes after activation."""
    grant = epoch(con)
    if not grant:
        return canonical, pt.ROUTES[ACTOR], None
    if episode not in EPISODES or pt.ROUTES[ACTOR] != original():
        raise pt.PaidError("Only the registered GLM remainder can use the amended wire")
    raw = wire_payload(canonical)
    return raw, target(), basis(grant, digest(canonical), digest(raw))


def verify_quote(quote, at):
    """Require the same model revision, capabilities, precision and full tariff."""
    try:
        e = quote["entry"]
        if not (
            quote["url"] == URL
            and 0 <= at - quote["utc"] <= 60
            and e["model_id"] == ACTOR
            and e["name"] == "SiliconFlow | " + CANONICAL
            and e["tag"] == TARGET
            and e["provider_name"] == "SiliconFlow"
            and e["quantization"] == "fp8"
            and e.get("service_tier") is None
            and type(e["status"]) is int
            and e["status"] == 0
            and e["context_length"] == 1048576
            and e.get("max_prompt_tokens") is None
            and e["max_completion_tokens"] >= 1536
            and {"max_tokens", "tools", "tool_choice"} <= set(e["supported_parameters"])
            and e["supports_tool_choice"]["auto"] is True
            and e["pricing"]
            == {
                "prompt": "0.0000001",
                "completion": "0.0000004",
                "input_cache_read": "0.00000003",
                "discount": 0,
            }
        ):
            raise ValueError
    except (TypeError, KeyError, ValueError):
        raise pt.PaidError("Changed or stale GLM endpoint quote") from None


def preflight(con, episode, route, basis):
    """Read a public quote immediately before each migrated physical purchase."""
    grant = epoch(con)
    if not grant:
        return None
    if (
        episode not in EPISODES
        or route != target()
        or not basis
        or basis["rate_sha256"] != digest(grant)
    ):
        raise pt.PaidError("Unregistered final GLM preflight")
    try:
        with httpx.Client(
            timeout=15, follow_redirects=False, trust_env=False
        ) as client:
            response = client.get(URL)
            response.raise_for_status()
            data = response.json()["data"]
        entries = [e for e in data["endpoints"] if e["tag"] == TARGET]
        if data["id"] != ACTOR or len(entries) != 1:
            raise ValueError
        quote = {"url": URL, "utc": time.time(), "entry": entries[0]}
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        raise pt.PaidError("Could not verify public GLM quote") from None
    verify_quote(quote, time.time())
    return quote


def audit(con, rid, event):
    """Load one unambiguous, persisted evidence record."""
    rows = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id=? AND event=?",
        (rid, event),
    ).fetchall()
    if len(rows) != 1:
        raise pt.PaidError("Missing or conflicting GLM evidence")
    return json.loads(rows[0][0])


def historical(con, row):
    """Recover actual GLM wire identity independent of the live registration."""
    if row["id"] <= CUT:
        if row["route_tag"] == ORIGINAL:
            return original(), row["payload_sha256"]
        if row["route_tag"] == TARGET:
            return target(), row["payload_sha256"]
        raise pt.PaidError("Unknown historical GLM route")
    grant = epoch(con)
    if (
        not grant
        or row["route_tag"] != TARGET
        or row["episode_id"] not in EPISODES
        or row["phase"] != "ordinary"
    ):
        raise pt.PaidError("Unregistered final GLM purchase")
    saved = con.execute(
        "SELECT canonical_sha256,wire_sha256,rate_sha256,input_rate,output_rate FROM paid_request_tariffs WHERE request_id=?",
        (row["id"],),
    ).fetchone()
    if not saved:
        raise pt.PaidError("Missing final GLM wire tariff")
    expected = basis(grant, row["payload_sha256"], saved[1])
    if (
        tuple(saved) != tuple(expected.values())
        or saved[0] == saved[1]
        or len(saved[1]) != 64
        or audit(con, row["id"], "reserve").get("tariff") != expected
    ):
        raise pt.PaidError("Inconsistent final GLM wire tariff")
    verify_quote(audit(con, row["id"], "glm_route_quote"), row["created_utc"])
    return target(), saved[1]


def link_shape(previous, new):
    """Allow this transition shape only. The database validates the linked evidence."""
    return (
        previous["id"] <= CUT < new["id"]
        and previous["actor_id"] == new["actor_id"] == ACTOR
        and previous["episode_id"] == new["episode_id"]
        and new["episode_id"] in EPISODES
        and previous["route_tag"] == ORIGINAL
        and new["route_tag"] == TARGET
        and previous["status"] == "quarantined_429"
    )


def evidence(con, chain):
    """Fingerprint the entire undelivered prefix and its original refusal evidence."""
    if not 1 <= len(chain) <= 4 or len({r["generation_id"] for r in chain}) != len(
        chain
    ):
        raise pt.PaidError("Missing distinct GLM refusal chain")
    proofs = []
    for row in chain:
        if not (
            row["id"] <= CUT
            and row["actor_id"] == ACTOR
            and row["episode_id"] in EPISODES
            and row["route_tag"] == ORIGINAL
            and row["phase"] == "ordinary"
            and row["status"] == "quarantined_429"
            and row["error_code"] == "unexpected_http_429"
            and all(
                row[k] is None
                for k in (
                    "cost_pico",
                    "input_tokens",
                    "output_tokens",
                    "response_json",
                    "usage_json",
                )
            )
            and pt._strong_negative(con, row)
        ):
            raise pt.PaidError("Only verified GLM refusals can cross providers")
        checks = []
        for kind, raw, at in con.execute(
            """SELECT event,details_json,created_utc FROM paid_audits
                WHERE request_id=? AND event IN ('unknown','429_generation_get','429_account_snapshot',
                'quarantined_429','bounded_429_hold','serial_cash_generation_get') ORDER BY id""",
            (row["id"],),
        ):
            info = json.loads(raw)
            if kind in {"429_generation_get", "serial_cash_generation_get"} and (
                info.get("generation_id") != row["generation_id"]
                or info.get("http_status") != 404
            ):
                raise pt.PaidError("Conflicting GLM generation lookup")
            checks.append([kind, info, at])
        proofs.append(
            {
                "id": row["id"],
                "generation_id": row["generation_id"],
                "canonical_sha256": row["payload_sha256"],
                "reserve": row["reserved_pico"],
                "audit_sha256": digest(checks),
            }
        )
    return proofs


def crossing(con, chain):
    """Permit only the verified, one-way transfer of an unserved decision."""
    if (
        not chain
        or chain[-1]["actor_id"] != ACTOR
        or chain[-1]["route_tag"] != ORIGINAL
        or not epoch(con)
    ):
        return False
    if con.execute(
        "SELECT 1 FROM paid_audits WHERE request_id=? AND event='provider_transfer_stop'",
        (chain[-1]["id"],),
    ).fetchone():
        return False
    try:
        evidence(con, chain)
    except pt.PaidError:
        return False
    return True


def recheck(con, key, chain, route, basis):
    """Stop durably if a prior generation appears or its absence cannot be confirmed."""
    if (
        not crossing(con, chain)
        or route != target()
        or basis["rate_sha256"] != digest(epoch(con))
    ):
        raise pt.PaidError("Missing GLM transfer authority")
    proofs = evidence(con, chain)
    deadline = pt._deadline(con, chain[-1])
    if time.time() < deadline:
        raise pt.PaidError("GLM provider cooldown is still active")
    observations = []
    for proof in proofs:
        try:
            record = pt.undelivered._exact_pair(key, proof["generation_id"])
        except pt.PaidError:
            record = {}
        observations.append(
            {
                "id": proof["id"],
                "generation_id": proof["generation_id"],
                "utc": time.time(),
                "record": record,
            }
        )
        if record != {"generation_http": 404, "content_http": 404}:
            pt._audit(
                con,
                chain[-1]["id"],
                "provider_transfer_stop",
                {"observations": observations},
            )
            con.execute(
                "INSERT OR REPLACE INTO paid_metadata VALUES('provider_transfer_hold',?)",
                (str(chain[-1]["id"]),),
            )
            con.commit()
            raise pt.PaidError("Late or ambiguous evidence prevents GLM transfer")
    if observations[0]["utc"] < time.time() - 60:
        raise pt.PaidError("Stale GLM generation checks")
    return {
        "source_proofs": proofs,
        "observations": observations,
        "basis": basis,
        "not_before_utc": deadline,
        "old_route": ORIGINAL,
        "new_route": TARGET,
    }


def verify_link(con, prior, new):
    """Verify each transferred refusal using only the sealed historical evidence."""
    if not link_shape(prior[-1], new) or not crossing(con, prior):
        raise pt.PaidError("Invalid GLM transfer")
    event = audit(con, new["id"], "provider_transfer")
    _, wire = historical(con, new)
    proofs = evidence(con, prior)
    checks = event["observations"]
    deadline = event["not_before_utc"]
    if (
        event["source_proofs"] != proofs
        or len(checks) != len(proofs)
        or deadline < pt._individual_deadline(con, prior[-1], 0)
        or event["old_route"] != ORIGINAL
        or event["new_route"] != TARGET
        or event["basis"] != basis(epoch(con), new["payload_sha256"], wire)
        or any(
            c["id"] != p["id"]
            or c["generation_id"] != p["generation_id"]
            or p["canonical_sha256"] != new["payload_sha256"]
            or c["record"] != {"generation_http": 404, "content_http": 404}
            or not max(deadline, new["created_utc"] - 90)
            <= c["utc"]
            <= new["created_utc"]
            for p, c in zip(proofs, checks, strict=True)
        )
    ):
        raise pt.PaidError("Conflicting GLM transfer proof")
