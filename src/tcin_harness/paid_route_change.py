"""Single prospective provider amendment for DeepSeek after documented upstream failures.

There is no routing fallback. A grant pins one exact endpoint for every subsequent
physical send on this actor. Each cross-provider recovery has its own proof.
"""

import hashlib
import json
import sqlite3
import time
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx

from . import paid_transport as pt

ACTOR = "deepseek/deepseek-v4.1-flash"
ORIGINAL = "baidu/fp8"
EVENT = "provider_epoch_v1"
URL = "https://openrouter.ai/api/v1/models/" + ACTOR + "/endpoints"
OPTIONS = {
    "coreweave/fp8": ("CoreWeave", ".13", ".59"),
    "deepinfra/fp8": ("DeepInfra", ".14", ".42"),
}


def digest(value):
    return hashlib.sha256(pt._json(value).encode()).hexdigest()


def target(tag):
    if tag not in OPTIONS:
        raise pt.PaidError("Unregistered provider or different precision/context")
    provider, inp, out = OPTIONS[tag]
    return replace(
        pt.ROUTES[ACTOR],
        tag=tag,
        provider=provider,
        input_rate=inp,
        output_rate=out,
        max_input_rate=inp,
        max_output_rate=out,
    )


def document(tag, source, *, after_block=None):
    """Prepare the exact prospective amendment for an operator to review."""
    route = target(tag)
    if after_block is not None and (
        type(after_block) is not int or not 1 <= after_block < 8
    ):
        raise pt.PaidError("A clean transition must precede a later registered block")
    if type(source) is not int or source < 1:
        raise pt.PaidError("Missing physical incident identifier")
    return {
        "version": 1,
        "source_request_id": source,
        "after_block": after_block,
        "actor": ACTOR,
        "canonical_model": route.canonical,
        "old_route": ORIGINAL,
        "new_route": tag,
        "precision": "fp8",
        "provider": route.provider,
        "input_usd_per_million": route.input_rate,
        "output_usd_per_million": route.output_rate,
        "only_after_boundary": after_block is not None,
        "mode": "sealed_block_boundary"
        if after_block is not None
        else "urgent_rate_incident",
        "no_fallback": True,
        "separate_provider_strata": True,
        "max_attempts_on_new_decision": 4,
        "one_final_transfer_after_four": after_block is None,
        "qualification_usd": 1,
        "ordinary_including_qualification_usd": 36,
        "hard_usd": 40,
    }


def catalogue(tag):
    """Obtain only open endpoint data, without authentication or cookies."""
    try:
        with httpx.Client(
            timeout=12, trust_env=False, follow_redirects=False
        ) as client:
            response = client.get(URL)
            response.raise_for_status()
            data = response.json()["data"]
        entries = [r for r in data["endpoints"] if r.get("tag") == tag]
        if data.get("id") != ACTOR or len(entries) != 1:
            raise ValueError
        return {"url": URL, "utc": time.time(), "entry": entries[0]}
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
        raise pt.PaidError("Public route could not be verified") from None


def verify_quote(quote, route, *, at):
    """Use a strict standard-tier FP8 route. Keep all known charge components bounded."""
    try:
        item = quote["entry"]
        if not (
            quote["url"] == URL
            and 0 <= at - quote["utc"] <= 60
            and item["model_id"] == ACTOR
            and item["name"] == f"{route.provider} | {route.canonical}"
            and item["tag"] == route.tag
            and item["provider_name"] == route.provider
            and item["quantization"] == "fp8"
            and item.get("service_tier") is None
            and type(item["status"]) is int
            and item["status"] == 0
            and item["context_length"] == route.context_limit
            and (
                item.get("max_prompt_tokens") is None
                or item["max_prompt_tokens"] >= route.context_limit
            )
            and item["max_completion_tokens"] >= pt.MAX_COMPLETION
            and {"tools", "tool_choice", "max_tokens"}
            <= set(item["supported_parameters"])
            and item["supports_tool_choice"]["auto"] is True
        ):
            raise ValueError
        prices = item["pricing"]
        if not {"prompt", "completion"} <= prices.keys():
            raise ValueError
        for field, amount in prices.items():
            value = Decimal(str(amount))
            if field == "discount":
                # Endpoint token prices are already discounted. Never discount twice.
                if not value.is_finite() or not 0 <= value <= 1:
                    raise ValueError
                continue
            bound = (
                route.input_rate
                if field in {"prompt", "input_cache_read", "input_cache_write"}
                else route.output_rate
                if field in {"completion", "internal_reasoning"}
                else "0"
            )
            if not value.is_finite() or not 0 <= value * 1000000 <= Decimal(bound):
                raise ValueError
    except (KeyError, ValueError, TypeError, InvalidOperation):
        raise pt.PaidError(
            "Provider identity, capability or price does not match the amendment"
        ) from None


def evidence(con, rows):
    """Require independent pre-output refusals, negative lookups and immutable raw holds."""
    if not 1 <= len(rows) <= 4 or len({r["generation_id"] for r in rows}) != len(rows):
        raise pt.PaidError("A provider handoff needs distinct refusal evidence")
    proofs = []
    for row in rows:
        if (
            row["actor_id"] != ACTOR
            or row["route_tag"] != ORIGINAL
            or row["phase"] != "ordinary"
            or row["status"] != "quarantined_429"
            or row["error_code"] != "unexpected_http_429"
            or any(
                row[k] is not None
                for k in (
                    "cost_pico",
                    "input_tokens",
                    "output_tokens",
                    "response_json",
                    "usage_json",
                )
            )
            or not pt._strong_negative(con, row)
        ):
            raise pt.PaidError(
                "Only proved, undelivered upstream 429s permit a handoff"
            )
        prefix = (
            f"variant-a-v1/ordinary/{ACTOR}/{row['harness_id']}/{row['condition']}/"
        )
        if (
            not row["episode_id"].startswith(prefix)
            or row["episode_id"][len(prefix) :]
            not in pt.undelivered._registered_cases()
        ):
            raise pt.PaidError("Only registered local Workbench decisions are eligible")
        checks = []
        for kind, raw, when in con.execute(
            "SELECT event,details_json,created_utc FROM paid_audits WHERE request_id=? AND event IN ('unknown','429_generation_get','429_account_snapshot','quarantined_429','bounded_429_hold') ORDER BY id",
            (row["id"],),
        ):
            info = json.loads(raw)
            if kind == "429_generation_get" and (
                info.get("generation_id") != row["generation_id"]
                or info.get("http_status") != 404
            ):
                raise pt.PaidError("Prior generation evidence conflicts")
            checks.append([kind, info, when])
        if pt.attempt_number(row["ordinal"]) == 4 and not any(
            c[0] == "bounded_429_hold" for c in checks
        ):
            raise pt.PaidError("Missing evidence of the fourth refusal")
        proofs.append(
            {
                "id": row["id"],
                "generation_id": row["generation_id"],
                "canonical_sha256": row["payload_sha256"],
                "original_wire_sha256": pt.tariff.historical(con, row)[1],
                "reserve": row["reserved_pico"],
                "audit_sha256": digest(checks),
            }
        )
    return proofs


def epoch(con):
    """Load one immutable amendment with an independently stored audit copy."""
    value = con.execute(
        "SELECT value FROM paid_metadata WHERE key=?", (EVENT,)
    ).fetchone()
    if not value:
        if con.execute(
            "SELECT 1 FROM sqlite_master WHERE name='paid_provider_boundary'"
        ).fetchone():
            raise pt.PaidError("Missing provider amendment")
        return None
    grant = json.loads(value[0])
    approval = grant["approval"]
    src = approval["source_request_id"]
    copies = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id=? AND event=?",
        (src, EVENT),
    ).fetchall()
    if (
        len(copies) != 1
        or copies[0][0] != value[0]
        or approval
        != document(approval["new_route"], src, after_block=approval["after_block"])
        or grant["rate_sha256"]
        != digest({k: v for k, v in grant.items() if k != "rate_sha256"})
    ):
        raise pt.PaidError("Inconsistent provider amendment")
    verify_quote(
        grant["quote"], target(approval["new_route"]), at=grant["activated_utc"]
    )
    return grant


def selection(con, physical_id=None):
    grant = epoch(con)
    if grant and (physical_id is None or physical_id > grant["through_request_id"]):
        return target(grant["approval"]["new_route"]), grant["rate_sha256"]
    return None


def authorize(db_path, *, approval, runtime=None, boundary_check=None):
    """Administrative staging operation. No key is required and no inference is submitted."""
    if not isinstance(approval, dict) or approval != document(
        approval.get("new_route"),
        approval.get("source_request_id"),
        after_block=approval.get("after_block"),
    ):
        raise pt.PaidError("Exact reviewed provider amendment required")
    with pt._exclusive(db_path), pt._conn(db_path) as con:
        con.execute("BEGIN IMMEDIATE")
        prior = epoch(con)
        if prior:
            if prior["approval"] == approval:
                if prior["qualification"]["runtime"] != pt.trial.check_runtime(runtime):
                    raise pt.PaidError("Candidate qualification runtime changed")
                pt.trial.require(Path(db_path).parent, con, approval["new_route"])
                return prior
            raise pt.PaidError("A further migration requires a separate review")
        if (
            not pt.tariff._registration(con)
            or pt.price_refusal.hold(con, ACTOR)
            or time.time() < pt._deadline(con)
        ):
            raise pt.PaidError(
                "Resolve prior route changes and observe service cooldown first"
            )
        if con.execute("""SELECT 1 FROM paid_requests WHERE status NOT IN
            ('settled','rejected','quarantined_429','quarantined_undelivered_504',
             'quarantined_undelivered_responses','quarantined_price_refusal','quarantined_incomplete') LIMIT 1""").fetchone():
            raise pt.PaidError("Outstanding financial uncertainty")
        row = con.execute(
            "SELECT * FROM paid_requests WHERE id=?", (approval["source_request_id"],)
        ).fetchone()
        if not row:
            raise pt.PaidError("Missing source request")
        chain = pt._decision_rows(
            con,
            tuple(row[k] for k in pt.SCOPE_FIELDS),
            pt.logical_ordinal(row["ordinal"]),
        )
        after = approval["after_block"]
        boundary = None
        if after is None:
            if chain[-1]["id"] != row["id"]:
                raise pt.PaidError("Stale incident")
            proofs = evidence(con, chain)
        else:
            if boundary_check is None or chain[-1]["status"] != "settled":
                raise pt.PaidError(
                    "A clean boundary needs closed incident evidence and a sealed prefix"
                )
            proofs = evidence(con, [r for r in chain if r["id"] <= row["id"]])
            boundary = boundary_check(con, after)
            if not boundary or boundary.get("after_block") != after:
                raise pt.PaidError("Unverified boundary")
        route = target(approval["new_route"])
        old = pt.tariff.active_route(con, ACTOR)
        if Decimal(route.input_rate) > Decimal(old.input_rate) or Decimal(
            route.output_rate
        ) > Decimal(old.output_rate):
            raise pt.PaidError("Provider change would raise an approved cap")
        qualified = pt.trial.require(Path(db_path).parent, con, route.tag)
        if qualified["runtime"] != pt.trial.check_runtime(runtime):
            raise pt.PaidError("Candidate qualification runtime changed")
        quote = catalogue(route.tag)
        now = time.time()
        verify_quote(quote, route, at=now)
        through = con.execute("SELECT max(id) FROM paid_requests").fetchone()[0]
        grant = {
            "approval": approval,
            "through_request_id": through,
            "activated_utc": now,
            "quote": quote,
            "source_proofs": proofs,
            "boundary": boundary,
            "qualification": qualified,
        }
        grant["rate_sha256"] = digest(grant)
        con.execute("CREATE INDEX paid_provider_boundary ON paid_requests(actor_id,id)")
        con.execute("INSERT INTO paid_metadata VALUES(?,?)", (EVENT, pt._json(grant)))
        pt._audit(con, row["id"], EVENT, grant)
        return grant


def crossing(con, chain):
    if (
        not chain
        or chain[-1]["actor_id"] != ACTOR
        or chain[-1]["route_tag"] != ORIGINAL
        or not epoch(con)
        or epoch(con)["approval"]["after_block"] is not None
    ):
        return False
    if con.execute(
        "SELECT 1 FROM paid_audits WHERE request_id=? AND event='provider_transfer_stop'",
        (chain[-1]["id"],),
    ).fetchone():
        return False
    try:
        proofs = evidence(con, chain)
        grant = epoch(con)
        if (
            chain[-1]["id"] == grant["approval"]["source_request_id"]
            and proofs != grant["source_proofs"]
        ):
            return False
    except pt.PaidError:
        return False
    return True


def recheck(con, key, chain, route, basis):
    """No alternate send after positive or ambiguous exact evidence. Persist that stop."""
    proofs = evidence(con, chain)
    final = []
    for proof in proofs:
        try:
            record = pt.undelivered._exact_pair(key, proof["generation_id"])
        except pt.PaidError:
            record = {"http_status": None}
        final.append(
            {
                "id": proof["id"],
                "generation_id": proof["generation_id"],
                "utc": time.time(),
                "record": record,
            }
        )
        if record != {"generation_http": 404, "content_http": 404}:
            pt._audit(
                con, chain[-1]["id"], "provider_transfer_stop", {"observations": final}
            )
            con.execute(
                "INSERT OR REPLACE INTO paid_metadata VALUES(?,?)",
                ("provider_transfer_hold", str(chain[-1]["id"])),
            )
            con.commit()
            raise pt.PaidError("Late evidence prevents provider transfer")
    quote = catalogue(route.tag)
    verify_quote(quote, route, at=time.time())
    now = time.time()
    deadline = pt._deadline(con, chain[-1])
    if min(c["utc"] for c in final) < max(now - 90, deadline):
        raise pt.PaidError("Stale or premature transfer checks")
    return {
        "source_proofs": proofs,
        "observations": final,
        "quote": quote,
        "basis": basis,
        "not_before_utc": deadline,
        "old_route": ORIGINAL,
        "new_route": route.tag,
    }


def verify_link(con, prior, new):
    """Replay authenticates the exact transition independently of current catalog state."""
    saved = con.execute(
        "SELECT details_json FROM paid_audits WHERE request_id=? AND event='provider_transfer'",
        (new["id"],),
    ).fetchall()
    if len(saved) != 1 or not crossing(con, prior):
        raise pt.PaidError("Missing or unsafe provider transition")
    event = json.loads(saved[0][0])
    route, wire = pt.tariff.historical(con, new)
    proofs = evidence(con, prior)
    checks = event["observations"]
    verify_quote(event["quote"], route, at=new["created_utc"])
    deadline = event["not_before_utc"]
    recorded = pt._individual_deadline(con, prior[-1], 0)
    if (
        event["source_proofs"] != proofs
        or len(checks) != len(proofs)
        or deadline < recorded
        or any(
            c["id"] != p["id"]
            or c["generation_id"] != p["generation_id"]
            or c["record"] != {"generation_http": 404, "content_http": 404}
            or not max(deadline, new["created_utc"] - 90)
            <= c["utc"]
            <= new["created_utc"]
            for p, c in zip(proofs, checks, strict=True)
        )
        or event["old_route"] != ORIGINAL
        or event["new_route"] != route.tag
        or event["basis"]["wire_sha256"] != wire
        or event["basis"]["canonical_sha256"] != new["payload_sha256"]
        or event["basis"]["rate_sha256"] != epoch(con)["rate_sha256"]
    ):
        raise pt.PaidError("Inconsistent provider transition evidence")


def episode_labels(rows):
    """Classify using every physical attempt, including a failed original handoff."""
    labels = {}
    for row in rows:
        episode, tag, status = row["episode_id"], row["route_tag"], row["status"]
        record = labels.setdefault(
            episode,
            {"attempted": set(), "settled": set(), "physical": 0, "verified": True},
        )
        record["attempted"].add(tag)
        record["physical"] += 1
        if status == "settled":
            provider = "Baidu" if tag == ORIGINAL else OPTIONS.get(tag, ("",))[0]
            record["verified"] &= (
                bool(provider)
                and provider.casefold() == (row["actual_provider"] or "").casefold()
            )
            record["settled"].add(tag)
    for record in labels.values():
        attempted = record["attempted"]
        record.update(
            label="mixed"
            if len(attempted) > 1
            else "original"
            if attempted == {ORIGINAL}
            else "alternate",
            attempted=sorted(attempted),
            settled=sorted(record["settled"]),
        )
    return labels


def strata(con):
    """Return private episode labels without content. Each shared control is counted once."""
    cursor = con.cursor()
    cursor.row_factory = sqlite3.Row
    return episode_labels(
        cursor.execute(
            "SELECT episode_id,route_tag,status,actual_provider FROM paid_requests WHERE actor_id=? AND phase='ordinary' ORDER BY id",
            (ACTOR,),
        )
    )


def pair_stratum(left, right):
    """Preserve the registered all-pairs result. Keep heterogeneous sensitivities separate."""
    if any(
        not r or not r.get("settled") or not r.get("verified") for r in (left, right)
    ):
        return "unclassified"
    if len(left["attempted"]) != 1 or left["attempted"] != right["attempted"]:
        return "mixed"
    return left["label"]
