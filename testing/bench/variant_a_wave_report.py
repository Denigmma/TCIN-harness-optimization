"""Read-only resource attribution for deferred GPU waves in Variant A."""

import bisect
import collections
import hashlib
import json
import math
import sqlite3

from testing.bench import journal


def duration(value):
    """Distinguish a missing timer from a measured real zero."""
    if value is not None and (
        type(value) not in (int, float) or not math.isfinite(value) or value < 0
    ):
        raise ValueError("Invalid resource duration")
    return value


def mode(receipt):
    admission = receipt.get("wave_admission")
    if admission:
        if admission.get("mode") not in {"fresh", "continued-existing"}:
            raise ValueError("Unknown GPU wave admission")
        return admission["mode"]
    if "wave_active_seconds" in receipt or "wave_checkpoint" in receipt:
        return "wave-admission-unrecorded"
    return "no-wave-evidence"


def project(receipt):
    cp = (
        receipt.get("wave_checkpoint", {})
        if receipt["status"] == "awaiting_gpu"
        else {}
    )
    if receipt["status"] == "awaiting_gpu" and not cp:
        raise ValueError("Missing parked resource checkpoint")
    if cp and (cp["job"][-1] != receipt["id"] or cp["turn"] != len(receipt["turns"])):
        raise ValueError("Parked resource checkpoint identity mismatch")
    historical = [
        e for e in receipt.get("recovery", []) if "archived_gpu_checkpoint" in e
    ]
    state_ids = {e["request_id"] for e in historical}
    if cp:
        state_ids.add(cp["request_id"])
        state_ids.update(a[0] for a in cp.get("earlier_states", []))
    return {
        "mode": mode(receipt),
        "state_ids": sorted(state_ids),
        "parked_count": len(historical) + int(bool(cp)),
        "parked_utc": cp.get("parked_utc"),
        "active": duration(receipt.get("wave_active_seconds")),
        "resumed": duration(receipt.get("wave_resumed_active_seconds")),
        "closed_wait": duration(receipt.get("wave_parked_seconds")),
    }


def referenced(r):
    ids = set(r["wave"]["state_ids"])
    for t in (*r["turns"], *r.get("archived_failure_turns", [])):
        for e in t.get("trace", []):
            remote = e.get("advisor", {}).get("remote_advisor", {})
            if remote.get("id"):
                ids.add(remote["id"])
    return ids


def _check_proof(remote, tier):
    proof = remote.get("wave_provenance")
    origin = duration(remote.get("origin_gpu_seconds"))
    if not proof:
        return None
    if (
        proof.get("state_id") != remote["id"]
        or proof.get("tier") != tier
        or not isinstance(proof.get("result_sha256"), str)
        or len(proof["result_sha256"]) != 64
        or not proof.get("session")
        or type(proof.get("version")) is not int
        or duration(proof.get("gpu_seconds")) is None
        or origin is not None
        and not math.isclose(origin, proof["gpu_seconds"], abs_tol=1e-8)
    ):
        raise ValueError("GPU state, origin time or attestation mismatch")
    return {
        "tier": tier,
        "gpu": proof["gpu_seconds"],
        "queue": duration(proof.get("queue_seconds")),
        "observed_to_completion": duration(proof.get("observed_to_completion_seconds")),
        "digest": proof["result_sha256"],
        "session": proof["session"],
        "worker_version": proof["version"],
        "source": "receipt-provenance",
    }


def origins(study, cache):
    """Match distinct states against durable per-state results, without exposing tool content."""
    wanted = {}
    proofs = {}
    origin_values = {}
    for (_, _, tier, _), r in cache.items():
        for ident in referenced(r):
            if wanted.setdefault(ident, tier) != tier:
                raise ValueError("A state ID is shared by distinct checkpoints")
        for t in (*r["turns"], *r.get("archived_failure_turns", [])):
            for event in t.get("trace", []):
                remote = event.get("advisor", {}).get("remote_advisor", {})
                if not remote.get("id"):
                    continue
                ident = remote["id"]
                if remote.get("tier", tier) != tier:
                    raise ValueError("Advisor trace tier mismatch")
                original = duration(remote.get("origin_gpu_seconds"))
                if original is not None and not math.isclose(
                    origin_values.setdefault(ident, original),
                    original,
                    abs_tol=1e-8,
                ):
                    raise ValueError("Inconsistent original GPU times")
                proof = _check_proof(remote, tier)
                if proof and proofs.setdefault(ident, proof) != proof:
                    raise ValueError("Inconsistent GPU proof for a single queue state")
    found = {
        ident: {
            "tier": wanted[ident],
            "gpu": seconds,
            "queue": None,
            "observed_to_completion": None,
            "worker_version": None,
            "source": "saved-origin-timer",
        }
        for ident, seconds in origin_values.items()
    }
    found.update(proofs)
    attested_sessions = {}
    path = study / "advisor/remote.sqlite3"
    if not path.is_file() or not wanted:
        return found
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        clock = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='wave_completion_clock'"
        ).fetchone()
        timer = "c.finished_at,c.owner" if clock else "NULL,NULL"
        join = "LEFT JOIN wave_completion_clock c ON c.id=j.id" if clock else ""
        keys = list(wanted)
        for offset in range(0, len(keys), 400):
            group = keys[offset : offset + 400]
            sql = f"""SELECT j.id,json_extract(j.payload,'$.tier'),j.result,j.owner,j.created,j.claimed_at,
                {timer} FROM jobs j {join} WHERE j.id IN ({",".join("?" * len(group))})"""
            for (
                ident,
                tier,
                raw,
                owner,
                created,
                claimed,
                finished,
                clock_owner,
            ) in db.execute(sql, group):
                if (
                    tier != wanted[ident]
                    or clock_owner is not None
                    and owner != clock_owner
                ):
                    raise ValueError(
                        "Queue state does not match the recorded owner or checkpoint"
                    )
                if raw is None:
                    if ident in proofs:
                        raise ValueError("Published GPU proof has no queued result")
                    continue
                result = json.loads(raw)
                gpu = duration(result.get("gpu_seconds"))
                if result.get("id") != ident or gpu is None or gpu <= 0:
                    raise ValueError("Invalid durable per-state GPU measurement")
                digest = hashlib.sha256(raw.encode()).hexdigest()
                proof = proofs.get(ident, {})
                if proof and (
                    digest != proof["digest"]
                    or gpu != proof["gpu"]
                    or owner != proof["session"]
                ):
                    raise ValueError("GPU receipt disagrees with durable queue result")
                if ident in origin_values and not math.isclose(
                    origin_values[ident], gpu, abs_tol=1e-8
                ):
                    raise ValueError(
                        "Original GPU duration disagrees with durable queue result"
                    )
                persistent_proof = (
                    study / "advisor" / "sessions" / str(owner) / "verified-smoke.json"
                )
                if (
                    isinstance(owner, str)
                    and len(owner) == 32
                    and all(c in "0123456789abcdef" for c in owner)
                    and persistent_proof.is_file()
                ):
                    from scripts.remote_advisor_supervisor import checked_proof

                    if owner not in attested_sessions:
                        attested_sessions[owner] = checked_proof(
                            study / "advisor", owner
                        )
                    worker = attested_sessions[owner]
                    if proof and proof["worker_version"] != worker["version"]:
                        raise ValueError("Receipt and verified worker versions differ")
                else:
                    worker = {}
                measured_queue = (
                    max(0, claimed - created) if claimed is not None else None
                )
                observed = max(0, finished - created) if finished is not None else None
                for field, measured in (
                    ("queue", measured_queue),
                    ("observed_to_completion", observed),
                ):
                    saved = proof.get(field)
                    if saved is not None and (
                        measured is None
                        or not math.isclose(saved, measured, abs_tol=1e-8)
                    ):
                        raise ValueError("Receipt and queue resource clocks differ")
                found[ident] = {
                    "tier": tier,
                    "gpu": gpu,
                    "queue": measured_queue,
                    "observed_to_completion": observed,
                    "worker_version": worker.get(
                        "version", proof.get("worker_version")
                    ),
                    "source": "queue+provenance" if proof else "queue",
                }
    finally:
        db.close()
    return found


def summary(recs, states, as_of, quantiles):
    """Report censored wait separately from active time and origin predictor measurements."""
    ids = set()
    timers = collections.defaultdict(list)
    modes = collections.Counter()
    sources = collections.Counter()
    workers = collections.Counter()
    parked = 0
    for r in recs:
        w = r["wave"]
        modes[w["mode"]] += 1
        ids.update(referenced(r))
        parked += w["parked_count"]
        if w["parked_utc"] is not None:
            timers["open_park_age"].append(max(0, as_of - w["parked_utc"]))
        for key in ("active", "resumed", "closed_wait"):
            if w[key] is not None:
                timers[key].append(w[key])
        if w["active"] is not None and w["closed_wait"] is not None:
            timers["observed_active_plus_park"].append(
                w["active"]
                + w["closed_wait"]
                + (
                    max(0, as_of - w["parked_utc"])
                    if w["parked_utc"] is not None
                    else 0
                )
            )
    for ident in ids:
        if ident not in states:
            continue
        v = states[ident]
        sources[v["source"]] += 1
        if v["worker_version"] is not None:
            workers[str(v["worker_version"])] += 1
        for key in ("gpu", "queue", "observed_to_completion"):
            if v.get(key) is not None:
                timers[key].append(v[key])
    return {
        "episode_admission_counts": dict(modes),
        "park_events": parked,
        "wave_active_episode_seconds_sum": sum(timers["active"]),
        "closed_park_episode_seconds_sum": sum(timers["closed_wait"]),
        "currently_parked_elapsed_seconds_sum": sum(timers["open_park_age"]),
        "wave_active_episode_seconds": quantiles(timers["active"]),
        "resumed_active_episode_seconds": quantiles(timers["resumed"]),
        "closed_park_episode_seconds": quantiles(timers["closed_wait"]),
        "currently_parked_elapsed_seconds": quantiles(timers["open_park_age"]),
        "wave_active_plus_park_episode_seconds": quantiles(
            timers["observed_active_plus_park"]
        ),
        "unique_requested_states": len(ids),
        "unique_states_with_origin": sum(sources.values()),
        "origin_source_counts": dict(sources),
        "gpu_worker_versions_when_attested": dict(workers),
        "predictor_seconds_per_unique_state": quantiles(timers["gpu"]),
        "unique_state_predictor_seconds_sum": sum(timers["gpu"]),
        "queue_seconds_per_unique_state": quantiles(timers["queue"]),
        "enqueue_to_visible_result_seconds_per_unique_state": quantiles(
            timers["observed_to_completion"]
        ),
    }


def runtime_coverage(study, rows):
    """Attribute physical sends to the registered revisions by actual SQLite row ID."""
    main = study / "protocol/main.json"
    if not main.exists():
        return {"available": False}
    current = journal.read_json(main)
    names = ["initial"]
    cutoffs = []
    digests = [journal.digest(current)]
    for p in sorted(main.parent.glob("revision-*.json")):
        v = journal.read_json(p)
        if (
            v["previous_sha256"] != digests[-1]
            or cutoffs
            and v["through_billing_id"] < cutoffs[-1]
        ):
            raise ValueError("Invalid registered runtime revision chain")
        cutoffs.append(v["through_billing_id"])
        names.append(p.stem)
        digests.append(journal.digest(v["runtime"]))
    requests = collections.Counter()
    episodes = collections.defaultdict(set)
    for r in rows:
        if r["phase"] != "ordinary":
            continue
        i = bisect.bisect_left(cutoffs, r["billing_id"])
        requests[i] += 1
        episodes[r["episode_id"]].add(i)
    return {
        "available": True,
        "revisions": [
            {
                "name": name,
                "sha256": digests[i],
                "ordinary_physical_reservations": requests[i],
                "ordinary_episodes_with_any_request": sum(
                    i in ids for ids in episodes.values()
                ),
            }
            for i, name in enumerate(names)
        ],
        "ordinary_episodes_spanning_revisions": sum(
            len(ids) > 1 for ids in episodes.values()
        ),
    }


def native_qwen(cells):
    """Expose native actor and episode timings on the same scopes as the quality report."""
    rows = []
    for c in cells:
        if c["harness"] != "native" or not c["actor"].startswith("qwen/"):
            continue
        row = {"actor": c["actor"], "condition": c["condition"]}
        for name, obs_key, cost_key in (
            ("all_recorded", "observed", "all_billing"),
            ("complete_prefix", "prefix_observed", "prefix_billing"),
        ):
            obs = c[obs_key]
            billing = c[cost_key]
            wave = obs["scheduling"]
            row[name] = {
                "recorded_episodes": obs["recorded_episodes"],
                "turn_wall_seconds": obs["turn_wall_seconds"],
                "actor_decision_wall_seconds_including_replays": obs[
                    "actor_decision_wall_seconds_including_replays"
                ],
                "physical_send_to_first_outcome_seconds": billing[
                    "send_to_first_recorded_outcome_seconds"
                ],
                "observed_physical_episode_span_seconds": billing[
                    "observed_episode_first_send_to_last_outcome_seconds"
                ],
                **{
                    k: wave[k]
                    for k in (
                        "wave_active_episode_seconds",
                        "resumed_active_episode_seconds",
                        "closed_park_episode_seconds",
                        "currently_parked_elapsed_seconds",
                        "queue_seconds_per_unique_state",
                        "predictor_seconds_per_unique_state",
                        "enqueue_to_visible_result_seconds_per_unique_state",
                    )
                },
            }
        rows.append(row)
    return rows
