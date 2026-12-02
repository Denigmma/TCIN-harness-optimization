"""Reproduce the exact blocked wire boundaries from the first incident using local data."""

from unittest.mock import patch

from tcin_harness import paid_transport as billing
from tcin_harness.runtime import run_turn
from testing.bench import journal
from testing.bench.run_v2 import DATA, ROOT, corpus
from testing.bench.variant_a_gate import INCIDENT, no_send_proof, request_hash
from testing.bench.variant_a_runner import (
    _requests,
    arm_dir,
    options_factory,
    use_registry,
)


class BoundaryReached(Exception):
    """The input matched the independently pinned request digest before any send."""


def verify():
    """Replay only settled in-memory answers and archived tool advice, with no paid sender."""
    import json

    study = ROOT / "runs/variant-a-v1"
    plan = journal.read_json(INCIDENT)
    _, cases, _ = corpus(DATA)
    use_registry(ROOT / "configs/variant-a.json")
    verified = 0
    for digest, item in plan["receipts"].items():
        scope = item["scope"]
        model, harness, condition = (
            scope[k] for k in ("actor_id", "harness_id", "condition")
        )
        ident = scope["episode_id"].rsplit("/", 1)[-1]
        folder = arm_dir(study, model, harness, condition)
        receipt = journal.read_json(folder / "receipts" / (ident + ".json"))
        if journal.digest(receipt) != digest:
            receipt = journal.read_json(
                folder / "attempts" / ident / (digest + ".json")
            )
        assert journal.digest(receipt) == digest
        rows = _requests(
            study, "ordinary", model, harness, condition, ident, 1, bodies=True
        )
        proof = no_send_proof(study, scope, receipt, rows)
        if not proof:
            raise ValueError(f"No non-dispatch proof for {model}/{harness}")
        failed = receipt["turns"][-1]
        advice = iter(e["advisor"] for e in failed["trace"] if "advisor" in e)
        seen = []

        class Reader:
            max_output_tokens = 1536

            def __init__(self, *args, **kwargs):
                pass

            def step(self, body, endpoint, seen=seen, proof=proof, rows=rows):
                seen.append(endpoint)
                ordinal = len(seen)
                if ordinal < proof["ordinal"]:
                    r = rows[ordinal - 1]
                    assert r["status"] == "settled" and r["endpoint"] == endpoint
                    assert request_hash(body, endpoint, 1536) == r["payload_sha256"]
                    return json.loads(r["response_json"])
                assert ordinal == proof["ordinal"] and endpoint == proof["endpoint"]
                assert (
                    request_hash(body, proof["digest_kind"], 1536)
                    == proof["payload_sha256"]
                )
                raise BoundaryReached

            def post_chat(self, body):
                return self.step(body, "chat/completions")

            def post_responses(self, body):
                return self.step(body, "responses")

        with (
            patch.object(billing, "PaidClient", Reader),
            options_factory(
                study, model, harness, condition, ident, "ordinary"
            ) as bind,
        ):
            turn = run_turn(
                message=cases[ident]["messages"][0],
                state=cases[ident]["world"],
                actor_id=model,
                harness_id=harness,
                advisor=None
                if condition == "silence"
                else lambda _, it=advice: next(it),
                capture_errors=True,
                **bind(1),
            )
        if turn.get("error_class") != "BoundaryReached":
            raise ValueError(
                f"Wire could not reproduce {model}/{harness}: {turn.get('error_class')}"
            )
        verified += 1
    print(
        f"Verified {verified} sibling boundaries with cached decisions and no upstream requests."
    )


if __name__ == "__main__":
    verify()
