"""Exercise the full encrypted preflight and ordinary-job transition without GPU or billing."""

import hashlib
import json
import time
from types import SimpleNamespace

from scripts.remote_advisor import Broker, smoke_items
from scripts.remote_advisor_kaggle import PREDICTION_HASH, ROOT
from scripts.remote_advisor_verify import LiveProbe, runtime_metrics
from tcin_harness import remote_advisor_worker as worker
from tcin_harness.remote_advisor import PROTOCOL, TIERS, AdvisorQueue, canonical
from tcin_harness.remote_advisor_crypto import new_key, open_packet, public, seal


def test_worker_gate_requires_two_real_exchange_waves_before_ordinary_lease(
    tmp_path, monkeypatch
):
    probes = smoke_items("prewarm")
    ordinary = smoke_items("ordinary")[0]
    q = AdvisorQueue(tmp_path / "queue")
    q.submit([ordinary, *probes[:2]])
    key = new_key()
    session = "bounded-test"
    home = q.home / "sessions" / session
    home.mkdir(parents=True)
    broker = Broker(q, session, key, home, 48, 5)
    broker.probe = LiveProbe(probes)
    broker.version = 2
    broker.publish_probe_to = tmp_path / "published.json"
    registrations = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_bytes()
    )
    models = {
        r["encoder"]: {
            "files": {k: v["sha256"] for k, v in r["checkpoint"]["files"].items()}
        }
        for r in registrations
        if r["encoder"] in TIERS and r["variant"] == "full"
    }
    waves = []

    class FixtureInference:
        def __init__(self, models):
            self.loaded = {}

        def evaluate(self, items):
            waves.append([row["id"] for row in items])
            if items == [ordinary]:
                document = broker.publish_probe_to.read_bytes()
                assert hashlib.sha256(document).hexdigest() == broker.probe_hash
                assert len(json.loads(document)["predictions"]) == 4
            outputs = []
            for item in items:
                self.loaded[item["tier"]] = True
                catalogue = {"NO_TOOL": 0.5} | {
                    s["name"]: 0.1 for s in item["record"]["tools"]
                }
                outputs.append(
                    {
                        "id": item["id"],
                        "gpu": "offline-fixture",
                        "gpu_seconds": 0.1,
                        "value": {
                            "strategy": "CONTINUE",
                            "tool": "NO_TOOL",
                            "feedback": "",
                            "intervene": False,
                            "aspects": dict.fromkeys("abcd", 0.5),
                            "strategies": dict.fromkeys(
                                ("CONTINUE", "GATHER", "REPLAN", "RETRY"), 0.25
                            ),
                            "tools": {"CONTINUE": catalogue},
                        },
                    }
                )
            return outputs

    lost_first_finish_ack = False

    def exchange(url, aead, session_id, peer, body):
        nonlocal lost_first_finish_ack
        if not broker.peer:
            broker.attest(peer)
        ticket = seal(
            aead, canonical(body).encode(), ("request:" + session_id).encode()
        )
        response = broker.handle(
            {"session": session_id, "worker": peer, "packet": ticket}
        )
        if body.get("probe", {}).get("stage") == 0 and not lost_first_finish_ack:
            lost_first_finish_ack = True
            raise OSError("Dropped ack fixture")
        return json.loads(
            open_packet(aead, response["packet"], ("reply:" + ticket).encode())
        )

    monkeypatch.setattr(worker, "LoadedAdvisors", FixtureInference)
    monkeypatch.setattr(worker, "Path", lambda path: tmp_path / "remote-advisor.json")
    monkeypatch.setattr(worker, "exchange", exchange)
    monkeypatch.setattr(
        worker,
        "time",
        SimpleNamespace(monotonic=time.monotonic, sleep=lambda seconds: None),
    )
    worker.run(
        {
            "models": models,
            "predictor_source": PREDICTION_HASH,
            "session": session,
            "protocol": PROTOCOL,
            "mode": "warm",
            "url": "fixture",
            "controller": public(key),
            "probe_ids": broker.probe.ids,
            "max_seconds": 60,
            "idle_seconds": 30,
            "attest_seconds": 5,
            "outage_seconds": 5,
        }
    )
    assert waves == [*broker.probe.ids, [ordinary["id"]]]
    assert lost_first_finish_ack and q.status() == {"done": 5}
    assert json.loads((tmp_path / "remote-advisor.json").read_bytes())["completed"] == 5
    report = runtime_metrics(q)
    assert (
        sum(
            r["unique_states"]
            for r in report["distinct_gpu_calls"]
            if r["scope"] == "prewarm"
        )
        == 4
    )
    assert (
        sum(
            r["unique_states"]
            for r in report["distinct_gpu_calls"]
            if r["scope"] == "ordinary"
        )
        == 1
    )
