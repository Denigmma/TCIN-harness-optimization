"""Finite Kaggle inference on immutable weights and allowlisted Workbench records."""

import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from cryptography.exceptions import InvalidTag

from .remote_advisor import canonical, request
from .remote_advisor_crypto import cipher, new_key, open_packet, public, seal


class LoadedAdvisors:
    """Load each required released model once per bounded worker session."""

    def __init__(self, models):
        self.models = models
        self.loaded = {}

    def predictor(self, tier):
        import hashlib

        import torch

        from tcin_model.predict import Predictor

        if tier in self.loaded:
            return self.loaded[tier]
        if not torch.cuda.is_available():
            raise RuntimeError("The research worker requires a Kaggle GPU")
        cfg = self.models[tier]
        slug = cfg["kernel"].split("/")[1]
        paths = [
            p.parent
            for p in Path("/kaggle/input").rglob("checkpoint/model.json")
            if slug in p.parts
        ]
        valid = [
            p
            for p in paths
            if all(
                (p / k).is_file()
                and hashlib.sha256((p / k).read_bytes()).hexdigest() == v
                for k, v in cfg["files"].items()
            )
        ]
        if len(valid) != 1:
            raise RuntimeError("Expected exactly one pinned checkpoint")
        device = (
            "cuda:1"
            if tier == "qwen3-8b" and torch.cuda.device_count() > 1
            else "cuda:0"
        )
        self.loaded[tier] = Predictor.from_checkpoint(valid[0], device=device)
        return self.loaded[tier]

    def evaluate(self, items):
        """Use native single-state arithmetic while sharing weights and schema caches across the wave."""
        import torch

        answers = []
        for item in items:
            if request(item["tier"], item["record"]) != item:
                raise ValueError("Invalid input digest")
            predictor = self.predictor(item["tier"])
            device = predictor.model.device
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            value = predictor.predict(item["record"])
            torch.cuda.synchronize(device)
            answers.append(
                {
                    "id": item["id"],
                    "value": value,
                    "gpu_seconds": time.perf_counter() - start,
                    "gpu": torch.cuda.get_device_name(device),
                }
            )
        return answers


def exchange(url, aead, session, peer_public, payload):
    """Call the sole broker route, with responses bound to this encrypted request."""
    aad = ("request:" + session).encode()
    ticket = seal(aead, canonical(payload).encode(), aad)
    envelope = canonical(
        {"session": session, "worker": peer_public, "packet": ticket}
    ).encode()
    req = Request(
        url + "/v1/advice", data=envelope, headers={"Content-Type": "application/json"}
    )
    with urlopen(req, timeout=35) as response:
        reply = json.loads(response.read(32 * 1024 * 1024))
    return json.loads(open_packet(aead, reply["packet"], ("reply:" + ticket).encode()))


def run(cfg):
    """Serve finite waves until the controller drains, hard time expires or transport is lost."""
    env = LoadedAdvisors(cfg["models"])
    results = Path("/kaggle/working/remote-advisor.json")
    meta = {
        "session": cfg["session"],
        "protocol": cfg["protocol"],
        "mode": cfg["mode"],
        "predictor_source": cfg["predictor_source"],
        "sha256": {t: r["files"] for t, r in cfg["models"].items()},
    }
    if cfg["mode"] == "batch":
        items = cfg["items"]
        answers = env.evaluate(items)
        results.write_text(canonical({**meta, "outputs": answers}))
        print(f"Completed a verified batch with {len(answers)} states", flush=True)
        return
    key = new_key()
    worker = public(key)
    session = cfg["session"]
    aead = cipher(key, cfg["controller"], session)
    print(f"TCIN-ATTEST {session} {worker}", flush=True)
    start = time.monotonic()
    last_contact = start
    last_work = start
    completed = 0
    payload = {"op": "claim"}
    seen_command = False
    while time.monotonic() - start < cfg["max_seconds"] or payload["op"] == "finish":
        if payload["op"] == "finish" and time.monotonic() - start >= cfg["max_seconds"]:
            payload["close"] = True
        try:
            cmd = exchange(cfg["url"], aead, session, worker, payload)
            last_contact = time.monotonic()
            seen_command = True
        except (OSError, URLError, ValueError, InvalidTag) as e:
            # Logs contain exception types only; ciphertext, user text and URLs stay out.
            if time.monotonic() - last_contact > (
                cfg["outage_seconds"] if seen_command else cfg["attest_seconds"]
            ):
                raise RuntimeError(
                    f"Unable to reach the authenticated broker: {type(e).__name__}"
                ) from None
            time.sleep(3)
            continue
        if payload["op"] == "finish":
            completed += len(payload["outputs"])
        if cmd["op"] == "stop":
            break
        if cmd["op"] == "work":
            items = cmd["items"]
            outputs = env.evaluate(items)
            payload = {"op": "finish", "outputs": outputs}
            identifiers = [r["id"] for r in items]
            for index, group in enumerate(cfg.get("probe_ids", [])):
                if set(identifiers) == set(group):
                    if len(env.loaded) != 2:
                        raise RuntimeError(
                            "Both real trained predictors must finish each probe"
                        )
                    payload["probe"] = {
                        "stage": index,
                        "ids": identifiers,
                        "session": session,
                        "worker_public": worker,
                        "predictor_source": cfg["predictor_source"],
                        "sha256": meta["sha256"],
                        "wall_seconds": time.monotonic() - start,
                    }
            last_work = last_contact = time.monotonic()
            print(f"Scored {len(items)} private requests", flush=True)
        else:
            if time.monotonic() - last_work > cfg["idle_seconds"]:
                break
            payload = {"op": "claim"}
            time.sleep(1)
    results.write_text(
        canonical(
            {
                **meta,
                "completed": completed,
                "worker_public": worker,
                "wall_seconds": time.monotonic() - start,
            }
        )
    )
    print(
        f"Closed finite research worker after {completed} completed requests",
        flush=True,
    )
