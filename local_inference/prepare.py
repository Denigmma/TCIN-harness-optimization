"""Materialize pinned Kaggle packets and released weights without executing notebooks."""

import argparse
import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from scripts.remote_advisor_kaggle import PREDICTION_HASH, PREDICTION_SOURCES
from scripts.remote_advisor_verify import verify_states
from tcin_harness.remote_advisor import request, verify_weights
from tcin_harness.remote_advisor_crypto import digest

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
ART = HOME / "artifacts"
SESSIONS = ROOT / "runs/variant-a-v1/advisor/sessions"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value):
    """Keep each complete local record across interruptions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode()
        )
        stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def copy(source, dest):
    """Prefer independent copy-on-write files on APFS, retaining a portable fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        require(sha(source) == sha(dest), f"Existing copy differs: {dest.name}")
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "file"
        if (
            sys.platform != "darwin"
            or subprocess.run(
                ["/bin/cp", "-c", str(source), str(part)], check=False
            ).returncode
        ):
            shutil.copy2(source, part)
        os.replace(part, dest)


def session(version):
    matches = [
        p.parent
        for p in SESSIONS.glob("*/controller.json")
        if read(p).get("version") == version and read(p).get("mode") == "batch"
    ]
    require(len(matches) == 1, "Expected one retained private batch")
    return matches[0]


def packet(version):
    """Read the data JSON embedded in the version-pinned Kaggle source, never its code."""
    root = session(version)
    out = ART / "packets" / str(version)
    (notebook,) = (root / f"pinned-source-{version}").glob("*.ipynb")
    (code,) = [
        "".join(c["source"])
        for c in read(notebook)["cells"]
        if c.get("id") == "packaged-setup"
    ]
    encoded = re.search(r'blob = base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', code)
    require(encoded, "Missing sealed input")
    raw = base64.b64decode(encoded[1], validate=True)
    require(hashlib.sha256(raw).hexdigest() in code, "Source archive mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        config = json.loads(archive.read("remote.json"))
        hashes = {
            n: hashlib.sha256(archive.read("tcin_model/" + n)).hexdigest()
            for n in PREDICTION_SOURCES
        }
    require(
        digest(hashes) == config["predictor_source"] == PREDICTION_HASH,
        "Different predictor",
    )
    require(
        all(sha(ROOT / "src/tcin_model" / n) == h for n, h in hashes.items()),
        "Local source changed",
    )
    manifest = read(root / "packet-manifest.json")
    items = config["items"]
    require(config["session"] == root.name == manifest["session"], "Wrong session")
    require(
        digest(items) == manifest["input_sha256"]
        and [i["id"] for i in items] == manifest["ids"],
        "Packet changed",
    )
    require(
        config["probe_ids"]
        == manifest["probe_ids"]
        == [manifest["ids"][:2], manifest["ids"][2:4]],
        "Wrong probes",
    )
    require(
        all(request(i["tier"], i["record"]) == i for i in items), "Unregistered state"
    )
    verify_weights({t: m["files"] for t, m in config["models"].items()})
    copy(notebook, out / notebook.name)
    copy(notebook.parent / "kernel-metadata.json", out / "kernel-metadata.json")
    copy(root / "packet-manifest.json", out / "packet-manifest.json")
    save(out / "inputs.json", config)
    ctrl = read(root / "controller.json")
    if ctrl.get("phase") == "complete":
        ref = root / "remote-advisor.json"
        require(sha(ref) == ctrl["terminal_receipt_sha256"], "Untrusted receipt")
        verify_states(items, read(ref), manifest)
        for name in ("remote-advisor.json", "verified-smoke.json", "controller.json"):
            copy(root / name, out / name)
    print(
        version,
        ctrl["phase"],
        dict(Counter(i["tier"] for i in items[4:])),
        "plus four probes",
        flush=True,
    )
    return config


def materialize(models):
    """Validate each released layer and its exact original backbone snapshot."""
    for tier, desc in models.items():
        target = ART / "models" / tier
        run = ROOT / "outputs" / tier / "full/v1"
        provenance = read(run / "provenance.json")
        require(provenance["kernel"] == desc["kernel"], "Wrong training version")
        ckpt = run / "output" / tier / "full/checkpoint"
        copy(run / "provenance.json", target / "provenance.json")
        for name, h in desc["files"].items():
            require(sha(ckpt / name) == h, "Checkpoint mismatch")
            copy(ckpt / name, target / "checkpoint" / name)
        spec = read(ckpt / "model.json")["encoder"]
        base = ROOT / "outputs/backbones" / spec["model_id"] / spec["revision"]
        snap = read(base / "tcin-snapshot.json")
        require(
            all(snap[k] == spec[k] for k in ("model_id", "revision")), "Wrong backbone"
        )
        for src in base.iterdir():
            if src.is_file():
                copy(src, target / "backbone" / src.name)
        hashes = {
            p.name: sha(p) for p in (target / "backbone").iterdir() if p.is_file()
        }
        require(
            all(hashes[n] == h for n, h in snap["sha256"].items()),
            "Backbone digest mismatch",
        )
        require(
            {n for n in hashes if n.endswith(".safetensors")}
            == {n for n in snap["sha256"] if n.endswith(".safetensors")},
            "Unpinned shards",
        )
        save(
            target / "verified.json",
            {
                "kernel": desc["kernel"],
                "files": desc["files"],
                "encoder": spec,
                "backbone": hashes,
            },
        )
        print(tier, "verified", len(hashes), "backbone files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", type=int, nargs="+")
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    configs = [packet(v) for v in args.versions]
    if args.weights:
        materialize(configs[0]["models"])


if __name__ == "__main__":
    main()
