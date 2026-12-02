"""Package a finite private inference version with an explicit allowlist of source and data."""

import base64
import hashlib
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcin_harness.remote_advisor import (
    MODEL_HASH,
    PROTOCOL,
    TIERS,
    canonical,
    registered_goals,
    verify_weights,
)

SLUG = "tcin-variant-a-remote-advisor"
PREDICTION_SOURCES = (
    "data.py",
    "network.py",
    "encoder.py",
    "decision.py",
    "predict.py",
)
PREDICTION_HASH = "0d7b7608a5836ee000591635df183bebaef8a0b8046f7d3fd9420cb7d5023b1b"


class SubmissionRefused(RuntimeError):
    """No new Kaggle session was created, so the input lease can be returned."""


def create_stage(config, path):
    """Embed inference code and public handshake values, never process environments or key files."""
    rows = json.loads(
        (ROOT / "testing/bench/results/trained-summary.json").read_bytes()
    )
    models = {
        r["encoder"]: {
            "kernel": r["kernel"],
            "files": {k: x["sha256"] for k, x in r["checkpoint"]["files"].items()},
        }
        for r in rows
        if r["encoder"] in TIERS and r["variant"] == "full"
    }
    if {t: r["files"]["model.json"] for t, r in models.items()} != MODEL_HASH:
        raise ValueError(
            "Model registration differs from the remote inference protocol"
        )
    verify_weights({tier: row["files"] for tier, row in models.items()})
    predictor_source = {
        name: hashlib.sha256((ROOT / "src/tcin_model" / name).read_bytes()).hexdigest()
        for name in PREDICTION_SOURCES
    }
    if (
        hashlib.sha256(canonical(predictor_source).encode()).hexdigest()
        != PREDICTION_HASH
    ):
        raise ValueError("The study's registered prediction implementation has changed")
    cfg = {
        **config,
        "models": models,
        "protocol": PROTOCOL,
        "predictor_source": PREDICTION_HASH,
    }
    if cfg["mode"] == "warm" and not re.fullmatch(
        r"https://[a-z0-9-]+\.trycloudflare\.com", cfg["url"]
    ):
        raise ValueError("The warm worker requires the designated HTTPS relay")
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("tcin_harness/__init__.py", "")
        z.writestr(
            "tcin_harness/remote_advisor_panel.json", canonical(registered_goals())
        )
        for file in (
            "remote_advisor.py",
            "remote_advisor_crypto.py",
            "remote_advisor_worker.py",
        ):
            z.write(ROOT / "src/tcin_harness" / file, "tcin_harness/" + file)
        for file in ("__init__.py", *PREDICTION_SOURCES):
            z.write(ROOT / "src/tcin_model" / file, "tcin_model/" + file)
        z.writestr("remote.json", canonical(cfg))
    buf = blob.getvalue()
    code = f'''import base64, hashlib, io, os, subprocess, sys, zipfile
from pathlib import Path
root = Path("/kaggle/temp/tcin-remote")
root.mkdir(parents=True, exist_ok=True)
blob = base64.b64decode("{base64.b64encode(buf).decode()}")
assert hashlib.sha256(blob).hexdigest() == "{hashlib.sha256(buf).hexdigest()}"
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    archive.extractall(root)
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "transformers==4.57.6", "peft==0.17.1", "bitsandbytes==0.49.2", "accelerate==1.15.0", "safetensors==0.8.0", "cryptography>=41"], check=True)'''
    path.mkdir(parents=True, exist_ok=True)
    book = json.loads((ROOT / "notebooks/remote-advisor.ipynb").read_bytes())
    setup = next(c for c in book["cells"] if c.get("id") == "packaged-setup")
    setup["source"] = code.splitlines(keepends=True)
    (path / "remote-advisor.ipynb").write_text(json.dumps(book))
    metadata = {
        "id": "denismuradyan/" + SLUG,
        "title": "TCIN Variant A Remote Advisor",
        "code_file": "remote-advisor.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [r["kernel"].rsplit("/", 1)[0] for r in models.values()],
    }
    (path / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata["id"]
