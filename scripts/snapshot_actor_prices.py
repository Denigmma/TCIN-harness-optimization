"""Audit reviewed actor identifiers against public OpenRouter metadata without inference."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
API = "https://openrouter.ai/api/v1/models"


def read_source(url, path):
    """Read an archived HTTP response or fetch public metadata without credentials."""
    if path:
        return path.read_bytes()
    with urlopen(url, timeout=40) as response:
        return response.read()


def per_million(raw):
    """Convert decimal per-token prices from the API into dollars per million."""
    return float(Decimal(raw) * 1_000_000)


def snapshot(catalogue_file=None, endpoint_folder=None):
    """Freeze model rates and the range of tool-capable standard routes."""
    registry = json.loads((ROOT / "configs/actors.json").read_text())
    raw = read_source(API, catalogue_file)
    entries = {item["id"]: item for item in json.loads(raw)["data"]}
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    report = {
        "retrieved_utc": stamp,
        "source": API,
        "response_sha256": hashlib.sha256(raw).hexdigest(),
        "models": {},
    }
    for actor in registry["actors"]:
        key = actor["id"]
        if key == "offline-scripted":
            continue
        model = entries[key]
        endpoint_url = f"{API}/{key}/endpoints"
        endpoint_file = (
            endpoint_folder / (key.replace("/", "--") + ".json")
            if endpoint_folder
            else None
        )
        routes_raw = read_source(endpoint_url, endpoint_file)
        routes = []
        for record in json.loads(routes_raw)["data"]["endpoints"]:
            if "tools" not in record["supported_parameters"] or record.get(
                "service_tier"
            ) not in (None, "standard", "default"):
                continue
            routes.append(
                {
                    "tag": record["tag"],
                    "provider": record["provider_name"],
                    "status": record["status"],
                    "pricing": record["pricing"],
                }
            )
        if "tools" not in model["supported_parameters"] or not routes:
            raise ValueError(f"No advertised tool-capable standard endpoint for {key}")
        report["models"][key] = {
            "pricing": model["pricing"],
            "supported_parameters": model["supported_parameters"],
            "context_length": model["context_length"],
            "input_modalities": model["architecture"]["input_modalities"],
            "weights": model.get("hugging_face_id"),
            "endpoints_url": endpoint_url,
            "endpoints_sha256": hashlib.sha256(routes_raw).hexdigest(),
            "tool_routes": routes,
        }
        if key.startswith("anthropic/"):
            actor["pricing"] = model["pricing"]
        actor.update(
            input_usd_per_million=per_million(model["pricing"]["prompt"]),
            output_usd_per_million=per_million(model["pricing"]["completion"]),
            supports_seed="seed" in model["supported_parameters"],
            supports_temperature="temperature" in model["supported_parameters"],
            input_modalities=model["architecture"]["input_modalities"],
            context_length=model["context_length"],
        )
    registry["checked"] = stamp[:10]
    return registry, report


def main():
    """Update the local study registry only when explicitly invoked."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalogue-file", type=Path)
    p.add_argument("--endpoint-folder", type=Path)
    p.add_argument("--output", type=Path, required=True)
    opt = p.parse_args()
    registry, report = snapshot(opt.catalogue_file, opt.endpoint_folder)
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    opt.output.write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "configs/actors.json").write_text(json.dumps(registry, indent=2) + "\n")
    print(
        f"Verified {len(report['models'])} live catalogue entries at {report['retrieved_utc']}"
    )


if __name__ == "__main__":
    main()
