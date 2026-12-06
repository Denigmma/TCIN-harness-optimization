"""Compare the frozen Harrier tokenizer with the optional Mistral regex offline.

Use python -B -m scripts.variant_a_tokenizer_audit after collection. The audit
reads cached extension inputs and writes counts only. No model weights are loaded.
"""

import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "runs/variant-a-v1/extension"
BUNDLE = ROOT / "local_inference/artifacts/models/harrier-0.6b"


def clip(tokens, limit):
    """Match EncoderModel.embed before padding and attention masking."""
    if len(tokens) <= limit:
        return tokens
    prefix = limit // 3
    return tokens[:prefix] + tokens[-(limit - prefix) :]


def compare(texts, limit, frozen, alternative):
    """Count changed token sequences before and after the exact prefix/suffix cut."""
    result = {
        "token_limit": limit,
        "occurrences_in_cached_states": texts.total(),
        "unique_texts": len(texts),
        "unique_different_raw": 0,
        "unique_different_clipped": 0,
        "occurrences_different_clipped": 0,
        "unique_clipped_by_frozen_encoder": 0,
    }
    for text, count in texts.items():
        left, right = (
            tok([text], add_special_tokens=True, verbose=False)["input_ids"][0]
            for tok in (frozen, alternative)
        )
        changed = clip(left, limit) != clip(right, limit)
        result["unique_different_raw"] += left != right
        result["unique_different_clipped"] += changed
        result["occurrences_different_clipped"] += count * changed
        result["unique_clipped_by_frozen_encoder"] += len(left) > limit
    return result


def inputs():
    """Recreate the same query prefix and canonical tool descriptions as inference."""
    from tcin_harness.remote_advisor_crypto import digest
    from tcin_model.data import describe_tools
    from tcin_model.encoder import QUERY

    contexts, tools = Counter(), Counter()
    for path in FOLDER.glob("advice/*/*.json"):
        packet = json.loads(path.read_bytes())
        item = packet["data"]["item"]
        if item["tier"] != "harrier-0.6b":
            continue
        if digest(packet["data"]) != packet["sha256"] or path.stem != item["id"]:
            raise ValueError("Cached Harrier input failed integrity verification")
        record = item["record"]
        contexts[QUERY + record["context"]] += 1
        tools.update(describe_tools(record)[1])
    if not contexts or not tools:
        raise ValueError("Missing cached Harrier contexts or tools")
    return contexts, tools


def audit():
    """Load only local tokenizers and check both against the distributed pre-tokenizer."""
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
    )
    from transformers import AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()
    source = BUNDLE / "backbone"
    config = json.loads((source / "config.json").read_bytes())
    original = json.loads((source / "tokenizer.json").read_bytes())["pre_tokenizer"]
    spec = json.loads((BUNDLE / "checkpoint/model.json").read_bytes())["encoder"]
    opts = {"local_files_only": True, "trust_remote_code": False}
    frozen = AutoTokenizer.from_pretrained(source, **opts)
    alternative = AutoTokenizer.from_pretrained(source, fix_mistral_regex=True, **opts)
    contexts, tools = inputs()

    def matches(tokenizer):
        return (
            json.loads(tokenizer.backend_tokenizer.to_str())["pre_tokenizer"]
            == original
        )

    return {
        "scope": "Harrier extension advice cache, including any qualification inputs stored there",
        "comparison": "Frozen loader versus fix_mistral_regex=True, with identical model input clipping",
        "transformers": version("transformers"),
        "tokenizers": version("tokenizers"),
        "backbone_model_type": config["model_type"],
        "config_transformers_version": config["transformers_version"],
        "frozen_matches_distributed_pre_tokenizer": matches(frozen),
        "alternative_matches_distributed_pre_tokenizer": matches(alternative),
        "contexts": compare(contexts, spec["context_tokens"], frozen, alternative),
        "tools": compare(tools, spec["tool_tokens"], frozen, alternative),
        "scope_limit": "Counts describe cached input strings. No predictions or downstream effects were estimated.",
    }


if __name__ == "__main__":
    output = json.dumps(audit(), indent=2) + "\n"
    destination = FOLDER / "analysis/tokenizer-audit.json"
    destination.parent.mkdir(mode=0o700, exist_ok=True)
    destination.write_text(output, encoding="utf-8")
    print(output, end="")
