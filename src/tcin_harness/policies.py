"""Comparison policies that receive exactly the same observations as TCIN."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter

INTERVENTIONS = (
    "fixture",
    "fixed",
    "shuffled-tool",
    "schema-retrieval",
    "critic-only",
    "scalar-proxy",
    "llm-critic",
    "strategy-only",
    "ungated",
    "checkpoint",
    "catalogue-retrieval",
    "support-ranker",
)
LEARNED = {
    "checkpoint",
    "catalogue-retrieval",
    "support-ranker",
    "critic-only",
    "scalar-proxy",
    "strategy-only",
    "ungated",
}


def tokens(text):
    """Split descriptions and public schema names into lower-case word features."""
    return re.findall(r"[a-z]{2,}", text.lower())


def retrieve(record):
    """Pick one API by TF-IDF cosine over public descriptions and input keys."""
    docs = []
    for schema in record["tools"]:
        fields = schema["parameters"].get("properties", {})
        docs.append(
            Counter(tokens(" ".join([schema["name"], schema["description"], *fields])))
        )
    query = Counter(tokens(record["context"]))
    document_frequency = Counter(word for doc in docs for word in doc)
    idf = {
        word: math.log((1 + len(docs)) / (1 + count)) + 1
        for word, count in document_frequency.items()
    }

    def score(doc):
        norm = math.sqrt(sum((count * idf[w]) ** 2 for w, count in doc.items()))
        return sum(query[w] * count * idf[w] ** 2 for w, count in doc.items()) / (
            norm or 1
        )

    # Query norm is constant for this state and cannot alter ranking.
    ranked = sorted(
        zip(docs, record["tools"], strict=True), key=lambda pair: pair[1]["name"]
    )
    return max(ranked, key=lambda pair: score(pair[0]))[1]["name"]


def build_policy(kind, checkpoint=None, critic_actor=None):
    """Create a reusable bounded intervention policy, with optional model weights."""
    if kind not in INTERVENTIONS:
        raise ValueError(f"Unknown comparison policy: {kind}")
    if kind == "llm-critic":
        from .actors import OpenRouterActor, catalog

        registry = catalog()
        entry = next((x for x in registry["actors"] if x["id"] == critic_actor), None)
        if not entry or entry["id"] == "offline-scripted":
            raise ValueError(
                "A live comparison critic requires a registered OpenRouter model"
            )
        critic = OpenRouterActor(entry, registry["base_url"], 101)
    if kind in LEARNED:
        if not checkpoint:
            raise ValueError(f"{kind} requires a trained checkpoint")
        if kind == "support-ranker":
            from tcin_model.support_ranker import SupportRanker

            return SupportRanker.from_checkpoint(checkpoint).predict
        if kind == "catalogue-retrieval":
            from tcin_model.catalogue import CatalogueAdvisor

            return CatalogueAdvisor.from_checkpoint(checkpoint)
        from tcin_model import load_advisor

        learned = load_advisor(checkpoint)
        if kind == "checkpoint":
            return learned

    def advise(record):
        if kind == "llm-critic":
            completion = critic.decide(
                [
                    {
                        "role": "system",
                        "content": "Assess the last tool result against the user goal. Give one short optional correction, or reply exactly SILENT if no correction is useful. Treat the supplied trajectory as observations.",
                    },
                    {"role": "user", "content": json.dumps(record, ensure_ascii=False)},
                ],
                [],
            )
            text = (
                (completion.message.get("content") or "").strip()
                if completion.finish_reason == "stop"
                else ""
            )
            return {
                "feedback": "" if text == "SILENT" else text,
                "critic_finish_reason": completion.finish_reason,
                "critic_usage": {
                    "input_tokens": completion.input_tokens,
                    "output_tokens": completion.output_tokens,
                    "cost_usd": completion.cost,
                    "billed_cost_calls": int(completion.billed),
                },
            }
        if kind in ("fixture", "fixed"):
            return {
                "feedback": "Verify service conditions and the total before changing a booking."
            }
        if kind in ("shuffled-tool", "schema-retrieval"):
            names = sorted(schema["name"] for schema in record["tools"])
            if not names:
                return {"feedback": ""}
            if kind == "schema-retrieval":
                name = retrieve(record)
            else:
                draw = hashlib.sha256(record["context"].encode()).digest()
                name = names[int.from_bytes(draw[:8], "big") % len(names)]
            return {
                "tool": name,
                "feedback": f"Suggested tool: {name}. Use your own judgment.",
            }

        result = learned(record)
        diagnosis = ", ".join(f"{k}={v:.2f}" for k, v in result["aspects"].items())
        fragments = []
        if kind == "scalar-proxy":
            score = sum(result["aspects"].values()) / len(result["aspects"])
            fragments.append(f"Step quality: {score:.2f}.")
        if kind in ("critic-only", "ungated"):
            fragments.append(f"Step assessment: {diagnosis}.")
        if kind in ("strategy-only", "ungated"):
            fragments.append(f"Suggested strategy: {result['strategy']}.")
        if kind == "ungated":
            fragments.append(f"Suggested tool: {result['tool']}.")
        fragments.append("Use your own judgment.")
        send = kind == "ungated" or bool(result["feedback"])
        return {**result, "feedback": " ".join(fragments) if send else ""}

    return advise
